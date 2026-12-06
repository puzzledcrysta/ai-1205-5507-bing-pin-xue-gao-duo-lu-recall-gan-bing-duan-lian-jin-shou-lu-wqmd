"""Deterministic conclusion engine for frozen-experiment replay and store replenishment.

The engine always judges on the cutoff snapshot so an activity conclusion can be reproduced
on the day it is due; delayed click attribution is only used to (a) measure evidence
completeness, which adjudicates the conclusion version and rollback scope, and (b) detect
whether attribution crossed the win/loss line after store actions were already executed.
Already-executed store actions are carried through verbatim under their original criterion.
"""

from __future__ import annotations

import hashlib

from icecream_chain_recall.core import digest_dict
from icecream_chain_recall.experiment_replay.contracts import (
    CONCLUSION_VERSION_CUTOFF,
    CONCLUSION_VERSION_FULL,
    CONCLUSION_VERSION_PARTIAL,
    ROLLBACK_SCOPE_NONE,
    ArmMetrics,
    AttributionRecord,
    ExperimentSpec,
    LateAttributionShift,
    ReplayPolicy,
    StoreReplenishmentAction,
)


def records_by_arm(
    records: tuple[AttributionRecord, ...] | list[AttributionRecord],
    cutoff_ts: int | None,
) -> dict[str, list[AttributionRecord]]:
    """Group attribution records per arm, optionally truncated at the cutoff snapshot."""
    grouped: dict[str, list[AttributionRecord]] = {}
    for rec in records:
        if cutoff_ts is not None and rec.attributed_ts > cutoff_ts:
            continue
        grouped.setdefault(rec.arm_id, []).append(rec)
    return grouped

def compute_arm_metrics(
    spec: ExperimentSpec,
    records: tuple[AttributionRecord, ...] | list[AttributionRecord],
    cutoff_ts: int | None,
    min_relative_uplift: float,
) -> tuple[tuple[ArmMetrics, ...], str | None]:
    """Compute per-arm metrics and the winning arm for a given snapshot boundary."""
    grouped = records_by_arm(records, cutoff_ts)
    control_metric = 0.0
    metrics: list[ArmMetrics] = []
    for arm in spec.arms:
        arm_records = grouped.get(arm.arm_id, [])
        exposures = sum(r.exposures for r in arm_records)
        clicks = sum(r.clicks for r in arm_records)
        orders = sum(r.orders for r in arm_records)
        revenue = sum(r.revenue for r in arm_records)
        metric = clicks / exposures if exposures > 0.0 else clicks
        is_control = arm.arm_id == spec.control_arm_id
        if is_control:
            control_metric = metric
        metrics.append(
            ArmMetrics(
                arm_id=arm.arm_id,
                exposures=round(exposures, 8),
                clicks=round(clicks, 8),
                orders=round(orders, 8),
                revenue=round(revenue, 8),
                metric_value=metric,
                uplift_vs_control=None,
                is_control=is_control,
            )
        )

    winners: list[tuple[float, str]] = []
    finalized: list[ArmMetrics] = []
    for m in metrics:
        if m.is_control:
            finalized.append(m)
            continue
        if control_metric > 0.0:
            uplift = (m.metric_value - control_metric) / control_metric
        else:
            uplift = 1.0 if m.metric_value > 0.0 else 0.0
        finalized.append(
            ArmMetrics(
                arm_id=m.arm_id,
                exposures=m.exposures,
                clicks=m.clicks,
                orders=m.orders,
                revenue=m.revenue,
                metric_value=m.metric_value,
                uplift_vs_control=uplift,
                is_control=False,
            )
        )
        if uplift >= min_relative_uplift:
            winners.append((uplift, m.arm_id))

    if not grouped:
        # No attribution has arrived at all: there is no defensible winner yet.
        return tuple(finalized), None
    if winners:
        winners.sort(key=lambda item: (-item[0], item[1]))
        winner = winners[0][1]
    else:
        winner = spec.control_arm_id
    return tuple(finalized), winner


def evidence_completeness(
    spec: ExperimentSpec,
    records: tuple[AttributionRecord, ...] | list[AttributionRecord],
    cutoff_ts: int | None = None,
) -> tuple[float, float, float]:
    """Return (completeness, expected_clicks, received_clicks) for the deciding snapshot.

    Completeness is judged only over the records this conclusion actually counts (those at
    or before the cutoff). It is what adjudicates the conclusion version and rollback
    scope: a cutoff snapshot that is still short of expected clicks must not claim a full
    conclusion, even if late attribution has already landed in the store.
    """
    expected = sum(arm.expected_clicks for arm in spec.arms)
    received = sum(r.clicks for r in records if cutoff_ts is None or r.attributed_ts <= cutoff_ts)
    if expected > 0.0:
        completeness = min(1.0, max(0.0, received / expected))
    else:
        completeness = 1.0 if received > 0.0 else 0.0
    return completeness, round(expected, 8), round(received, 8)


def adjudicate_conclusion_version(completeness: float, policy: ReplayPolicy) -> str:
    """Evidence completeness decides which conclusion version is publishable right now."""
    if completeness >= policy.full_evidence_threshold:
        return CONCLUSION_VERSION_FULL
    if completeness >= policy.cutoff_evidence_threshold:
        return CONCLUSION_VERSION_PARTIAL
    return CONCLUSION_VERSION_CUTOFF


def adjudicate_rollback(
    winner_arm_id: str | None,
    spec: ExperimentSpec,
    conclusion_version: str,
    policy: ReplayPolicy,
    observed_store_ids: tuple[str, ...],
    observed_arm_ids: tuple[str, ...] = (),
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Return (scope, rollback_arm_ids, rollback_store_ids) tied to evidence version."""
    treatment_arms = tuple(
        a.arm_id
        for a in spec.arms
        if a.arm_id != spec.control_arm_id and (not observed_arm_ids or a.arm_id in observed_arm_ids)
    )
    if winner_arm_id is None:
        # Nothing has arrived yet: no defensible verdict, so nothing is rolled back.
        return ROLLBACK_SCOPE_NONE, (), ()
    winner_is_treatment = winner_arm_id != spec.control_arm_id
    if winner_is_treatment:
        return ROLLBACK_SCOPE_NONE, (), ()

    if conclusion_version == CONCLUSION_VERSION_FULL:
        scope = policy.full_rollback_scope
    elif conclusion_version == CONCLUSION_VERSION_PARTIAL:
        scope = policy.partial_rollback_scope
    else:
        scope = policy.cutoff_rollback_scope

    if scope == ROLLBACK_SCOPE_NONE:
        return ROLLBACK_SCOPE_NONE, (), ()

    if scope == "ALL_STORES":
        stores = tuple(sorted(set(spec.pilot_store_ids) | set(observed_store_ids)))
    elif spec.pilot_store_ids:
        stores = tuple(sorted(spec.pilot_store_ids))
    else:
        stores = tuple(sorted(set(observed_store_ids)))
    return scope, treatment_arms, stores


def detect_late_attribution_shift(
    spec: ExperimentSpec,
    records: tuple[AttributionRecord, ...] | list[AttributionRecord],
    cutoff_ts: int,
    cutoff_winner: str | None,
    full_winner: str | None,
) -> LateAttributionShift:
    late_records = [r for r in records if r.attributed_ts > cutoff_ts]
    return LateAttributionShift(
        crossed_win_loss_line=cutoff_winner != full_winner,
        cutoff_winner_arm_id=cutoff_winner,
        full_winner_arm_id=full_winner,
        late_record_count=len(late_records),
        late_clicks=round(sum(r.clicks for r in late_records), 8),
    )


def basis_digest(records: tuple[AttributionRecord, ...] | list[AttributionRecord], cutoff_ts: int) -> str:
    """Stable digest over the cutoff-snapshot records actually counted into the conclusion."""
    basis = sorted(
        (r.record_id, r.arm_id, r.store_id, r.attributed_ts, r.exposures, r.clicks, r.orders, r.revenue)
        for r in records
        if r.attributed_ts <= cutoff_ts
    )
    return digest_dict({"cutoff_ts": cutoff_ts, "basis": basis})


def policy_digest(policy: ReplayPolicy, spec: ExperimentSpec) -> str:
    return digest_dict({"policy": policy.payload(), "experiment": spec.to_dict()})


def conclusion_key(experiment_id: str) -> str:
    return f"REPLENISH-CONCLUSION::{experiment_id}"


def conclusion_identity(
    experiment_id: str,
    cutoff_ts: int,
    index_version_id: str,
    pol_digest: str,
    record_basis_digest: str,
    conclusion_version: str,
    evidence_completeness: float,
) -> tuple[str, str]:
    """Deterministic conclusion id + dedup key so reruns and concurrent resends collapse.

    The dedup key intentionally excludes the conclusion version and completeness so an
    exact rerun of the same cutoff snapshot (even after late attribution arrived) resolves
    to the already-published conclusion instead of minting a duplicate count.
    """
    dedup_key = digest_dict(
        {
            "experiment_id": experiment_id,
            "cutoff_ts": cutoff_ts,
            "index_version_id": index_version_id,
            "policy_digest": pol_digest,
            "record_basis_digest": record_basis_digest,
        }
    )
    conclusion_id = "REPL-" + hashlib.sha256(
        f"{dedup_key}|{conclusion_version}|{round(evidence_completeness, 6)}".encode("utf-8")
    ).hexdigest()[:16]
    return conclusion_id, dedup_key
