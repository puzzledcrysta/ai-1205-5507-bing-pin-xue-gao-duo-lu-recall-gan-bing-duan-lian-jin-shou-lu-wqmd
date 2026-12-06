"""Contracts for versioned recall experiment replay and store replenishment conclusions."""

from __future__ import annotations

import dataclasses
from typing import Any

CONCLUSION_VERSION_CUTOFF = "CUTOFF_SNAPSHOT"
CONCLUSION_VERSION_PARTIAL = "PARTIAL_REFRESH"
CONCLUSION_VERSION_FULL = "FULL_EVIDENCE"

ROLLBACK_SCOPE_NONE = "NO_ROLLBACK"
ROLLBACK_SCOPE_PILOT = "PILOT_STORES"
ROLLBACK_SCOPE_ALL = "ALL_STORES"


@dataclasses.dataclass(frozen=True)
class ReplayPolicy:
    """Thresholds that let the system decide the conclusion version and rollback scope."""

    cutoff_evidence_threshold: float = 0.60
    full_evidence_threshold: float = 0.95
    min_relative_uplift: float = 0.05
    cutoff_rollback_scope: str = ROLLBACK_SCOPE_PILOT
    partial_rollback_scope: str = ROLLBACK_SCOPE_PILOT
    full_rollback_scope: str = ROLLBACK_SCOPE_ALL
    no_rollback_scope: str = ROLLBACK_SCOPE_NONE

    def payload(self) -> dict[str, Any]:
        return {
            "cutoff_evidence_threshold": self.cutoff_evidence_threshold,
            "full_evidence_threshold": self.full_evidence_threshold,
            "min_relative_uplift": self.min_relative_uplift,
            "cutoff_rollback_scope": self.cutoff_rollback_scope,
            "partial_rollback_scope": self.partial_rollback_scope,
            "full_rollback_scope": self.full_rollback_scope,
            "no_rollback_scope": self.no_rollback_scope,
        }


@dataclasses.dataclass(frozen=True)
class ExperimentArmSpec:
    arm_id: str
    expected_clicks: float = 0.0

    @classmethod
    def from_raw(cls, raw: Any) -> ExperimentArmSpec:
        if isinstance(raw, str):
            return cls(arm_id=raw.strip().upper(), expected_clicks=0.0)
        return cls(
            arm_id=str(raw["arm_id"]).strip().upper(),
            expected_clicks=float(raw.get("expected_clicks", raw.get("expected_attributions", 0.0))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"arm_id": self.arm_id, "expected_clicks": self.expected_clicks}


@dataclasses.dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    control_arm_id: str
    arms: tuple[ExperimentArmSpec, ...]
    pilot_store_ids: tuple[str, ...] = ()
    description: str = ""

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> ExperimentSpec:
        arms = tuple(ExperimentArmSpec.from_raw(a) for a in raw.get("arms", ()))
        return cls(
            experiment_id=str(raw["experiment_id"]).strip().upper(),
            control_arm_id=str(raw["control_arm_id"]).strip().upper(),
            arms=arms,
            pilot_store_ids=tuple(
                str(s).strip().upper() for s in raw.get("pilot_store_ids", ()) if str(s).strip()
            ),
            description=str(raw.get("description", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "control_arm_id": self.control_arm_id,
            "arms": [a.to_dict() for a in self.arms],
            "pilot_store_ids": list(self.pilot_store_ids),
            "description": self.description,
        }

    def arm_ids(self) -> tuple[str, ...]:
        return tuple(a.arm_id for a in self.arms)


@dataclasses.dataclass(frozen=True)
class AttributionRecord:
    record_id: str
    experiment_id: str
    arm_id: str
    store_id: str
    event_ts: int
    attributed_ts: int
    exposures: float = 0.0
    clicks: float = 0.0
    orders: float = 0.0
    revenue: float = 0.0

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> AttributionRecord:
        return cls(
            record_id=str(raw["record_id"]).strip(),
            experiment_id=str(raw["experiment_id"]).strip().upper(),
            arm_id=str(raw["arm_id"]).strip().upper(),
            store_id=str(raw.get("store_id", "")).strip().upper(),
            event_ts=int(raw.get("event_ts", raw["attributed_ts"])),
            attributed_ts=int(raw["attributed_ts"]),
            exposures=float(raw.get("exposures", raw.get("impressions", 0.0))),
            clicks=float(raw.get("clicks", raw.get("attributed_clicks", 0.0))),
            orders=float(raw.get("orders", raw.get("conversions", 0.0))),
            revenue=float(raw.get("revenue", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "experiment_id": self.experiment_id,
            "arm_id": self.arm_id,
            "store_id": self.store_id,
            "event_ts": self.event_ts,
            "attributed_ts": self.attributed_ts,
            "exposures": self.exposures,
            "clicks": self.clicks,
            "orders": self.orders,
            "revenue": self.revenue,
        }


@dataclasses.dataclass(frozen=True)
class IngestionResult:
    accepted: int
    duplicates: int
    conflicting_duplicates: int
    total_records: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "duplicates": self.duplicates,
            "conflicting_duplicates": self.conflicting_duplicates,
            "total_records": self.total_records,
        }


@dataclasses.dataclass(frozen=True)
class ArmMetrics:
    arm_id: str
    exposures: float
    clicks: float
    orders: float
    revenue: float
    metric_value: float
    uplift_vs_control: float | None
    is_control: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "exposures": self.exposures,
            "clicks": self.clicks,
            "orders": self.orders,
            "revenue": self.revenue,
            "metric_value": round(self.metric_value, 8),
            "uplift_vs_control": None if self.uplift_vs_control is None else round(self.uplift_vs_control, 8),
            "is_control": self.is_control,
        }


@dataclasses.dataclass(frozen=True)
class LateAttributionShift:
    crossed_win_loss_line: bool
    cutoff_winner_arm_id: str | None
    full_winner_arm_id: str | None
    late_record_count: int
    late_clicks: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "crossed_win_loss_line": self.crossed_win_loss_line,
            "cutoff_winner_arm_id": self.cutoff_winner_arm_id,
            "full_winner_arm_id": self.full_winner_arm_id,
            "late_record_count": self.late_record_count,
            "late_clicks": round(self.late_clicks, 8),
        }


@dataclasses.dataclass(frozen=True)
class StoreReplenishmentAction:
    action_id: str
    experiment_id: str
    store_id: str
    arm_id: str
    action_type: str
    decided_revision: int
    criterion_hash: str
    decided_winner: str | None
    executed_ts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "experiment_id": self.experiment_id,
            "store_id": self.store_id,
            "arm_id": self.arm_id,
            "action_type": self.action_type,
            "decided_revision": self.decided_revision,
            "criterion_hash": self.criterion_hash,
            "decided_winner": self.decided_winner,
            "executed_ts": self.executed_ts,
        }


@dataclasses.dataclass(frozen=True)
class ReplenishmentConclusion:
    conclusion_id: str
    conclusion_key: str
    experiment_id: str
    revision: int
    conclusion_version: str
    winner_arm_id: str | None
    control_arm_id: str
    cutoff_ts: int
    issued_ts: int
    evidence_completeness: float
    expected_clicks: float
    received_clicks: float
    basis_record_count: int
    snapshot_reproducible: bool
    rollback_scope: str
    rollback_arm_ids: tuple[str, ...]
    rollback_store_ids: tuple[str, ...]
    arm_metrics: tuple[ArmMetrics, ...]
    late_attribution_shift: LateAttributionShift
    retained_executed_actions: tuple[StoreReplenishmentAction, ...]
    index_sample_version: str
    index_feature_version: str
    index_version_id: str
    index_fallback_active: bool
    index_config_hash: str
    policy_digest: str
    prior_winner_arm_id: str | None
    duplicate: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "conclusion_id": self.conclusion_id,
            "conclusion_key": self.conclusion_key,
            "experiment_id": self.experiment_id,
            "revision": self.revision,
            "conclusion_version": self.conclusion_version,
            "winner_arm_id": self.winner_arm_id,
            "control_arm_id": self.control_arm_id,
            "cutoff_ts": self.cutoff_ts,
            "issued_ts": self.issued_ts,
            "evidence_completeness": round(self.evidence_completeness, 6),
            "expected_clicks": self.expected_clicks,
            "received_clicks": round(self.received_clicks, 8),
            "basis_record_count": self.basis_record_count,
            "snapshot_reproducible": self.snapshot_reproducible,
            "rollback_scope": self.rollback_scope,
            "rollback_arm_ids": list(self.rollback_arm_ids),
            "rollback_store_ids": list(self.rollback_store_ids),
            "arm_metrics": [m.to_dict() for m in self.arm_metrics],
            "late_attribution_shift": self.late_attribution_shift.to_dict(),
            "retained_executed_actions": [a.to_dict() for a in self.retained_executed_actions],
            "retained_action_criterion": "ORIGINAL_EXECUTED_CRITERION",
            "index": {
                "sample_version": self.index_sample_version,
                "feature_version": self.index_feature_version,
                "version_id": self.index_version_id,
                "fallback_active": self.index_fallback_active,
                "config_hash": self.index_config_hash,
            },
            "policy_digest": self.policy_digest,
            "prior_winner_arm_id": self.prior_winner_arm_id,
            "duplicate": self.duplicate,
        }

    def to_dict(self) -> dict[str, Any]:
        return self.as_dict()


@dataclasses.dataclass(frozen=True)
class IndexVersionRecord:
    sample_version: str
    feature_version: str
    version_id: str
    status: str
    sample_count: int
    feature_count: int
    config_hash: str
    created_ts: int
    duplicate: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_version": self.sample_version,
            "feature_version": self.feature_version,
            "version_id": self.version_id,
            "status": self.status,
            "sample_count": self.sample_count,
            "feature_count": self.feature_count,
            "config_hash": self.config_hash,
            "created_ts": self.created_ts,
            "duplicate": self.duplicate,
        }


@dataclasses.dataclass(frozen=True)
class IndexSwitchResult:
    requested_sample_version: str
    requested_feature_version: str
    version_id: str
    activated: bool
    status: str
    error_code: str | None
    active_version_id: str | None
    active_sample_version: str | None
    active_feature_version: str | None
    lock_seq: int
    switch_ts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_sample_version": self.requested_sample_version,
            "requested_feature_version": self.requested_feature_version,
            "version_id": self.version_id,
            "activated": self.activated,
            "status": self.status,
            "error_code": self.error_code,
            "active_version_id": self.active_version_id,
            "active_sample_version": self.active_sample_version,
            "active_feature_version": self.active_feature_version,
            "lock_seq": self.lock_seq,
            "switch_ts": self.switch_ts,
        }


@dataclasses.dataclass(frozen=True)
class IndexBinding:
    sample_version: str
    feature_version: str
    version_id: str
    samples: dict[str, Any]
    features: dict[str, Any]
    config_hash: str
    fallback_active: bool
    requested_sample_version: str | None
    requested_feature_version: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_version": self.sample_version,
            "feature_version": self.feature_version,
            "version_id": self.version_id,
            "sample_count": len(self.samples),
            "feature_count": len(self.features),
            "config_hash": self.config_hash,
            "fallback_active": self.fallback_active,
            "requested_sample_version": self.requested_sample_version,
            "requested_feature_version": self.requested_feature_version,
        }

    def aligned_dataset(self) -> dict[str, Any]:
        return {
            "index": self.to_dict(),
            "samples": self.samples,
            "features": self.features,
        }

    def aligned_rows(self) -> list[dict[str, Any]]:
        """Join samples and features on sku_id from the SAME version pair (single read)."""
        return [
            {
                "sku_id": sku_id,
                "sample": self.samples[sku_id],
                "feature": self.features.get(sku_id, {}),
                "version_id": self.version_id,
                "fallback_active": self.fallback_active,
            }
            for sku_id in sorted(self.samples)
        ]
