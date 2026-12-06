"""Deterministic veto precedence lattice and SQLite WAL optimistic-locked ban revisions."""

from __future__ import annotations

import json
import sqlite3
from typing import Callable

from icecream_chain_recall.core import (
    BanRevisionStaleError,
    ColdChainCatalogStore,
    ColdChainThresholds,
    digest_dict,
)
from icecream_chain_recall.dryice_melt_guard.contracts import (
    BanRevisionSnapshot,
    ColdTelemetrySignal,
    SkuVetoVerdict,
)

VetoEvaluator = Callable[[ColdTelemetrySignal, ColdChainThresholds], str | None]


def _rule_temp_breach(sig: ColdTelemetrySignal, cfg: ColdChainThresholds) -> str | None:
    return "TEMP_BREACH" if sig.chamber_temp_c > cfg.melt_temp_ceiling_c else None


def _rule_dryice_exhausted(sig: ColdTelemetrySignal, cfg: ColdChainThresholds) -> str | None:
    return "DRYICE_EXHAUSTED" if sig.dryice_kg < cfg.min_dryice_kg else None


def _rule_freezer_offline(sig: ColdTelemetrySignal, cfg: ColdChainThresholds) -> str | None:
    return "FREEZER_OFFLINE" if not sig.freezer_online else None


def _rule_pack_damage(sig: ColdTelemetrySignal, cfg: ColdChainThresholds) -> str | None:
    return "PACK_DAMAGE" if not sig.pack_intact else None


DEFAULT_VETO_RULES: tuple[VetoEvaluator, ...] = (
    _rule_temp_breach,
    _rule_dryice_exhausted,
    _rule_freezer_offline,
    _rule_pack_damage,
)


def evaluate_signal_with_precedence(
    signal: ColdTelemetrySignal,
    thresholds: ColdChainThresholds,
    rules: tuple[VetoEvaluator, ...] = DEFAULT_VETO_RULES,
) -> SkuVetoVerdict:
    """Apply all rules and pick deterministic highest-precedence veto code."""
    hits: set[str] = set()
    for rule_fn in rules:
        code = rule_fn(signal, thresholds)
        if code:
            hits.add(code)

    if not hits:
        return SkuVetoVerdict(
            sku_id=signal.sku_id,
            depot_id=signal.depot_id,
            is_banned=False,
            primary_veto_code="CLEAR",
            triggered_rules=(),
            observed_ts=signal.observed_ts,
        )

    rank_map = {code: idx for idx, code in enumerate(thresholds.veto_precedence)}
    ordered_hits = tuple(sorted(hits, key=lambda c: (rank_map.get(c, 999), c)))
    return SkuVetoVerdict(
        sku_id=signal.sku_id,
        depot_id=signal.depot_id,
        is_banned=True,
        primary_veto_code=ordered_hits[0],
        triggered_rules=ordered_hits,
        observed_ts=signal.observed_ts,
    )


def commit_ban_revision_cas(
    store: ColdChainCatalogStore,
    revision_label: str,
    thresholds: ColdChainThresholds,
    verdicts: dict[str, SkuVetoVerdict],
    signals_by_sku: dict[str, ColdTelemetrySignal],
    published_ts: int,
    expected_lock_seq: int | None = None,
    scope: str = "cold_chain",
) -> BanRevisionSnapshot:
    """Persist new melt-ban revision and update pointer via SQLite WAL optimistic lock."""
    banned_skus = sorted(sid for sid, v in verdicts.items() if v.is_banned)
    reason_map = {sid: verdicts[sid].primary_veto_code for sid in banned_skus}
    cfg_hash = digest_dict(
        {
            "policy_tag": thresholds.policy_tag,
            "revision_label": revision_label,
            "melt_temp_ceiling_c": thresholds.melt_temp_ceiling_c,
            "min_dryice_kg": thresholds.min_dryice_kg,
            "reason_map": reason_map,
        }
    )

    def _tx(conn: sqlite3.Connection) -> tuple[int, int]:
        ptr = conn.execute(
            "SELECT active_ban_version, lock_seq FROM ban_pointer WHERE scope = ?",
            (scope,),
        ).fetchone()
        cur_lock = int(ptr["lock_seq"]) if ptr is not None else 0
        if expected_lock_seq is not None and expected_lock_seq != cur_lock:
            raise BanRevisionStaleError(
                "STALE_BAN_LOCK",
                f"expected lock_seq={expected_lock_seq}, actual={cur_lock}",
            )

        try:
            cur = conn.execute(
                "INSERT INTO ban_revisions "
                "(revision_label, config_hash, banned_skus_json, reason_map_json, published_ts) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    revision_label,
                    cfg_hash,
                    json.dumps(banned_skus, ensure_ascii=False),
                    json.dumps(reason_map, sort_keys=True, ensure_ascii=False),
                    published_ts,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise BanRevisionStaleError("DUPLICATE_BAN_REVISION", f"label={revision_label} exists") from exc

        ban_ver = int(cur.lastrowid)
        next_lock = cur_lock + 1
        conn.execute(
            "INSERT INTO ban_pointer (scope, active_ban_version, revision_label, config_hash, lock_seq) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(scope) DO UPDATE SET "
            "active_ban_version=excluded.active_ban_version, revision_label=excluded.revision_label, "
            "config_hash=excluded.config_hash, lock_seq=excluded.lock_seq",
            (scope, ban_ver, revision_label, cfg_hash, next_lock),
        )
        for sid, verdict in sorted(verdicts.items()):
            sig = signals_by_sku[sid]
            conn.execute(
                "INSERT OR REPLACE INTO sku_cold_status "
                "(sku_id, depot_id, chamber_temp_c, dryice_kg, primary_veto_code, all_veto_codes_json, observed_ts, ban_version) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sid,
                    verdict.depot_id,
                    sig.chamber_temp_c,
                    sig.dryice_kg,
                    verdict.primary_veto_code,
                    json.dumps(list(verdict.triggered_rules), ensure_ascii=False),
                    verdict.observed_ts,
                    ban_ver,
                ),
            )
        return ban_ver, next_lock

    ban_ver, next_lock = store.run_wal_unit(_tx, write=True)
    return BanRevisionSnapshot(
        ban_version=ban_ver,
        revision_label=revision_label,
        config_hash=cfg_hash,
        lock_seq=next_lock,
        banned_skus=frozenset(banned_skus),
        verdicts=verdicts,
        published_ts=published_ts,
    )
