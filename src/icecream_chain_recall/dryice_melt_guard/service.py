"""Public service facade for dry-ice cold-chain melt veto gate."""

from __future__ import annotations

from typing import Any

from icecream_chain_recall.core import ColdChainCatalogStore, ColdChainThresholds, load_cold_thresholds
from icecream_chain_recall.dryice_melt_guard.contracts import (
    BanRevisionSnapshot,
    ColdTelemetrySignal,
    SkuVetoVerdict,
)
from icecream_chain_recall.dryice_melt_guard.melt_veto_engine import (
    DEFAULT_VETO_RULES,
    VetoEvaluator,
    commit_ban_revision_cas,
    evaluate_signal_with_precedence,
)


class DryIceMeltGuardService:
    """Evaluates cold-chain telemetry with deterministic precedence and publishes CAS ban versions."""

    def __init__(
        self,
        store: ColdChainCatalogStore,
        thresholds: ColdChainThresholds | None = None,
    ) -> None:
        self._store = store
        self._cfg = thresholds or load_cold_thresholds()

    def evaluate_telemetry(
        self,
        raw_signals: list[dict[str, Any]],
        rules: tuple[VetoEvaluator, ...] = DEFAULT_VETO_RULES,
    ) -> tuple[dict[str, SkuVetoVerdict], dict[str, ColdTelemetrySignal]]:
        signals_by_sku: dict[str, ColdTelemetrySignal] = {}
        verdicts: dict[str, SkuVetoVerdict] = {}
        for item in raw_signals:
            sig = ColdTelemetrySignal.from_raw(item)
            prior = signals_by_sku.get(sig.sku_id)
            if prior is None or sig.observed_ts >= prior.observed_ts:
                signals_by_sku[sig.sku_id] = sig
        for sid in sorted(signals_by_sku):
            verdicts[sid] = evaluate_signal_with_precedence(
                signals_by_sku[sid],
                thresholds=self._cfg,
                rules=rules,
            )
        return verdicts, signals_by_sku

    def publish_ban_revision(
        self,
        revision_label: str,
        raw_signals: list[dict[str, Any]],
        published_ts: int,
        expected_lock_seq: int | None = None,
        rules: tuple[VetoEvaluator, ...] = DEFAULT_VETO_RULES,
    ) -> BanRevisionSnapshot:
        verdicts, sigs = self.evaluate_telemetry(raw_signals, rules=rules)
        return commit_ban_revision_cas(
            store=self._store,
            revision_label=revision_label,
            thresholds=self._cfg,
            verdicts=verdicts,
            signals_by_sku=sigs,
            published_ts=published_ts,
            expected_lock_seq=expected_lock_seq,
        )

    def current_pointer(self) -> dict[str, Any] | None:
        return self._store.current_ban_pointer("cold_chain")

    def list_revisions(self) -> list[dict[str, Any]]:
        return self._store.list_ban_revisions()
