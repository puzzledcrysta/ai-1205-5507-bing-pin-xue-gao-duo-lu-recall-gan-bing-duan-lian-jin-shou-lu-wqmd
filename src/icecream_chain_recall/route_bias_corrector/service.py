"""Public service facade for melt-ban filtering and IPS exposure position debiasing."""

from __future__ import annotations

from icecream_chain_recall.chill_score_fuser.contracts import FusedRecallPool
from icecream_chain_recall.core import ColdChainThresholds, load_cold_thresholds
from icecream_chain_recall.dryice_melt_guard.contracts import BanRevisionSnapshot
from icecream_chain_recall.frozen_intent_embed.contracts import FrozenSkuDoc
from icecream_chain_recall.route_bias_corrector.contracts import (
    DebiasedPoolResult,
    RecallEvalReport,
)
from icecream_chain_recall.route_bias_corrector.ips_debiaser import (
    apply_veto_and_ips_debias,
    evaluate_post_veto_metrics,
)


class RouteBiasCorrectorService:
    """Applies cold-chain veto filtering and IPS position debiasing with ban-hash cache invalidation."""

    def __init__(self, thresholds: ColdChainThresholds | None = None) -> None:
        self._cfg = thresholds or load_cold_thresholds()
        self._debias_cache: dict[str, DebiasedPoolResult] = {}
        self._active_hash: str | None = None

    def _invalidate_if_hash_shifted(self, config_hash: str) -> None:
        if self._active_hash != config_hash:
            self._debias_cache.clear()
            self._active_hash = config_hash

    def debias_pool(
        self,
        fused_pool: FusedRecallPool,
        sku_catalog: dict[str, FrozenSkuDoc],
        ban_snapshot: BanRevisionSnapshot | None,
        use_cache: bool = True,
    ) -> DebiasedPoolResult:
        cfg_hash = ban_snapshot.config_hash if ban_snapshot else fused_pool.config_hash
        ban_ver = ban_snapshot.ban_version if ban_snapshot else fused_pool.ban_version
        self._invalidate_if_hash_shifted(cfg_hash)

        key = f"{cfg_hash}:{fused_pool.query_id}"
        if use_cache and key in self._debias_cache:
            prev = self._debias_cache[key]
            return DebiasedPoolResult(
                query_id=fused_pool.query_id,
                ban_version=prev.ban_version,
                config_hash=prev.config_hash,
                pool_status=prev.pool_status,
                cache_hit=True,
                deliverable=prev.deliverable,
                intercepted_skus=prev.intercepted_skus,
                intercept_reasons=prev.intercept_reasons,
            )

        debiased, intercepted, reasons = apply_veto_and_ips_debias(
            fused_candidates=list(fused_pool.candidates),
            sku_catalog=sku_catalog,
            ban_snapshot=ban_snapshot,
            thresholds=self._cfg,
        )
        status = "DELIVERABLE" if debiased else "EMPTY_POST_VETO_POOL"
        result = DebiasedPoolResult(
            query_id=fused_pool.query_id,
            ban_version=ban_ver,
            config_hash=cfg_hash,
            pool_status=status,
            cache_hit=False,
            deliverable=tuple(debiased),
            intercepted_skus=tuple(intercepted),
            intercept_reasons=reasons,
        )
        if use_cache:
            self._debias_cache[key] = result
        return result

    def evaluate_pools(
        self,
        results: list[DebiasedPoolResult],
        relevant_by_query: dict[str, tuple[str, ...]],
        k: int = 5,
    ) -> RecallEvalReport:
        pairs = [
            (list(r.deliverable), relevant_by_query.get(r.query_id, ()))
            for r in results
        ]
        return evaluate_post_veto_metrics(pairs, k=k)

    def cache_size(self) -> int:
        return len(self._debias_cache)
