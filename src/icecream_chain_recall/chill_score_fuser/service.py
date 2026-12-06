"""Public service facade for heterogeneous frozen channel score fusion."""

from __future__ import annotations

from icecream_chain_recall.chill_score_fuser.contracts import FusedRecallPool
from icecream_chain_recall.chill_score_fuser.hetero_fuser import (
    fuse_heterogeneous_channels,
    logsumexp_softmax,
    welford_zscore,
)
from icecream_chain_recall.cold_coop_graph.contracts import CoopGraphHit
from icecream_chain_recall.core import ColdChainThresholds, load_cold_thresholds
from icecream_chain_recall.dryice_melt_guard.contracts import BanRevisionSnapshot
from icecream_chain_recall.flavor_bm25_channel.contracts import Bm25ChannelHit
from icecream_chain_recall.frozen_intent_embed.contracts import EmbedChannelHit


class ChillScoreFuserService:
    """Fuses 3 heterogeneous recall channels with ban_version/config_hash cache invalidation."""

    def __init__(self, thresholds: ColdChainThresholds | None = None) -> None:
        self._cfg = thresholds or load_cold_thresholds()
        self._pool_cache: dict[str, FusedRecallPool] = {}
        self._cached_hash: str | None = None

    def _evict_on_hash_change(self, config_hash: str) -> None:
        if self._cached_hash != config_hash:
            self._pool_cache.clear()
            self._cached_hash = config_hash

    def fuse_channels(
        self,
        query_id: str,
        embed_hits: list[EmbedChannelHit],
        bm25_hits: list[Bm25ChannelHit],
        coop_hits: list[CoopGraphHit],
        ban_snapshot: BanRevisionSnapshot | None = None,
        use_cache: bool = True,
    ) -> FusedRecallPool:
        ban_ver = ban_snapshot.ban_version if ban_snapshot else 0
        cfg_hash = ban_snapshot.config_hash if ban_snapshot else "unbanned-default"
        self._evict_on_hash_change(cfg_hash)

        cache_key = f"{cfg_hash}:{query_id}"
        if use_cache and cache_key in self._pool_cache:
            prev = self._pool_cache[cache_key]
            return FusedRecallPool(
                query_id=query_id,
                ban_version=prev.ban_version,
                config_hash=prev.config_hash,
                cache_hit=True,
                candidates=prev.candidates,
            )

        fused = fuse_heterogeneous_channels(
            embed_hits=embed_hits,
            bm25_hits=bm25_hits,
            coop_hits=coop_hits,
            thresholds=self._cfg,
        )
        pool = FusedRecallPool(
            query_id=query_id,
            ban_version=ban_ver,
            config_hash=cfg_hash,
            cache_hit=False,
            candidates=tuple(fused),
        )
        if use_cache:
            self._pool_cache[cache_key] = pool
        return pool

    def cache_entries(self) -> int:
        return len(self._pool_cache)

    @staticmethod
    def standardize_welford(values: list[float], eps: float = 1e-8) -> list[float]:
        return welford_zscore(values, eps=eps)

    @staticmethod
    def stable_softmax(logits: list[float], tau: float = 1.0) -> list[float]:
        return logsumexp_softmax(logits, tau=tau)
