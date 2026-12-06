"""Public service facade for cold-cabinet co-occurrence graph recall."""

from __future__ import annotations

from icecream_chain_recall.cold_coop_graph.contracts import CoopEdge, CoopGraphHit, CoopGraphStats
from icecream_chain_recall.cold_coop_graph.cooccurrence_walker import (
    build_weighted_coop_graph,
    compute_graph_stats,
    personalized_two_hop_walk,
)
from icecream_chain_recall.frozen_intent_embed.contracts import FrozenSkuDoc


class ColdCoopGraphService:
    """Provides 2-hop personalized co-purchase recall and topology diagnostics over frozen SKUs."""

    def __init__(self, catalog: list[FrozenSkuDoc] | None = None) -> None:
        self._catalog: list[FrozenSkuDoc] = []
        self._adj: dict[str, tuple[CoopEdge, ...]] = {}
        self._stats = CoopGraphStats(0, 0, 0, (), 0.0)
        if catalog:
            self.index_catalog(catalog)

    def index_catalog(self, catalog: list[FrozenSkuDoc]) -> int:
        self._catalog = list(catalog)
        self._adj = build_weighted_coop_graph(self._catalog)
        self._stats = compute_graph_stats(self._adj)
        return len(self._catalog)

    def recall(
        self,
        seed_sku_ids: list[str] | tuple[str, ...],
        alpha: float = 0.65,
        top_k: int = 10,
    ) -> list[CoopGraphHit]:
        return personalized_two_hop_walk(
            seed_sku_ids=seed_sku_ids,
            catalog=self._catalog,
            adjacency=self._adj,
            alpha=alpha,
            top_k=top_k,
        )

    def neighbor_count(self, sku_id: str) -> int:
        return len(self._adj.get(sku_id.upper(), ()))

    def graph_stats(self) -> CoopGraphStats:
        return self._stats
