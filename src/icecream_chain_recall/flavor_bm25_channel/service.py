"""Public service facade for BM25 lexical recall and alias canonicalization."""

from __future__ import annotations

from icecream_chain_recall.flavor_bm25_channel.bm25_retriever import (
    AliasUnionFind,
    run_bm25_retrieval,
)
from icecream_chain_recall.flavor_bm25_channel.contracts import AliasEquivalenceClass, Bm25ChannelHit
from icecream_chain_recall.frozen_intent_embed.contracts import FrozenSkuDoc


class FlavorBm25ChannelService:
    """Provides order-independent SKU packaging alias canonicalization and BM25 recall."""

    def __init__(
        self,
        catalog: list[FrozenSkuDoc] | None = None,
        alias_groups: list[list[str]] | None = None,
    ) -> None:
        self._catalog: list[FrozenSkuDoc] = list(catalog) if catalog else []
        self._alias_uf = AliasUnionFind()
        if alias_groups:
            self.register_alias_groups(alias_groups)

    def register_alias_groups(self, groups: list[list[str]]) -> list[AliasEquivalenceClass]:
        for grp in groups:
            self._alias_uf.merge_group(grp)
        return self._alias_uf.equivalence_classes()

    def index_catalog(self, catalog: list[FrozenSkuDoc]) -> int:
        self._catalog = list(catalog)
        return len(self._catalog)

    def canonicalize_alias(self, term: str) -> str:
        return self._alias_uf.canonicalize(term)

    def recall(
        self,
        query_text: str,
        required_pack_alias: str = "",
        top_k: int = 10,
    ) -> list[Bm25ChannelHit]:
        return run_bm25_retrieval(
            query_text=query_text,
            catalog=self._catalog,
            alias_uf=self._alias_uf,
            required_pack_alias=required_pack_alias,
            top_k=top_k,
        )
