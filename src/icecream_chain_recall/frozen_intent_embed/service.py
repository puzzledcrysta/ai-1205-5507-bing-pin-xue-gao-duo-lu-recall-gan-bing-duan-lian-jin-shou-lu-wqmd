"""Public service facade for frozen intent dense vector recall."""

from __future__ import annotations

from icecream_chain_recall.frozen_intent_embed.contracts import (
    EmbedChannelHit,
    FrozenSkuDoc,
    VectorIndexSummary,
)
from icecream_chain_recall.frozen_intent_embed.intent_vectorizer import (
    EMBED_DIM,
    build_catalog_embeddings,
    encode_dense_vector,
    score_intent_channel,
)


class FrozenIntentEmbedService:
    """Computes dense embedding recall candidates for ice cream replenishment queries."""

    def __init__(self, catalog: list[FrozenSkuDoc] | None = None, dim: int = EMBED_DIM) -> None:
        self._dim = dim
        self._catalog: list[FrozenSkuDoc] = []
        self._vectors: dict[str, list[float]] = {}
        self._grams: dict[str, set[str]] = {}
        self._summary = VectorIndexSummary(0, dim, {}, 0.0)
        if catalog:
            self.index_catalog(catalog)

    def index_catalog(self, catalog: list[FrozenSkuDoc]) -> int:
        self._catalog = list(catalog)
        self._vectors, self._grams, self._summary = build_catalog_embeddings(
            self._catalog, dim=self._dim
        )
        return len(self._catalog)

    def recall(
        self,
        query_text: str,
        preferred_tier: str = "",
        top_k: int = 10,
    ) -> list[EmbedChannelHit]:
        return score_intent_channel(
            query_text=query_text,
            catalog=self._catalog,
            precomputed_vectors=self._vectors,
            precomputed_grams=self._grams,
            preferred_tier=preferred_tier,
            top_k=top_k,
        )

    def recall_batch(self, query_texts: list[str], top_k: int = 10) -> list[list[EmbedChannelHit]]:
        return [self.recall(q, top_k=top_k) for q in query_texts]

    def index_summary(self) -> VectorIndexSummary:
        return self._summary

    @staticmethod
    def embed_text(text: str, dim: int = EMBED_DIM) -> list[float]:
        return encode_dense_vector(text, dim=dim)
