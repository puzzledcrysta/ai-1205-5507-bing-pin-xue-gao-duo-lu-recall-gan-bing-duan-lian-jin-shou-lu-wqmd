"""Deterministic hashed n-gram + thermal tier dense embedding vectorizer."""

from __future__ import annotations

import hashlib
import math
from collections import Counter

from icecream_chain_recall.frozen_intent_embed.contracts import (
    EmbedChannelHit,
    FrozenSkuDoc,
    VectorIndexSummary,
)

EMBED_DIM = 48
THERMAL_TIER_WEIGHTS: dict[str, float] = {
    "ULTRA_COLD_25": 0.08,
    "DEEP_FREEZE_22": 0.05,
    "STANDARD_18": 0.02,
}


def extract_char_ngrams(text: str) -> list[str]:
    cleaned = "".join(ch for ch in text.lower() if not ch.isspace())
    grams: list[str] = []
    for n in (1, 2, 3):
        if len(cleaned) >= n:
            for i in range(len(cleaned) - n + 1):
                grams.append(cleaned[i : i + n])
    return grams


def encode_dense_vector(
    text: str,
    extra_tokens: tuple[str, ...] = (),
    dim: int = EMBED_DIM,
) -> list[float]:
    vec = [0.0] * dim
    tokens = extract_char_ngrams(text) + [t.lower() for t in extra_tokens if t.strip()]
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 1.0 + 0.1 * len(tok)
        vec[bucket] += sign * weight
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector dimensions mismatch")
    return sum(x * y for x, y in zip(a, b))


def build_catalog_embeddings(
    catalog: list[FrozenSkuDoc],
    dim: int = EMBED_DIM,
) -> tuple[dict[str, list[float]], dict[str, set[str]], VectorIndexSummary]:
    vectors: dict[str, list[float]] = {}
    ngram_sets: dict[str, set[str]] = {}
    tier_counts: Counter[str] = Counter()
    norm_sum = 0.0

    for doc in catalog:
        full_text = f"{doc.title} {doc.brand} {doc.pack_form}"
        vec = encode_dense_vector(
            full_text,
            extra_tokens=doc.flavor_tokens + (doc.storage_tier,),
            dim=dim,
        )
        vectors[doc.sku_id] = vec
        grams = set(extract_char_ngrams(full_text)) | {t.lower() for t in doc.flavor_tokens}
        ngram_sets[doc.sku_id] = grams
        tier_counts[doc.storage_tier] += 1
        norm_sum += math.sqrt(sum(x * x for x in vec))

    mean_norm = round(norm_sum / len(catalog), 6) if catalog else 0.0
    summary = VectorIndexSummary(
        indexed_skus=len(catalog),
        embedding_dim=dim,
        storage_tiers=dict(sorted(tier_counts.items())),
        mean_vector_norm=mean_norm,
    )
    return vectors, ngram_sets, summary


def score_intent_channel(
    query_text: str,
    catalog: list[FrozenSkuDoc],
    precomputed_vectors: dict[str, list[float]] | None = None,
    precomputed_grams: dict[str, set[str]] | None = None,
    preferred_tier: str = "",
    top_k: int = 10,
) -> list[EmbedChannelHit]:
    if not catalog:
        return []
    q_vec = encode_dense_vector(query_text)
    q_grams = set(extract_char_ngrams(query_text))
    tier_pref = preferred_tier.strip().upper()

    scored: list[tuple[str, float, str, int]] = []
    for doc in catalog:
        if precomputed_vectors is not None and doc.sku_id in precomputed_vectors:
            doc_vec = precomputed_vectors[doc.sku_id]
        else:
            doc_vec = encode_dense_vector(
                f"{doc.title} {doc.brand} {doc.pack_form}",
                extra_tokens=doc.flavor_tokens + (doc.storage_tier,),
            )
        if precomputed_grams is not None and doc.sku_id in precomputed_grams:
            overlap = len(q_grams & precomputed_grams[doc.sku_id])
        else:
            overlap = len(q_grams & set(extract_char_ngrams(doc.title)))

        sim = cosine_similarity(q_vec, doc_vec)
        if tier_pref and doc.storage_tier == tier_pref:
            sim += THERMAL_TIER_WEIGHTS.get(doc.storage_tier, 0.03)
        scored.append((doc.sku_id, round(sim, 8), doc.storage_tier, overlap))

    scored.sort(key=lambda pair: (-pair[1], -pair[3], pair[0]))
    return [
        EmbedChannelHit(
            sku_id=sku_id,
            cosine_score=score,
            rank=idx,
            storage_tier=tier,
            matched_grams=overlap,
        )
        for idx, (sku_id, score, tier, overlap) in enumerate(scored[:top_k], start=1)
    ]
