"""Contracts for alias equivalence classes and BM25 lexical recall hits."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class AliasEquivalenceClass:
    representative: str
    members: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Bm25ChannelHit:
    sku_id: str
    bm25_score: float
    canonical_pack: str
    rank: int
    channel_name: str = "flavor_bm25"
