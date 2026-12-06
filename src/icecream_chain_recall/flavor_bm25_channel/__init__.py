"""M2: BM25 flavor lexical recall channel with SKU packaging alias canonicalization."""

from .contracts import AliasEquivalenceClass, Bm25ChannelHit
from .service import FlavorBm25ChannelService

__all__ = [
    "AliasEquivalenceClass",
    "Bm25ChannelHit",
    "FlavorBm25ChannelService",
]
