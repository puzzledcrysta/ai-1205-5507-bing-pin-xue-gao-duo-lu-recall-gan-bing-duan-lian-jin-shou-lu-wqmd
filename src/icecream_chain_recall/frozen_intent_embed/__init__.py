"""M1: Frozen retail intent embedding recall channel."""

from .contracts import EmbedChannelHit, FrozenSkuDoc
from .service import FrozenIntentEmbedService

__all__ = [
    "FrozenSkuDoc",
    "EmbedChannelHit",
    "FrozenIntentEmbedService",
]
