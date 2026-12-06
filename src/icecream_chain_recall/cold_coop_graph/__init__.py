"""M3: Cold-cabinet co-occurrence and substitution graph recall channel."""

from .contracts import CoopGraphHit
from .service import ColdCoopGraphService

__all__ = [
    "CoopGraphHit",
    "ColdCoopGraphService",
]
