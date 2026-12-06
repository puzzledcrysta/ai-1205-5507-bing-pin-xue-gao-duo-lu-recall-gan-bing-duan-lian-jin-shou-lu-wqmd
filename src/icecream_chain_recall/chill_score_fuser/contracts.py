"""Contracts for heterogeneous channel score fusion and calibrated frozen recall."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class FusedChannelCandidate:
    sku_id: str
    rrf_score: float
    calibrated_z_blend: float
    fused_logit: float
    fusion_prob: float
    channel_ranks: dict[str, int]
    rank: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "rrf_score": self.rrf_score,
            "calibrated_z_blend": self.calibrated_z_blend,
            "fused_logit": self.fused_logit,
            "fusion_prob": self.fusion_prob,
            "channel_ranks": dict(self.channel_ranks),
            "rank": self.rank,
        }


@dataclasses.dataclass(frozen=True)
class FusedRecallPool:
    query_id: str
    ban_version: int
    config_hash: str
    cache_hit: bool
    candidates: tuple[FusedChannelCandidate, ...]
