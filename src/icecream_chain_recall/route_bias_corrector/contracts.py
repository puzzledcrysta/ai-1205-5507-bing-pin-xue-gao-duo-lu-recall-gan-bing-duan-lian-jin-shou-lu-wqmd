"""Data contracts for IPS-debiased ice cream recall and post-veto evaluation."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class DebiasedColdCandidate:
    sku_id: str
    debiased_score: float
    ips_weight: float
    historical_slot: int
    exposure_propensity: float
    rank: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "debiased_score": self.debiased_score,
            "ips_weight": self.ips_weight,
            "historical_slot": self.historical_slot,
            "exposure_propensity": self.exposure_propensity,
            "rank": self.rank,
        }


@dataclasses.dataclass(frozen=True)
class DebiasedPoolResult:
    query_id: str
    ban_version: int
    config_hash: str
    pool_status: str
    cache_hit: bool
    deliverable: tuple[DebiasedColdCandidate, ...]
    intercepted_skus: tuple[str, ...]
    intercept_reasons: dict[str, str]


@dataclasses.dataclass(frozen=True)
class RecallEvalReport:
    ndcg_at_k: float
    recall_at_k: float
    mrr: float
    eval_status: str
    empty_post_veto_count: int
    valid_eval_count: int
