"""Contracts for frozen SKU documents, index stats, and dense vector recall hits."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class FrozenSkuDoc:
    sku_id: str
    family_id: str
    title: str
    brand: str
    flavor_tokens: tuple[str, ...]
    pack_form: str
    storage_tier: str
    base_margin_score: float
    historical_slot: int
    exposure_propensity: float
    coop_neighbors: tuple[str, ...]

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> FrozenSkuDoc:
        return cls(
            sku_id=str(raw["sku_id"]).strip().upper(),
            family_id=str(raw["family_id"]).strip().upper(),
            title=str(raw["title"]).strip(),
            brand=str(raw["brand"]).strip(),
            flavor_tokens=tuple(str(t).strip().lower() for t in raw.get("flavor_tokens", ()) if str(t).strip()),
            pack_form=str(raw["pack_form"]).strip(),
            storage_tier=str(raw["storage_tier"]).strip().upper(),
            base_margin_score=float(raw["base_margin_score"]),
            historical_slot=int(raw["historical_slot"]),
            exposure_propensity=float(raw["exposure_propensity"]),
            coop_neighbors=tuple(str(n).strip().upper() for n in raw.get("coop_neighbors", ()) if str(n).strip()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "family_id": self.family_id,
            "title": self.title,
            "brand": self.brand,
            "flavor_tokens": list(self.flavor_tokens),
            "pack_form": self.pack_form,
            "storage_tier": self.storage_tier,
            "base_margin_score": self.base_margin_score,
            "historical_slot": self.historical_slot,
            "exposure_propensity": self.exposure_propensity,
            "coop_neighbors": list(self.coop_neighbors),
        }


@dataclasses.dataclass(frozen=True)
class EmbedChannelHit:
    sku_id: str
    cosine_score: float
    rank: int
    storage_tier: str = ""
    matched_grams: int = 0
    channel_name: str = "intent_embed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "cosine_score": self.cosine_score,
            "rank": self.rank,
            "storage_tier": self.storage_tier,
            "matched_grams": self.matched_grams,
            "channel_name": self.channel_name,
        }


@dataclasses.dataclass(frozen=True)
class VectorIndexSummary:
    indexed_skus: int
    embedding_dim: int
    storage_tiers: dict[str, int]
    mean_vector_norm: float
