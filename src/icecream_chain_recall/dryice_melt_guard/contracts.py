"""Contracts for dry-ice cold-chain telemetry signals and veto revisions."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class ColdTelemetrySignal:
    sku_id: str
    depot_id: str
    chamber_temp_c: float
    dryice_kg: float
    freezer_online: bool
    pack_intact: bool
    observed_ts: int

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> ColdTelemetrySignal:
        return cls(
            sku_id=str(raw["sku_id"]).strip().upper(),
            depot_id=str(raw["depot_id"]).strip().upper(),
            chamber_temp_c=float(raw["chamber_temp_c"]),
            dryice_kg=float(raw["dryice_kg"]),
            freezer_online=bool(raw.get("freezer_online", True)),
            pack_intact=bool(raw.get("pack_intact", True)),
            observed_ts=int(raw["observed_ts"]),
        )


@dataclasses.dataclass(frozen=True)
class SkuVetoVerdict:
    sku_id: str
    depot_id: str
    is_banned: bool
    primary_veto_code: str
    triggered_rules: tuple[str, ...]
    observed_ts: int


@dataclasses.dataclass(frozen=True)
class BanRevisionSnapshot:
    ban_version: int
    revision_label: str
    config_hash: str
    lock_seq: int
    banned_skus: frozenset[str]
    verdicts: dict[str, SkuVetoVerdict]
    published_ts: int
