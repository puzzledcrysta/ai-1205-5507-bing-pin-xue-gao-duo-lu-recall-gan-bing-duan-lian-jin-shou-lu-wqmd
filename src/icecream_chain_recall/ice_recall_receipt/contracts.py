"""Data contracts for cold-chain recall delivery and melt-intercept receipts."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class InterceptDetail:
    sku_id: str
    veto_code: str


@dataclasses.dataclass(frozen=True)
class RecallReceiptRecord:
    receipt_id: str
    query_id: str
    ban_version: int
    config_hash: str
    pool_status: str
    pre_veto_count: int
    deliverable_skus: tuple[str, ...]
    intercepted_items: tuple[InterceptDetail, ...]
    conservation_ok: bool
    leakage_free: bool
    created_ts: int
    snapshot_file: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "query_id": self.query_id,
            "ban_version": self.ban_version,
            "config_hash": self.config_hash,
            "pool_status": self.pool_status,
            "pre_veto_count": self.pre_veto_count,
            "deliverable_skus": list(self.deliverable_skus),
            "intercepted_items": [
                {"sku_id": i.sku_id, "veto_code": i.veto_code} for i in self.intercepted_items
            ],
            "conservation_ok": self.conservation_ok,
            "leakage_free": self.leakage_free,
            "created_ts": self.created_ts,
            "snapshot_file": self.snapshot_file,
        }
