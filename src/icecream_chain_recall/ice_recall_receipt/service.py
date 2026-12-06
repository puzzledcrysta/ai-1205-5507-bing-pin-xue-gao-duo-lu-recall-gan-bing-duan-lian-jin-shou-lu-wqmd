"""Public service facade for recording and verifying ice cream recall receipts."""

from __future__ import annotations

from pathlib import Path

from icecream_chain_recall.chill_score_fuser.contracts import FusedRecallPool
from icecream_chain_recall.core import ColdChainCatalogStore, save_json_atomic
from icecream_chain_recall.dryice_melt_guard.contracts import BanRevisionSnapshot
from icecream_chain_recall.ice_recall_receipt.contracts import RecallReceiptRecord
from icecream_chain_recall.ice_recall_receipt.receipt_journal import build_verified_receipt
from icecream_chain_recall.route_bias_corrector.contracts import DebiasedPoolResult


class IceRecallReceiptService:
    """Issues and persists verified cold-chain delivery and melt-intercept receipts."""

    def __init__(
        self,
        store: ColdChainCatalogStore | None = None,
        receipt_dir: str | Path | None = None,
    ) -> None:
        self._store = store
        self._receipt_dir = Path(receipt_dir) if receipt_dir is not None else None

    def issue_receipt(
        self,
        fused_pool: FusedRecallPool,
        debiased_pool: DebiasedPoolResult,
        ban_snapshot: BanRevisionSnapshot | None,
        created_ts: int,
    ) -> RecallReceiptRecord:
        record = build_verified_receipt(
            fused_pool=fused_pool,
            debiased_pool=debiased_pool,
            ban_snapshot=ban_snapshot,
            created_ts=created_ts,
        )
        snap_path: str | None = None
        if self._receipt_dir is not None:
            snap_path = save_json_atomic(
                self._receipt_dir / f"{record.receipt_id}.json",
                record.as_dict(),
            )
            record = RecallReceiptRecord(
                receipt_id=record.receipt_id,
                query_id=record.query_id,
                ban_version=record.ban_version,
                config_hash=record.config_hash,
                pool_status=record.pool_status,
                pre_veto_count=record.pre_veto_count,
                deliverable_skus=record.deliverable_skus,
                intercepted_items=record.intercepted_items,
                conservation_ok=record.conservation_ok,
                leakage_free=record.leakage_free,
                created_ts=record.created_ts,
                snapshot_file=snap_path,
            )

        if self._store is not None:
            self._store.insert_receipt(
                receipt_id=record.receipt_id,
                query_id=record.query_id,
                ban_version=record.ban_version,
                config_hash=record.config_hash,
                deliverable_skus=list(record.deliverable_skus),
                intercepted_skus=[
                    {"sku_id": i.sku_id, "veto_code": i.veto_code} for i in record.intercepted_items
                ],
                created_ts=record.created_ts,
            )
        return record

    def list_recorded_receipts(self) -> list[dict]:
        if self._store is None:
            return []
        return self._store.list_receipts()
