"""Receipt verification rules checking pre-veto vs post-veto conservation and zero ban leakage."""

from __future__ import annotations

from icecream_chain_recall.chill_score_fuser.contracts import FusedRecallPool
from icecream_chain_recall.core import digest_dict
from icecream_chain_recall.dryice_melt_guard.contracts import BanRevisionSnapshot
from icecream_chain_recall.ice_recall_receipt.contracts import InterceptDetail, RecallReceiptRecord
from icecream_chain_recall.route_bias_corrector.contracts import DebiasedPoolResult


def build_verified_receipt(
    fused_pool: FusedRecallPool,
    debiased_pool: DebiasedPoolResult,
    ban_snapshot: BanRevisionSnapshot | None,
    created_ts: int,
    snapshot_file: str | None = None,
) -> RecallReceiptRecord:
    pre_ids = {c.sku_id for c in fused_pool.candidates}
    deliv_ids = [c.sku_id for c in debiased_pool.deliverable]
    intercepted_ids = list(debiased_pool.intercepted_skus)

    # Conservation: deliverable + intercepted == pre_veto candidates (disjoint partition)
    conservation_ok = (
        len(set(deliv_ids) & set(intercepted_ids)) == 0
        and (set(deliv_ids) | set(intercepted_ids)) == pre_ids
    )
    banned_set = ban_snapshot.banned_skus if ban_snapshot else frozenset()
    leakage_free = len(set(deliv_ids) & set(banned_set)) == 0 and (
        ban_snapshot is None or debiased_pool.config_hash == ban_snapshot.config_hash
    )
    intercept_details = tuple(
        InterceptDetail(
            sku_id=sid,
            veto_code=debiased_pool.intercept_reasons.get(sid, "COLD_CHAIN_BAN"),
        )
        for sid in intercepted_ids
    )
    rid_hash = digest_dict(
        {
            "query_id": debiased_pool.query_id,
            "ban_version": debiased_pool.ban_version,
            "config_hash": debiased_pool.config_hash,
            "ts": created_ts,
        }
    )[:12]
    return RecallReceiptRecord(
        receipt_id=f"ICE-RCP-{rid_hash}",
        query_id=debiased_pool.query_id,
        ban_version=debiased_pool.ban_version,
        config_hash=debiased_pool.config_hash,
        pool_status=debiased_pool.pool_status,
        pre_veto_count=len(pre_ids),
        deliverable_skus=tuple(deliv_ids),
        intercepted_items=intercept_details,
        conservation_ok=conservation_ok,
        leakage_free=leakage_free,
        created_ts=created_ts,
        snapshot_file=snapshot_file,
    )
