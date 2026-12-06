"""CLI interface for icecream_chain_recall."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from icecream_chain_recall import IceCreamColdRecallPipeline
from icecream_chain_recall.core import ColdRecallFault


def _new_pipeline(
    db_file: str | None,
    receipt_dir: str | None,
) -> tuple[IceCreamColdRecallPipeline, tempfile.TemporaryDirectory[str] | None]:
    if db_file is not None:
        return IceCreamColdRecallPipeline(db_file=db_file, receipt_dir=receipt_dir), None
    tmp = tempfile.TemporaryDirectory(prefix="ice_recall_cli_")
    root = Path(tmp.name)
    return IceCreamColdRecallPipeline(db_file=root / "cold.db", receipt_dir=root / "receipts"), tmp


def run_demo_scenario(db_file: str | None = None, receipt_dir: str | None = None) -> dict[str, Any]:
    pipe, tmp = _new_pipeline(db_file, receipt_dir)
    try:
        catalog_doc = pipe.load_sample("frozen_sku_catalog.json")
        queries_doc = pipe.load_sample("replenish_queries.json")
        telemetry_doc = pipe.load_sample("dryice_telemetry_alerts.json")

        pipe.load_catalog(catalog_doc["skus"], alias_groups=catalog_doc["alias_groups"])
        ban1 = pipe.publish_melt_telemetry(
            revision_label="ban-rev-1",
            raw_signals=telemetry_doc["initial_telemetry"],
            published_ts=1767000100,
        )
        pools_r1, eval_r1 = pipe.evaluate_recall_batch(queries_doc["queries"], issued_ts=1767000120)
        pools_r1_cached, _ = pipe.evaluate_recall_batch(queries_doc["queries"], issued_ts=1767000130)

        ban2 = pipe.publish_melt_telemetry(
            revision_label="ban-rev-2",
            raw_signals=telemetry_doc["initial_telemetry"] + telemetry_doc["escalated_melt_breach"],
            published_ts=1767000600,
            expected_lock_seq=ban1.lock_seq,
        )
        pools_r2, eval_r2 = pipe.evaluate_recall_batch(queries_doc["queries"], issued_ts=1767000620)
        receipts = pipe.receipt_svc.list_recorded_receipts()

        return {
            "command": "demo",
            "ban_rev1": {
                "ban_version": ban1.ban_version,
                "config_hash": ban1.config_hash,
                "banned_skus": sorted(ban1.banned_skus),
            },
            "r1_cache_hit_second_pass": all(p.cache_hit for p in pools_r1_cached),
            "r1_metrics": {
                "ndcg_at_k": eval_r1.ndcg_at_k,
                "recall_at_k": eval_r1.recall_at_k,
                "eval_status": eval_r1.eval_status,
            },
            "ban_rev2": {
                "ban_version": ban2.ban_version,
                "config_hash": ban2.config_hash,
                "banned_skus": sorted(ban2.banned_skus),
            },
            "r2_cache_invalidated": all(not p.cache_hit for p in pools_r2),
            "r2_deliverable_q1": [c.sku_id for c in pools_r2[0].deliverable],
            "r2_metrics": {
                "ndcg_at_k": eval_r2.ndcg_at_k,
                "empty_post_veto_count": eval_r2.empty_post_veto_count,
                "eval_status": eval_r2.eval_status,
            },
            "receipt_count": len(receipts),
        }
    finally:
        if tmp is not None:
            tmp.cleanup()


def run_degraded_scenario(db_file: str | None = None, receipt_dir: str | None = None) -> dict[str, Any]:
    pipe, tmp = _new_pipeline(db_file, receipt_dir)
    try:
        catalog_doc = pipe.load_sample("frozen_sku_catalog.json")
        queries_doc = pipe.load_sample("replenish_queries.json")
        telemetry_doc = pipe.load_sample("dryice_telemetry_alerts.json")

        pipe.load_catalog(catalog_doc["skus"], alias_groups=catalog_doc["alias_groups"])
        # Ban ALL SKUs in the durian query pool + escalated melt breach
        all_banned = [
            {
                "sku_id": sku["sku_id"],
                "depot_id": "DEPOT-SH-01",
                "chamber_temp_c": -10.0,
                "dryice_kg": 0.1,
                "freezer_online": False,
                "pack_intact": False,
                "observed_ts": 1767000800,
            }
            for sku in catalog_doc["skus"]
        ]
        ban1 = pipe.publish_melt_telemetry("ban-total", all_banned, published_ts=1767000800)

        stale_lock_rejected = False
        stale_lock_code = ""
        try:
            pipe.publish_melt_telemetry(
                "ban-stale-overwrite",
                telemetry_doc["initial_telemetry"],
                published_ts=1767000900,
                expected_lock_seq=0,
            )
        except ColdRecallFault as fault:
            stale_lock_rejected = True
            stale_lock_code = fault.fault_id

        pools, report = pipe.evaluate_recall_batch(queries_doc["queries"], issued_ts=1767000850)
        const_z = pipe.fuser.standardize_welford([100000.0, 100000.0, 100000.0])

        return {
            "command": "degraded",
            "ban_version": ban1.ban_version,
            "stale_lock_rejected": stale_lock_rejected,
            "stale_lock_code": stale_lock_code,
            "all_pools_empty_status": [p.pool_status for p in pools],
            "eval_status": report.eval_status,
            "constant_vector_zscore": const_z,
        }
    finally:
        if tmp is not None:
            tmp.cleanup()


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="icecream-chain-recall", description="Ice cream multi-channel recall CLI")
    parser.add_argument("--db-file", default=None)
    parser.add_argument("--receipt-dir", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("demo", help="Run multi-channel recall, dry-ice melt ban, and IPS debiasing demo")
    sub.add_parser("degraded", help="Run total melt ban empty-pool, constant-variance, and stale lock demo")

    p_rec = sub.add_parser("recall-sku", help="Run recall for a replenishment query")
    p_rec.add_argument("--query", required=True)
    p_rec.add_argument("--pack-alias", default="")

    p_ban = sub.add_parser("trip-melt-ban", help="Evaluate telemetry JSON and commit ban revision")
    p_ban.add_argument("--telemetry-file", required=True)
    p_ban.add_argument("--label", required=True)

    sub.add_parser("inspect-receipts", help="Inspect persisted recall receipts in SQLite WAL")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        res = run_demo_scenario(args.db_file, args.receipt_dir)
    elif args.cmd == "degraded":
        res = run_degraded_scenario(args.db_file, args.receipt_dir)
    elif args.cmd == "recall-sku":
        pipe, tmp = _new_pipeline(args.db_file, args.receipt_dir)
        try:
            cat = pipe.load_sample("frozen_sku_catalog.json")
            pipe.load_catalog(cat["skus"], alias_groups=cat["alias_groups"])
            fused, deb, rec = pipe.execute_recall(
                {
                    "query_id": "CLI-ICE-Q1",
                    "raw_text": args.query,
                    "seed_sku_ids": [],
                    "required_pack_alias": args.pack_alias,
                },
                issued_ts=1767000100,
            )
            res = {
                "canon_pack": pipe.bm25_channel.canonicalize_alias(args.pack_alias) if args.pack_alias else "",
                "fused_count": len(fused.candidates),
                "deliverable": [c.as_dict() for c in deb.deliverable],
                "receipt": rec.as_dict(),
            }
        finally:
            if tmp is not None:
                tmp.cleanup()
    elif args.cmd == "trip-melt-ban":
        pipe, tmp = _new_pipeline(args.db_file, args.receipt_dir)
        try:
            doc = json.loads(Path(args.telemetry_file).read_text(encoding="utf-8"))
            sigs = doc.get("initial_telemetry") or doc.get("signals") or []
            snap = pipe.publish_melt_telemetry(args.label, sigs, published_ts=1767000500)
            res = {
                "ban_version": snap.ban_version,
                "config_hash": snap.config_hash,
                "banned_skus": sorted(snap.banned_skus),
                "lock_seq": snap.lock_seq,
            }
        finally:
            if tmp is not None:
                tmp.cleanup()
    else:
        pipe, tmp = _new_pipeline(args.db_file, args.receipt_dir)
        try:
            res = {"receipts": pipe.receipt_svc.list_recorded_receipts()}
        finally:
            if tmp is not None:
                tmp.cleanup()

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
