"""End-to-end integration tests for icecream_chain_recall pipeline, CLI, and HTTP server."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from icecream_chain_recall import IceCreamColdRecallPipeline
from icecream_chain_recall.cli import run_degraded_scenario, run_demo_scenario
from icecream_chain_recall.server import create_cold_server


class TestIceCreamChainEndToEnd(unittest.TestCase):
    def test_end_to_end_recall_veto_escalation_and_cache_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = IceCreamColdRecallPipeline(
                db_file=Path(tmp) / "cold.db",
                receipt_dir=Path(tmp) / "receipts",
            )
            cat = pipe.load_sample("frozen_sku_catalog.json")
            queries = pipe.load_sample("replenish_queries.json")["queries"]
            telemetry = pipe.load_sample("dryice_telemetry_alerts.json")

            pipe.load_catalog(cat["skus"], alias_groups=cat["alias_groups"])
            ban1 = pipe.publish_melt_telemetry("rev-1", telemetry["initial_telemetry"], published_ts=1767000100)

            pools1, eval1 = pipe.evaluate_recall_batch(queries, issued_ts=1767000120)
            pools1_cached, _ = pipe.evaluate_recall_batch(queries, issued_ts=1767000130)
            self.assertTrue(all(p.cache_hit for p in pools1_cached))
            self.assertEqual(pools1[0].deliverable[0].sku_id, "ICE-MATCHA-S2")
            self.assertGreater(eval1.ndcg_at_k, 0.5)

            ban2 = pipe.publish_melt_telemetry(
                "rev-2",
                telemetry["initial_telemetry"] + telemetry["escalated_melt_breach"],
                published_ts=1767000600,
                expected_lock_seq=ban1.lock_seq,
            )
            self.assertIn("ICE-MAGNUM-S1", ban2.banned_skus)

            pools2, _ = pipe.evaluate_recall_batch(queries, issued_ts=1767000620)
            self.assertTrue(all(not p.cache_hit for p in pools2))
            self.assertNotIn("ICE-MAGNUM-S1", [c.sku_id for c in pools2[0].deliverable])
            self.assertIn("ICE-MAGNUM-S1", pools2[0].intercepted_skus)

    def test_cli_demo_and_degraded_functions(self) -> None:
        demo = run_demo_scenario()
        self.assertTrue(demo["r1_cache_hit_second_pass"])
        self.assertTrue(demo["r2_cache_invalidated"])
        self.assertGreaterEqual(demo["receipt_count"], 3)

        deg = run_degraded_scenario()
        self.assertTrue(deg["stale_lock_rejected"])
        self.assertEqual(deg["eval_status"], "EMPTY_POST_VETO_POOL")
        self.assertEqual(deg["constant_vector_zscore"], [0.0, 0.0, 0.0])

    def test_cli_subprocess_demo_and_degraded(self) -> None:
        proj_root = Path(__file__).resolve().parents[1]
        for sub in ("demo", "degraded"):
            proc = subprocess.run(
                [sys.executable, "-m", "icecream_chain_recall.cli", sub],
                cwd=str(proj_root),
                env={"PYTHONPATH": str(proj_root / "src")},
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["command"], sub)

    def test_live_http_endpoints_and_optimistic_lock_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = create_cold_server(
                listen="127.0.0.1",
                port=0,
                db_file=Path(tmp) / "http_cold.db",
                receipt_dir=Path(tmp) / "rcps",
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
                    raw = json.dumps(body).encode("utf-8") if body is not None else None
                    hdr = {"Content-Type": "application/json"} if body is not None else {}
                    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=raw, headers=hdr, method=method)
                    try:
                        with urllib.request.urlopen(req, timeout=3) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as err:
                        return err.code, json.loads(err.read().decode("utf-8"))

                st, h = call("GET", "/healthz")
                self.assertEqual(st, 200)
                self.assertEqual(h["status"], "healthy")

                st, routes = call("GET", "/routes")
                self.assertEqual(st, 200)
                self.assertGreaterEqual(len(routes["routes"]), 8)

                tel = IceCreamColdRecallPipeline.load_sample("dryice_telemetry_alerts.json")
                queries = IceCreamColdRecallPipeline.load_sample("replenish_queries.json")["queries"]

                st, b1 = call(
                    "POST",
                    "/ice/coldchain/ban",
                    {"revision_label": "http-ban-1", "signals": tel["initial_telemetry"]},
                )
                self.assertEqual(st, 200)
                self.assertEqual(b1["lock_seq"], 1)

                st, q1 = call("POST", "/ice/recall/query", queries[0])
                self.assertEqual(st, 200)
                self.assertEqual(q1["pool_status"], "DELIVERABLE")

                st, stale = call(
                    "POST",
                    "/ice/coldchain/ban",
                    {"revision_label": "http-ban-stale", "signals": tel["escalated_melt_breach"], "expected_lock_seq": 0},
                )
                self.assertEqual(st, 409)
                self.assertEqual(stale["fault"], "STALE_BAN_LOCK")

                st, ev = call("POST", "/ice/metrics/evaluate", {"queries": queries})
                self.assertEqual(st, 200)
                self.assertIn("eval", ev)

                st, rcps = call("GET", "/ice/receipts/list")
                self.assertEqual(st, 200)
                self.assertGreaterEqual(len(rcps["receipts"]), 1)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_store_persistence_across_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "persist.db"
            p1 = IceCreamColdRecallPipeline(db_file=db, receipt_dir=Path(tmp) / "r")
            tel = p1.load_sample("dryice_telemetry_alerts.json")
            b1 = p1.publish_melt_telemetry("p1", tel["initial_telemetry"], published_ts=1767000100)

            p2 = IceCreamColdRecallPipeline(db_file=db, receipt_dir=Path(tmp) / "r")
            ptr = p2.melt_guard.current_pointer()
            self.assertEqual(ptr["config_hash"], b1.config_hash)

    def test_canonicalize_and_release_http_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = create_cold_server(listen="127.0.0.1", port=0, db_file=Path(tmp) / "rel.db")
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/ice/catalog/canonicalize",
                    data=json.dumps({"terms": ["冷柜单支", "单支装", "桶装家庭装"]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["canonical_map"]["冷柜单支"], body["canonical_map"]["单支装"])
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
