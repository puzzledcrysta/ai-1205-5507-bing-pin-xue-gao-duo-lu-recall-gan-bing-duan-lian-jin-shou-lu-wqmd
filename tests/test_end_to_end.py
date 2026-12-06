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
from icecream_chain_recall.cli import (
    run_degraded_scenario,
    run_demo_scenario,
    run_experiment_replay_scenario,
)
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

    def test_cli_replay_experiment_scenario(self) -> None:
        replay = run_experiment_replay_scenario()
        self.assertEqual(replay["command"], "replay-experiment")
        self.assertTrue(replay["index"]["first_switch_activated"])
        self.assertEqual(replay["index"]["failed_switch_status"], "FALLBACK_OLD_VERSION")
        # On-time cutoff conclusion is stable; exact rerun collapses to the same revision.
        self.assertEqual(replay["on_time_conclusion"]["winner_arm_id"], "CONTROL")
        self.assertTrue(replay["rerun_is_duplicate"])
        self.assertEqual(replay["rerun_revision"], 1)
        self.assertEqual(replay["rerun_winner_arm_id"], "CONTROL")
        self.assertTrue(replay["same_input_rerun_duplicate"])
        # Full evidence would flip to the treatment, but it is too late for the window.
        self.assertEqual(replay["full_evidence_conclusion"]["winner_arm_id"], "TREAT_TUB")
        self.assertTrue(replay["full_evidence_late_shift_crossed"])
        self.assertTrue(replay["stale_replay_rejected"])
        self.assertEqual(replay["stale_replay_code"], "STALE_CONCLUSION_REVISION")
        # Executed actions are retained verbatim under their original criterion.
        self.assertEqual(len(replay["retained_actions"]), 2)
        self.assertEqual({a["decided_revision"] for a in replay["retained_actions"]}, {1})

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

    def test_replay_http_routes_publish_and_dedupe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = create_cold_server(listen="127.0.0.1", port=0, db_file=Path(tmp) / "replay.db")
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
                    raw = json.dumps(body).encode("utf-8") if body is not None else None
                    hdr = {"Content-Type": "application/json"} if body is not None else {}
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}", data=raw, headers=hdr, method=method
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=3) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as err:
                        return err.code, json.loads(err.read().decode("utf-8"))

                st, _ = call(
                    "POST",
                    "/ice/replay/index/publish",
                    {
                        "sample_version": "S-1",
                        "feature_version": "F-1",
                        "samples": [{"sku_id": "ICE-A"}, {"sku_id": "ICE-B"}],
                        "features": [{"sku_id": "ICE-A", "f": 1}, {"sku_id": "ICE-B", "f": 2}],
                    },
                )
                self.assertEqual(st, 200)
                st, sw = call(
                    "POST", "/ice/replay/index/switch", {"sample_version": "S-1", "feature_version": "F-1"}
                )
                self.assertEqual(st, 200)
                self.assertTrue(sw["switch"]["activated"])

                st, active = call("GET", "/ice/replay/index/active")
                self.assertEqual(st, 200)
                self.assertEqual(len(active["rows"]), 2)
                self.assertFalse(active["index"]["fallback_active"])
                # Every row in a single response shares one version id.
                self.assertEqual({r["version_id"] for r in active["rows"]}, {active["index"]["version_id"]})

                st, _ = call(
                    "POST",
                    "/ice/replay/experiment/register",
                    {
                        "experiment_id": "EXP-HTTP",
                        "control_arm_id": "CONTROL",
                        "pilot_store_ids": ["D1"],
                        "arms": [
                            {"arm_id": "CONTROL", "expected_clicks": 100.0},
                            {"arm_id": "TREAT", "expected_clicks": 100.0},
                        ],
                    },
                )
                self.assertEqual(st, 200)

                def ingest(rid: str, arm: str, ts: int, clicks: float) -> tuple[int, dict]:
                    return call(
                        "POST",
                        "/ice/replay/attribution/ingest",
                        {
                            "experiment_id": "EXP-HTTP",
                            "records": [
                                {
                                    "record_id": rid,
                                    "experiment_id": "EXP-HTTP",
                                    "arm_id": arm,
                                    "attributed_ts": ts,
                                    "exposures": 1000.0,
                                    "clicks": clicks,
                                }
                            ],
                        },
                    )

                st, ing = ingest("r1", "CONTROL", 100, 100)
                self.assertEqual(st, 200)
                self.assertEqual(ing["ingestion"]["accepted"], 1)
                st, dup = ingest("r1", "CONTROL", 100, 100)
                self.assertEqual(dup["ingestion"]["duplicates"], 1)
                self.assertEqual(dup["ingestion"]["total_records"], 1)

                st, pub = call(
                    "POST",
                    "/ice/replay/conclusion/publish",
                    {"experiment_id": "EXP-HTTP", "cutoff_ts": 100, "issued_ts": 100},
                )
                self.assertEqual(st, 200)
                self.assertFalse(pub["conclusion"]["duplicate"])
                st, again = call(
                    "POST",
                    "/ice/replay/conclusion/publish",
                    {"experiment_id": "EXP-HTTP", "cutoff_ts": 100, "issued_ts": 100},
                )
                self.assertTrue(again["conclusion"]["duplicate"])
                self.assertEqual(again["conclusion"]["revision"], pub["conclusion"]["revision"])

                st, stale = call(
                    "POST",
                    "/ice/replay/conclusion/publish",
                    {"experiment_id": "EXP-HTTP", "cutoff_ts": 50, "issued_ts": 50},
                )
                self.assertEqual(st, 409)
                self.assertEqual(stale["fault"], "STALE_CONCLUSION_REVISION")

                st, listed = call("GET", "/ice/replay/conclusions/list?experiment_id=EXP-HTTP")
                self.assertEqual(st, 200)
                self.assertEqual(len(listed["conclusions"]), 1)
            finally:
                srv.shutdown()
                srv.server_close()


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
