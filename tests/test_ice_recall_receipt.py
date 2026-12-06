"""Unit tests for M7 ice_recall_receipt."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from icecream_chain_recall.chill_score_fuser.contracts import FusedChannelCandidate, FusedRecallPool
from icecream_chain_recall.core import ColdChainCatalogStore
from icecream_chain_recall.dryice_melt_guard.contracts import BanRevisionSnapshot
from icecream_chain_recall.ice_recall_receipt import IceRecallReceiptService
from icecream_chain_recall.route_bias_corrector.contracts import DebiasedColdCandidate, DebiasedPoolResult


class TestIceRecallReceipt(unittest.TestCase):
    def test_receipt_conservation_and_leakage_free_pass(self) -> None:
        svc = IceRecallReceiptService()
        fused = FusedRecallPool(
            "Q1",
            1,
            "h1",
            False,
            (
                FusedChannelCandidate("S1", 0.03, 0.0, 3.0, 0.6, {}, 1),
                FusedChannelCandidate("S2", 0.02, 0.0, 2.0, 0.4, {}, 2),
            ),
        )
        deb = DebiasedPoolResult(
            "Q1",
            1,
            "h1",
            "DELIVERABLE",
            False,
            (DebiasedColdCandidate("S1", 4.0, 1.0, 2, 0.5, 1),),
            ("S2",),
            {"S2": "TEMP_BREACH"},
        )
        ban = BanRevisionSnapshot(1, "b1", "h1", 1, frozenset({"S2"}), {}, 100)
        rec = svc.issue_receipt(fused, deb, ban, created_ts=150)
        self.assertTrue(rec.conservation_ok)
        self.assertTrue(rec.leakage_free)
        self.assertEqual(rec.intercepted_items[0].veto_code, "TEMP_BREACH")

    def test_detects_banned_sku_leakage_into_deliverable(self) -> None:
        svc = IceRecallReceiptService()
        fused = FusedRecallPool("Q1", 1, "h1", False, (FusedChannelCandidate("S2", 0.03, 0.0, 3.0, 1.0, {}, 1),))
        deb = DebiasedPoolResult(
            "Q1",
            1,
            "h1",
            "DELIVERABLE",
            False,
            (DebiasedColdCandidate("S2", 4.0, 1.0, 1, 0.9, 1),),
            (),
            {},
        )
        ban = BanRevisionSnapshot(1, "b1", "h1", 1, frozenset({"S2"}), {}, 100)
        rec = svc.issue_receipt(fused, deb, ban, created_ts=150)
        self.assertFalse(rec.leakage_free)

    def test_detects_conservation_mismatch(self) -> None:
        svc = IceRecallReceiptService()
        fused = FusedRecallPool(
            "Q1",
            1,
            "h1",
            False,
            (
                FusedChannelCandidate("S1", 0.03, 0.0, 3.0, 0.5, {}, 1),
                FusedChannelCandidate("S2", 0.02, 0.0, 2.0, 0.5, {}, 2),
            ),
        )
        deb = DebiasedPoolResult("Q1", 1, "h1", "DELIVERABLE", False, (DebiasedColdCandidate("S1", 4.0, 1.0, 1, 0.5, 1),), (), {})
        rec = svc.issue_receipt(fused, deb, None, created_ts=150)
        self.assertFalse(rec.conservation_ok)

    def test_receipt_persists_to_sqlite_wal_and_atomic_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ColdChainCatalogStore(Path(tmp) / "rcp.db")
            rec_dir = Path(tmp) / "snapshots"
            svc = IceRecallReceiptService(store=store, receipt_dir=rec_dir)
            fused = FusedRecallPool("Q1", 1, "h1", False, (FusedChannelCandidate("S1", 0.03, 0.0, 3.0, 1.0, {}, 1),))
            deb = DebiasedPoolResult("Q1", 1, "h1", "DELIVERABLE", False, (DebiasedColdCandidate("S1", 4.0, 1.0, 1, 0.5, 1),), (), {})
            rec = svc.issue_receipt(fused, deb, None, created_ts=200)
            self.assertIsNotNone(rec.snapshot_file)
            loaded = json.loads(Path(rec.snapshot_file).read_text(encoding="utf-8"))
            self.assertEqual(loaded["receipt_id"], rec.receipt_id)
            self.assertEqual(len(svc.list_recorded_receipts()), 1)

    def test_detects_config_hash_drift_as_leakage(self) -> None:
        svc = IceRecallReceiptService()
        fused = FusedRecallPool("Q1", 1, "h-old", False, ())
        deb = DebiasedPoolResult("Q1", 1, "h-old", "EMPTY_POST_VETO_POOL", False, (), (), {})
        ban = BanRevisionSnapshot(2, "b2", "h-new", 2, frozenset(), {}, 200)
        rec = svc.issue_receipt(fused, deb, ban, created_ts=250)
        self.assertFalse(rec.leakage_free)

    def test_empty_deliverable_with_intercepts_is_conserved(self) -> None:
        svc = IceRecallReceiptService()
        fused = FusedRecallPool("Q1", 1, "h1", False, (FusedChannelCandidate("S9", 0.03, 0.0, 3.0, 1.0, {}, 1),))
        deb = DebiasedPoolResult("Q1", 1, "h1", "EMPTY_POST_VETO_POOL", False, (), ("S9",), {"S9": "FREEZER_OFFLINE"})
        ban = BanRevisionSnapshot(1, "b1", "h1", 1, frozenset({"S9"}), {}, 100)
        rec = svc.issue_receipt(fused, deb, ban, created_ts=300)
        self.assertTrue(rec.conservation_ok)
        self.assertTrue(rec.leakage_free)


if __name__ == "__main__":
    unittest.main()
