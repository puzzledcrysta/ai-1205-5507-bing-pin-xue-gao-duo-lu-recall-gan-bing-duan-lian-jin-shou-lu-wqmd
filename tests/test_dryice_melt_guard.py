"""Unit tests for M4 dryice_melt_guard."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from icecream_chain_recall.core import BanRevisionStaleError, ColdChainCatalogStore, ColdChainThresholds
from icecream_chain_recall.dryice_melt_guard import DryIceMeltGuardService
from icecream_chain_recall.dryice_melt_guard.melt_veto_engine import DEFAULT_VETO_RULES


class TestDryIceMeltGuard(unittest.TestCase):
    def _thresholds(self) -> ColdChainThresholds:
        return ColdChainThresholds(
            policy_tag="test-cold",
            melt_temp_ceiling_c=-18.0,
            min_dryice_kg=1.2,
            rrf_k=30,
            channel_weights={"intent_embed": 0.36, "flavor_bm25": 0.34, "cold_coop": 0.30},
            ips_min_propensity=0.15,
            welford_eps=1e-8,
            softmax_tau=0.9,
            veto_precedence=("TEMP_BREACH", "DRYICE_EXHAUSTED", "FREEZER_OFFLINE", "PACK_DAMAGE"),
        )

    def _multi_fault_signal(self) -> dict:
        return {
            "sku_id": "ICE-MAGNUM-S1",
            "depot_id": "DEPOT-1",
            "chamber_temp_c": -11.5,
            "dryice_kg": 0.2,
            "freezer_online": False,
            "pack_intact": False,
            "observed_ts": 1000,
        }

    def test_veto_precedence_independent_of_rule_order(self) -> None:
        """Reversing rule evaluation order preserves highest-precedence TEMP_BREACH veto."""
        with tempfile.TemporaryDirectory() as tmp:
            guard = DryIceMeltGuardService(ColdChainCatalogStore(Path(tmp) / "g.db"), self._thresholds())
            sig = self._multi_fault_signal()
            verdicts_fwd, _ = guard.evaluate_telemetry([sig], rules=DEFAULT_VETO_RULES)
            verdicts_rev, _ = guard.evaluate_telemetry([sig], rules=tuple(reversed(DEFAULT_VETO_RULES)))
            v1 = verdicts_fwd["ICE-MAGNUM-S1"]
            v2 = verdicts_rev["ICE-MAGNUM-S1"]
            self.assertEqual(v1.primary_veto_code, "TEMP_BREACH")
            self.assertEqual(v1.primary_veto_code, v2.primary_veto_code)
            self.assertEqual(v1.triggered_rules, v2.triggered_rules)

    def test_optimistic_lock_rejects_stale_ban_revision(self) -> None:
        """Concurrent stale expected_lock_seq commit is rejected via SQLite WAL CAS."""
        with tempfile.TemporaryDirectory() as tmp:
            guard = DryIceMeltGuardService(ColdChainCatalogStore(Path(tmp) / "cas.db"), self._thresholds())
            b1 = guard.publish_ban_revision("rev-1", [self._multi_fault_signal()], published_ts=1000)
            self.assertEqual(b1.lock_seq, 1)
            with self.assertRaises(BanRevisionStaleError):
                guard.publish_ban_revision(
                    "rev-stale",
                    [self._multi_fault_signal()],
                    published_ts=1100,
                    expected_lock_seq=0,
                )

    def test_clear_signal_not_banned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            guard = DryIceMeltGuardService(ColdChainCatalogStore(Path(tmp) / "clr.db"), self._thresholds())
            ok_sig = {
                "sku_id": "ICE-SAFE",
                "depot_id": "DEPOT-1",
                "chamber_temp_c": -22.0,
                "dryice_kg": 2.5,
                "freezer_online": True,
                "pack_intact": True,
                "observed_ts": 1000,
            }
            snap = guard.publish_ban_revision("rev-safe", [ok_sig], published_ts=1000)
            self.assertEqual(len(snap.banned_skus), 0)
            self.assertEqual(snap.verdicts["ICE-SAFE"].primary_veto_code, "CLEAR")

    def test_dryice_exhausted_triggers_when_temp_still_cold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            guard = DryIceMeltGuardService(ColdChainCatalogStore(Path(tmp) / "dry.db"), self._thresholds())
            sig = {
                "sku_id": "ICE-LOW-DRY",
                "depot_id": "DEPOT-1",
                "chamber_temp_c": -19.5,
                "dryice_kg": 0.4,
                "freezer_online": True,
                "pack_intact": False,
                "observed_ts": 1000,
            }
            verdicts, _ = guard.evaluate_telemetry([sig])
            self.assertEqual(verdicts["ICE-LOW-DRY"].primary_veto_code, "DRYICE_EXHAUSTED")

    def test_ban_revision_persists_across_store_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "reopen.db"
            g1 = DryIceMeltGuardService(ColdChainCatalogStore(db), self._thresholds())
            b1 = g1.publish_ban_revision("rev-p1", [self._multi_fault_signal()], published_ts=1000)
            g2 = DryIceMeltGuardService(ColdChainCatalogStore(db), self._thresholds())
            ptr = g2.current_pointer()
            self.assertEqual(ptr["config_hash"], b1.config_hash)
            self.assertEqual(len(g2.list_revisions()), 1)

    def test_duplicate_revision_label_raises_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            guard = DryIceMeltGuardService(ColdChainCatalogStore(Path(tmp) / "dup.db"), self._thresholds())
            b1 = guard.publish_ban_revision("dup-label", [self._multi_fault_signal()], published_ts=1000)
            with self.assertRaises(BanRevisionStaleError):
                guard.publish_ban_revision(
                    "dup-label",
                    [self._multi_fault_signal()],
                    published_ts=1100,
                    expected_lock_seq=b1.lock_seq,
                )


if __name__ == "__main__":
    unittest.main()
