"""Unit tests for M8 versioned recall index registry and sample/feature alignment."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from icecream_chain_recall.core import ColdChainCatalogStore, ColdRecallFault
from icecream_chain_recall.experiment_replay import VersionedIndexRegistry


def _samples(tag: str) -> list[dict]:
    return [
        {"sku_id": "ICE-A", "sample_key": f"a-{tag}"},
        {"sku_id": "ICE-B", "sample_key": f"b-{tag}"},
    ]


def _features(tag: str) -> list[dict]:
    return [
        {"sku_id": "ICE-A", "feature_key": f"fa-{tag}"},
        {"sku_id": "ICE-B", "feature_key": f"fb-{tag}"},
    ]


class TestVersionedIndexRegistry(unittest.TestCase):
    def _registry(self, tmp: str) -> VersionedIndexRegistry:
        return VersionedIndexRegistry(ColdChainCatalogStore(Path(tmp) / "idx.db"))

    def test_publish_and_switch_activates_aligned_pair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = self._registry(tmp)
            rec = reg.publish_version("S-1", "F-1", _samples("1"), _features("1"), created_ts=10)
            self.assertFalse(rec.duplicate)
            sw = reg.switch_version("S-1", "F-1", switch_ts=11)
            self.assertTrue(sw.activated)
            self.assertEqual(sw.lock_seq, 1)
            binding = reg.bind()
            self.assertEqual(binding.sample_version, "S-1")
            self.assertEqual(binding.feature_version, "F-1")
            self.assertEqual(binding.samples["ICE-A"]["sample_key"], "a-1")
            self.assertEqual(binding.features["ICE-A"]["feature_key"], "fa-1")
            self.assertFalse(binding.fallback_active)

    def test_repeated_publish_is_idempotent_and_conflict_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = self._registry(tmp)
            reg.publish_version("S-1", "F-1", _samples("1"), _features("1"), created_ts=10)
            again = reg.publish_version("S-1", "F-1", _samples("1"), _features("1"), created_ts=11)
            self.assertTrue(again.duplicate)
            with self.assertRaises(ColdRecallFault) as ctx:
                reg.publish_version("S-1", "F-1", _samples("2"), _features("1"), created_ts=12)
            self.assertEqual(ctx.exception.fault_id, "INDEX_VERSION_CONFLICT")

    def test_failed_switch_keeps_old_version_active(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = self._registry(tmp)
            reg.publish_version("S-OLD", "F-OLD", _samples("old"), _features("old"), created_ts=1)
            first = reg.switch_version("S-OLD", "F-OLD", switch_ts=2)
            self.assertTrue(first.activated)

            missing = reg.switch_version("S-NEW", "F-NEW", switch_ts=3)
            self.assertFalse(missing.activated)
            self.assertEqual(missing.status, "FALLBACK_OLD_VERSION")
            self.assertEqual(missing.error_code, "INDEX_VERSION_NOT_FOUND")
            self.assertEqual(missing.active_version_id, first.version_id)
            self.assertEqual(missing.active_sample_version, "S-OLD")

            binding = reg.bind(sample_version="S-NEW", feature_version="F-NEW")
            self.assertTrue(binding.fallback_active)
            self.assertEqual(binding.version_id, first.version_id)
            self.assertEqual(binding.samples["ICE-A"]["sample_key"], "a-old")

    def test_empty_version_cannot_be_activated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = self._registry(tmp)
            reg.publish_version("S-OK", "F-OK", _samples("ok"), _features("ok"), created_ts=1)
            reg.switch_version("S-OK", "F-OK", switch_ts=2)
            reg.publish_version("S-EMPTY", "F-EMPTY", [], _features("empty"), created_ts=3)
            res = reg.switch_version("S-EMPTY", "F-EMPTY", switch_ts=4)
            self.assertFalse(res.activated)
            self.assertEqual(res.error_code, "INDEX_VERSION_EMPTY")
            self.assertEqual(res.active_sample_version, "S-OK")

    def test_stale_index_lock_switch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = self._registry(tmp)
            reg.publish_version("S-1", "F-1", _samples("1"), _features("1"), created_ts=1)
            reg.publish_version("S-2", "F-2", _samples("2"), _features("2"), created_ts=2)
            first = reg.switch_version("S-1", "F-1", switch_ts=3)
            self.assertEqual(first.lock_seq, 1)
            stale = reg.switch_version("S-2", "F-2", switch_ts=4, expected_lock_seq=0)
            self.assertFalse(stale.activated)
            self.assertEqual(stale.error_code, "STALE_INDEX_LOCK")
            self.assertEqual(stale.active_sample_version, "S-1")

    def test_samples_and_features_cannot_be_read_from_a_mismatched_pair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = self._registry(tmp)
            reg.publish_version("S-1", "F-1", _samples("1"), _features("1"), created_ts=1)
            reg.publish_version("S-2", "F-2", _samples("2"), _features("2"), created_ts=2)
            with self.assertRaises(ColdRecallFault) as ctx:
                reg.fetch_features("S-1", "F-2")
            self.assertEqual(ctx.exception.fault_id, "INDEX_VERSION_NOT_FOUND")
            samples = reg.fetch_samples("S-2", "F-2")
            features = reg.fetch_features("S-2", "F-2")
            self.assertEqual(samples["ICE-A"]["sample_key"], "a-2")
            self.assertEqual(features["ICE-A"]["feature_key"], "fa-2")

    def test_bind_with_explicit_valid_pair_ignores_active_pointer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = self._registry(tmp)
            reg.publish_version("S-1", "F-1", _samples("1"), _features("1"), created_ts=1)
            reg.publish_version("S-2", "F-2", _samples("2"), _features("2"), created_ts=2)
            reg.switch_version("S-2", "F-2", switch_ts=3)
            binding = reg.bind(sample_version="S-1", feature_version="F-1")
            self.assertFalse(binding.fallback_active)
            self.assertEqual(binding.sample_version, "S-1")
            self.assertEqual(binding.feature_version, "F-1")
            self.assertEqual(binding.samples["ICE-A"]["sample_key"], "a-1")
            self.assertEqual(binding.features["ICE-A"]["feature_key"], "fa-1")

    def test_deterministic_version_id_for_same_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            reg_a = self._registry(tmp_a)
            reg_b = self._registry(tmp_b)
            a = reg_a.publish_version("S-1", "F-1", _samples("x"), _features("x"), created_ts=1)
            b = reg_b.publish_version("S-1", "F-1", _samples("x"), _features("x"), created_ts=2)
            self.assertEqual(a.version_id, b.version_id)
            self.assertEqual(a.config_hash, b.config_hash)

    def test_no_active_version_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = self._registry(tmp)
            reg.publish_version("S-1", "F-1", _samples("1"), _features("1"), created_ts=1)
            with self.assertRaises(ColdRecallFault) as ctx:
                reg.bind()
            self.assertEqual(ctx.exception.fault_id, "NO_ACTIVE_INDEX_VERSION")


if __name__ == "__main__":
    unittest.main()
