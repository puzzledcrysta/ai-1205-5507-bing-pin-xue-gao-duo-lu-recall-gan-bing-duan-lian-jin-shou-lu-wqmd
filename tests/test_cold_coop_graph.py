"""Unit tests for M3 cold_coop_graph."""

from __future__ import annotations

import unittest

from icecream_chain_recall.cold_coop_graph import ColdCoopGraphService
from icecream_chain_recall.frozen_intent_embed.contracts import FrozenSkuDoc


class TestColdCoopGraph(unittest.TestCase):
    def _catalog(self) -> list[FrozenSkuDoc]:
        return [
            FrozenSkuDoc("S1", "F1", "A", "B1", (), "single", "DEEP", 0.85, 1, 0.9, ("S2",)),
            FrozenSkuDoc("S2", "F2", "B", "B2", (), "single", "DEEP", 0.91, 6, 0.25, ("S1", "S3")),
            FrozenSkuDoc("S3", "F3", "C", "B3", (), "tub", "DEEP", 0.80, 4, 0.4, ("S2",)),
            FrozenSkuDoc("S4", "F4", "D", "B1", (), "tub", "DEEP", 0.70, 5, 0.5, ()),
        ]

    def test_direct_and_same_brand_neighbors_connected(self) -> None:
        svc = ColdCoopGraphService(self._catalog())
        # S1 connects to S2 (explicit) and S4 (same brand B1)
        self.assertEqual(svc.neighbor_count("S1"), 2)

    def test_two_hop_walk_recalls_seed_and_neighbors(self) -> None:
        svc = ColdCoopGraphService(self._catalog())
        hits = svc.recall(["S1"], top_k=4)
        ids = [h.sku_id for h in hits]
        self.assertIn("S2", ids)
        self.assertIn("S3", ids)

    def test_cold_start_without_seeds_uses_margin_degree_fallback(self) -> None:
        svc = ColdCoopGraphService(self._catalog())
        hits = svc.recall([], top_k=4)
        self.assertEqual(len(hits), 4)
        self.assertEqual(hits[0].sku_id, "S2")

    def test_hop_distances_assigned_accurately(self) -> None:
        svc = ColdCoopGraphService(self._catalog())
        hits = {h.sku_id: h for h in svc.recall(["S1"], top_k=4)}
        self.assertEqual(hits["S1"].hop_distance, 0)
        self.assertEqual(hits["S2"].hop_distance, 1)
        self.assertEqual(hits["S3"].hop_distance, 2)

    def test_empty_catalog_returns_no_hits(self) -> None:
        svc = ColdCoopGraphService([])
        self.assertEqual(svc.recall(["S1"]), [])

    def test_unknown_seed_returns_empty_graph_scores(self) -> None:
        svc = ColdCoopGraphService(self._catalog())
        self.assertEqual(svc.recall(["UNKNOWN-SKU"]), [])


if __name__ == "__main__":
    unittest.main()
