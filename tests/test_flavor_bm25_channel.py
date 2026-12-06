"""Unit tests for M2 flavor_bm25_channel."""

from __future__ import annotations

import unittest

from icecream_chain_recall.flavor_bm25_channel import FlavorBm25ChannelService
from icecream_chain_recall.frozen_intent_embed.contracts import FrozenSkuDoc


class TestFlavorBm25Channel(unittest.TestCase):
    def _catalog(self) -> list[FrozenSkuDoc]:
        return [
            FrozenSkuDoc("SKU-S1", "F1", "香草 黑巧 脆皮 雪糕", "极境", ("香草", "黑巧"), "冷柜单支", "DEEP_FREEZE_22", 0.88, 1, 0.9, ()),
            FrozenSkuDoc("SKU-S2", "F2", "宇治 抹茶 红豆 雪糕", "青岚", ("抹茶", "红豆"), "单支装", "DEEP_FREEZE_22", 0.91, 6, 0.25, ()),
            FrozenSkuDoc("SKU-T1", "F3", "树莓 白桃 牛乳 冰淇淋", "雪岭", ("树莓", "白桃"), "家庭分享装", "DEEP_FREEZE_22", 0.94, 7, 0.22, ()),
        ]

    def test_alias_canonicalization_order_invariance(self) -> None:
        """Shuffling alias equivalence groups yields identical canonical representatives and recall."""
        svc_a = FlavorBm25ChannelService(
            self._catalog(),
            alias_groups=[["冷柜单支", "单支装", "retail_single"], ["家庭分享装", "桶装家庭装"]],
        )
        svc_b = FlavorBm25ChannelService(
            self._catalog(),
            alias_groups=[["桶装家庭装", "家庭分享装"], ["retail_single", "单支装", "冷柜单支"]],
        )
        for term in ("冷柜单支", "单支装", "retail_single", "家庭分享装", "桶装家庭装"):
            self.assertEqual(svc_a.canonicalize_alias(term), svc_b.canonicalize_alias(term))

        hits_a = svc_a.recall("retail_single 抹茶", required_pack_alias="冷柜单支")
        hits_b = svc_b.recall("retail_single 抹茶", required_pack_alias="单支装")
        self.assertEqual([(h.sku_id, h.bm25_score) for h in hits_a], [(h.sku_id, h.bm25_score) for h in hits_b])

    def test_pack_alias_filter_excludes_tub_from_single_query(self) -> None:
        svc = FlavorBm25ChannelService(
            self._catalog(),
            alias_groups=[["冷柜单支", "单支装"]],
        )
        hits = svc.recall("雪糕", required_pack_alias="冷柜单支")
        self.assertEqual({h.sku_id for h in hits}, {"SKU-S1", "SKU-S2"})

    def test_bm25_ranks_exact_flavor_match_first(self) -> None:
        svc = FlavorBm25ChannelService(self._catalog())
        hits = svc.recall("抹茶 红豆", top_k=3)
        self.assertEqual(hits[0].sku_id, "SKU-S2")

    def test_transitive_alias_merge_collapses_classes(self) -> None:
        svc = FlavorBm25ChannelService()
        classes = svc.register_alias_groups([["A", "B"], ["B", "C"]])
        self.assertEqual(len(classes), 1)
        self.assertEqual(svc.canonicalize_alias("C"), svc.canonicalize_alias("A"))

    def test_empty_catalog_returns_empty_hits(self) -> None:
        svc = FlavorBm25ChannelService([])
        self.assertEqual(svc.recall("抹茶"), [])

    def test_unknown_alias_returns_normalized_self(self) -> None:
        svc = FlavorBm25ChannelService()
        self.assertEqual(svc.canonicalize_alias("  CustomPack "), "custompack")


if __name__ == "__main__":
    unittest.main()
