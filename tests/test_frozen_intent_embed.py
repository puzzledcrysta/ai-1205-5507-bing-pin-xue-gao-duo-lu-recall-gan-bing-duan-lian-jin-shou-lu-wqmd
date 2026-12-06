"""Unit tests for M1 frozen_intent_embed."""

from __future__ import annotations

import math
import unittest

from icecream_chain_recall.frozen_intent_embed import FrozenIntentEmbedService, FrozenSkuDoc


class TestFrozenIntentEmbed(unittest.TestCase):
    def _catalog(self) -> list[FrozenSkuDoc]:
        return [
            FrozenSkuDoc("SKU-1", "F1", "香草黑巧脆皮雪糕 冷柜单支", "极境", ("香草", "黑巧"), "冷柜单支", "DEEP_FREEZE_22", 0.88, 1, 0.9, ("SKU-2",)),
            FrozenSkuDoc("SKU-2", "F2", "宇治抹茶红豆雪糕 单支装", "青岚", ("抹茶", "红豆"), "单支装", "DEEP_FREEZE_22", 0.91, 6, 0.25, ("SKU-1",)),
            FrozenSkuDoc("SKU-3", "F3", "树莓白桃冰淇淋 家庭分享装", "雪岭", ("树莓", "白桃"), "家庭分享装", "DEEP_FREEZE_22", 0.94, 7, 0.22, ()),
        ]

    def test_embeddings_are_unit_normalized_and_deterministic(self) -> None:
        v1 = FrozenIntentEmbedService.embed_text("宇治抹茶红豆雪糕")
        v2 = FrozenIntentEmbedService.embed_text("宇治抹茶红豆雪糕")
        self.assertEqual(v1, v2)
        norm = math.sqrt(sum(x * x for x in v1))
        self.assertAlmostEqual(norm, 1.0, places=6)

    def test_empty_text_returns_zero_vector_safely(self) -> None:
        vec = FrozenIntentEmbedService.embed_text("   ")
        self.assertEqual(sum(abs(x) for x in vec), 0.0)

    def test_matcha_query_recalls_matcha_sku_highest(self) -> None:
        svc = FrozenIntentEmbedService(self._catalog())
        hits = svc.recall("抹茶 红豆 雪糕", top_k=3)
        self.assertEqual(hits[0].sku_id, "SKU-2")
        self.assertEqual([h.rank for h in hits], [1, 2, 3])

    def test_top_k_limits_returned_candidates(self) -> None:
        svc = FrozenIntentEmbedService(self._catalog())
        hits = svc.recall("雪糕", top_k=2)
        self.assertEqual(len(hits), 2)

    def test_empty_catalog_returns_empty_list(self) -> None:
        svc = FrozenIntentEmbedService([])
        self.assertEqual(svc.recall("抹茶"), [])

    def test_reindex_catalog_replaces_previous_skus(self) -> None:
        svc = FrozenIntentEmbedService(self._catalog())
        new_doc = FrozenSkuDoc("SKU-9", "F9", "猫山王榴莲雪糕", "热带", ("榴莲",), "礼盒", "ULTRA_COLD_25", 0.95, 3, 0.5, ())
        count = svc.index_catalog([new_doc])
        self.assertEqual(count, 1)
        hits = svc.recall("榴莲")
        self.assertEqual([h.sku_id for h in hits], ["SKU-9"])


if __name__ == "__main__":
    unittest.main()
