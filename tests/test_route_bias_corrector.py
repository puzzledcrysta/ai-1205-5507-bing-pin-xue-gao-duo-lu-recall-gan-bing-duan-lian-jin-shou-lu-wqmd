"""Unit tests for M6 route_bias_corrector."""

from __future__ import annotations

import unittest

from icecream_chain_recall.chill_score_fuser.contracts import FusedChannelCandidate, FusedRecallPool
from icecream_chain_recall.core import ColdChainThresholds
from icecream_chain_recall.dryice_melt_guard.contracts import BanRevisionSnapshot, SkuVetoVerdict
from icecream_chain_recall.frozen_intent_embed.contracts import FrozenSkuDoc
from icecream_chain_recall.route_bias_corrector import RouteBiasCorrectorService


class TestRouteBiasCorrector(unittest.TestCase):
    def _thresholds(self) -> ColdChainThresholds:
        return ColdChainThresholds(
            policy_tag="ips-test",
            melt_temp_ceiling_c=-18.0,
            min_dryice_kg=1.2,
            rrf_k=30,
            channel_weights={"intent_embed": 0.36, "flavor_bm25": 0.34, "cold_coop": 0.30},
            ips_min_propensity=0.15,
            welford_eps=1e-8,
            softmax_tau=0.9,
            veto_precedence=("TEMP_BREACH",),
        )

    def _catalog(self) -> dict[str, FrozenSkuDoc]:
        return {
            "SKU-TOP": FrozenSkuDoc("SKU-TOP", "F1", "Top", "B", (), "single", "DEEP", 0.75, 1, 0.92, ()),
            "SKU-TAIL": FrozenSkuDoc("SKU-TAIL", "F2", "Tail", "B", (), "single", "DEEP", 0.95, 8, 0.20, ()),
        }

    def test_ips_debiasing_lifts_underexposed_high_margin_tail_sku(self) -> None:
        """Clipped IPS exposure debiasing boosts high-margin tail SKU buried at slot 8."""
        svc = RouteBiasCorrectorService(self._thresholds())
        pool = FusedRecallPool(
            query_id="Q1",
            ban_version=1,
            config_hash="h1",
            cache_hit=False,
            candidates=(
                FusedChannelCandidate("SKU-TOP", 0.031, 0.5, 3.2, 0.52, {"intent_embed": 1}, 1),
                FusedChannelCandidate("SKU-TAIL", 0.030, 0.4, 3.1, 0.48, {"intent_embed": 2}, 2),
            ),
        )
        res = svc.debias_pool(pool, self._catalog(), ban_snapshot=None, use_cache=False)
        self.assertEqual(res.deliverable[0].sku_id, "SKU-TAIL")
        self.assertGreater(res.deliverable[0].ips_weight, res.deliverable[1].ips_weight)

    def test_empty_post_veto_pool_safe_metrics(self) -> None:
        """All-banned post-veto empty pool returns EMPTY_POST_VETO_POOL without ZeroDivisionError."""
        svc = RouteBiasCorrectorService(self._thresholds())
        pool = FusedRecallPool(
            query_id="Q-VETO-ALL",
            ban_version=1,
            config_hash="h-ban",
            cache_hit=False,
            candidates=(FusedChannelCandidate("SKU-TOP", 0.03, 0.0, 3.0, 1.0, {}, 1),),
        )
        ban = BanRevisionSnapshot(
            1,
            "ban-all",
            "h-ban",
            1,
            frozenset({"SKU-TOP"}),
            {"SKU-TOP": SkuVetoVerdict("SKU-TOP", "D1", True, "TEMP_BREACH", ("TEMP_BREACH",), 100)},
            100,
        )
        res = svc.debias_pool(pool, self._catalog(), ban_snapshot=ban, use_cache=False)
        self.assertEqual(res.pool_status, "EMPTY_POST_VETO_POOL")
        self.assertEqual(res.deliverable, ())
        report = svc.evaluate_pools([res], {"Q-VETO-ALL": ("SKU-TOP",)})
        self.assertEqual(report.eval_status, "EMPTY_POST_VETO_POOL")
        self.assertEqual(report.ndcg_at_k, 0.0)

    def test_ban_hash_change_invalidates_debias_cache(self) -> None:
        """Changing ban config_hash clears cached IPS-debiased pools."""
        svc = RouteBiasCorrectorService(self._thresholds())
        pool1 = FusedRecallPool("Q1", 1, "h1", False, (FusedChannelCandidate("SKU-TOP", 0.03, 0.0, 3.0, 1.0, {}, 1),))
        ban1 = BanRevisionSnapshot(1, "b1", "h1", 1, frozenset(), {}, 100)
        ban2 = BanRevisionSnapshot(2, "b2", "h2", 2, frozenset({"SKU-TOP"}), {}, 200)

        r1 = svc.debias_pool(pool1, self._catalog(), ban1, use_cache=True)
        r1_hit = svc.debias_pool(pool1, self._catalog(), ban1, use_cache=True)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r1_hit.cache_hit)

        pool2 = FusedRecallPool("Q1", 2, "h2", False, pool1.candidates)
        r2 = svc.debias_pool(pool2, self._catalog(), ban2, use_cache=True)
        self.assertFalse(r2.cache_hit)
        self.assertEqual(svc.cache_size(), 1)

    def test_intercepted_skus_carry_primary_veto_reason(self) -> None:
        svc = RouteBiasCorrectorService(self._thresholds())
        pool = FusedRecallPool(
            "Q1",
            1,
            "h1",
            False,
            (
                FusedChannelCandidate("SKU-TOP", 0.03, 0.0, 3.0, 0.5, {}, 1),
                FusedChannelCandidate("SKU-TAIL", 0.02, 0.0, 2.0, 0.5, {}, 2),
            ),
        )
        ban = BanRevisionSnapshot(
            1,
            "b1",
            "h1",
            1,
            frozenset({"SKU-TOP"}),
            {"SKU-TOP": SkuVetoVerdict("SKU-TOP", "D1", True, "DRYICE_EXHAUSTED", ("DRYICE_EXHAUSTED",), 100)},
            100,
        )
        res = svc.debias_pool(pool, self._catalog(), ban, use_cache=False)
        self.assertEqual(res.intercepted_skus, ("SKU-TOP",))
        self.assertEqual(res.intercept_reasons["SKU-TOP"], "DRYICE_EXHAUSTED")

    def test_propensity_clipped_at_minimum_floor(self) -> None:
        svc = RouteBiasCorrectorService(self._thresholds())
        cat = {"SKU-TINY": FrozenSkuDoc("SKU-TINY", "F", "T", "B", (), "s", "D", 0.9, 10, 0.001, ())}
        pool = FusedRecallPool("Q1", 1, "h1", False, (FusedChannelCandidate("SKU-TINY", 0.03, 0.0, 3.0, 1.0, {}, 1),))
        res = svc.debias_pool(pool, cat, None, use_cache=False)
        self.assertAlmostEqual(res.deliverable[0].ips_weight, 1.0, places=5)

    def test_evaluate_pools_with_mixed_valid_and_empty(self) -> None:
        svc = RouteBiasCorrectorService(self._thresholds())
        pool1 = FusedRecallPool("Q1", 1, "h1", False, (FusedChannelCandidate("SKU-TAIL", 0.03, 0.0, 3.0, 1.0, {}, 1),))
        pool2 = FusedRecallPool("Q2", 1, "h1", False, ())
        r1 = svc.debias_pool(pool1, self._catalog(), None, use_cache=False)
        r2 = svc.debias_pool(pool2, self._catalog(), None, use_cache=False)
        rep = svc.evaluate_pools([r1, r2], {"Q1": ("SKU-TAIL",), "Q2": ("SKU-TOP",)})
        self.assertEqual(rep.eval_status, "OK_WITH_EMPTY_POOLS")
        self.assertEqual(rep.empty_post_veto_count, 1)
        self.assertEqual(rep.valid_eval_count, 1)


if __name__ == "__main__":
    unittest.main()
