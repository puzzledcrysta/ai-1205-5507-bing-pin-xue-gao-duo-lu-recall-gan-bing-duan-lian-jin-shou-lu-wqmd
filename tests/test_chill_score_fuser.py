"""Unit tests for M5 chill_score_fuser."""

from __future__ import annotations

import decimal
import math
import unittest

from icecream_chain_recall.chill_score_fuser import ChillScoreFuserService
from icecream_chain_recall.cold_coop_graph.contracts import CoopGraphHit
from icecream_chain_recall.core import ColdChainThresholds
from icecream_chain_recall.dryice_melt_guard.contracts import BanRevisionSnapshot
from icecream_chain_recall.flavor_bm25_channel.contracts import Bm25ChannelHit
from icecream_chain_recall.frozen_intent_embed.contracts import EmbedChannelHit


class TestChillScoreFuser(unittest.TestCase):
    def _thresholds(self) -> ColdChainThresholds:
        return ColdChainThresholds(
            policy_tag="fuse-test",
            melt_temp_ceiling_c=-18.0,
            min_dryice_kg=1.2,
            rrf_k=30,
            channel_weights={"intent_embed": 0.36, "flavor_bm25": 0.34, "cold_coop": 0.30},
            ips_min_propensity=0.15,
            welford_eps=1e-8,
            softmax_tau=0.9,
            veto_precedence=("TEMP_BREACH", "DRYICE_EXHAUSTED"),
        )

    def test_welford_large_offset_and_constant_vector_guard(self) -> None:
        """Welford z-score resists catastrophic cancellation at 1e5 offset and constant zero-variance rows."""
        shifted = [100000.0 + 1e-4, 100000.0 + 2e-4, 100000.0 + 3e-4]
        z_shifted = ChillScoreFuserService.standardize_welford(shifted, eps=1e-8)
        self.assertTrue(all(math.isfinite(v) for v in z_shifted))
        self.assertAlmostEqual(sum(z_shifted), 0.0, places=6)
        self.assertLess(z_shifted[0], z_shifted[1])
        self.assertLess(z_shifted[1], z_shifted[2])

        const = [42.0, 42.0, 42.0]
        z_const = ChillScoreFuserService.standardize_welford(const, eps=1e-8)
        self.assertEqual(z_const, [0.0, 0.0, 0.0])

    def test_heterogeneous_scale_invariance(self) -> None:
        """Scaling one channel raw scores by 500x does not change RRF + calibrated fusion order."""
        fuser = ChillScoreFuserService(self._thresholds())
        emb = [EmbedChannelHit("SKU-A", 0.85, 1), EmbedChannelHit("SKU-B", 0.72, 2)]
        bm_base = [Bm25ChannelHit("SKU-B", 8.0, "single", 1), Bm25ChannelHit("SKU-A", 4.0, "single", 2)]
        bm_scaled = [Bm25ChannelHit("SKU-B", 4000.0, "single", 1), Bm25ChannelHit("SKU-A", 2000.0, "single", 2)]
        coop = [CoopGraphHit("SKU-A", 0.6, 1, 1), CoopGraphHit("SKU-B", 0.3, 2, 2)]

        p1 = fuser.fuse_channels("Q1", emb, bm_base, coop, use_cache=False)
        p2 = fuser.fuse_channels("Q1", emb, bm_scaled, coop, use_cache=False)
        self.assertEqual([c.sku_id for c in p1.candidates], [c.sku_id for c in p2.candidates])
        for c1, c2 in zip(p1.candidates, p2.candidates):
            self.assertAlmostEqual(c1.fused_logit, c2.fused_logit, places=6)

    def test_logsumexp_softmax_extreme_logits(self) -> None:
        """Log-sum-exp softmax avoids overflow/underflow on ±500 logits and matches Decimal."""
        logits = [500.0, 499.1, -500.0, 497.8]
        probs = ChillScoreFuserService.stable_softmax(logits, tau=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=6)

        with decimal.localcontext() as ctx:
            ctx.prec = 80
            d = [decimal.Decimal(str(v)) for v in logits]
            m = max(d)
            exps = [(v - m).exp() for v in d]
            tot = sum(exps)
            ref = [float(e / tot) for e in exps]

        for got, exp_v in zip(probs, ref):
            self.assertLess(abs(got - exp_v), 1e-6)

    def test_ban_config_hash_invalidates_fusion_cache(self) -> None:
        """Publishing a new ban_version config_hash evicts stale fused recall pools."""
        fuser = ChillScoreFuserService(self._thresholds())
        emb = [EmbedChannelHit("SKU-A", 0.9, 1)]
        b1 = BanRevisionSnapshot(1, "ban-1", "hash-1", 1, frozenset(), {}, 100)
        b2 = BanRevisionSnapshot(2, "ban-2", "hash-2", 2, frozenset({"SKU-A"}), {}, 200)

        p1 = fuser.fuse_channels("Q1", emb, [], [], ban_snapshot=b1, use_cache=True)
        p1_hit = fuser.fuse_channels("Q1", emb, [], [], ban_snapshot=b1, use_cache=True)
        self.assertFalse(p1.cache_hit)
        self.assertTrue(p1_hit.cache_hit)

        p2 = fuser.fuse_channels("Q1", emb, [], [], ban_snapshot=b2, use_cache=True)
        self.assertFalse(p2.cache_hit)
        self.assertEqual(p2.config_hash, "hash-2")
        self.assertEqual(fuser.cache_entries(), 1)

    def test_empty_channels_return_empty_pool(self) -> None:
        fuser = ChillScoreFuserService(self._thresholds())
        pool = fuser.fuse_channels("Q-EMPTY", [], [], [], use_cache=False)
        self.assertEqual(pool.candidates, ())

    def test_fusion_probabilities_sum_to_one(self) -> None:
        fuser = ChillScoreFuserService(self._thresholds())
        emb = [EmbedChannelHit("S1", 0.9, 1), EmbedChannelHit("S2", 0.7, 2), EmbedChannelHit("S3", 0.5, 3)]
        pool = fuser.fuse_channels("Q-PROB", emb, [], [], use_cache=False)
        self.assertAlmostEqual(sum(c.fusion_prob for c in pool.candidates), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
