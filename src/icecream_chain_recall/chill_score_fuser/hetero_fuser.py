"""Welford variance standardization, RRF rank fusion, and log-sum-exp softmax."""

from __future__ import annotations

import math

from icecream_chain_recall.chill_score_fuser.contracts import FusedChannelCandidate
from icecream_chain_recall.cold_coop_graph.contracts import CoopGraphHit
from icecream_chain_recall.core import ColdChainThresholds
from icecream_chain_recall.flavor_bm25_channel.contracts import Bm25ChannelHit
from icecream_chain_recall.frozen_intent_embed.contracts import EmbedChannelHit


def welford_zscore(values: list[float], eps: float = 1e-8) -> list[float]:
    """Single-pass Welford online mean/M2 z-score immune to cancellation and zero variance."""
    if not values:
        return []
    n = 0
    mean = 0.0
    m2 = 0.0
    for x in values:
        n += 1
        delta = x - mean
        mean += delta / n
        delta2 = x - mean
        m2 += delta * delta2
    variance = m2 / n if n > 0 else 0.0
    # Clamp tiny negative float artifacts and keep eps strictly inside sqrt(var + eps)
    denom = math.sqrt(max(variance, 0.0) + max(eps, 1e-12))
    return [(x - mean) / denom for x in values]


def logsumexp_softmax(logits: list[float], tau: float = 1.0) -> list[float]:
    """Log-sum-exp stabilized softmax for arbitrary logit magnitudes."""
    if not logits:
        return []
    inv_tau = 1.0 / max(tau, 1e-6)
    scaled = [v * inv_tau for v in logits]
    m = max(scaled)
    log_z = m + math.log(sum(math.exp(max(v - m, -745.0)) for v in scaled))
    probs = [math.exp(max(v - log_z, -745.0)) for v in scaled]
    s = sum(probs)
    if s <= 0.0 or not math.isfinite(s):
        return [1.0 / len(logits)] * len(logits)
    return [p / s for p in probs]


def fuse_heterogeneous_channels(
    embed_hits: list[EmbedChannelHit],
    bm25_hits: list[Bm25ChannelHit],
    coop_hits: list[CoopGraphHit],
    thresholds: ColdChainThresholds,
) -> list[FusedChannelCandidate]:
    """Combine heterogeneous recall channels via RRF + Welford z-score calibration."""
    all_skus = sorted(
        {h.sku_id for h in embed_hits}
        | {h.sku_id for h in bm25_hits}
        | {h.sku_id for h in coop_hits}
    )
    if not all_skus:
        return []

    emb_map = {h.sku_id: h for h in embed_hits}
    bm_map = {h.sku_id: h for h in bm25_hits}
    coop_map = {h.sku_id: h for h in coop_hits}

    emb_raw = [emb_map[s].cosine_score if s in emb_map else 0.0 for s in all_skus]
    bm_raw = [bm_map[s].bm25_score if s in bm_map else 0.0 for s in all_skus]
    coop_raw = [coop_map[s].graph_score if s in coop_map else 0.0 for s in all_skus]

    emb_z = welford_zscore(emb_raw, eps=thresholds.welford_eps)
    bm_z = welford_zscore(bm_raw, eps=thresholds.welford_eps)
    coop_z = welford_zscore(coop_raw, eps=thresholds.welford_eps)

    w_emb = float(thresholds.channel_weights.get("intent_embed", 0.36))
    w_bm = float(thresholds.channel_weights.get("flavor_bm25", 0.34))
    w_coop = float(thresholds.channel_weights.get("cold_coop", 0.30))
    rrf_k = max(1, thresholds.rrf_k)

    rows: list[tuple[str, float, float, float, dict[str, int]]] = []
    for idx, sid in enumerate(all_skus):
        ranks: dict[str, int] = {}
        rrf = 0.0
        if sid in emb_map:
            r = emb_map[sid].rank
            ranks["intent_embed"] = r
            rrf += w_emb * (1.0 / (rrf_k + r))
        if sid in bm_map:
            r = bm_map[sid].rank
            ranks["flavor_bm25"] = r
            rrf += w_bm * (1.0 / (rrf_k + r))
        if sid in coop_map:
            r = coop_map[sid].rank
            ranks["cold_coop"] = r
            rrf += w_coop * (1.0 / (rrf_k + r))

        z_blend = w_emb * emb_z[idx] + w_bm * bm_z[idx] + w_coop * coop_z[idx]
        # RRF dominates ordering while calibrated z_blend breaks ties smoothly across scales
        logit = 100.0 * rrf + 0.25 * math.tanh(z_blend)
        rows.append((sid, round(rrf, 8), round(z_blend, 8), round(logit, 8), ranks))

    rows.sort(key=lambda item: (-item[3], -item[1], item[0]))
    probs = logsumexp_softmax([r[3] for r in rows], tau=thresholds.softmax_tau)
    return [
        FusedChannelCandidate(
            sku_id=sid,
            rrf_score=rrf,
            calibrated_z_blend=zb,
            fused_logit=logit,
            fusion_prob=round(prob, 8),
            channel_ranks=ranks,
            rank=pos,
        )
        for pos, ((sid, rrf, zb, logit, ranks), prob) in enumerate(zip(rows, probs), start=1)
    ]
