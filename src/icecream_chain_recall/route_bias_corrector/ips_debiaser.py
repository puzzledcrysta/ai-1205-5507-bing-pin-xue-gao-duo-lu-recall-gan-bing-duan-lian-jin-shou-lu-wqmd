"""Clipped Inverse Propensity Scoring (IPS) debiasing and post-veto metric safety."""

from __future__ import annotations

import math

from icecream_chain_recall.chill_score_fuser.contracts import FusedChannelCandidate
from icecream_chain_recall.core import ColdChainThresholds
from icecream_chain_recall.dryice_melt_guard.contracts import BanRevisionSnapshot
from icecream_chain_recall.frozen_intent_embed.contracts import FrozenSkuDoc
from icecream_chain_recall.route_bias_corrector.contracts import (
    DebiasedColdCandidate,
    RecallEvalReport,
)


def apply_veto_and_ips_debias(
    fused_candidates: list[FusedChannelCandidate],
    sku_catalog: dict[str, FrozenSkuDoc],
    ban_snapshot: BanRevisionSnapshot | None,
    thresholds: ColdChainThresholds,
) -> tuple[list[DebiasedColdCandidate], list[str], dict[str, str]]:
    """Filter melt-banned SKUs and reweight survivors via clipped IPS propensity."""
    banned_set = ban_snapshot.banned_skus if ban_snapshot else frozenset()
    verdicts = ban_snapshot.verdicts if ban_snapshot else {}

    survivors: list[tuple[FusedChannelCandidate, FrozenSkuDoc, float]] = []
    intercepted: list[str] = []
    reasons: dict[str, str] = {}

    for cand in fused_candidates:
        if cand.sku_id in banned_set:
            intercepted.append(cand.sku_id)
            reasons[cand.sku_id] = verdicts[cand.sku_id].primary_veto_code if cand.sku_id in verdicts else "COLD_CHAIN_BAN"
            continue
        doc = sku_catalog.get(cand.sku_id)
        if doc is None:
            continue
        propensity = max(doc.exposure_propensity, thresholds.ips_min_propensity)
        raw_ips = 1.0 / propensity
        survivors.append((cand, doc, raw_ips))

    if not survivors:
        return [], sorted(intercepted), reasons

    mean_ips = sum(w for _, _, w in survivors) / len(survivors)
    scored: list[tuple[str, float, float, int, float]] = []
    for cand, doc, raw_ips in survivors:
        norm_ips = raw_ips / max(mean_ips, 1e-9)
        # IPS-weighted margin-quality lift rescues tail high-margin SKUs buried by top-slot bias
        debiased = (1.0 + 0.35 * norm_ips * doc.base_margin_score) * cand.rrf_score * 100.0
        scored.append(
            (
                cand.sku_id,
                round(debiased, 8),
                round(norm_ips, 6),
                doc.historical_slot,
                doc.exposure_propensity,
            )
        )

    scored.sort(key=lambda item: (-item[1], item[0]))
    debiased_list = [
        DebiasedColdCandidate(
            sku_id=sid,
            debiased_score=sc,
            ips_weight=w,
            historical_slot=slot,
            exposure_propensity=prop,
            rank=idx,
        )
        for idx, (sid, sc, w, slot, prop) in enumerate(scored, start=1)
    ]
    return debiased_list, sorted(intercepted), reasons


def evaluate_post_veto_metrics(
    pools: list[tuple[list[DebiasedColdCandidate], tuple[str, ...]]],
    k: int = 5,
) -> RecallEvalReport:
    """Evaluate NDCG@K, Recall@K, and MRR with empty post-veto pool zero-division protection."""
    if not pools:
        return RecallEvalReport(0.0, 0.0, 0.0, "NO_QUERIES", 0, 0)

    sum_ndcg = 0.0
    sum_recall = 0.0
    sum_mrr = 0.0
    valid_cnt = 0
    empty_cnt = 0

    for cands, relevant in pools:
        rel_set = set(relevant)
        if not cands or not rel_set:
            empty_cnt += 1
            continue
        valid_cnt += 1
        top_k = cands[:k]
        hits = 0
        dcg = 0.0
        rr = 0.0
        for idx, c in enumerate(top_k, start=1):
            if c.sku_id in rel_set:
                hits += 1
                dcg += 1.0 / math.log2(idx + 1.0)
                if rr == 0.0:
                    rr = 1.0 / idx
        ideal_n = min(len(rel_set), k)
        idcg = sum(1.0 / math.log2(i + 1.0) for i in range(1, ideal_n + 1))
        sum_ndcg += (dcg / idcg) if idcg > 0.0 else 0.0
        sum_recall += hits / len(rel_set)
        sum_mrr += rr

    if valid_cnt == 0:
        return RecallEvalReport(0.0, 0.0, 0.0, "EMPTY_POST_VETO_POOL", empty_cnt, 0)

    status = "OK_WITH_EMPTY_POOLS" if empty_cnt > 0 else "OK"
    return RecallEvalReport(
        ndcg_at_k=round(sum_ndcg / valid_cnt, 6),
        recall_at_k=round(sum_recall / valid_cnt, 6),
        mrr=round(sum_mrr / valid_cnt, 6),
        eval_status=status,
        empty_post_veto_count=empty_cnt,
        valid_eval_count=valid_cnt,
    )
