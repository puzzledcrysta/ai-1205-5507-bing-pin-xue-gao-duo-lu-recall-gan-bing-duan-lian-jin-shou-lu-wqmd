"""Weighted 2-hop personalized transition walker and topology diagnostics."""

from __future__ import annotations

from collections import defaultdict, deque

from icecream_chain_recall.cold_coop_graph.contracts import (
    CoopEdge,
    CoopGraphHit,
    CoopGraphStats,
)
from icecream_chain_recall.frozen_intent_embed.contracts import FrozenSkuDoc


def build_weighted_coop_graph(catalog: list[FrozenSkuDoc]) -> dict[str, tuple[CoopEdge, ...]]:
    edge_weights: dict[tuple[str, str], float] = defaultdict(float)
    edge_relations: dict[tuple[str, str], str] = {}
    doc_map = {doc.sku_id: doc for doc in catalog}

    for doc in catalog:
        for nb in doc.coop_neighbors:
            if nb in doc_map and nb != doc.sku_id:
                tier_bonus = 0.25 if doc.storage_tier == doc_map[nb].storage_tier else 0.0
                w = 1.0 + tier_bonus
                for u, v in ((doc.sku_id, nb), (nb, doc.sku_id)):
                    edge_weights[(u, v)] = max(edge_weights[(u, v)], w)
                    edge_relations[(u, v)] = "CO_REPLENISH"

    for a in catalog:
        for b in catalog:
            if a.sku_id != b.sku_id and a.brand == b.brand:
                pair = (a.sku_id, b.sku_id)
                if pair not in edge_weights:
                    edge_weights[pair] = 0.55
                    edge_relations[pair] = "BRAND_SUBSTITUTE"

    adj: dict[str, list[CoopEdge]] = {doc.sku_id: [] for doc in catalog}
    for (u, v), weight in sorted(edge_weights.items()):
        adj[u].append(CoopEdge(src_sku=u, dst_sku=v, weight=round(weight, 6), relation=edge_relations[(u, v)]))
    return {k: tuple(v) for k, v in adj.items()}


def compute_graph_stats(adjacency: dict[str, tuple[CoopEdge, ...]]) -> CoopGraphStats:
    if not adjacency:
        return CoopGraphStats(0, 0, 0, (), 0.0)

    nodes = sorted(adjacency)
    visited: set[str] = set()
    components = 0
    isolated: list[str] = []
    directed_edges = 0

    for node in nodes:
        edges = adjacency[node]
        directed_edges += len(edges)
        if not edges:
            isolated.append(node)
        if node in visited:
            continue
        components += 1
        queue = deque([node])
        visited.add(node)
        while queue:
            cur = queue.popleft()
            for edge in adjacency.get(cur, ()):
                if edge.dst_sku not in visited:
                    visited.add(edge.dst_sku)
                    queue.append(edge.dst_sku)

    mean_deg = directed_edges / len(nodes)
    return CoopGraphStats(
        node_count=len(nodes),
        edge_count=directed_edges // 2,
        component_count=components,
        isolated_nodes=tuple(isolated),
        mean_degree=round(mean_deg, 4),
    )


def personalized_two_hop_walk(
    seed_sku_ids: tuple[str, ...] | list[str],
    catalog: list[FrozenSkuDoc],
    adjacency: dict[str, tuple[CoopEdge, ...]],
    alpha: float = 0.65,
    top_k: int = 10,
) -> list[CoopGraphHit]:
    if not catalog:
        return []
    seeds = [s.strip().upper() for s in seed_sku_ids if s.strip()]
    doc_map = {d.sku_id: d for d in catalog}

    if not seeds:
        fallback = [
            (
                d.sku_id,
                round(0.5 * d.base_margin_score + 0.05 * len(adjacency.get(d.sku_id, ())), 8),
                2,
                (d.sku_id,),
            )
            for d in catalog
        ]
        fallback.sort(key=lambda item: (-item[1], item[0]))
        return [
            CoopGraphHit(sku_id=sid, graph_score=sc, hop_distance=hop, rank=idx, support_path=path)
            for idx, (sid, sc, hop, path) in enumerate(fallback[:top_k], start=1)
        ]

    scores: dict[str, float] = defaultdict(float)
    min_hop: dict[str, int] = {}
    best_path: dict[str, tuple[str, ...]] = {}
    best_contrib: dict[str, float] = defaultdict(float)
    seed_mass = 1.0 / len(seeds)

    for s in seeds:
        if s not in doc_map:
            continue
        seed_score = (1.0 - alpha) * seed_mass
        scores[s] += seed_score
        min_hop[s] = 0
        if seed_score > best_contrib[s]:
            best_contrib[s] = seed_score
            best_path[s] = (s,)

        nbrs1 = adjacency.get(s, ())
        total_w1 = sum(e.weight for e in nbrs1)
        if total_w1 <= 0.0:
            continue
        for e1 in nbrs1:
            mass1 = alpha * seed_mass * (e1.weight / total_w1)
            c1 = mass1 * 0.75
            scores[e1.dst_sku] += c1
            min_hop[e1.dst_sku] = min(min_hop.get(e1.dst_sku, 99), 1)
            if c1 > best_contrib[e1.dst_sku]:
                best_contrib[e1.dst_sku] = c1
                best_path[e1.dst_sku] = (s, e1.dst_sku)

            nbrs2 = adjacency.get(e1.dst_sku, ())
            total_w2 = sum(e.weight for e in nbrs2)
            if total_w2 <= 0.0:
                continue
            for e2 in nbrs2:
                c2 = mass1 * 0.25 * (e2.weight / total_w2)
                scores[e2.dst_sku] += c2
                min_hop[e2.dst_sku] = min(min_hop.get(e2.dst_sku, 99), 2)
                if c2 > best_contrib[e2.dst_sku]:
                    best_contrib[e2.dst_sku] = c2
                    best_path[e2.dst_sku] = (s, e1.dst_sku, e2.dst_sku)

    ranked = [
        (
            sid,
            round(sc + 0.05 * doc_map[sid].base_margin_score, 8),
            min_hop.get(sid, 2),
            best_path.get(sid, (sid,)),
        )
        for sid, sc in scores.items()
        if sid in doc_map
    ]
    ranked.sort(key=lambda item: (-item[1], item[2], item[0]))
    return [
        CoopGraphHit(sku_id=sid, graph_score=sc, hop_distance=hop, rank=idx, support_path=path)
        for idx, (sid, sc, hop, path) in enumerate(ranked[:top_k], start=1)
    ]
