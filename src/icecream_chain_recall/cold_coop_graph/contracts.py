"""Data contracts for cold-cabinet co-purchase graph edges, diagnostics, and recall hits."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class CoopEdge:
    src_sku: str
    dst_sku: str
    weight: float
    relation: str


@dataclasses.dataclass(frozen=True)
class CoopGraphHit:
    sku_id: str
    graph_score: float
    hop_distance: int
    rank: int
    support_path: tuple[str, ...] = ()
    channel_name: str = "cold_coop"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "graph_score": self.graph_score,
            "hop_distance": self.hop_distance,
            "rank": self.rank,
            "support_path": list(self.support_path),
            "channel_name": self.channel_name,
        }


@dataclasses.dataclass(frozen=True)
class CoopGraphStats:
    node_count: int
    edge_count: int
    component_count: int
    isolated_nodes: tuple[str, ...]
    mean_degree: float
