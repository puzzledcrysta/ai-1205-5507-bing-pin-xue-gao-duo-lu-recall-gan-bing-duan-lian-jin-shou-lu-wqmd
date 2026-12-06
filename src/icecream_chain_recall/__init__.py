"""Top-level pipeline orchestrator for icecream_chain_recall."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from icecream_chain_recall.chill_score_fuser import ChillScoreFuserService, FusedRecallPool
from icecream_chain_recall.cold_coop_graph import ColdCoopGraphService
from icecream_chain_recall.core import (
    ColdChainCatalogStore,
    ColdChainThresholds,
    load_cold_thresholds,
)
from icecream_chain_recall.dryice_melt_guard import BanRevisionSnapshot, DryIceMeltGuardService
from icecream_chain_recall.experiment_replay import (
    ExperimentReplayService,
    IndexBinding,
    ReplayPolicy,
    VersionedIndexRegistry,
)
from icecream_chain_recall.flavor_bm25_channel import FlavorBm25ChannelService
from icecream_chain_recall.frozen_intent_embed import FrozenIntentEmbedService, FrozenSkuDoc
from icecream_chain_recall.ice_recall_receipt import IceRecallReceiptService, RecallReceiptRecord
from icecream_chain_recall.route_bias_corrector import (
    DebiasedPoolResult,
    RecallEvalReport,
    RouteBiasCorrectorService,
)


class IceCreamColdRecallPipeline:
    """Coordinates 3-channel frozen SKU recall, dry-ice veto, IPS debiasing, and receipt auditing."""

    def __init__(
        self,
        db_file: str | Path,
        receipt_dir: str | Path | None = None,
        thresholds_file: str | Path | None = None,
    ) -> None:
        self.thresholds: ColdChainThresholds = load_cold_thresholds(thresholds_file)
        self.store = ColdChainCatalogStore(db_file)
        self.embed_channel = FrozenIntentEmbedService()
        self.bm25_channel = FlavorBm25ChannelService()
        self.coop_channel = ColdCoopGraphService()
        self.melt_guard = DryIceMeltGuardService(store=self.store, thresholds=self.thresholds)
        self.fuser = ChillScoreFuserService(thresholds=self.thresholds)
        self.bias_corrector = RouteBiasCorrectorService(thresholds=self.thresholds)
        self.receipt_svc = IceRecallReceiptService(store=self.store, receipt_dir=receipt_dir)
        self.index_registry = VersionedIndexRegistry(
            store=self.store,
            snapshot_dir=str(receipt_dir) if receipt_dir is not None else None,
        )
        self.experiment_replay = ExperimentReplayService(
            store=self.store,
            index_registry=self.index_registry,
            policy=ReplayPolicy(),
            snapshot_dir=str(receipt_dir) if receipt_dir is not None else None,
        )
        self.catalog_map: dict[str, FrozenSkuDoc] = {}
        self.active_ban: BanRevisionSnapshot | None = None

    def load_catalog(
        self,
        raw_skus: list[dict[str, Any]],
        alias_groups: list[list[str]] | None = None,
    ) -> int:
        docs = [FrozenSkuDoc.from_raw(s) for s in raw_skus]
        self.catalog_map = {d.sku_id: d for d in docs}
        self.embed_channel.index_catalog(docs)
        if alias_groups:
            self.bm25_channel.register_alias_groups(alias_groups)
        self.bm25_channel.index_catalog(docs)
        self.coop_channel.index_catalog(docs)
        return len(docs)

    # -- versioned recall index binding ---------------------------------
    def publish_recall_index(
        self,
        sample_version: str,
        feature_version: str,
        samples: list[dict[str, Any]] | dict[str, Any],
        features: list[dict[str, Any]] | dict[str, Any],
        created_ts: int = 0,
    ) -> dict[str, Any]:
        record = self.index_registry.publish_version(
            sample_version=sample_version,
            feature_version=feature_version,
            samples=samples,
            features=features,
            created_ts=created_ts,
        )
        return record.to_dict()

    def switch_recall_index(
        self,
        sample_version: str,
        feature_version: str,
        switch_ts: int = 0,
        expected_lock_seq: int | None = None,
    ) -> dict[str, Any]:
        result = self.index_registry.switch_version(
            sample_version=sample_version,
            feature_version=feature_version,
            switch_ts=switch_ts,
            expected_lock_seq=expected_lock_seq,
        )
        return result.to_dict()

    def bind_recall_index(
        self,
        sample_version: str | None = None,
        feature_version: str | None = None,
    ) -> IndexBinding:
        return self.index_registry.bind(
            sample_version=sample_version, feature_version=feature_version
        )

    def publish_melt_telemetry(
        self,
        revision_label: str,
        raw_signals: list[dict[str, Any]],
        published_ts: int,
        expected_lock_seq: int | None = None,
    ) -> BanRevisionSnapshot:
        snap = self.melt_guard.publish_ban_revision(
            revision_label=revision_label,
            raw_signals=raw_signals,
            published_ts=published_ts,
            expected_lock_seq=expected_lock_seq,
        )
        self.active_ban = snap
        return snap

    def execute_recall(
        self,
        query_doc: dict[str, Any],
        issued_ts: int,
        top_k: int = 10,
        use_cache: bool = True,
    ) -> tuple[FusedRecallPool, DebiasedPoolResult, RecallReceiptRecord]:
        qid = str(query_doc["query_id"])
        raw_text = str(query_doc["raw_text"])
        seeds = list(query_doc.get("seed_sku_ids", ()))
        pack_alias = str(query_doc.get("required_pack_alias", ""))

        emb_hits = self.embed_channel.recall(raw_text, top_k=top_k)
        bm_hits = self.bm25_channel.recall(raw_text, required_pack_alias=pack_alias, top_k=top_k)
        coop_hits = self.coop_channel.recall(seeds, top_k=top_k)

        fused = self.fuser.fuse_channels(
            query_id=qid,
            embed_hits=emb_hits,
            bm25_hits=bm_hits,
            coop_hits=coop_hits,
            ban_snapshot=self.active_ban,
            use_cache=use_cache,
        )
        debiased = self.bias_corrector.debias_pool(
            fused_pool=fused,
            sku_catalog=self.catalog_map,
            ban_snapshot=self.active_ban,
            use_cache=use_cache,
        )
        receipt = self.receipt_svc.issue_receipt(
            fused_pool=fused,
            debiased_pool=debiased,
            ban_snapshot=self.active_ban,
            created_ts=issued_ts,
        )
        return fused, debiased, receipt

    def evaluate_recall_batch(
        self,
        query_docs: list[dict[str, Any]],
        issued_ts: int,
        k: int = 5,
    ) -> tuple[list[DebiasedPoolResult], RecallEvalReport]:
        pools: list[DebiasedPoolResult] = []
        rel_map: dict[str, tuple[str, ...]] = {}
        for q in query_docs:
            _, deb, _ = self.execute_recall(q, issued_ts=issued_ts, use_cache=True)
            pools.append(deb)
            rel_map[str(q["query_id"])] = tuple(str(x).upper() for x in q.get("relevant_skus", ()))
        report = self.bias_corrector.evaluate_pools(pools, rel_map, k=k)
        return pools, report

    @staticmethod
    def load_sample(name: str) -> dict[str, Any]:
        sample_dir = Path(__file__).resolve().parents[2] / "sample_data"
        return json.loads((sample_dir / name).read_text(encoding="utf-8"))


__all__ = [
    "IceCreamColdRecallPipeline",
    "ExperimentReplayService",
    "VersionedIndexRegistry",
    "ReplayPolicy",
    "IndexBinding",
]
