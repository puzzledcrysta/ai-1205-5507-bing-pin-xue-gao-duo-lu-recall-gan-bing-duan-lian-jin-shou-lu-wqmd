"""Unit tests for M8 experiment_replay: idempotent conclusions, late attribution, and revision guards."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from icecream_chain_recall.core import (
    ColdChainCatalogStore,
    ColdRecallFault,
    StaleConclusionRevisionError,
)
from icecream_chain_recall.experiment_replay import (
    AttributionRecord,
    ExperimentReplayService,
    IngestionResult,
    ReplayPolicy,
    VersionedIndexRegistry,
)

EXP = "EXP-REPL-01"
CUTOFF = 3600


def _spec(control: str = "CONTROL", treatment: str = "TREAT", expected: dict[str, float] | None = None) -> dict:
    expected = expected or {"CONTROL": 300.0, "TREAT": 320.0}
    return {
        "experiment_id": EXP,
        "control_arm_id": control,
        "pilot_store_ids": ["D1", "D2"],
        "arms": [
            {"arm_id": "CONTROL", "expected_clicks": expected.get("CONTROL", 300.0)},
            {"arm_id": treatment, "expected_clicks": expected.get(treatment, 320.0)},
        ],
    }


def _rec(
    rid: str,
    arm: str,
    attributed_ts: int,
    clicks: float,
    exposures: float = 1000.0,
    store: str = "D1",
    orders: float = 0.0,
    revenue: float = 0.0,
) -> dict:
    return {
        "record_id": rid,
        "experiment_id": EXP,
        "arm_id": arm,
        "store_id": store,
        "event_ts": attributed_ts - 100,
        "attributed_ts": attributed_ts,
        "exposures": exposures,
        "clicks": clicks,
        "orders": orders,
        "revenue": revenue,
    }


class _ReplayHarness:
    def __init__(
        self, tmp: str, policy: ReplayPolicy | None = None, spec: dict | None = None
    ) -> None:
        self.store = ColdChainCatalogStore(Path(tmp) / "replay.db")
        self.registry = VersionedIndexRegistry(self.store)
        self.replay = ExperimentReplayService(self.store, self.registry, policy=policy)
        self.replay.register_experiment(spec or _spec(), created_ts=1)
        self.index = self.publish_and_activate("S1", "F1", ts=1)

    def publish_and_activate(self, sample: str, feature: str, ts: int) -> dict:
        record = self.registry.publish_version(
            sample, feature,
            [{"sku_id": "SKU-A", "sample_key": "a"}, {"sku_id": "SKU-B", "sample_key": "b"}],
            [{"sku_id": "SKU-A", "feature_key": "fa"}, {"sku_id": "SKU-B", "feature_key": "fb"}],
            created_ts=ts,
        )
        self.registry.switch_version(sample, feature, switch_ts=ts)
        return record.to_dict()


class TestExperimentReplayConclusions(unittest.TestCase):
    def test_on_time_cutoff_conclusion_count_only_records_before_cutoff(self) -> None:
        # expected_clicks=800 keeps a 275-click cutoff snapshot below the FULL threshold.
        policy = ReplayPolicy(cutoff_evidence_threshold=0.25, full_evidence_threshold=0.95)
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp, policy=policy)
            h.replay.ingest_attribution(
                EXP,
                [
                    _rec("C-1", "CONTROL", 2100, 150),
                    _rec("T-1", "TREAT", 2100, 125),
                    _rec("C-LATE", "CONTROL", 4200, 900),  # arrives after the cutoff
                ],
            )
            c1 = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            c2 = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            self.assertEqual(c1.conclusion_version, "PARTIAL_REFRESH")
            self.assertEqual(c1.winner_arm_id, "CONTROL")
            self.assertEqual(c1.basis_record_count, 2)
            self.assertFalse(c1.duplicate)
            self.assertTrue(c2.duplicate)
            self.assertEqual(c2.revision, c1.revision)
            self.assertEqual(c2.conclusion_id, c1.conclusion_id)
            self.assertEqual(h.replay.count_attribution(EXP), 3)

    def test_identical_rerun_after_late_ingestion_is_not_recounted(self) -> None:
        """A late record ingested between reruns must not change the cutoff conclusion."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp)
            h.replay.ingest_attribution(EXP, [_rec("C-1", "CONTROL", 2100, 150), _rec("T-1", "TREAT", 2100, 125)])
            first = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            h.replay.ingest_attribution(EXP, [_rec("LATE-T", "TREAT", 4200, 900, store="D2")])
            same = h.replay.reconcile_rerun(EXP, cutoff_ts=CUTOFF)
            self.assertTrue(same.duplicate)
            self.assertEqual(same.conclusion_id, first.conclusion_id)
            self.assertEqual(same.winner_arm_id, first.winner_arm_id)
            self.assertEqual(same.basis_record_count, first.basis_record_count)
            self.assertEqual(h.replay.count_attribution(EXP), 3)

    def test_ingest_duplicate_records_are_counted_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp)
            rec = _rec("DUP-1", "CONTROL", 2100, 150)
            r1 = h.replay.ingest_attribution(EXP, [rec])
            r2 = h.replay.ingest_attribution(EXP, [rec, rec])
            self.assertEqual(r1.accepted, 1)
            self.assertEqual(r2.accepted, 0)
            self.assertEqual(r2.duplicates, 2)
            self.assertEqual(r2.total_records, 1)

    def test_conflicting_duplicate_record_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp)
            h.replay.ingest_attribution(EXP, [_rec("SAME-ID", "CONTROL", 2100, 150)])
            with self.assertRaises(ColdRecallFault) as ctx:
                h.replay.ingest_attribution(EXP, [_rec("SAME-ID", "TREAT", 2100, 150)])
            self.assertEqual(ctx.exception.fault_id, "ATTRIBUTION_RECORD_CONFLICT")
            self.assertEqual(h.replay.count_attribution(EXP), 1)

    def test_late_attribution_crossing_win_loss_line_keeps_executed_actions(self) -> None:
        """The cutoff winner is CONTROL; full evidence flips to TREAT; executed actions stay original."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp)
            h.replay.ingest_attribution(
                EXP,
                [
                    _rec("C-1", "CONTROL", 2100, 150, store="D1", orders=60),
                    _rec("C-2", "CONTROL", 3300, 120, store="D2", orders=48),
                    _rec("T-1", "TREAT", 2100, 125, store="D1"),
                    _rec("T-2", "TREAT", 3300, 125, store="D2"),
                ],
            )
            criterion = h.replay.criterion_hash_for(EXP, CUTOFF, h.index["version_id"])
            h.replay.record_store_actions(
                EXP,
                [
                    {
                        "action_id": "ACT-1",
                        "store_id": "D1",
                        "arm_id": "TREAT",
                        "action_type": "REPLENISH_TUB",
                        "decided_revision": 1,
                        "criterion_hash": criterion,
                        "executed_ts": 3800,
                    },
                ],
            )
            on_time = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            self.assertEqual(on_time.winner_arm_id, "CONTROL")
            self.assertEqual(on_time.rollback_scope, "PILOT_STORES")
            self.assertEqual(on_time.retained_executed_actions[0].decided_revision, 1)
            self.assertEqual(on_time.retained_executed_actions[0].criterion_hash, criterion)

            h.replay.ingest_attribution(
                EXP,
                [
                    _rec("LATE-T", "TREAT", 4200, 120, exposures=300, store="D1"),
                    _rec("LATE-C", "CONTROL", 4200, 5, exposures=100, store="D1"),
                ],
            )
            full = h.replay.publish_conclusion(
                EXP, cutoff_ts=4200, issued_ts=4201
            )
            self.assertEqual(full.conclusion_version, "FULL_EVIDENCE")
            self.assertEqual(full.winner_arm_id, "TREAT")
            # Relative to the on-time decision cutoff (3600), late rows crossed the line.
            self.assertTrue(full.late_attribution_shift.crossed_win_loss_line)
            # The executed action keeps its original criterion, not the full-evidence one.
            retained = full.retained_executed_actions[0]
            self.assertEqual(retained.decided_revision, 1)
            self.assertEqual(retained.criterion_hash, criterion)

    def test_shift_flag_true_when_late_records_flip_the_winner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp)
            h.replay.ingest_attribution(
                EXP,
                [
                    _rec("C-1", "CONTROL", 2100, 150),
                    _rec("T-1", "TREAT", 2100, 125),
                    _rec("LATE-T", "TREAT", 4200, 120, exposures=300, store="D2"),
                    _rec("LATE-C", "CONTROL", 4200, 5, exposures=100, store="D2"),
                ],
            )
            # The cutoff snapshot is published on time, then a newer revision with a newer
            # cutoff still reports that late rows crossed the win/loss line observed at cutoff.
            on_time = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            self.assertEqual(on_time.winner_arm_id, "CONTROL")
            self.assertTrue(on_time.late_attribution_shift.crossed_win_loss_line)
            later = h.replay.publish_conclusion(EXP, cutoff_ts=4200, issued_ts=4201)
            shift = later.late_attribution_shift
            self.assertEqual(later.winner_arm_id, "TREAT")
            # Win/loss crossing is measured against the activity decision cutoff (3600).
            self.assertTrue(shift.crossed_win_loss_line)
            self.assertEqual(shift.cutoff_winner_arm_id, "CONTROL")
            self.assertEqual(shift.full_winner_arm_id, "TREAT")
            self.assertEqual(shift.late_record_count, 2)

    def test_cutoff_snapshot_after_late_ingest_still_reports_cutoff_decision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp)
            h.replay.ingest_attribution(
                EXP,
                [
                    _rec("C-1", "CONTROL", 2100, 150),
                    _rec("T-1", "TREAT", 2100, 125),
                    _rec("LATE-T", "TREAT", 4200, 120, exposures=300, store="D2"),
                    _rec("LATE-C", "CONTROL", 4200, 5, exposures=100, store="D2"),
                ],
            )
            cutoff_view = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            self.assertEqual(cutoff_view.winner_arm_id, "CONTROL")
            self.assertTrue(cutoff_view.snapshot_reproducible)
            self.assertEqual(cutoff_view.basis_record_count, 2)
            # The cutoff conclusion keeps CONTROL even though later records would flip it.
            self.assertTrue(cutoff_view.late_attribution_shift.crossed_win_loss_line)
            self.assertEqual(cutoff_view.late_attribution_shift.full_winner_arm_id, "TREAT")

    def test_stale_replay_cannot_overwrite_newer_conclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp)
            h.replay.ingest_attribution(EXP, [_rec("C-1", "CONTROL", 2100, 150)])
            fresh = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            with self.assertRaises(StaleConclusionRevisionError) as ctx:
                h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF - 600, issued_ts=CUTOFF - 600)
            self.assertEqual(ctx.exception.fault_id, "STALE_CONCLUSION_REVISION")
            latest = h.replay.latest_conclusion(EXP)
            self.assertEqual(latest.revision, fresh.revision)

    def test_concurrent_duplicate_resends_collapse_to_one_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp)
            h.replay.ingest_attribution(EXP, [_rec("C-1", "CONTROL", 2100, 150), _rec("T-1", "TREAT", 2100, 125)])
            results: list = []

            def publish() -> None:
                try:
                    c = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
                    results.append(("ok", c.revision, c.duplicate, c.conclusion_id))
                except ColdRecallFault as exc:  # pragma: no cover - defensive
                    results.append(("err", exc.fault_id))

            threads = [threading.Thread(target=publish) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(sum(1 for r in results if r[0] == "ok"), 8)
            self.assertEqual(sum(1 for r in results if r[0] == "ok" and not r[2]), 1)
            self.assertEqual({r[3] for r in results if r[0] == "ok"}, {results[0][3]})
            self.assertEqual(len(h.replay.list_conclusions(EXP)), 1)

    def test_concurrent_stale_publish_never_overwrites_newer_winner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp)
            h.replay.ingest_attribution(EXP, [_rec("C-1", "CONTROL", 2100, 150), _rec("T-1", "TREAT", 2100, 125)])
            # The newer result succeeds first; every late stale resend must be refused.
            newer = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            self.assertEqual(newer.revision, 1)
            results: list = []

            def publish() -> None:
                try:
                    c = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF - 600, issued_ts=CUTOFF - 600)
                    results.append(("ok", c.revision, c.duplicate))
                except ColdRecallFault as exc:
                    results.append(("err", exc.fault_id))

            threads = [threading.Thread(target=publish) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(
                sum(1 for r in results if r[0] == "err" and r[1] == "STALE_CONCLUSION_REVISION"), 8
            )
            latest = h.replay.latest_conclusion(EXP)
            self.assertEqual(latest.cutoff_ts, CUTOFF)
            self.assertEqual(latest.winner_arm_id, newer.winner_arm_id)
            self.assertEqual(len(h.replay.list_conclusions(EXP)), 1)

    def test_newer_cutoff_publishes_new_revision_and_tracks_prior_winner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp)
            h.replay.ingest_attribution(
                EXP,
                [
                    _rec("C-1", "CONTROL", 2100, 150),
                    _rec("T-1", "TREAT", 2100, 125),
                    _rec("T-2", "TREAT", 4200, 120, exposures=300),
                    _rec("C-2", "CONTROL", 4200, 5, exposures=100),
                ],
            )
            first = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            second = h.replay.publish_conclusion(EXP, cutoff_ts=4200, issued_ts=4201)
            self.assertEqual(first.revision, 1)
            self.assertEqual(second.revision, 2)
            self.assertEqual(second.prior_winner_arm_id, "CONTROL")
            self.assertEqual(len(h.replay.list_conclusions(EXP)), 2)

    def test_evidence_completeness_adjudicates_version(self) -> None:
        spec = _spec(expected={"CONTROL": 400.0, "TREAT": 400.0})  # expected total = 800
        policy = ReplayPolicy(cutoff_evidence_threshold=0.25, full_evidence_threshold=0.95)
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp, policy=policy, spec=spec)
            h.replay.ingest_attribution(EXP, [_rec("C-1", "CONTROL", 2100, 100)])
            partial = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            self.assertEqual(partial.conclusion_version, "CUTOFF_SNAPSHOT")
            self.assertEqual(partial.winner_arm_id, "CONTROL")
            # Reaching the expected click count flips the version to FULL_EVIDENCE.
            h.replay.ingest_attribution(
                EXP,
                [
                    _rec("C-2", "CONTROL", 4200, 300, exposures=500),
                    _rec("T-1", "TREAT", 4200, 400, exposures=500),
                ],
            )
            complete = h.replay.publish_conclusion(EXP, cutoff_ts=4200, issued_ts=4201)
            self.assertEqual(complete.conclusion_version, "FULL_EVIDENCE")
            self.assertEqual(complete.evidence_completeness, 800 / 800)


class TestExperimentReplayPolicyGuards(unittest.TestCase):
    def test_rollback_scope_escalates_with_evidence_version(self) -> None:
        policy = ReplayPolicy(
            cutoff_rollback_scope="PILOT_STORES",
            partial_rollback_scope="PILOT_STORES",
            full_rollback_scope="ALL_STORES",
        )
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp, policy=policy)
            h.replay.ingest_attribution(
                EXP,
                [
                    _rec("C-1", "CONTROL", 2100, 150),
                    _rec("T-1", "TREAT", 2100, 125),
                    _rec("T-2", "TREAT", 4200, 120, exposures=300),
                    _rec("C-2", "CONTROL", 4200, 5, exposures=100),
                ],
            )
            cutoff = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            self.assertEqual(cutoff.rollback_scope, "PILOT_STORES")
            self.assertEqual(cutoff.rollback_store_ids, ("D1", "D2"))
            full_winner = h.replay.publish_conclusion(EXP, cutoff_ts=4200, issued_ts=4201)
            self.assertEqual(full_winner.rollback_scope, "NO_ROLLBACK")
            self.assertEqual(full_winner.winner_arm_id, "TREAT")

    def test_control_winning_under_full_evidence_rolls_back_all_observed_stores(self) -> None:
        spec = _spec(expected={"CONTROL": 350.0, "TREAT": 350.0})  # expected total = 700
        policy = ReplayPolicy(
            cutoff_evidence_threshold=0.25, full_evidence_threshold=0.95, full_rollback_scope="ALL_STORES"
        )
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp, policy=policy, spec=spec)
            h.replay.ingest_attribution(
                EXP,
                [
                    _rec("C-1", "CONTROL", 2100, 100),
                    _rec("T-1", "TREAT", 2100, 100),
                    _rec("C-2", "CONTROL", 4200, 300, store="D3", exposures=500),
                    _rec("T-2", "TREAT", 4200, 200, store="D3", exposures=500),
                ],
            )
            res = h.replay.publish_conclusion(EXP, cutoff_ts=4200, issued_ts=4201)
            self.assertEqual(res.conclusion_version, "FULL_EVIDENCE")
            self.assertEqual(res.winner_arm_id, "CONTROL")
            self.assertEqual(res.rollback_scope, "ALL_STORES")
            self.assertEqual(set(res.rollback_store_ids), {"D1", "D2", "D3"})
            self.assertEqual(res.rollback_arm_ids, ("TREAT",))

    def test_spec_registration_is_immutable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ColdChainCatalogStore(Path(tmp) / "s.db")
            registry = VersionedIndexRegistry(store)
            replay = ExperimentReplayService(store, registry)
            replay.register_experiment(_spec())
            changed = _spec(expected={"CONTROL": 500.0, "TREAT": 520.0})
            with self.assertRaises(ColdRecallFault) as ctx:
                replay.register_experiment(changed)
            self.assertEqual(ctx.exception.fault_id, "EXPERIMENT_SPEC_CONFLICT")

    def test_conclusion_never_published_without_ingested_attribution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _ReplayHarness(tmp)
            empty = h.replay.publish_conclusion(EXP, cutoff_ts=CUTOFF, issued_ts=CUTOFF)
            self.assertEqual(empty.evidence_completeness, 0.0)
            self.assertEqual(empty.conclusion_version, "CUTOFF_SNAPSHOT")
            self.assertIsNone(empty.winner_arm_id)


if __name__ == "__main__":
    unittest.main()
