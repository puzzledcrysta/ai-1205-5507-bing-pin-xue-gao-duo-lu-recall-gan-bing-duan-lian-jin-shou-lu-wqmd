"""Public service facade for experiment replay, replenishment conclusions, and action ledgers."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from icecream_chain_recall.core import (
    ColdChainCatalogStore,
    ColdRecallFault,
    StaleConclusionRevisionError,
    digest_dict,
    save_json_atomic,
)
from icecream_chain_recall.experiment_replay.conclusion_engine import (
    adjudicate_conclusion_version,
    adjudicate_rollback,
    basis_digest,
    compute_arm_metrics,
    conclusion_identity,
    conclusion_key,
    detect_late_attribution_shift,
    evidence_completeness,
    policy_digest,
)
from icecream_chain_recall.experiment_replay.contracts import (
    ArmMetrics,
    AttributionRecord,
    ExperimentSpec,
    IngestionResult,
    LateAttributionShift,
    ReplayPolicy,
    ReplenishmentConclusion,
    StoreReplenishmentAction,
)
from icecream_chain_recall.experiment_replay.index_registry import VersionedIndexRegistry


def _records_from_json(payload: str) -> tuple[AttributionRecord, ...]:
    return tuple(AttributionRecord.from_raw(item) for item in json.loads(payload))


def _records_to_json(records: tuple[AttributionRecord, ...] | list[AttributionRecord]) -> str:
    ordered = sorted(records, key=lambda r: (r.arm_id, r.record_id))
    return json.dumps([r.to_dict() for r in ordered], sort_keys=True, ensure_ascii=False)


class ExperimentReplayService:
    """Records experiment specs/attribution and publishes idempotent replenishment conclusions."""

    def __init__(
        self,
        store: ColdChainCatalogStore,
        index_registry: VersionedIndexRegistry,
        policy: ReplayPolicy | None = None,
        snapshot_dir: str | None = None,
    ) -> None:
        self._store = store
        self._index = index_registry
        self._policy = policy or ReplayPolicy()
        self._snapshot_dir = snapshot_dir
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        conn = self._store._dial()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiment_specs (
                    experiment_id TEXT PRIMARY KEY,
                    spec_json TEXT NOT NULL,
                    created_ts INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS experiment_attributions (
                    record_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    arm_id TEXT NOT NULL,
                    store_id TEXT NOT NULL,
                    event_ts INTEGER NOT NULL,
                    attributed_ts INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS replenishment_actions (
                    action_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    store_id TEXT NOT NULL,
                    arm_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    decided_revision INTEGER NOT NULL,
                    criterion_hash TEXT NOT NULL,
                    decided_winner TEXT,
                    executed_ts INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS replay_tasks (
                    dedup_key TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL,
                    last_ts INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conclusions (
                    conclusion_key TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    conclusion_id TEXT NOT NULL,
                    experiment_id TEXT NOT NULL,
                    cutoff_ts INTEGER NOT NULL,
                    index_version_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    record_digest TEXT NOT NULL,
                    issued_ts INTEGER NOT NULL,
                    PRIMARY KEY (conclusion_key, revision)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS ux_conclusions_id ON conclusions (conclusion_id);
                CREATE TABLE IF NOT EXISTS conclusion_dedup (
                    dedup_key TEXT PRIMARY KEY,
                    conclusion_key TEXT NOT NULL,
                    conclusion_id TEXT NOT NULL,
                    created_ts INTEGER NOT NULL
                );
                """
            )
        finally:
            conn.close()

    # -- experiment specs ------------------------------------------------
    def register_experiment(self, raw_spec: dict[str, Any], created_ts: int = 0) -> ExperimentSpec:
        spec = ExperimentSpec.from_raw(raw_spec)
        arm_ids = spec.arm_ids()
        if not arm_ids:
            raise ValueError("experiment arms are required")
        if spec.control_arm_id not in arm_ids:
            raise ValueError("control_arm_id must name one of the arms")
        if len(set(arm_ids)) != len(arm_ids):
            raise ValueError("arm ids must be unique")
        spec_json = json.dumps(spec.to_dict(), sort_keys=True, ensure_ascii=False)

        def _tx(conn: sqlite3.Connection) -> int:
            row = conn.execute(
                "SELECT spec_json FROM experiment_specs WHERE experiment_id = ?",
                (spec.experiment_id,),
            ).fetchone()
            if row is not None:
                if row["spec_json"] != spec_json:
                    raise ColdRecallFault(
                        "EXPERIMENT_SPEC_CONFLICT",
                        f"experiment {spec.experiment_id} already registered with a different spec",
                    )
                return 0
            conn.execute(
                "INSERT INTO experiment_specs (experiment_id, spec_json, created_ts) VALUES (?, ?, ?)",
                (spec.experiment_id, spec_json, int(created_ts)),
            )
            return 1

        self._store.run_wal_unit(_tx, write=True)
        return spec

    def load_experiment(self, experiment_id: str) -> ExperimentSpec:
        eid = str(experiment_id).strip().upper()

        def _read(conn: sqlite3.Connection) -> dict[str, Any]:
            row = conn.execute(
                "SELECT spec_json FROM experiment_specs WHERE experiment_id = ?", (eid,)
            ).fetchone()
            if row is None:
                raise ColdRecallFault("EXPERIMENT_NOT_FOUND", f"experiment {eid} is not registered")
            return json.loads(row["spec_json"])

        return ExperimentSpec.from_raw(self._store.run_wal_unit(_read, write=False))

    def has_experiment(self, experiment_id: str) -> bool:
        eid = str(experiment_id).strip().upper()

        def _read(conn: sqlite3.Connection) -> bool:
            return conn.execute(
                "SELECT 1 FROM experiment_specs WHERE experiment_id = ?", (eid,)
            ).fetchone() is not None

        return self._store.run_wal_unit(_read, write=False)

    # -- attribution ingestion (idempotent) -----------------------------
    def ingest_attribution(
        self, experiment_id: str, raw_records: list[dict[str, Any]]
    ) -> IngestionResult:
        spec = self.load_experiment(experiment_id)
        arm_ids = set(spec.arm_ids())
        records = [AttributionRecord.from_raw(item) for item in raw_records]
        accepted = 0
        duplicates = 0
        conflicts = 0
        for rec in records:
            if rec.experiment_id != spec.experiment_id:
                raise ColdRecallFault(
                    "ATTRIBUTION_EXPERIMENT_MISMATCH",
                    f"record {rec.record_id} targets {rec.experiment_id}, expected {spec.experiment_id}",
                )
            if rec.arm_id not in arm_ids:
                raise ColdRecallFault(
                    "ATTRIBUTION_UNKNOWN_ARM",
                    f"record {rec.record_id} names unknown arm {rec.arm_id}",
                )
            payload = _records_to_json((rec,))

            def _tx(conn: sqlite3.Connection, rec: AttributionRecord = rec, payload: str = payload) -> str:
                row = conn.execute(
                    "SELECT payload_json FROM experiment_attributions WHERE record_id = ?",
                    (rec.record_id,),
                ).fetchone()
                if row is not None:
                    return "same" if row["payload_json"] == payload else "conflict"
                conn.execute(
                    "INSERT INTO experiment_attributions "
                    "(record_id, experiment_id, arm_id, store_id, event_ts, attributed_ts, payload_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        rec.record_id,
                        rec.experiment_id,
                        rec.arm_id,
                        rec.store_id,
                        rec.event_ts,
                        rec.attributed_ts,
                        payload,
                    ),
                )
                return "inserted"

            outcome = self._store.run_wal_unit(_tx, write=True)
            if outcome == "inserted":
                accepted += 1
            elif outcome == "same":
                duplicates += 1
            else:
                conflicts += 1
                raise ColdRecallFault(
                    "ATTRIBUTION_RECORD_CONFLICT",
                    f"record {rec.record_id} already stored with a different payload",
                )
        return IngestionResult(
            accepted=accepted,
            duplicates=duplicates,
            conflicting_duplicates=conflicts,
            total_records=self.count_attribution(spec.experiment_id),
        )

    def count_attribution(self, experiment_id: str) -> int:
        eid = str(experiment_id).strip().upper()

        def _read(conn: sqlite3.Connection) -> int:
            return int(
                conn.execute(
                    "SELECT COUNT(*) AS n FROM experiment_attributions WHERE experiment_id = ?",
                    (eid,),
                ).fetchone()["n"]
            )

        return self._store.run_wal_unit(_read, write=False)

    def load_attribution(self, experiment_id: str) -> tuple[AttributionRecord, ...]:
        eid = str(experiment_id).strip().upper()

        def _read(conn: sqlite3.Connection) -> list[str]:
            return [
                r["payload_json"]
                for r in conn.execute(
                    "SELECT payload_json FROM experiment_attributions WHERE experiment_id = ? "
                    "ORDER BY record_id ASC",
                    (eid,),
                ).fetchall()
            ]

        payloads = self._store.run_wal_unit(_read, write=False)
        return tuple(rec for p in payloads for rec in _records_from_json(p))

    # -- executed store actions ------------------------------------------
    def record_store_actions(
        self, experiment_id: str, raw_actions: list[dict[str, Any]]
    ) -> tuple[StoreReplenishmentAction, ...]:
        """Persist already-executed store actions verbatim under their original criterion.

        The ledger is append-only: whichever conclusion revision later arrives, the action
        keeps the decided_revision/criterion_hash it was executed under and is never re-judged.
        """
        eid = str(experiment_id).strip().upper()
        out: list[StoreReplenishmentAction] = []
        for raw in raw_actions:
            action = StoreReplenishmentAction(
                action_id=str(raw["action_id"]).strip(),
                experiment_id=eid,
                store_id=str(raw["store_id"]).strip().upper(),
                arm_id=str(raw["arm_id"]).strip().upper(),
                action_type=str(raw.get("action_type", "REPLENISH")),
                decided_revision=int(raw.get("decided_revision", 0)),
                criterion_hash=str(raw.get("criterion_hash", "")),
                decided_winner=(
                    None if raw.get("decided_winner") is None else str(raw["decided_winner"]).strip().upper()
                ),
                executed_ts=int(raw["executed_ts"]),
            )

            def _tx(conn: sqlite3.Connection, action: StoreReplenishmentAction = action) -> None:
                row = conn.execute(
                    "SELECT * FROM replenishment_actions WHERE action_id = ?", (action.action_id,)
                ).fetchone()
                if row is not None:
                    existing = dict(row)
                    if (
                        existing["experiment_id"] != action.experiment_id
                        or existing["store_id"] != action.store_id
                        or existing["arm_id"] != action.arm_id
                        or int(existing["executed_ts"]) != action.executed_ts
                    ):
                        raise ColdRecallFault(
                            "STORE_ACTION_CONFLICT",
                            f"action {action.action_id} already recorded with a different ledger entry",
                        )
                    return
                conn.execute(
                    "INSERT INTO replenishment_actions "
                    "(action_id, experiment_id, store_id, arm_id, action_type, decided_revision, "
                    "criterion_hash, decided_winner, executed_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        action.action_id,
                        action.experiment_id,
                        action.store_id,
                        action.arm_id,
                        action.action_type,
                        action.decided_revision,
                        action.criterion_hash,
                        action.decided_winner,
                        action.executed_ts,
                    ),
                )

            self._store.run_wal_unit(_tx, write=True)
            out.append(action)
        return tuple(out)

    def load_store_actions(self, experiment_id: str) -> tuple[StoreReplenishmentAction, ...]:
        eid = str(experiment_id).strip().upper()

        def _read(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            rows = conn.execute(
                "SELECT * FROM replenishment_actions WHERE experiment_id = ? "
                "ORDER BY executed_ts ASC, action_id ASC",
                (eid,),
            ).fetchall()
            return [dict(r) for r in rows]

        rows = self._store.run_wal_unit(_read, write=False)
        return tuple(
            StoreReplenishmentAction(
                action_id=r["action_id"],
                experiment_id=r["experiment_id"],
                store_id=r["store_id"],
                arm_id=r["arm_id"],
                action_type=r["action_type"],
                decided_revision=int(r["decided_revision"]),
                criterion_hash=r["criterion_hash"],
                decided_winner=r["decided_winner"],
                executed_ts=int(r["executed_ts"]),
            )
            for r in rows
        )

    def criterion_hash_for(
        self, experiment_id: str, cutoff_ts: int, index_version_id: str
    ) -> str:
        spec = self.load_experiment(experiment_id)
        return digest_dict(
            {
                "experiment_id": spec.experiment_id,
                "cutoff_ts": int(cutoff_ts),
                "index_version_id": index_version_id,
                "policy_digest": policy_digest(self._policy, spec),
                "basis_digest": basis_digest(self.load_attribution(spec.experiment_id), cutoff_ts),
            }
        )

    # -- conclusion publication ------------------------------------------
    def publish_conclusion(
        self,
        experiment_id: str,
        cutoff_ts: int,
        issued_ts: int | None = None,
        sample_version: str | None = None,
        feature_version: str | None = None,
    ) -> ReplenishmentConclusion:
        spec = self.load_experiment(experiment_id)
        records = self.load_attribution(spec.experiment_id)
        binding = self._index.bind(sample_version=sample_version, feature_version=feature_version)
        cutoff = int(cutoff_ts)
        issued = int(issued_ts if issued_ts is not None else cutoff_ts)
        pol_digest = policy_digest(self._policy, spec)

        metrics, cutoff_winner = compute_arm_metrics(
            spec, records, cutoff_ts=cutoff, min_relative_uplift=self._policy.min_relative_uplift
        )
        # Win/loss crossing is judged against the activity's decision cutoff: the earliest
        # cutoff this experiment has ever published, not each newer revision's own boundary.
        active_cutoff = self._active_cutoff(spec.experiment_id)
        decision_cutoff = min(cutoff, active_cutoff) if active_cutoff is not None else cutoff
        _, decision_winner = compute_arm_metrics(
            spec, records, cutoff_ts=decision_cutoff, min_relative_uplift=self._policy.min_relative_uplift
        )
        _, full_winner = compute_arm_metrics(
            spec, records, cutoff_ts=None, min_relative_uplift=self._policy.min_relative_uplift
        )
        completeness, expected_clicks, received_clicks = evidence_completeness(spec, records, cutoff)
        version = adjudicate_conclusion_version(completeness, self._policy)
        observed_stores = tuple(sorted({r.store_id for r in records if r.store_id}))
        observed_arms = tuple(sorted({r.arm_id for r in records}))
        rollback_scope, rollback_arms, rollback_stores = adjudicate_rollback(
            cutoff_winner, spec, version, self._policy, observed_stores, observed_arms
        )
        shift = detect_late_attribution_shift(
            spec, records, decision_cutoff, decision_winner, full_winner
        )
        retained = self.load_store_actions(spec.experiment_id)
        basis = basis_digest(records, cutoff)
        conclusion_id, dedup_key = conclusion_identity(
            spec.experiment_id, cutoff, binding.version_id, pol_digest, basis, version, completeness
        )
        key = conclusion_key(spec.experiment_id)

        def build(revision: int, prior_winner: str | None, duplicate: bool) -> ReplenishmentConclusion:
            return ReplenishmentConclusion(
                conclusion_id=conclusion_id,
                conclusion_key=key,
                experiment_id=spec.experiment_id,
                revision=revision,
                conclusion_version=version,
                winner_arm_id=cutoff_winner,
                control_arm_id=spec.control_arm_id,
                cutoff_ts=cutoff,
                issued_ts=issued,
                evidence_completeness=completeness,
                expected_clicks=expected_clicks,
                received_clicks=received_clicks,
                basis_record_count=len([r for r in records if r.attributed_ts <= cutoff]),
                snapshot_reproducible=True,
                rollback_scope=rollback_scope,
                rollback_arm_ids=rollback_arms,
                rollback_store_ids=rollback_stores,
                arm_metrics=metrics,
                late_attribution_shift=shift,
                retained_executed_actions=tuple(retained),
                index_sample_version=binding.sample_version,
                index_feature_version=binding.feature_version,
                index_version_id=binding.version_id,
                index_fallback_active=binding.fallback_active,
                index_config_hash=binding.config_hash,
                policy_digest=pol_digest,
                prior_winner_arm_id=prior_winner,
                duplicate=duplicate,
            )

        def _tx(conn: sqlite3.Connection) -> tuple[ReplenishmentConclusion, bool]:
            existing = conn.execute(
                "SELECT conclusion_id FROM conclusion_dedup WHERE dedup_key = ?", (dedup_key,)
            ).fetchone()
            if existing is not None:
                row = conn.execute(
                    "SELECT payload_json FROM conclusions WHERE conclusion_key = ? AND conclusion_id = ?",
                    (key, existing["conclusion_id"]),
                ).fetchone()
                if row is not None:
                    return _conclusion_from_dict(json.loads(row["payload_json"]), duplicate=True), False

            head = conn.execute(
                "SELECT revision, cutoff_ts, issued_ts, payload_json FROM conclusions "
                "WHERE conclusion_key = ? ORDER BY revision DESC LIMIT 1",
                (key,),
            ).fetchone()
            prior_winner = None
            revision = 1
            if head is not None:
                head_cutoff = int(head["cutoff_ts"])
                head_issued = int(head["issued_ts"])
                if cutoff < head_cutoff or (cutoff == head_cutoff and issued < head_issued):
                    raise StaleConclusionRevisionError(
                        "STALE_CONCLUSION_REVISION",
                        f"conclusion for cutoff {cutoff} (issued {issued}) is older than "
                        f"revision {head['revision']} (cutoff {head_cutoff}, issued {head_issued})",
                    )
                revision = int(head["revision"]) + 1
                prior_winner = json.loads(head["payload_json"]).get("winner_arm_id")

            conclusion = build(revision, prior_winner, duplicate=False)
            conn.execute(
                "INSERT INTO conclusions "
                "(conclusion_key, revision, conclusion_id, experiment_id, cutoff_ts, index_version_id, "
                "payload_json, record_digest, issued_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    revision,
                    conclusion_id,
                    spec.experiment_id,
                    cutoff,
                    binding.version_id,
                    json.dumps(conclusion.as_dict(), sort_keys=True, ensure_ascii=False),
                    basis,
                    issued,
                ),
            )
            conn.execute(
                "INSERT INTO conclusion_dedup (dedup_key, conclusion_key, conclusion_id, created_ts) "
                "VALUES (?, ?, ?, ?)",
                (dedup_key, key, conclusion_id, issued),
            )
            conn.execute(
                "INSERT INTO replay_tasks (dedup_key, experiment_id, status, attempts, last_ts) "
                "VALUES (?, ?, 'DONE', 1, ?) "
                "ON CONFLICT(dedup_key) DO UPDATE SET attempts=replay_tasks.attempts+1, last_ts=excluded.last_ts",
                (dedup_key, spec.experiment_id, issued),
            )
            return conclusion, True

        conclusion, created = self._store.run_wal_unit(_tx, write=True)
        if created and self._snapshot_dir:
            save_json_atomic(f"{self._snapshot_dir}/{conclusion_id}.json", conclusion.as_dict())
        return conclusion

    # -- reads -----------------------------------------------------------
    def _active_cutoff(self, experiment_id: str) -> int | None:
        key = conclusion_key(str(experiment_id).strip().upper())

        def _read(conn: sqlite3.Connection) -> int | None:
            row = conn.execute(
                "SELECT MIN(cutoff_ts) AS c FROM conclusions WHERE conclusion_key = ?", (key,)
            ).fetchone()
            return int(row["c"]) if row is not None and row["c"] is not None else None

        return self._store.run_wal_unit(_read, write=False)

    def latest_conclusion(self, experiment_id: str) -> ReplenishmentConclusion | None:
        key = conclusion_key(str(experiment_id).strip().upper())

        def _read(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT payload_json FROM conclusions WHERE conclusion_key = ? "
                "ORDER BY revision DESC LIMIT 1",
                (key,),
            ).fetchone()
            return dict(row) if row is not None else None

        row = self._store.run_wal_unit(_read, write=False)
        if row is None:
            return None
        return _conclusion_from_dict(json.loads(row["payload_json"]), duplicate=False)

    def list_conclusions(self, experiment_id: str) -> list[ReplenishmentConclusion]:
        key = conclusion_key(str(experiment_id).strip().upper())

        def _read(conn: sqlite3.Connection) -> list[str]:
            return [
                r["payload_json"]
                for r in conn.execute(
                    "SELECT payload_json FROM conclusions WHERE conclusion_key = ? ORDER BY revision ASC",
                    (key,),
                ).fetchall()
            ]

        payloads = self._store.run_wal_unit(_read, write=False)
        return [_conclusion_from_dict(json.loads(p), duplicate=False) for p in payloads]

    def conclusion_by_dedup(self, dedup_key: str) -> ReplenishmentConclusion | None:
        def _read(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT payload_json FROM conclusions WHERE conclusion_id = "
                "(SELECT conclusion_id FROM conclusion_dedup WHERE dedup_key = ?)",
                (dedup_key,),
            ).fetchone()
            return dict(row) if row is not None else None

        row = self._store.run_wal_unit(_read, write=False)
        if row is None:
            return None
        return _conclusion_from_dict(json.loads(row["payload_json"]), duplicate=True)

    def reconcile_rerun(
        self,
        experiment_id: str,
        cutoff_ts: int,
        sample_version: str | None = None,
        feature_version: str | None = None,
    ) -> ReplenishmentConclusion:
        """Idempotent rerun keyed on the cutoff snapshot only: never recounts late records."""
        spec = self.load_experiment(experiment_id)
        binding = self._index.bind(sample_version=sample_version, feature_version=feature_version)
        cutoff = int(cutoff_ts)
        only_cutoff = [r for r in self.load_attribution(spec.experiment_id) if r.attributed_ts <= cutoff]
        _, cutoff_winner = compute_arm_metrics(
            spec, only_cutoff, cutoff_ts=cutoff, min_relative_uplift=self._policy.min_relative_uplift
        )
        pol_digest = policy_digest(self._policy, spec)
        basis = basis_digest(only_cutoff, cutoff)
        completeness, _, _ = evidence_completeness(spec, only_cutoff, cutoff)
        version = adjudicate_conclusion_version(completeness, self._policy)
        _, dedup_key = conclusion_identity(
            spec.experiment_id, cutoff, binding.version_id, pol_digest, basis, version, completeness
        )
        existing = self.conclusion_by_dedup(dedup_key)
        if existing is not None:
            return existing
        return self.publish_conclusion(
            spec.experiment_id,
            cutoff_ts=cutoff,
            issued_ts=cutoff,
            sample_version=binding.sample_version,
            feature_version=binding.feature_version,
        )


def _conclusion_from_dict(payload: dict[str, Any], duplicate: bool) -> ReplenishmentConclusion:
    return ReplenishmentConclusion(
        conclusion_id=payload["conclusion_id"],
        conclusion_key=payload["conclusion_key"],
        experiment_id=payload["experiment_id"],
        revision=int(payload["revision"]),
        conclusion_version=payload["conclusion_version"],
        winner_arm_id=payload["winner_arm_id"],
        control_arm_id=payload["control_arm_id"],
        cutoff_ts=int(payload["cutoff_ts"]),
        issued_ts=int(payload["issued_ts"]),
        evidence_completeness=float(payload["evidence_completeness"]),
        expected_clicks=float(payload["expected_clicks"]),
        received_clicks=float(payload["received_clicks"]),
        basis_record_count=int(payload["basis_record_count"]),
        snapshot_reproducible=bool(payload["snapshot_reproducible"]),
        rollback_scope=payload["rollback_scope"],
        rollback_arm_ids=tuple(payload["rollback_arm_ids"]),
        rollback_store_ids=tuple(payload["rollback_store_ids"]),
        arm_metrics=tuple(ArmMetrics(**m) for m in payload["arm_metrics"]),
        late_attribution_shift=LateAttributionShift(**payload["late_attribution_shift"]),
        retained_executed_actions=tuple(
            StoreReplenishmentAction(**a) for a in payload["retained_executed_actions"]
        ),
        index_sample_version=payload["index"]["sample_version"],
        index_feature_version=payload["index"]["feature_version"],
        index_version_id=payload["index"]["version_id"],
        index_fallback_active=bool(payload["index"]["fallback_active"]),
        index_config_hash=payload["index"]["config_hash"],
        policy_digest=payload["policy_digest"],
        prior_winner_arm_id=payload["prior_winner_arm_id"],
        duplicate=duplicate,
    )
