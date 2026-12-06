"""SQLite WAL cold-chain store, atomic JSON writer, and threshold loader."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Callable, TypeVar

R = TypeVar("R")


class ColdRecallFault(Exception):
    """Base error for icecream chain recall and dry-ice veto engine."""

    def __init__(self, fault_id: str, message: str) -> None:
        super().__init__(message)
        self.fault_id = fault_id
        self.message = message


class BanRevisionStaleError(ColdRecallFault):
    """Raised when optimistic ban_version check fails during melt veto update."""


class EmptyColdPoolError(ColdRecallFault):
    """Raised when an operation strictly requires non-empty deliverable SKUs."""


class AliasResolutionError(ColdRecallFault):
    """Raised when SKU alias union-find detects malformed equivalence definitions."""


class IndexSwitchRejectedError(ColdRecallFault):
    """Raised when a candidate index version fails validation and cannot be activated."""


class IndexVersionConflictError(ColdRecallFault):
    """Raised when a version label is reused for different sample/feature content."""


class StaleIndexLockError(ColdRecallFault):
    """Raised when an index pointer CAS compares against an outdated lock sequence."""


class StaleConclusionRevisionError(ColdRecallFault):
    """Raised when a delayed replay task tries to publish over a newer conclusion revision."""


class ReplayTaskInFlightError(ColdRecallFault):
    """Raised when a concurrent duplicate experiment replay finds the task still running."""


@dataclasses.dataclass(frozen=True)
class ColdChainThresholds:
    policy_tag: str
    melt_temp_ceiling_c: float
    min_dryice_kg: float
    rrf_k: int
    channel_weights: dict[str, float]
    ips_min_propensity: float
    welford_eps: float
    softmax_tau: float
    veto_precedence: tuple[str, ...]


def load_cold_thresholds(path: str | Path | None = None) -> ColdChainThresholds:
    cfg_path = path or os.environ.get("COLD_THRESHOLDS_FILE")
    if cfg_path is None:
        cfg_path = Path(__file__).resolve().parents[3] / "configs" / "cold_chain_thresholds.json"
    obj = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    return ColdChainThresholds(
        policy_tag=str(obj["policy_tag"]),
        melt_temp_ceiling_c=float(obj["melt_temp_ceiling_c"]),
        min_dryice_kg=float(obj["min_dryice_kg"]),
        rrf_k=int(obj["rrf_k"]),
        channel_weights={str(k): float(v) for k, v in obj["channel_weights"].items()},
        ips_min_propensity=float(obj["ips_min_propensity"]),
        welford_eps=float(obj["welford_eps"]),
        softmax_tau=float(obj["softmax_tau"]),
        veto_precedence=tuple(str(x) for x in obj["veto_precedence"]),
    )


def digest_dict(data: Any) -> str:
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def save_json_atomic(path: str | Path, content: Any) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(content, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_file = tempfile.mkstemp(prefix=".cold_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(rendered)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, target)
    except Exception:
        if os.path.exists(tmp_file):
            os.unlink(tmp_file)
        raise
    return str(target)


class ColdChainCatalogStore:
    """SQLite WAL state store for dry-ice melt bans, ban revisions, and intercept receipts."""

    def __init__(self, db_file: str | Path) -> None:
        self.db_file = Path(db_file)
        self.db_file.parent.mkdir(parents=True, exist_ok=True)
        self._create_tables()

    def _dial(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_file), isolation_level=None, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def run_wal_unit(self, work: Callable[[sqlite3.Connection], R], write: bool = True) -> R:
        conn = self._dial()
        try:
            conn.execute("BEGIN IMMEDIATE;" if write else "BEGIN;")
            val = work(conn)
            conn.execute("COMMIT;")
            return val
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def _create_tables(self) -> None:
        conn = self._dial()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ban_revisions (
                    ban_version INTEGER PRIMARY KEY AUTOINCREMENT,
                    revision_label TEXT NOT NULL UNIQUE,
                    config_hash TEXT NOT NULL,
                    banned_skus_json TEXT NOT NULL,
                    reason_map_json TEXT NOT NULL,
                    published_ts INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ban_pointer (
                    scope TEXT PRIMARY KEY,
                    active_ban_version INTEGER NOT NULL,
                    revision_label TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    lock_seq INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sku_cold_status (
                    sku_id TEXT NOT NULL,
                    depot_id TEXT NOT NULL,
                    chamber_temp_c REAL NOT NULL,
                    dryice_kg REAL NOT NULL,
                    primary_veto_code TEXT NOT NULL,
                    all_veto_codes_json TEXT NOT NULL,
                    observed_ts INTEGER NOT NULL,
                    ban_version INTEGER NOT NULL,
                    PRIMARY KEY (sku_id, depot_id)
                );
                CREATE TABLE IF NOT EXISTS intercept_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    query_id TEXT NOT NULL,
                    ban_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    deliverable_skus_json TEXT NOT NULL,
                    intercepted_skus_json TEXT NOT NULL,
                    created_ts INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS index_versions (
                    sample_version TEXT NOT NULL,
                    feature_version TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    samples_json TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    created_ts INTEGER NOT NULL,
                    PRIMARY KEY (sample_version, feature_version)
                );
                CREATE TABLE IF NOT EXISTS index_pipeline (
                    scope TEXT PRIMARY KEY,
                    sample_version TEXT NOT NULL,
                    feature_version TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    lock_seq INTEGER NOT NULL,
                    switch_ts INTEGER NOT NULL,
                    switch_status TEXT NOT NULL
                );
                """
            )
        finally:
            conn.close()

    def current_ban_pointer(self, scope: str = "cold_chain") -> dict[str, Any] | None:
        def _read(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT scope, active_ban_version, revision_label, config_hash, lock_seq "
                "FROM ban_pointer WHERE scope = ?",
                (scope,),
            ).fetchone()
            return dict(row) if row is not None else None

        return self.run_wal_unit(_read, write=False)

    def list_ban_revisions(self) -> list[dict[str, Any]]:
        def _read(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            rows = conn.execute(
                "SELECT ban_version, revision_label, config_hash, banned_skus_json, reason_map_json, published_ts "
                "FROM ban_revisions ORDER BY ban_version ASC"
            ).fetchall()
            return [dict(r) for r in rows]

        return self.run_wal_unit(_read, write=False)

    def fetch_cold_statuses(self, depot_id: str | None = None) -> list[dict[str, Any]]:
        def _read(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            if depot_id is None:
                rows = conn.execute("SELECT * FROM sku_cold_status ORDER BY sku_id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sku_cold_status WHERE depot_id = ? ORDER BY sku_id ASC",
                    (depot_id,),
                ).fetchall()
            return [dict(r) for r in rows]

        return self.run_wal_unit(_read, write=False)

    def insert_receipt(
        self,
        receipt_id: str,
        query_id: str,
        ban_version: int,
        config_hash: str,
        deliverable_skus: list[str],
        intercepted_skus: list[dict[str, str]],
        created_ts: int,
    ) -> None:
        self.run_wal_unit(
            lambda conn: conn.execute(
                "INSERT OR REPLACE INTO intercept_receipts "
                "(receipt_id, query_id, ban_version, config_hash, deliverable_skus_json, intercepted_skus_json, created_ts) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    receipt_id,
                    query_id,
                    ban_version,
                    config_hash,
                    json.dumps(deliverable_skus, ensure_ascii=False),
                    json.dumps(intercepted_skus, ensure_ascii=False),
                    created_ts,
                ),
            ),
            write=True,
        )

    def list_receipts(self) -> list[dict[str, Any]]:
        return self.run_wal_unit(
            lambda conn: [
                dict(r)
                for r in conn.execute("SELECT * FROM intercept_receipts ORDER BY created_ts ASC, receipt_id ASC").fetchall()
            ],
            write=False,
        )
