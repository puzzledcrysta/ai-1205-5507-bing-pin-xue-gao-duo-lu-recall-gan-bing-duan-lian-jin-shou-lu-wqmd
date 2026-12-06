"""Versioned recall index registry with atomic pointer switch and old-version fallback.

Sample and feature payloads for every (sample_version, feature_version) pair are stored
together and read together, so queries and experiment replays can never observe a torn
mix of one sample version with a different feature version.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

from icecream_chain_recall.core import (
    ColdChainCatalogStore,
    ColdRecallFault,
    digest_dict,
    save_json_atomic,
)
from icecream_chain_recall.experiment_replay.contracts import (
    IndexBinding,
    IndexSwitchResult,
    IndexVersionRecord,
)

SCOPE = "experiment_replay"


def _canonical_field_map(raw: Any, field_name: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return {str(k): v for k, v in raw.items()}
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field_name} payload must be a list or object")
    out: dict[str, Any] = {}
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{field_name} entries must be objects")
        key = item.get("sku_id", item.get("id", item.get("sample_id", f"__{field_name}_{idx}")))
        out[str(key)] = item
    return out


def _require_index_payload(raw: Any, field_name: str) -> dict[str, Any]:
    if raw is None:
        raise ValueError(f"{field_name} payload is required")
    if not isinstance(raw, (list, tuple, dict)):
        raise ValueError(f"{field_name} payload must be a list or object")
    return _canonical_field_map(raw, field_name)


class VersionedIndexRegistry:
    """Stores immutable sample/feature versions and CAS-switches the active binding."""

    def __init__(self, store: ColdChainCatalogStore, snapshot_dir: str | None = None) -> None:
        self._store = store
        self._snapshot_dir = snapshot_dir

    @staticmethod
    def compute_version_id(
        sample_version: str,
        feature_version: str,
        samples: dict[str, Any],
        features: dict[str, Any],
    ) -> tuple[str, str]:
        config_hash = digest_dict(
            {
                "sample_version": sample_version,
                "feature_version": feature_version,
                "samples": samples,
                "features": features,
            }
        )
        version_id = "IDX-" + hashlib.sha256(
            f"{sample_version}|{feature_version}|{config_hash}".encode("utf-8")
        ).hexdigest()[:16]
        return version_id, config_hash

    def publish_version(
        self,
        sample_version: str,
        feature_version: str,
        samples: Any,
        features: Any,
        created_ts: int,
    ) -> IndexVersionRecord:
        sample_v = str(sample_version).strip()
        feature_v = str(feature_version).strip()
        if not sample_v or not feature_v:
            raise ValueError("sample_version and feature_version are required")
        sample_map = _require_index_payload(samples, "samples")
        feature_map = _require_index_payload(features, "features")
        version_id, config_hash = self.compute_version_id(sample_v, feature_v, sample_map, feature_map)

        def _tx(conn: sqlite3.Connection) -> int:
            row = conn.execute(
                "SELECT config_hash FROM index_versions "
                "WHERE sample_version = ? AND feature_version = ?",
                (sample_v, feature_v),
            ).fetchone()
            if row is not None:
                if row["config_hash"] != config_hash:
                    raise ColdRecallFault(
                        "INDEX_VERSION_CONFLICT",
                        f"version pair ({sample_v}, {feature_v}) already registered with different content",
                    )
                return 0
            conn.execute(
                "INSERT INTO index_versions "
                "(sample_version, feature_version, version_id, status, samples_json, features_json, config_hash, created_ts) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sample_v,
                    feature_v,
                    version_id,
                    "READY",
                    json.dumps(sample_map, sort_keys=True, ensure_ascii=False),
                    json.dumps(feature_map, sort_keys=True, ensure_ascii=False),
                    config_hash,
                    int(created_ts),
                ),
            )
            return 1

        inserted = self._store.run_wal_unit(_tx, write=True)
        record = IndexVersionRecord(
            sample_version=sample_v,
            feature_version=feature_v,
            version_id=version_id,
            status="READY",
            sample_count=len(sample_map),
            feature_count=len(feature_map),
            config_hash=config_hash,
            created_ts=int(created_ts),
            duplicate=inserted == 0,
        )
        if self._snapshot_dir:
            save_json_atomic(
                f"{self._snapshot_dir}/{version_id}.json",
                {"version": record.to_dict(), "samples": sample_map, "features": feature_map},
            )
        return record

    def _active_row(self, conn: sqlite3.Connection) -> dict[str, Any] | None:
        row = conn.execute("SELECT * FROM index_pipeline WHERE scope = ?", (SCOPE,)).fetchone()
        return dict(row) if row is not None else None

    def _version_row(
        self, conn: sqlite3.Connection, sample_v: str, feature_v: str
    ) -> dict[str, Any] | None:
        row = conn.execute(
            "SELECT * FROM index_versions WHERE sample_version = ? AND feature_version = ?",
            (sample_v, feature_v),
        ).fetchone()
        return dict(row) if row is not None else None

    def switch_version(
        self,
        sample_version: str,
        feature_version: str,
        switch_ts: int,
        expected_lock_seq: int | None = None,
    ) -> IndexSwitchResult:
        sample_v = str(sample_version).strip()
        feature_v = str(feature_version).strip()

        def _fallback(
            active: dict[str, Any] | None,
            error_code: str,
            version_id: str,
            cur_lock: int,
        ) -> IndexSwitchResult:
            # Rejected switch never touches the pointer: the old active version stays in force.
            return IndexSwitchResult(
                requested_sample_version=sample_v,
                requested_feature_version=feature_v,
                version_id=version_id,
                activated=False,
                status="FALLBACK_OLD_VERSION",
                error_code=error_code,
                active_version_id=active["version_id"] if active else None,
                active_sample_version=active["sample_version"] if active else None,
                active_feature_version=active["feature_version"] if active else None,
                lock_seq=cur_lock,
                switch_ts=int(switch_ts),
            )

        def _tx(conn: sqlite3.Connection) -> IndexSwitchResult:
            active = self._active_row(conn)
            cur_lock = int(active["lock_seq"]) if active is not None else 0
            target = self._version_row(conn, sample_v, feature_v)
            if expected_lock_seq is not None and expected_lock_seq != cur_lock:
                return _fallback(active, "STALE_INDEX_LOCK", "", cur_lock)
            if target is None:
                return _fallback(active, "INDEX_VERSION_NOT_FOUND", "", cur_lock)
            if target["status"] != "READY":
                return _fallback(active, "INDEX_VERSION_NOT_READY", str(target["version_id"]), cur_lock)
            try:
                samples = json.loads(target["samples_json"])
                features = json.loads(target["features_json"])
            except json.JSONDecodeError:
                return _fallback(active, "INDEX_VERSION_CORRUPT", str(target["version_id"]), cur_lock)
            if not samples:
                return _fallback(active, "INDEX_VERSION_EMPTY", str(target["version_id"]), cur_lock)
            if not features:
                return _fallback(active, "INDEX_VERSION_EMPTY", str(target["version_id"]), cur_lock)

            next_lock = cur_lock + 1
            conn.execute(
                "INSERT INTO index_pipeline "
                "(scope, sample_version, feature_version, version_id, config_hash, lock_seq, switch_ts, switch_status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(scope) DO UPDATE SET "
                "sample_version=excluded.sample_version, feature_version=excluded.feature_version, "
                "version_id=excluded.version_id, config_hash=excluded.config_hash, "
                "lock_seq=excluded.lock_seq, switch_ts=excluded.switch_ts, switch_status=excluded.switch_status",
                (
                    SCOPE,
                    sample_v,
                    feature_v,
                    str(target["version_id"]),
                    str(target["config_hash"]),
                    next_lock,
                    int(switch_ts),
                    "ACTIVE",
                ),
            )
            return IndexSwitchResult(
                requested_sample_version=sample_v,
                requested_feature_version=feature_v,
                version_id=str(target["version_id"]),
                activated=True,
                status="ACTIVE",
                error_code=None,
                active_version_id=str(target["version_id"]),
                active_sample_version=sample_v,
                active_feature_version=feature_v,
                lock_seq=next_lock,
                switch_ts=int(switch_ts),
            )

        return self._store.run_wal_unit(_tx, write=True)

    def active_pointer(self) -> dict[str, Any] | None:
        return self._store.run_wal_unit(self._active_row, write=False)

    def bind(
        self,
        sample_version: str | None = None,
        feature_version: str | None = None,
    ) -> IndexBinding:
        """Return one aligned sample+feature binding, falling back to the active version."""
        want_sample = (sample_version or "").strip() or None
        want_feature = (feature_version or "").strip() or None

        def _read(conn: sqlite3.Connection) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            active = self._active_row(conn)
            if want_sample and want_feature:
                requested = self._version_row(conn, want_sample, want_feature)
                return requested, active
            if active is None:
                return None, None
            active_version = conn.execute(
                "SELECT * FROM index_versions WHERE version_id = ?", (active["version_id"],)
            ).fetchone()
            return (dict(active_version) if active_version is not None else None), active

        chosen, active_row = self._store.run_wal_unit(_read, write=False)
        if chosen is not None:
            return IndexBinding(
                sample_version=str(chosen["sample_version"]),
                feature_version=str(chosen["feature_version"]),
                version_id=str(chosen["version_id"]),
                samples=json.loads(chosen["samples_json"]),
                features=json.loads(chosen["features_json"]),
                config_hash=str(chosen["config_hash"]),
                fallback_active=False,
                requested_sample_version=want_sample,
                requested_feature_version=want_feature,
            )
        if active_row is None:
            raise ColdRecallFault(
                "NO_ACTIVE_INDEX_VERSION",
                "no index version requested or active; publish and switch a version first",
            )
        active_version = self._store.run_wal_unit(
            lambda conn: self._version_row(
                conn, str(active_row["sample_version"]), str(active_row["feature_version"])
            ),
            write=False,
        )
        if active_version is None:
            raise ColdRecallFault("NO_ACTIVE_INDEX_VERSION", "active index pointer has no version row")
        return IndexBinding(
            sample_version=str(active_version["sample_version"]),
            feature_version=str(active_version["feature_version"]),
            version_id=str(active_version["version_id"]),
            samples=json.loads(active_version["samples_json"]),
            features=json.loads(active_version["features_json"]),
            config_hash=str(active_version["config_hash"]),
            fallback_active=True,
            requested_sample_version=want_sample,
            requested_feature_version=want_feature,
        )

    def fetch_samples(self, sample_version: str, feature_version: str) -> dict[str, Any]:
        """Return only the sample payload for an aligned version pair, refusing to fall back."""
        return self._fetch_pair(sample_version, feature_version)[0]

    def fetch_features(self, sample_version: str, feature_version: str) -> dict[str, Any]:
        """Return only the feature payload for the same aligned version pair."""
        return self._fetch_pair(sample_version, feature_version)[1]

    def _fetch_pair(
        self, sample_version: str, feature_version: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        sample_v = str(sample_version).strip()
        feature_v = str(feature_version).strip()

        def _read(conn: sqlite3.Connection) -> dict[str, Any] | None:
            return self._version_row(conn, sample_v, feature_v)

        row = self._store.run_wal_unit(_read, write=False)
        if row is None:
            raise ColdRecallFault(
                "INDEX_VERSION_NOT_FOUND",
                f"requested pair ({sample_v}, {feature_v}) is not registered",
            )
        return json.loads(row["samples_json"]), json.loads(row["features_json"])
