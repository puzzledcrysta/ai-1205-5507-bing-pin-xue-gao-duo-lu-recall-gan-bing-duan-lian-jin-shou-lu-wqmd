"""Standard-library ThreadingHTTPServer JSON API for icecream_chain_recall."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qsl

from icecream_chain_recall import IceCreamColdRecallPipeline
from icecream_chain_recall.core import ColdRecallFault


@dataclasses.dataclass(frozen=True)
class RouteSpec:
    method: str
    path: str
    description: str


ROUTES_SPEC: tuple[RouteSpec, ...] = (
    RouteSpec("GET", "/healthz", "Health status and active dry-ice ban pointer"),
    RouteSpec("GET", "/routes", "List registered API endpoints"),
    RouteSpec("POST", "/ice/recall/query", "Execute 3-channel recall, fusion, veto, and IPS debiasing"),
    RouteSpec("POST", "/ice/coldchain/ban", "Evaluate cold telemetry and publish optimistic-locked ban revision"),
    RouteSpec("POST", "/ice/coldchain/release", "Publish cleared cold-chain revision restoring SKUs"),
    RouteSpec("POST", "/ice/catalog/canonicalize", "Canonicalize packaging aliases and reload SKU catalog"),
    RouteSpec("POST", "/ice/metrics/evaluate", "Evaluate batch post-veto recall metrics"),
    RouteSpec("GET", "/ice/receipts/list", "List persisted intercept receipts and ban revisions"),
    RouteSpec(
        "POST",
        "/ice/replay/index/publish",
        "Publish an immutable sample+feature recall index version",
    ),
    RouteSpec(
        "POST",
        "/ice/replay/index/switch",
        "Atomically switch the active recall index binding (falls back to old version on failure)",
    ),
    RouteSpec(
        "GET",
        "/ice/replay/index/active",
        "Show the active sample+feature index binding and aligned dataset rows",
    ),
    RouteSpec(
        "POST",
        "/ice/replay/experiment/register",
        "Register an immutable A/B experiment spec",
    ),
    RouteSpec(
        "POST",
        "/ice/replay/attribution/ingest",
        "Ingest idempotent attribution records (duplicates counted once, late records kept)",
    ),
    RouteSpec(
        "POST",
        "/ice/replay/actions/record",
        "Record already-executed store replenishment actions under their original criterion",
    ),
    RouteSpec(
        "POST",
        "/ice/replay/conclusion/publish",
        "Publish the cutoff-snapshot replenishment conclusion with evidence-adjudicated version",
    ),
    RouteSpec(
        "GET",
        "/ice/replay/conclusion/latest",
        "Read the latest replenishment conclusion revision for an experiment",
    ),
    RouteSpec(
        "GET",
        "/ice/replay/conclusions/list",
        "List every published conclusion revision for an experiment",
    ),
)


class ColdHttpApp:
    """Request handler builder backed by IceCreamColdRecallPipeline."""

    def __init__(self, pipeline: IceCreamColdRecallPipeline) -> None:
        self.pipeline = pipeline
        self._ensure_default_catalog()

    def _ensure_default_catalog(self) -> None:
        if not self.pipeline.catalog_map:
            cat = self.pipeline.load_sample("frozen_sku_catalog.json")
            self.pipeline.load_catalog(cat["skus"], alias_groups=cat["alias_groups"])

    def build_handler(self) -> type[BaseHTTPRequestHandler]:
        app = self

        class ColdChainHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _reply(self, code: int, body: dict[str, Any]) -> None:
                encoded = json.dumps(body, ensure_ascii=False, indent=2).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def _json_body(self) -> dict[str, Any]:
                n = int(self.headers.get("Content-Length", "0"))
                if n <= 0:
                    return {}
                raw = self.rfile.read(n)
                return json.loads(raw.decode("utf-8")) if raw else {}

            def _query_params(self) -> dict[str, str]:
                if "?" not in self.path:
                    return {}
                return dict(parse_qsl(self.path.split("?", 1)[1], keep_blank_values=True))

            def _resolve(self, method: str) -> None:
                route_path = self.path.split("?", 1)[0]
                routes: dict[tuple[str, str], Callable[[], tuple[int, dict[str, Any]]]] = {
                    ("GET", "/healthz"): self._healthz,
                    ("GET", "/routes"): self._routes,
                    ("POST", "/ice/recall/query"): self._recall_query,
                    ("POST", "/ice/coldchain/ban"): self._coldchain_ban,
                    ("POST", "/ice/coldchain/release"): self._coldchain_release,
                    ("POST", "/ice/catalog/canonicalize"): self._canonicalize,
                    ("POST", "/ice/metrics/evaluate"): self._evaluate_metrics,
                    ("GET", "/ice/receipts/list"): self._list_receipts,
                    ("POST", "/ice/replay/index/publish"): self._replay_index_publish,
                    ("POST", "/ice/replay/index/switch"): self._replay_index_switch,
                    ("GET", "/ice/replay/index/active"): self._replay_index_active,
                    ("POST", "/ice/replay/experiment/register"): self._replay_register,
                    ("POST", "/ice/replay/attribution/ingest"): self._replay_ingest,
                    ("POST", "/ice/replay/actions/record"): self._replay_actions,
                    ("POST", "/ice/replay/conclusion/publish"): self._replay_publish,
                    ("GET", "/ice/replay/conclusion/latest"): self._replay_latest,
                    ("GET", "/ice/replay/conclusions/list"): self._replay_list,
                }
                fn = routes.get((method, route_path))
                if fn is None:
                    self._reply(HTTPStatus.NOT_FOUND, {"fault": "ROUTE_NOT_FOUND", "path": route_path})
                    return
                try:
                    status, data = fn()
                    self._reply(status, data)
                except ColdRecallFault as exc:
                    conflict_codes = ("LOCK", "DUPLICATE", "STALE", "IN_FLIGHT", "CONFLICT")
                    st = (
                        HTTPStatus.CONFLICT
                        if any(code in exc.fault_id for code in conflict_codes)
                        else HTTPStatus.BAD_REQUEST
                    )
                    self._reply(st, {"fault": exc.fault_id, "message": exc.message})
                except (KeyError, ValueError, json.JSONDecodeError) as exc:
                    self._reply(HTTPStatus.BAD_REQUEST, {"fault": "INVALID_PAYLOAD", "message": str(exc)})

            def do_GET(self) -> None:  # noqa: N802
                self._resolve("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._resolve("POST")

            def _healthz(self) -> tuple[int, dict[str, Any]]:
                return HTTPStatus.OK, {
                    "status": "healthy",
                    "service": "icecream_chain_recall",
                    "ban_pointer": app.pipeline.melt_guard.current_pointer(),
                }

            def _routes(self) -> tuple[int, dict[str, Any]]:
                return HTTPStatus.OK, {
                    "routes": [dataclasses.asdict(r) for r in ROUTES_SPEC],
                }

            def _recall_query(self) -> tuple[int, dict[str, Any]]:
                body = self._json_body()
                fused, deb, rec = app.pipeline.execute_recall(
                    query_doc=body,
                    issued_ts=int(body.get("issued_ts", 1767000200)),
                    top_k=int(body.get("top_k", 10)),
                    use_cache=bool(body.get("use_cache", True)),
                )
                return HTTPStatus.OK, {
                    "ban_version": deb.ban_version,
                    "config_hash": deb.config_hash,
                    "pool_status": deb.pool_status,
                    "cache_hit": deb.cache_hit,
                    "fused_count": len(fused.candidates),
                    "deliverable": [c.as_dict() for c in deb.deliverable],
                    "intercepted_skus": list(deb.intercepted_skus),
                    "receipt": rec.as_dict(),
                }

            def _coldchain_ban(self) -> tuple[int, dict[str, Any]]:
                body = self._json_body()
                snap = app.pipeline.publish_melt_telemetry(
                    revision_label=str(body["revision_label"]),
                    raw_signals=body["signals"],
                    published_ts=int(body.get("published_ts", 1767000500)),
                    expected_lock_seq=body.get("expected_lock_seq"),
                )
                return HTTPStatus.OK, {
                    "ban_version": snap.ban_version,
                    "revision_label": snap.revision_label,
                    "config_hash": snap.config_hash,
                    "lock_seq": snap.lock_seq,
                    "banned_skus": sorted(snap.banned_skus),
                }

            def _coldchain_release(self) -> tuple[int, dict[str, Any]]:
                body = self._json_body()
                clear_signals = [
                    {
                        "sku_id": sid,
                        "depot_id": str(body.get("depot_id", "DEPOT-SH-01")),
                        "chamber_temp_c": -22.0,
                        "dryice_kg": 3.0,
                        "freezer_online": True,
                        "pack_intact": True,
                        "observed_ts": int(body.get("published_ts", 1767000900)),
                    }
                    for sid in body.get("sku_ids", ())
                ]
                snap = app.pipeline.publish_melt_telemetry(
                    revision_label=str(body["revision_label"]),
                    raw_signals=clear_signals,
                    published_ts=int(body.get("published_ts", 1767000900)),
                    expected_lock_seq=body.get("expected_lock_seq"),
                )
                return HTTPStatus.OK, {
                    "ban_version": snap.ban_version,
                    "config_hash": snap.config_hash,
                    "lock_seq": snap.lock_seq,
                    "banned_skus": sorted(snap.banned_skus),
                }

            def _canonicalize(self) -> tuple[int, dict[str, Any]]:
                body = self._json_body()
                if "skus" in body:
                    app.pipeline.load_catalog(body["skus"], alias_groups=body.get("alias_groups"))
                elif "alias_groups" in body:
                    app.pipeline.bm25_channel.register_alias_groups(body["alias_groups"])
                terms = [str(t) for t in body.get("terms", ())]
                return HTTPStatus.OK, {
                    "canonical_map": {t: app.pipeline.bm25_channel.canonicalize_alias(t) for t in terms},
                    "catalog_size": len(app.pipeline.catalog_map),
                }

            def _evaluate_metrics(self) -> tuple[int, dict[str, Any]]:
                body = self._json_body()
                pools, report = app.pipeline.evaluate_recall_batch(
                    query_docs=body["queries"],
                    issued_ts=int(body.get("issued_ts", 1767000300)),
                    k=int(body.get("k", 5)),
                )
                return HTTPStatus.OK, {
                    "eval": dataclasses.asdict(report),
                    "pool_statuses": [p.pool_status for p in pools],
                }

            def _list_receipts(self) -> tuple[int, dict[str, Any]]:
                return HTTPStatus.OK, {
                    "receipts": app.pipeline.receipt_svc.list_recorded_receipts(),
                    "revisions": app.pipeline.melt_guard.list_revisions(),
                }

            def _replay_index_publish(self) -> tuple[int, dict[str, Any]]:
                body = self._json_body()
                record = app.pipeline.publish_recall_index(
                    sample_version=str(body["sample_version"]),
                    feature_version=str(body["feature_version"]),
                    samples=body["samples"],
                    features=body["features"],
                    created_ts=int(body.get("created_ts", 0)),
                )
                return HTTPStatus.OK, {"version": record}

            def _replay_index_switch(self) -> tuple[int, dict[str, Any]]:
                body = self._json_body()
                res = app.pipeline.switch_recall_index(
                    sample_version=str(body["sample_version"]),
                    feature_version=str(body["feature_version"]),
                    switch_ts=int(body.get("switch_ts", 0)),
                    expected_lock_seq=body.get("expected_lock_seq"),
                )
                return HTTPStatus.OK, {"switch": res}

            def _replay_index_active(self) -> tuple[int, dict[str, Any]]:
                binding = app.pipeline.bind_recall_index(
                    sample_version=self._query_params().get("sample_version"),
                    feature_version=self._query_params().get("feature_version"),
                )
                return HTTPStatus.OK, {
                    "index": binding.to_dict(),
                    "rows": binding.aligned_rows(),
                }

            def _replay_register(self) -> tuple[int, dict[str, Any]]:
                body = self._json_body()
                spec = app.pipeline.experiment_replay.register_experiment(
                    body, created_ts=int(body.get("created_ts", 0))
                )
                return HTTPStatus.OK, {"experiment": spec.to_dict()}

            def _replay_ingest(self) -> tuple[int, dict[str, Any]]:
                body = self._json_body()
                result = app.pipeline.experiment_replay.ingest_attribution(
                    str(body["experiment_id"]), body["records"]
                )
                return HTTPStatus.OK, {"ingestion": result.to_dict()}

            def _replay_actions(self) -> tuple[int, dict[str, Any]]:
                body = self._json_body()
                actions = app.pipeline.experiment_replay.record_store_actions(
                    str(body["experiment_id"]), body["actions"]
                )
                return HTTPStatus.OK, {"actions": [a.to_dict() for a in actions]}

            def _replay_publish(self) -> tuple[int, dict[str, Any]]:
                body = self._json_body()
                conclusion = app.pipeline.experiment_replay.publish_conclusion(
                    experiment_id=str(body["experiment_id"]),
                    cutoff_ts=int(body["cutoff_ts"]),
                    issued_ts=None if body.get("issued_ts") is None else int(body["issued_ts"]),
                    sample_version=body.get("sample_version"),
                    feature_version=body.get("feature_version"),
                )
                return HTTPStatus.OK, {"conclusion": conclusion.as_dict()}

            def _replay_latest(self) -> tuple[int, dict[str, Any]]:
                exp_id = self._query_params().get("experiment_id", "")
                conclusion = app.pipeline.experiment_replay.latest_conclusion(exp_id)
                return HTTPStatus.OK, {
                    "conclusion": None if conclusion is None else conclusion.as_dict(),
                }

            def _replay_list(self) -> tuple[int, dict[str, Any]]:
                exp_id = self._query_params().get("experiment_id", "")
                conclusions = app.pipeline.experiment_replay.list_conclusions(exp_id)
                return HTTPStatus.OK, {
                    "conclusions": [c.as_dict() for c in conclusions],
                }

        return ColdChainHandler


def create_cold_server(
    listen: str = "127.0.0.1",
    port: int = 8000,
    db_file: str | Path | None = None,
    receipt_dir: str | Path | None = None,
) -> ThreadingHTTPServer:
    resolved_db = db_file or os.environ.get("COLD_STORE_DB")
    resolved_rec = receipt_dir or os.environ.get("COLD_SNAPSHOT_DIR")
    if not resolved_db:
        tmp = tempfile.mkdtemp(prefix="ice_srv_")
        resolved_db = str(Path(tmp) / "cold_store.db")
        resolved_rec = resolved_rec or str(Path(tmp) / "receipts")
    pipe = IceCreamColdRecallPipeline(db_file=resolved_db, receipt_dir=resolved_rec)
    return ThreadingHTTPServer((listen, port), ColdHttpApp(pipe).build_handler())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ice cream recall & cold-chain veto HTTP server")
    parser.add_argument("--listen", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--db-file", default=None)
    parser.add_argument("--receipt-dir", default=None)
    args = parser.parse_args(argv)

    srv = create_cold_server(listen=args.listen, port=args.port, db_file=args.db_file, receipt_dir=args.receipt_dir)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
