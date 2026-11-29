"""Tiny Alertmanager webhook receiver for development (Day 24).

Alertmanager POSTs a JSON notification to ``/alerts``; this server appends one JSON line per
notification to ``$ALERT_LOG`` (default ``/var/log/scad-alerts/alerts.jsonl``) and prints a short
summary to stdout, so ``docker compose logs alert-webhook`` shows alerts as they fire. It uses
only the standard library, so it runs in a plain ``python:3.11-slim`` container.

    python scripts/alert_webhook_logger.py --port 5001 --log alerts.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_BODY_BYTES = 1_000_000
_write_lock = threading.Lock()


def summarize(payload: dict) -> str:
    """One readable line for a notification: status, alert names and counts."""
    alerts = payload.get("alerts") or []
    names = sorted({str(a.get("labels", {}).get("alertname", "?")) for a in alerts})
    return (
        f"[{str(payload.get('status', '?')).upper()}] {', '.join(names)} ({len(alerts)} alert(s))"
    )


def append_record(log_path: Path, payload: dict) -> None:
    """Append ``payload`` with a receive timestamp as one JSON line."""
    record = {"received_at": datetime.now(UTC).isoformat(), **payload}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock, log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def make_handler(log_path: Path) -> type[BaseHTTPRequestHandler]:
    """Build a request handler that writes to ``log_path``."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server API
            ok = self.path in ("/health", "/healthz", "/")
            self._reply(200 if ok else 404, b"ok" if ok else b"not found")

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if self.path != "/alerts":
                self._reply(404, b"not found")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY_BYTES:
                    raise ValueError("bad length")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("not an object")
            except (ValueError, json.JSONDecodeError):
                self._reply(400, b"invalid notification")
                return
            append_record(log_path, payload)
            print(summarize(payload), flush=True)
            self._reply(200, b"ok")

        def _reply(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return  # the summary line above is the log

    return Handler


def main() -> None:
    """Serve until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="0.0.0.0")  # noqa: S104 - container-internal service
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument(
        "--log",
        type=Path,
        default=Path(os.environ.get("ALERT_LOG", "/var/log/scad-alerts/alerts.jsonl")),
    )
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.log))
    print(f"alert webhook listening on {args.host}:{args.port}, logging to {args.log}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
