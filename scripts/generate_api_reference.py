"""Generate ``docs/api_reference.md`` and ``docs/openapi.json`` from the FastAPI app (Day 26).

The OpenAPI schema is the source of truth for endpoints, parameters, request and response models.
This script renders it as Markdown and puts hand-written narrative (authentication, rate limits,
ordering, streaming, error shape, worked examples) around it, so the reference can be read without
running the service and cannot drift from the code.

Usage::

    python scripts/generate_api_reference.py            # write docs/api_reference.md + docs/openapi.json
    python scripts/generate_api_reference.py --check    # exit 1 if the committed files are stale

The app is built with an isolated Prometheus registry and no Kafka, so the script needs no running
services and no trained models.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DOCS_DIR = PROJECT_ROOT / "docs"
MARKDOWN_PATH = DOCS_DIR / "api_reference.md"
SPEC_PATH = DOCS_DIR / "openapi.json"

#: Tag order and the one-line introduction of each endpoint group.
GROUPS: list[tuple[str, str, str]] = [
    ("detection", "Detection", "Score events and read the alerts they raise."),
    ("feedback", "Feedback", "Record analyst verdicts and read what the system learned from them."),
    (
        "models",
        "Models",
        "Inspect the model registry, hot-reload models and review a retrained challenger.",
    ),
    ("telemetry", "Telemetry", "Recent readings of live entities, used by the dashboard charts."),
    ("stream", "Stream", "Push alerts to a client as Server-Sent Events."),
    ("ops", "Operations", "Liveness and readiness."),
]

NARRATIVE = """\
# API reference

This page extends the OpenAPI schema with the behaviour that the schema cannot express. The
endpoint sections below are **generated** from the running application by
`scripts/generate_api_reference.py`; the raw schema is in [`openapi.json`](openapi.json). When the
service is running, the same schema is served interactively at `/docs` (Swagger UI), `/redoc` and
`/openapi.json`.

**Base URL:** `http://localhost:8000` (Docker: port 8000 of the `api` service). Every endpoint except
`/health` and `/metrics` lives under `/api/v1`.

## Conventions

### Requests and responses

- Bodies are JSON (`Content-Type: application/json`). Request models reject unknown fields, so a
  misspelt key returns `422` instead of being ignored.
- Timestamps are ISO 8601 and are treated as UTC.
- Every response carries an `X-Request-ID` header. Send your own `X-Request-ID` to have it echoed,
  and quote it when reporting a problem; it also appears in the service logs.
- Responses are gzip-compressed when the client sends `Accept-Encoding: gzip`.

### Errors

| Status | Meaning | Body |
|---|---|---|
| `401` | Missing or wrong `X-API-Key` on a protected endpoint | `ErrorResponse` |
| `404` | Unknown alert id, entity or challenger | `ErrorResponse` |
| `409` | The action does not apply to the current state (for example no challenger is waiting) | `ErrorResponse` |
| `413` | Batch larger than the limit | `ErrorResponse` |
| `422` | Request failed validation | `HTTPValidationError` (FastAPI's standard shape, field by field) |
| `429` | Rate limit exceeded | `ErrorResponse`, with a `Retry-After` header in seconds |
| `500` | Unexpected failure, including a failed model reload (the previous models keep serving). The body has `detail` and the `request_id` | `ErrorResponse` |
| `503` | The service or the alert stream is not available | `ErrorResponse` |

### Authentication

There is no per-user authentication. Three privileged endpoints (`POST /api/v1/models/reload`,
`POST /api/v1/models/promote`, `POST /api/v1/models/reject`) and
`POST /api/v1/feedback/recalibrate` check an `X-API-Key` header **only when the `API_ADMIN_KEY`
environment variable is set** on the server. With the variable unset (the local-development default)
they are open. Set it for any deployment that is reachable by other people. The dashboard reads the
same variable and sends it for its Promote and Reject buttons. The comparison is constant-time.

`analyst_id` in feedback requests is a free-text label, not an identity: the API does not verify it.

### Rate limits

A token-bucket limiter keys on the client IP and applies to the two scoring endpoints only:

| Endpoint | Limit |
|---|---|
| `POST /api/v1/predict` | 100 requests per minute |
| `POST /api/v1/batch-predict` | 10 requests per minute |

The limits come from `api.predict_rate_limit_per_min` and `api.batch_predict_rate_limit_per_min` in
`configs/config.yaml`. A `429` response includes `Retry-After`. Behind a reverse proxy every request
shares the proxy's address unless the app is created with `trust_forwarded_for=True`; configure that
only when the proxy is trusted to set `X-Forwarded-For`.

!!! note "The limits are far below the pipeline's throughput"
    The Kafka path (`scripts/run_streaming_pipeline.py`) scores events in-process and is not rate
    limited. `/predict` is for ad-hoc scoring and integration tests. For volume, produce to Kafka.

### CORS

Cross-origin requests are allowed only from the origins in `api.cors_origins` (default
`http://localhost:8050`, the dashboard). Add the dashboard's public origin there when it is served
from another host, otherwise the browser cannot open the alert stream.

## Behaviour worth knowing

### Scoring is stateful

`POST /api/v1/predict` updates the entity's rolling 1, 5 and 15-minute windows and the statistical
baselines before it scores. Send an entity's events **in time order**. Replaying old events, or
sending the same event twice, changes the state and therefore later scores. Events that arrive more
than 30 seconds late are handled by the watermark rules of the stream processor.

### Warm-up

The LSTM models need a history before they can score an entity: 30 feature vectors for the
classifier and 60 for the autoencoder. Until then they report a warm-up result and the ensemble
uses the members that have scored. The statistical detector scores from the first event. A response
says which members contributed in `individual_scores`.

### Degraded mode

If the model registry is empty or its artefacts do not load, the service keeps running on the
statistical detector alone. `GET /health` still returns HTTP `200`, with `status: "degraded"` and a
`degraded_reason`, so a container health check treats the process as alive. Alert on the `status`
field, not on the HTTP code.

### Alert lifecycle

Scoring a reading that the ensemble considers anomalous produces an alert (`AnomalyEventModel`). It
is enriched with a severity level (`INFO`, `WARNING`, `CRITICAL` or `EMERGENCY`, from the ensemble
score, a business-impact weight and a business-hours factor), run through the deduplicator (repeats
for the same entity within 5 minutes are suppressed; an anomaly that persists for 10 minutes is
escalated one level) and stored in a ring buffer that holds the newest 10,000 alerts. It is then
available from `GET /api/v1/anomalies`, from the stream, and on the `anomaly-alerts` Kafka topic
when it came from the stream. Snapshots of the buffer are written every 5 minutes and restored on
start-up.

### Feedback

`POST /api/v1/feedback` stores one verdict per `(anomaly_event_id, analyst_id)`: a second verdict
from the same analyst on the same alert replaces the first. A verdict immediately adjusts that
entity's detection threshold (five false positives within an hour raise it by 0.1; the total raise is
capped at 0.3). The meta-learner is recalibrated every 30 minutes or after 50 new feedback events,
and `POST /api/v1/feedback/recalibrate` runs it on demand. Use `missed_detection: true` with a
`true_positive` verdict to report a real anomaly the system did not alert on; give the `entity_id`
when the alert id is not one the store knows.

### Hot reload and promotion

`POST /api/v1/models/reload` builds new detectors beside the serving ones and swaps them in one step,
so in-flight requests finish on the old models. If the build fails, the old models keep serving and
the endpoint returns `500`. The statistical detector is kept across reloads, because replacing it
would discard every entity's learned baseline.

After a retraining run, the challenger waits for review. `GET /api/v1/models/retraining` shows it,
and `promote` or `reject` resolves it (`409` when no challenger is waiting).

### Alert stream (Server-Sent Events)

`GET /api/v1/stream/alerts` returns `text/event-stream`. Each new alert arrives as an event whose
`id` has the form `<epoch>-<number>` (opaque: pass it back unchanged) and whose `data` is the alert
as JSON. Browsers reconnect by themselves and
send `Last-Event-ID`, so missed alerts are replayed; clients that cannot set the header can pass
`last_event_id` as a query parameter. `min_severity` filters the stream. A slow client is sent an
`overflow` event and disconnected so that it never slows detection; it should reconnect.
At most `dashboard.max_sse_connections` (50) streams are served at once, and further requests get
`503`. `GET /api/v1/stream/status` reports the stream state. The server sends a `: ping` comment line every
15 seconds to keep idle connections open.

### Metrics

`GET /metrics` serves Prometheus text format. It is mounted outside the OpenAPI schema and so is not
listed below. All series are prefixed `scad_`: API request counts and latencies, detection latency,
Kafka consumer lag, per-model inference time, alert counts, feedback and retraining counters. See the
[SLO report](slo_report.md) and the [alert runbooks](runbooks/alert_runbooks.md).

## Worked examples

Score a warehouse reading:

```bash
curl -s -X POST http://localhost:8000/api/v1/predict \\
  -H 'Content-Type: application/json' \\
  -d '{
        "source_type": "warehouse",
        "payload": {
          "sensor_id": "wh1-A-temp-01",
          "warehouse_id": "wh1",
          "timestamp": "2026-11-24T08:00:00Z",
          "reading_type": "temperature",
          "value": 11.7,
          "unit": "C",
          "metadata": {"storage_type": "cold_storage", "zone": "A"}
        }
      }'
```

List critical alerts for one sensor:

```bash
curl -s 'http://localhost:8000/api/v1/anomalies?entity_id=wh1-A-temp-01&severity=CRITICAL&limit=20'
```

Mark an alert as a false positive:

```bash
curl -s -X POST http://localhost:8000/api/v1/feedback \\
  -H 'Content-Type: application/json' \\
  -d '{"anomaly_event_id": "<event_id from the alert>",
       "feedback_type": "false_positive",
       "analyst_id": "analyst-42",
       "notes": "Door was open during stock-take."}'
```

Reload models after copying new ones into the registry (add `-H "X-API-Key: $API_ADMIN_KEY"` when the
key is set):

```bash
curl -s -X POST http://localhost:8000/api/v1/models/reload
```

Watch alerts from a terminal:

```bash
curl -N 'http://localhost:8000/api/v1/stream/alerts?min_severity=CRITICAL'
```

The response fields of `predict` are described under [Schemas](#schemas). In the JSON that comes
back, `is_anomaly` is the verdict, `severity` and `score` carry the weighted score, and
`individual_scores` shows each detector's contribution.

---

# Endpoints

"""


def build_spec() -> dict[str, Any]:
    """Create the app without Kafka or trained models and return its OpenAPI schema."""
    from prometheus_client import CollectorRegistry

    from src.api.main import create_app

    app = create_app(metrics_registry=CollectorRegistry())
    return app.openapi()


def resolve(spec: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    """Follow one ``$ref`` (only local ``#/components/schemas/...`` refs occur here)."""
    ref = node.get("$ref")
    if not ref:
        return node
    name = ref.rsplit("/", 1)[-1]
    return spec["components"]["schemas"][name]


def ref_name(node: dict[str, Any]) -> str | None:
    """Return the schema name a ``$ref`` node points at, or ``None`` without a reference."""
    ref = node.get("$ref")
    return ref.rsplit("/", 1)[-1] if ref else None


def type_label(spec: dict[str, Any], schema: dict[str, Any]) -> str:
    """Compact, human-readable type of a JSON-schema fragment."""
    if "$ref" in schema:
        name = ref_name(schema)
        if name in {"ValidationError", "HTTPValidationError"}:  # FastAPI's own shape, no section
            return f"`{name}`"
        return f"[{name}](#{(name or '').lower()})"
    if "anyOf" in schema:
        parts = [type_label(spec, s) for s in schema["anyOf"]]
        parts = [p for p in parts if p != "null"]
        return " or ".join(parts) + (" (nullable)" if len(parts) != len(schema["anyOf"]) else "")
    if "enum" in schema:
        return " \\| ".join(f"`{v}`" for v in schema["enum"])
    kind = schema.get("type", "any")
    if kind == "array":
        return f"array of {type_label(spec, schema.get('items', {}))}"
    if kind == "object" and "additionalProperties" in schema:
        extra = schema["additionalProperties"]
        return "object" if extra is True else f"object of {type_label(spec, extra)}"
    fmt = schema.get("format")
    return f"{kind} ({fmt})" if fmt else str(kind)


def constraints(schema: dict[str, Any]) -> str:
    """Render min/max/default constraints, looking through a nullable ``anyOf``."""
    candidates = [schema] + [s for s in schema.get("anyOf", []) if isinstance(s, dict)]
    out: list[str] = []
    for node in candidates:
        for key, label in (
            ("minimum", "min"),
            ("maximum", "max"),
            ("exclusiveMinimum", "> "),
            ("minLength", "min length"),
            ("maxLength", "max length"),
            ("minItems", "min items"),
            ("maxItems", "max items"),
        ):
            if key in node:
                out.append(
                    f"{label} {node[key]}" if not label.endswith(" ") else f"{label}{node[key]}"
                )
    if "default" in schema:
        out.append(f"default `{json.dumps(schema['default'])}`")
    return ", ".join(dict.fromkeys(out))


def one_line(text: str | None) -> str:
    """Collapse ``text`` to one line and escape pipes so it fits a Markdown table cell."""
    return " ".join((text or "").split()).replace("|", "\\|")


def schema_table(spec: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Render the properties of one schema as Markdown table rows."""
    props = schema.get("properties", {})
    if not props:
        return []
    required = set(schema.get("required", []))
    lines = ["| Field | Type | Required | Description |", "|---|---|---|---|"]
    for name, prop in props.items():
        notes = [one_line(prop.get("description"))]
        extra = constraints(prop)
        if extra:
            notes.append(extra)
        lines.append(
            f"| `{name}` | {type_label(spec, prop)} | {'yes' if name in required else 'no'} | "
            f"{'; '.join(n for n in notes if n)} |"
        )
    return lines


def render_operation(spec: dict[str, Any], path: str, method: str, op: dict[str, Any]) -> list[str]:
    """Render one endpoint (summary, parameters, request body and responses) as Markdown lines."""
    lines = [f"### `{method.upper()} {path}`", ""]
    lines.append(f"**{op.get('summary', '')}**")
    lines.append("")
    if op.get("description"):
        lines += [op["description"].strip(), ""]

    params = [p for p in op.get("parameters", []) if p["name"].lower() != "x-api-key"]
    if any(p["name"].lower() == "x-api-key" for p in op.get("parameters", [])):
        lines += [
            "Requires the `X-API-Key` header when the server has `API_ADMIN_KEY` set "
            "(see [Authentication](#authentication)).",
            "",
        ]
    if params:
        lines += ["| Parameter | In | Type | Required | Description |", "|---|---|---|---|---|"]
        for p in params:
            schema = p.get("schema", {})
            notes = [one_line(p.get("description") or schema.get("description"))]
            extra = constraints(schema)
            if extra:
                notes.append(extra)
            lines.append(
                f"| `{p['name']}` | {p['in']} | {type_label(spec, schema)} | "
                f"{'yes' if p.get('required') else 'no'} | {'; '.join(n for n in notes if n)} |"
            )
        lines.append("")

    body = op.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema")
    if body:
        lines += [f"**Request body:** {type_label(spec, body)}", ""]

    lines += ["| Status | Description | Body |", "|---|---|---|"]
    for status, resp in op["responses"].items():
        content = resp.get("content", {})
        schema = (content.get("application/json") or next(iter(content.values()), {})).get(
            "schema", {}
        )
        shown = type_label(spec, schema) if schema else ""
        if not schema and content:
            shown = ", ".join(content)
        lines.append(f"| `{status}` | {one_line(resp.get('description'))} | {shown} |")
    lines.append("")
    return lines


def render_schemas(spec: dict[str, Any]) -> list[str]:
    """Render the schema reference section as Markdown lines."""
    lines = ["# Schemas", ""]
    for name, schema in sorted(spec["components"]["schemas"].items()):
        if name in {"ValidationError", "HTTPValidationError"}:
            continue
        lines += [f"## {name}", ""]
        if schema.get("description"):
            lines += [schema["description"].strip(), ""]
        table = schema_table(spec, schema)
        if table:
            lines += table + [""]
        elif "enum" in schema:
            lines += ["Values: " + ", ".join(f"`{v}`" for v in schema["enum"]), ""]
        examples = schema.get("examples")
        if examples:
            lines += ["Example:", "", "```json", json.dumps(examples[0], indent=2), "```", ""]
    return lines


def render(spec: dict[str, Any]) -> str:
    """Render the whole API reference document from an OpenAPI ``spec``."""
    info = spec["info"]
    lines = [NARRATIVE.rstrip("\n"), ""]
    lines += [
        f"_Generated from the OpenAPI schema of **{info['title']}**, version `{info['version']}`._",
        "",
    ]
    for tag, title, intro in GROUPS:
        ops = [
            (path, method, op)
            for path, item in spec["paths"].items()
            for method, op in item.items()
            if tag in op.get("tags", [])
        ]
        if not ops:
            continue
        lines += [f"## {title}", "", intro, ""]
        for path, method, op in ops:
            lines += render_operation(spec, path, method, op)
    lines += render_schemas(spec)
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write ``docs/api_reference.md`` and the OpenAPI JSON; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--check", action="store_true", help="fail if the committed files are stale"
    )
    args = parser.parse_args(argv)

    spec = build_spec()
    markdown = render(spec)
    spec_text = json.dumps(spec, indent=2, ensure_ascii=False) + "\n"

    if args.check:
        stale = [
            p.name
            for p, text in ((MARKDOWN_PATH, markdown), (SPEC_PATH, spec_text))
            if not p.exists() or p.read_text(encoding="utf-8") != text
        ]
        if stale:
            print(f"stale: {', '.join(stale)}; run `make docs-api`", file=sys.stderr)
            return 1
        print("API reference is up to date")
        return 0

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    MARKDOWN_PATH.write_text(markdown, encoding="utf-8")
    SPEC_PATH.write_text(spec_text, encoding="utf-8")
    print(
        f"wrote {MARKDOWN_PATH.relative_to(PROJECT_ROOT)} and {SPEC_PATH.relative_to(PROJECT_ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
