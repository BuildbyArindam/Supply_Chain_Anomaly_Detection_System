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
curl -s -X POST http://localhost:8000/api/v1/predict \
  -H 'Content-Type: application/json' \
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
curl -s -X POST http://localhost:8000/api/v1/feedback \
  -H 'Content-Type: application/json' \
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

_Generated from the OpenAPI schema of **Supply Chain Anomaly Detection API**, version `0.1.0`._

## Detection

Score events and read the alerts they raise.

### `POST /api/v1/predict`

**Score one event**

Score a single warehouse / vehicle / inventory event.

The event updates the entity's rolling windows, so scoring is stateful: send an entity's
events in time order. Anomalies are also stored and returned by ``GET /anomalies``.

**Request body:** [SensorEventRequest](#sensoreventrequest)

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | [AnomalyDetectionResponse](#anomalydetectionresponse) |
| `429` | Rate limit exceeded | [ErrorResponse](#errorresponse) |
| `422` | Validation Error | `HTTPValidationError` |

### `POST /api/v1/batch-predict`

**Score up to 100 events**

Score events in the order given (results keep that order).

**Request body:** [BatchPredictRequest](#batchpredictrequest)

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | [BatchPredictResponse](#batchpredictresponse) |
| `413` | Batch larger than the configured maximum | [ErrorResponse](#errorresponse) |
| `429` | Rate limit exceeded | [ErrorResponse](#errorresponse) |
| `422` | Validation Error | `HTTPValidationError` |

### `GET /api/v1/anomalies`

**List recent alerts**

Alerts from the in-memory store, newest first, with optional filters.

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `entity_id` | query | string (nullable) | no | Exact entity id |
| `severity` | query | `INFO` \| `WARNING` \| `CRITICAL` \| `EMERGENCY` (nullable) | no |  |
| `anomaly_type` | query | `point` \| `contextual` \| `collective` (nullable) | no |  |
| `start_time` | query | string (date-time) (nullable) | no | ISO 8601, inclusive |
| `end_time` | query | string (date-time) (nullable) | no | ISO 8601, inclusive |
| `limit` | query | integer | no | min 1, max 1000, default `100` |
| `offset` | query | integer | no | min 0, default `0` |

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | [AnomalyListResponse](#anomalylistresponse) |
| `422` | Validation Error | `HTTPValidationError` |

### `GET /api/v1/anomalies/{event_id}`

**Get one alert**

Return the full alert record, including top contributing features when available.

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `event_id` | path | string | yes |  |

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | [AnomalyEventModel](#anomalyeventmodel) |
| `404` | Unknown or evicted alert | [ErrorResponse](#errorresponse) |
| `422` | Validation Error | `HTTPValidationError` |

## Feedback

Record analyst verdicts and read what the system learned from them.

### `POST /api/v1/feedback`

**Give feedback on an alert**

Record an analyst verdict and learn from it.

* ``false_positive`` / ``true_positive``: the alert's ``false_positive_marked`` flag follows
  the latest verdict, the entity's decision threshold is recalibrated (a burst of false
  positives raises it, missed detections lower it) and the verdict feeds the periodic
  ensemble recalibration and the drift detector.
* ``severity_adjustment``: records the severity the analyst thinks is right
  (``corrected_severity``).
* ``missed_detection``: with ``true_positive``, reports a real anomaly the system did not alert
  on; pass ``entity_id`` when there is no stored alert to point at.

A second verdict of the same kind from the same analyst on the same alert replaces the first
(``replaced_previous`` is then true) and is not counted twice by the calibrators.

**Request body:** [FeedbackRequest](#feedbackrequest)

| Status | Description | Body |
|---|---|---|
| `201` | Successful Response | [FeedbackResponse](#feedbackresponse) |
| `404` | Unknown or evicted alert | [ErrorResponse](#errorresponse) |
| `422` | Validation Error | `HTTPValidationError` |

### `GET /api/v1/feedback/stats`

**Feedback statistics**

Return true / false positive tallies overall, per flagging detector and per entity.

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | [FeedbackStatsResponse](#feedbackstatsresponse) |

### `GET /api/v1/feedback/analytics`

**Feedback analytics, calibration state and drift**

Summarise the feedback loop.

False-positive rates (overall, last hour, last 24 h), the noisiest entities, entities whose
threshold was adjusted, severity corrections, the latest ensemble recalibration (weights
before / after, estimated false-positive reduction) and the drift detector's state.

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | object |

### `GET /api/v1/feedback/timeline`

**Daily false-positive rate and feedback volume**

Per-day false-positive rates, the day x hour feedback volume and per-entity tallies.

Days are UTC calendar days ending today; a day without verdicts has a ``null`` rate. Feeds the
dashboard's feedback analytics.

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `days` | query | integer | no | min 1, max 90, default `7` |

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | object |
| `422` | Validation Error | `HTTPValidationError` |

### `POST /api/v1/feedback/recalibrate`

**Run the ensemble recalibration now**

Recalibrate the meta-learner and LSTM temperature from the unused verdicts right now.

Normally this runs every 30 minutes or after 50 new verdicts. The minimum-data checks still
apply: with too few labelled verdicts the report says ``skipped`` and why.

Requires the `X-API-Key` header when the server has `API_ADMIN_KEY` set (see [Authentication](#authentication)).

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | object |
| `422` | Validation Error | `HTTPValidationError` |

## Models

Inspect the model registry, hot-reload models and review a retrained challenger.

### `GET /api/v1/models`

**List registry models and versions**

Every model type in the registry with its versions (newest first) and saved metrics.

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | [ModelListResponse](#modellistresponse) |

### `GET /api/v1/models/current`

**Active configuration**

Which models serve traffic, how the ensemble combines them, and any load errors.

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | [CurrentModelsResponse](#currentmodelsresponse) |

### `POST /api/v1/models/reload`

**Hot-reload models from the registry**

Rebuild the ensembles from the newest registry versions and swap them in.

Requests in flight finish on the old models. If loading fails the old models keep serving.
Protected by ``X-API-Key`` when the ``API_ADMIN_KEY`` environment variable is set.

Requires the `X-API-Key` header when the server has `API_ADMIN_KEY` set (see [Authentication](#authentication)).

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | [ReloadResponse](#reloadresponse) |
| `401` | Missing or invalid X-API-Key | [ErrorResponse](#errorresponse) |
| `500` | Reload failed; old models keep serving | [ErrorResponse](#errorresponse) |
| `422` | Validation Error | `HTTPValidationError` |

### `GET /api/v1/models/retraining`

**Retraining history and the challenger awaiting review**

Return what the dashboard's model-health page shows about continuous retraining.

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | object |

### `POST /api/v1/models/promote`

**Promote the challenger model**

Make the waiting challenger the serving model (protected by ``X-API-Key`` when set).

Requires the `X-API-Key` header when the server has `API_ADMIN_KEY` set (see [Authentication](#authentication)).

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | object |
| `401` | Missing or invalid X-API-Key | [ErrorResponse](#errorresponse) |
| `404` | No challenger is waiting for review | [ErrorResponse](#errorresponse) |
| `409` | The challenger could not be promoted | [ErrorResponse](#errorresponse) |
| `422` | Validation Error | `HTTPValidationError` |

### `POST /api/v1/models/reject`

**Reject the challenger model**

Discard the waiting challenger; the champion keeps serving.

Requires the `X-API-Key` header when the server has `API_ADMIN_KEY` set (see [Authentication](#authentication)).

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | object |
| `401` | Missing or invalid X-API-Key | [ErrorResponse](#errorresponse) |
| `404` | No challenger is waiting for review | [ErrorResponse](#errorresponse) |
| `409` | The challenger could not be promoted | [ErrorResponse](#errorresponse) |
| `422` | Validation Error | `HTTPValidationError` |

## Telemetry

Recent readings of live entities, used by the dashboard charts.

### `GET /api/v1/telemetry/entities`

**Latest reading of every live entity**

Latest plotted signal, unit, zone and healthy range per entity, sorted by id.

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | object |

### `GET /api/v1/telemetry/{entity_id}`

**Recent readings of one entity**

Return the readings of the last ``lookback_seconds`` (event time), oldest first.

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `entity_id` | path | string | yes |  |
| `lookback_seconds` | query | number | no | min 1, max 3600, default `300.0` |

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | object |
| `404` | Unknown or expired entity | [ErrorResponse](#errorresponse) |
| `422` | Validation Error | `HTTPValidationError` |

## Stream

Push alerts to a client as Server-Sent Events.

### `GET /api/v1/stream/alerts`

**Live alerts (Server-Sent Events)**

Stream every new alert as it is detected.

Browsers reconnect automatically and resume from the last id they saw. At most
``dashboard.max_sse_connections`` streams are served at once.

| Parameter | In | Type | Required | Description |
|---|---|---|---|---|
| `min_severity` | query | `INFO` \| `WARNING` \| `CRITICAL` \| `EMERGENCY` (nullable) | no | Lowest level |
| `last_event_id` | query | string (nullable) | no | Replay from this id |
| `Last-Event-ID` | header | string (nullable) | no |  |

| Status | Description | Body |
|---|---|---|
| `200` | SSE stream of alerts | application/json, text/event-stream |
| `503` | All connection slots are in use |  |
| `422` | Validation Error | `HTTPValidationError` |

### `GET /api/v1/stream/status`

**State of the alert stream**

Open connections, the limit and how many alerts were broadcast.

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | object |

## Operations

Liveness and readiness.

### `GET /health`

**Health check**

Report liveness and readiness (always HTTP 200 while the process is up).

``status`` is ``degraded`` when the service can answer but is not at full strength:
statistical fallback only, or Kafka unreachable.

| Status | Description | Body |
|---|---|---|
| `200` | Successful Response | [HealthResponse](#healthresponse) |

# Schemas

## AnomalyDetectionResponse

The verdict for one event.

| Field | Type | Required | Description |
|---|---|---|---|
| `entity_id` | string | yes |  |
| `source_type` | `warehouse` \| `vehicle` \| `inventory` | yes |  |
| `timestamp` | string | yes |  |
| `is_anomaly` | boolean | yes |  |
| `anomaly_score` | number | yes | Ensemble score; 0.5 is the boundary.; min 0.0, max 1.0 |
| `confidence` | number | yes | min 0.0, max 1.0 |
| `anomaly_type` | `point` \| `contextual` \| `collective` (nullable) | no |  |
| `severity` | `INFO` \| `WARNING` \| `CRITICAL` \| `EMERGENCY` (nullable) | no | Only set when ``is_anomaly`` is true. |
| `severity_score` | number (nullable) | no | min 0.0, max 1.0 |
| `event_id` | string (nullable) | no | Id of the stored alert (see GET /api/v1/anomalies/{event_id}). |
| `alert_suppressed` | boolean | no | True when an alert for this entity is already open (dedup).; default `false` |
| `method` | string | yes | ``meta_learner``, ``weighted_average`` or ``none``. |
| `models_used` | array of string | no |  |
| `individual_scores` | object of number | no |  |
| `recommended_action` | string (nullable) | no |  |
| `warming_up` | boolean | no | No detector had enough history yet (cold start).; default `false` |
| `ingest_status` | string | no | What the stream aggregator did with the event.; default `"emitted"` |
| `processing_ms` | number | yes | min 0.0 |

Example:

```json
{
  "alert_suppressed": false,
  "anomaly_score": 0.93,
  "anomaly_type": "point",
  "confidence": 0.86,
  "entity_id": "wh1-A-temp-01",
  "event_id": "5f0c3a9e-2d57-4b8d-9d1e-0a8e0e7c5d11",
  "individual_scores": {
    "statistical": 0.93
  },
  "is_anomaly": true,
  "method": "weighted_average",
  "models_used": [
    "statistical"
  ],
  "processing_ms": 3.2,
  "recommended_action": "IMMEDIATE ACTION: inspect the cold-storage unit.",
  "severity": "EMERGENCY",
  "severity_score": 0.97,
  "source_type": "warehouse",
  "timestamp": "2026-11-24T08:00:00Z",
  "warming_up": false
}
```

## AnomalyEventModel

The canonical alert record (see ``AnomalyEvent.to_dict``).

| Field | Type | Required | Description |
|---|---|---|---|
| `event_id` | string | yes |  |
| `entity_id` | string | yes |  |
| `entity_type` | string | yes |  |
| `timestamp` | string (date-time) | yes |  |
| `anomaly_type` | `point` \| `contextual` \| `collective` (nullable) | yes |  |
| `severity` | `INFO` \| `WARNING` \| `CRITICAL` \| `EMERGENCY` | yes |  |
| `raw_value` | number (nullable) | yes |  |
| `expected_range` | array of any (nullable) | yes | min items 2, max items 2 |
| `top_contributing_features` | array of object | yes |  |
| `recommended_action` | string | yes |  |
| `is_resolved` | boolean | yes |  |
| `false_positive_marked` | boolean | yes |  |
| `severity_score` | number | yes |  |
| `ensemble_score` | number | yes |  |
| `confidence` | number | yes |  |
| `business_impact` | number | yes |  |
| `individual_scores` | object of number | yes |  |
| `first_seen` | string (date-time) | yes |  |
| `last_seen` | string (date-time) | yes |  |
| `occurrence_count` | integer | yes |  |
| `escalated_from` | `INFO` \| `WARNING` \| `CRITICAL` \| `EMERGENCY` (nullable) | no |  |

## AnomalyListResponse

A page of alerts, newest first.

| Field | Type | Required | Description |
|---|---|---|---|
| `total` | integer | yes | Matches before ``limit`` / ``offset``. |
| `limit` | integer | yes |  |
| `offset` | integer | yes |  |
| `items` | array of [AnomalyEventModel](#anomalyeventmodel) | yes |  |

## BatchPredictRequest

Up to 100 events, scored in the order given.

| Field | Type | Required | Description |
|---|---|---|---|
| `events` | array of [SensorEventRequest](#sensoreventrequest) | yes | min items 1, max items 100 |

Example:

```json
{
  "events": [
    {
      "payload": {
        "metadata": {
          "storage_type": "cold_storage",
          "zone": "A"
        },
        "reading_type": "temperature",
        "sensor_id": "wh1-A-temp-01",
        "timestamp": "2026-11-24T08:00:00Z",
        "unit": "C",
        "value": 11.7,
        "warehouse_id": "wh1"
      },
      "source_type": "warehouse"
    },
    {
      "payload": {
        "heading": 87.5,
        "latitude": 22.5726,
        "longitude": 88.3639,
        "route_adherence_score": 0.31,
        "speed_kmh": 142.0,
        "timestamp": "2026-11-24T08:00:10Z",
        "vehicle_id": "veh-007"
      },
      "source_type": "vehicle"
    }
  ]
}
```

## BatchPredictResponse

One response per request event, in request order.

| Field | Type | Required | Description |
|---|---|---|---|
| `count` | integer | yes |  |
| `anomalies` | integer | yes |  |
| `results` | array of [AnomalyDetectionResponse](#anomalydetectionresponse) | yes |  |

## CurrentModelsResponse

The active model configuration.

| Field | Type | Required | Description |
|---|---|---|---|
| `generation` | integer | yes | Incremented by every successful (re)load. |
| `loaded_at` | string (date-time) | yes |  |
| `degraded` | boolean | yes | Only the statistical fallback is serving. |
| `versions` | object of string | yes | Registry version of each loaded model type. |
| `ensembles` | object of [EnsembleInfo](#ensembleinfo) | yes |  |
| `load_errors` | object of string | yes | Models that exist but failed to load. |

## EnsembleInfo

How one source type is scored.

| Field | Type | Required | Description |
|---|---|---|---|
| `members` | array of string | yes |  |
| `method` | `meta_learner` \| `weighted_average` | yes |  |

## ErrorResponse

Error body of non-validation failures.

| Field | Type | Required | Description |
|---|---|---|---|
| `detail` | string | yes |  |
| `request_id` | string (nullable) | no |  |

## FeedbackGroupStats

True / false positive tallies plus the derived false-positive rate.

| Field | Type | Required | Description |
|---|---|---|---|
| `true_positive` | integer | no | default `0` |
| `false_positive` | integer | no | default `0` |
| `total` | integer | no | default `0` |
| `false_positive_rate` | number | no | default `0.0` |

## FeedbackRequest

An analyst's verdict on one alert.

| Field | Type | Required | Description |
|---|---|---|---|
| `anomaly_event_id` | string | yes | min length 1, max length 64 |
| `feedback_type` | `false_positive` \| `true_positive` \| `severity_adjustment` | yes |  |
| `analyst_id` | string | no | min length 1, max length 64, default `"anonymous"` |
| `notes` | string (nullable) | no | max length 1000 |
| `corrected_severity` | `INFO` \| `WARNING` \| `CRITICAL` \| `EMERGENCY` (nullable) | no | The right severity; required for ``severity_adjustment``. |
| `missed_detection` | boolean | no | ``true_positive`` only: the system did NOT alert on a real anomaly. Needs ``entity_id`` when ``anomaly_event_id`` is not a stored alert.; default `false` |
| `entity_id` | string (nullable) | no | Only for a missed detection.; min length 1, max length 128 |

Example:

```json
{
  "analyst_id": "analyst-42",
  "anomaly_event_id": "5f0c3a9e-2d57-4b8d-9d1e-0a8e0e7c5d11",
  "feedback_type": "false_positive",
  "notes": "Door was open during stock-take."
}
```

## FeedbackResponse

The stored verdict.

| Field | Type | Required | Description |
|---|---|---|---|
| `feedback_id` | string | yes |  |
| `anomaly_event_id` | string | yes |  |
| `entity_id` | string | yes |  |
| `feedback_type` | `false_positive` \| `true_positive` \| `severity_adjustment` | yes |  |
| `analyst_id` | string | yes |  |
| `notes` | string (nullable) | yes |  |
| `timestamp` | string (date-time) | yes |  |
| `replaced_previous` | boolean | yes | True when this analyst had already rated the alert (verdict replaced). |
| `corrected_severity` | `INFO` \| `WARNING` \| `CRITICAL` \| `EMERGENCY` (nullable) | no |  |
| `missed_detection` | boolean | no | default `false` |
| `threshold_adjustment` | number (nullable) | no | The entity's decision-threshold adjustment after this verdict (labels only). |
| `drift_alert_id` | string (nullable) | no | Set when this verdict made the drift detector fire. |

## FeedbackStatsResponse

Feedback statistics overall, per model that flagged the alert, and per entity.

| Field | Type | Required | Description |
|---|---|---|---|
| `overall` | [FeedbackGroupStats](#feedbackgroupstats) | yes |  |
| `per_model` | object of [FeedbackGroupStats](#feedbackgroupstats) | yes |  |
| `per_entity` | object of [FeedbackGroupStats](#feedbackgroupstats) | yes |  |
| `per_severity` | object of [FeedbackGroupStats](#feedbackgroupstats) | yes |  |

## HealthResponse

Liveness and readiness summary.

| Field | Type | Required | Description |
|---|---|---|---|
| `status` | `ok` \| `degraded` | yes |  |
| `uptime_s` | number | yes |  |
| `version` | string | yes |  |
| `models_loaded` | boolean | yes |  |
| `degraded_reason` | string (nullable) | no |  |
| `checks` | object of string | no |  |
| `stored_anomalies` | integer | no | default `0` |

## ModelListResponse

All models in the registry.

| Field | Type | Required | Description |
|---|---|---|---|
| `registry_path` | string | yes |  |
| `models` | array of [ModelTypeInfo](#modeltypeinfo) | yes |  |

## ModelTypeInfo

A model type and its versions, newest first.

| Field | Type | Required | Description |
|---|---|---|---|
| `model_type` | string | yes |  |
| `versions` | array of [ModelVersionInfo](#modelversioninfo) | yes |  |

## ModelVersionInfo

One registry version of a model type.

| Field | Type | Required | Description |
|---|---|---|---|
| `version` | string | yes |  |
| `created_at` | string (date-time) | yes |  |
| `metrics` | object | yes |  |
| `hyperparams` | object | yes |  |
| `active` | boolean | yes | Currently serving traffic. |

## ReloadResponse

Result of ``POST /api/v1/models/reload``.

| Field | Type | Required | Description |
|---|---|---|---|
| `reloaded` | boolean | yes |  |
| `previous_generation` | integer | yes |  |
| `current` | [CurrentModelsResponse](#currentmodelsresponse) | yes |  |

## SensorEventRequest

One raw event (warehouse reading, GPS fix or inventory change) to score.

| Field | Type | Required | Description |
|---|---|---|---|
| `source_type` | `warehouse` \| `vehicle` \| `inventory` | yes | Which simulator schema ``payload`` follows. |
| `payload` | object | yes | The Day 2/3 record. ``is_anomaly`` is optional (ground truth, never used). |

Example:

```json
{
  "payload": {
    "metadata": {
      "storage_type": "cold_storage",
      "zone": "A"
    },
    "reading_type": "temperature",
    "sensor_id": "wh1-A-temp-01",
    "timestamp": "2026-11-24T08:00:00Z",
    "unit": "C",
    "value": 11.7,
    "warehouse_id": "wh1"
  },
  "source_type": "warehouse"
}
```
