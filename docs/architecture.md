# Architecture

This page describes how the system is built, how an event travels through it, and why each
major technology was chosen. Everything here is taken from the code in `src/`; where a number
comes from a notebook or a report, the source is named.

## System overview

```mermaid
flowchart LR
    subgraph Sources["Data sources (simulated)"]
        WH["Warehouse sensors<br/>1 reading/s/sensor"]
        GPS["Vehicle GPS<br/>1 reading/10 s"]
        INV["Inventory events<br/>1 event/5 s"]
    end

    ORCH["SimulationOrchestrator<br/>src/data_simulation"]
    PROD["KafkaProducerManager<br/>retry + DLQ"]

    subgraph Kafka["Kafka (KRaft, single broker)"]
        T1[["warehouse-sensors (6)"]]
        T2[["vehicle-gps (4)"]]
        T3[["inventory-events (4)"]]
        T4[["anomaly-alerts (3)"]]
        T5[["dlq-events (1)"]]
        T6[["model-health (1)"]]
    end

    subgraph Engine["API + inference process (scripts/run_streaming_pipeline.py)"]
        CONS["KafkaConsumerGroup<br/>manual offset commit"]
        SIE["StreamingInferenceEngine<br/>sharded queues, backpressure"]
        SVC["InferenceService.evaluate()"]
        AGG["WindowedAggregator<br/>1 / 5 / 15 min"]
        CACHE[("FeatureCache<br/>in memory")]
        FP["FeaturePipeline<br/>~30 features + scaler"]
        ENS["EnsembleDetector<br/>4 detectors + LightGBM stacker"]
        SEV["SeverityScorer +<br/>AlertDeduplicator"]
        STORE[("AnomalyStore<br/>ring buffer, 10 000")]
        FB["FeedbackProcessor<br/>thresholds, recalibration, drift"]
        API["FastAPI /api/v1/*<br/>/health /metrics SSE"]
    end

    DASH["Dash dashboard<br/>:8050"]
    PROM["Prometheus"] --> GRAF["Grafana"]
    PROM --> AM["Alertmanager"]
    REG[("Model registry<br/>files, versioned")]

    WH --> ORCH
    GPS --> ORCH
    INV --> ORCH
    ORCH --> PROD
    PROD --> T1 & T2 & T3
    PROD -. failures .-> T5
    T1 & T2 & T3 --> CONS --> SIE --> SVC
    SVC --> AGG --> CACHE --> FP --> ENS --> SEV --> STORE
    SEV --> T4
    STORE --> API
    FB <--> API
    FB -. drift alerts .-> T6
    REG --> ENS
    API -->|HTTP + SSE| DASH
    API -->|/metrics| PROM
```

The API server and the streaming inference engine share one process in the Docker stack. That is
deliberate: alerts raised from the stream land in the same `AnomalyStore` that
`GET /api/v1/anomalies` reads, with no network hop between them. The cost is that the API cannot
be scaled out without first moving its state out of memory (see [ADR-005](adr/ADR-005-in-memory-cache.md)).

## Data flow, step by step

1. **Simulate.** `SimulationOrchestrator` merges the warehouse, GPS and inventory simulators into
   one stream in timestamp order. Every record carries ground truth (`is_anomaly`,
   `anomaly_type`), which the models never see as an input.
2. **Produce.** `KafkaProducerManager` wraps each record in a `KafkaMessage` envelope
   (`message_id`, `source_type`, `schema_version`, `entity_id`, `timestamp`, `produced_at`,
   `payload`). `entity_id` is the partition key, so one sensor/vehicle/SKU stays in order on one
   partition. Failed sends are retried with exponential backoff (3 retries) and then written to
   `dlq-events` with the error attached.
3. **Consume.** `KafkaConsumerGroup` runs a pool of workers, commits offsets manually and exposes
   per-partition lag. Delivery is at-least-once; the inference engine drops replays by
   `message_id`.
4. **Aggregate.** `WindowedAggregator` keeps sliding 1, 5 and 15-minute windows per entity
   (mean, std, min, max, rate of change, p95) with a 30-second event-time watermark.
5. **Cache.** `FeatureCache` stores each entity's window history (TTL 1 hour, bounded history).
   Its interface mirrors Redis commands so it can be swapped later.
6. **Featurise.** `FeaturePipeline` turns the cached windows into a fixed-width vector per source
   type (30 features for warehouse sensors) and standardises it with an online scaler. The same
   code builds training data offline, so there is no train/serve skew.
7. **Detect.** `EnsembleDetector` collects scores from the statistical detector, the Isolation
   Forest, the LSTM autoencoder and the LSTM classifier, and combines them with a LightGBM
   meta-learner. If the meta-learner or a member is missing, it falls back to a weighted average
   over the members that reported.
8. **Score severity.** `SeverityScorer` maps the ensemble score to INFO / WARNING / CRITICAL /
   EMERGENCY using business-impact weights, a business-hours boost and an asset-value factor.
   `AlertDeduplicator` suppresses repeats of the same alert within 5 minutes and escalates
   anomalies that persist for 10 minutes.
9. **Publish and store.** The `AnomalyEvent` goes to the `anomaly-alerts` topic, into the
   `AnomalyStore`, and out to connected SSE clients.
10. **Review and learn.** Analysts mark alerts as true or false positives. Feedback adjusts
    per-entity thresholds immediately, recalibrates the meta-learner periodically, and feeds a
    drift detector that can trigger retraining.

## Component interactions

| Component | Module | Inputs | Outputs | Depends on |
|---|---|---|---|---|
| Simulators | `src/data_simulation/` | Config (rates, seed, speed) | Labelled event dicts with `source_type` tag | `utils.config` |
| Producer | `src/kafka/producer.py` | Event dicts | `KafkaMessage` JSON on topics; DLQ records; `scad_kafka_*` metrics | confluent-kafka, `kafka.schemas` |
| Consumer group | `src/kafka/consumer.py` | Topic messages | `ConsumedMessage` to a handler; lag gauges; DLQ for poison messages | confluent-kafka |
| Stream processor | `src/kafka/stream_processor.py` | `KafkaMessage` | `WindowedFeatures` per entity per window | none beyond schemas |
| Feature cache | `src/kafka/feature_cache.py` | `WindowedFeatures` | Latest and historical windows per entity | stream processor types |
| Feature pipeline | `src/models/feature_engineering.py` | Cached windows, entity history | Scaled feature vectors, LSTM sequences | feature cache, torch |
| Statistical detector | `src/models/statistical_detector.py` | One observation per signal | `AnomalyScore` (Z-score, IQR, CUSUM merged) | none (online, no artefact) |
| Isolation Forest | `src/models/isolation_forest_detector.py` | Feature vectors | `AnomalyScore`; SHAP top features | scikit-learn, shap |
| LSTM autoencoder | `src/models/lstm_autoencoder.py` | `(60, n_features)` window | `AnomalyScore` + reconstruction error, MC-dropout spread | torch |
| LSTM classifier | `src/models/lstm_classifier.py` | `(30, n_features)` window | `AnomalyScore` + class probabilities, attention | torch |
| Ensemble | `src/models/ensemble_detector.py` | Four `AnomalyScore`s | `EnsembleAnomalyScore`, `SeverityResult`, `AnomalyEvent` | LightGBM, the four detectors |
| Model registry | `src/models/model_registry.py` | Trained artefacts | Versioned directories with `metadata.json` and a SHA-256 checksum | joblib, torch |
| Inference service | `src/api/service.py` | Events, feedback | Verdicts, stores, hot-swappable `ActiveModels` | everything above |
| Streaming engine | `src/kafka/streaming_inference.py` | Kafka messages | Alerts to `anomaly-alerts` and the store; latency histogram | consumer, inference service |
| API | `src/api/` | HTTP requests | JSON responses, SSE stream, `/metrics` | inference service |
| Feedback loop | `src/models/feedback_loop.py` | Analyst verdicts | Threshold adjustments, recalibrated stacker, drift alerts | ensemble |
| Retraining | `src/models/retraining_pipeline.py` | Drift alerts, feedback volume, schedule | Champion/challenger result, audit log, rollback | feedback loop, registry |
| Dashboard | `src/dashboard/` | API over HTTP, SSE | Six pages (overview, warehouse, vehicles, inventory, alerts, model health) | API only (no model imports) |
| Observability | `configs/`, `src/utils/metrics.py` | `/metrics` | Dashboards, alert rules, notifications | Prometheus, Grafana, Alertmanager |

Dependencies flow inward: `api`, `dashboard` and `kafka` may import `models` and
`data_simulation`, and all of them may import `utils`. `utils` imports nothing from the other
packages. The dashboard never imports model code; it talks to the API over HTTP, which is why the
dashboard image has no torch in it.

## Kafka topics

| Topic | Partitions | Producer | Consumer |
|---|---|---|---|
| `warehouse-sensors` | 6 | Simulator | Inference engine |
| `vehicle-gps` | 4 | Simulator | Inference engine |
| `inventory-events` | 4 | Simulator | Inference engine |
| `anomaly-alerts` | 3 | Inference engine | Downstream consumers (none shipped) |
| `dlq-events` | 1 | Producer and consumer | Manual inspection (Kafka UI) |
| `model-health` | 1 | API (drift alerts), retraining pipeline | Dashboard monitoring |

All topics use replication factor 1, 7-day retention and a 1 MB maximum message size. See
`configs/config.yaml` and `docker/docker-compose.full.yml`.

## Technology justification

These are design rationales, not benchmark results. Where the repository measured something, the
measurement is cited.

| Decision | Chosen | Alternative | Why this choice | What it costs |
|---|---|---|---|---|
| Event transport | **Apache Kafka** | Redis Streams | Per-key ordering on partitions, replayable log with 7-day retention, consumer groups with committed offsets, and a topic layout that matches the three source types. The same code path can replay history into the models. See [ADR-001](adr/ADR-001-kafka.md). | A broker to run. The Docker stack uses one node, so there is no replication and no failover. |
| Dashboard | **Dash** (with dash-bootstrap-components, dash-ag-grid) | Streamlit | Dash callbacks are explicit and per-component, so the 2-second refresh updates a shared `dcc.Store` once and every page reads from it. Streamlit reruns the whole script on interaction, which makes a live multi-page monitoring screen harder to keep stable. See [ADR-004](adr/ADR-004-dash.md). | More boilerplate than Streamlit, and a callback model to learn. |
| Deep learning | **PyTorch** | TensorFlow / Keras | The models need custom pieces that are direct in PyTorch: a variational bottleneck with a KL term, MC Dropout at inference, attention weights returned from `forward`, per-epoch gradient-norm logging. Training and inference share one code path. | A larger image than a pure scikit-learn stack. The API image uses the CPU wheel. |
| Meta-learner | **LightGBM** | Logistic regression, a neural stacker | Handles missing members natively (a warming-up detector's score is `NaN`), supports monotone constraints on the four scores, and trains in seconds. | One more native dependency (`libgomp1` in the image). |
| Kafka client | **confluent-kafka** | kafka-python | librdkafka-backed client with delivery callbacks and a lag API. `kafka-python` is pinned in `requirements.txt` but the producer, consumer and tests use `confluent-kafka`. | C extension to install. |
| API framework | **FastAPI + Pydantic v2** | Flask | Typed request/response models produce the OpenAPI schema used by the [API reference](api_reference.md); strict models reject malformed events with a 422 and a request id. | None notable. |
| Feature store | **In-memory `FeatureCache`** | Redis | No extra service for a single-process deployment; the interface is Redis-shaped for a later swap. See [ADR-005](adr/ADR-005-in-memory-cache.md). | State is lost on restart and cannot be shared between API replicas. |
| Data | **Simulated, labelled** | Unsupervised only, or real data | Ground truth makes supervised training and honest evaluation possible. See [ADR-003](adr/ADR-003-simulated-data.md). | Results describe the simulator, not real sensors. |

## Failure behaviour

| Failure | What happens |
|---|---|
| No trained models in the registry | The statistical detector keeps serving. `/health` returns HTTP 200 with `status: degraded`. |
| A model artefact is corrupt or fails to load | That member is skipped and the load error is reported at `GET /api/v1/models/current`. The ensemble uses the members that loaded. |
| `POST /api/v1/models/reload` fails | The previous models keep serving; the endpoint returns 500. |
| A message cannot be delivered after 3 retries | It is written to `dlq-events` with the original payload and the error. |
| Queue depth above 1000 events | The engine samples non-critical entities (every 5th event per entity) until depth falls to 500. Cold-storage temperature sensors are never sampled out. Skipped events are not ingested at all, so those entities' windows are built from fewer points while the mode lasts. |
| A slow SSE client | It receives `event: overflow` and is disconnected; it replays missed alerts on reconnect. Detection is never blocked. |
| API process restart | Alerts are restored from the latest snapshot (written every 5 minutes) and feedback from `feedback_store.json`. The feature cache and the statistical baselines start empty. |

## Known limitations

These are the limits a reader should know before relying on the system. Each is documented in more
detail in the page named.

- **The SLOs for latency and throughput are not met with trained models.** The Day 25 benchmark
  measured a batched p99 of 954 ms and 119 events/s on 2 CPUs, against targets of 500 ms and
  500 events/s. See the [SLO report](slo_report.md).
- **Detection quality on the simulator is below the 0.80 F1 target.** The final stacked ensemble
  reached F1 0.644 (precision 0.930, recall 0.492) on a held-out simulated day. Contextual
  anomalies are the weak spot. See the [model cards](model_cards/index.md).
- **The deployed statistical detector is configured differently from the one that was evaluated.**
  The notebooks evaluate `UnifiedStatisticalDetector.production()` (Z-score 3.5, IQR 2.5, CUSUM
  k 0.75 / h 10, vote threshold 0.25). The service builds its detector from `configs/config.yaml`
  (Z-score 3.0, IQR 1.5, CUSUM k 0.5 / h 5.0). See the
  [statistical model card](model_cards/model_card_statistical.md).
- **State is in memory.** The alert store, feedback store and feature cache live in one process, so
  the API runs as a single replica.
- **Kafka is a single node** with replication factor 1, and the clients are configured for
  plaintext connections only.
