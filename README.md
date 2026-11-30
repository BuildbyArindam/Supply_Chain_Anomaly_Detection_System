# Real-Time Supply Chain Anomaly Detection

**Catch the cold-storage failure, the off-route truck and the vanishing stock while they are still happening.**

[![CI](https://github.com/BuildbyArindam/Supply_Chain_Anomaly_Detection_System/actions/workflows/ci.yml/badge.svg)](https://github.com/BuildbyArindam/Supply_Chain_Anomaly_Detection_System/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white)](docs/model_cards/index.md)
[![Apache Kafka](https://img.shields.io/badge/Apache%20Kafka-KRaft-231F20?logo=apachekafka&logoColor=white)](docs/architecture.md)
[![Docker](https://img.shields.io/badge/docker-compose-2496ED?logo=docker&logoColor=white)](DOCKER.md)
[![Docs](https://img.shields.io/badge/docs-MkDocs-526CFE?logo=materialformkdocs&logoColor=white)](https://buildbyarindam.github.io/Supply_Chain_Anomaly_Detection_System/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Streams warehouse sensor, vehicle GPS and inventory events through Kafka and scores every event with an
ensemble of a statistical detector, an Isolation Forest and two LSTMs, stacked by a LightGBM meta-learner.
Alerts go to a FastAPI service and a six-page Dash dashboard, and analyst feedback tunes the thresholds
and can trigger retraining, so the system keeps learning from the people who use it.

> **All results below come from simulated data.** The simulator labels every anomaly, which is what makes
> measurement possible, but the numbers show how the models compare with each other, not how they would
> perform on real sensors. [ADR-003](docs/adr/ADR-003-simulated-data.md) explains the trade-off.

## Architecture

```mermaid
flowchart LR
    SIM["Simulators<br/>warehouse - GPS - inventory<br/>(ground-truth labels)"] --> PROD["Kafka producer<br/>retry + dead-letter queue"]
    PROD --> K[["Kafka (KRaft)<br/>warehouse-sensors - vehicle-gps<br/>inventory-events - anomaly-alerts<br/>dlq-events - model-health"]]
    K --> CONS["Consumer group<br/>manual commits - lag metrics"]

    subgraph ENGINE["API + streaming inference process"]
        CONS --> WIN["Windowed aggregation<br/>1 / 5 / 15 min"] --> FC[("Feature cache")]
        FC --> FEAT["Feature pipeline<br/>~30 features"]
        FEAT --> ENS["Ensemble<br/>statistical - Isolation Forest<br/>LSTM autoencoder - LSTM classifier<br/>LightGBM stacker"]
        ENS --> SEV["Severity scoring<br/>+ de-duplication"]
        SEV --> STORE[("Alert store")]
        FB["Feedback loop<br/>thresholds - recalibration - drift"] <--> STORE
    end

    SEV --> K
    STORE --> API["FastAPI<br/>REST + SSE"]
    API --> DASH["Dash dashboard<br/>6 pages"]
    API --> PROM["Prometheus"] --> GRAF["Grafana + Alertmanager"]
    FB -. drift alert .-> K
    REG[("Model registry<br/>versioned")] --> ENS
```

A longer walk-through, with a component table and technology choices, is in
[docs/architecture.md](docs/architecture.md).

## Key features

- **Three data streams, three anomaly types.** Warehouse temperature and humidity, vehicle GPS and
  inventory movements, each with injected point, contextual and collective anomalies and ground-truth labels.
- **Kafka done properly.** KRaft broker, entity-keyed partitions so each sensor stays ordered, exponential
  backoff with a dead-letter topic, manual offset commits and per-partition lag exported to Prometheus.
- **A four-detector ensemble that beats its parts.** On the held-out day the stacked model reaches
  F1 0.644 against 0.576 for the best single model ([results](#results)).
- **Alerts an analyst can act on.** Severity levels weighted by business impact, de-duplication with
  escalation, SHAP top features for the Isolation Forest, and a recommended action on every alert.
- **A feedback loop that closes.** False-positive verdicts adjust per-entity thresholds immediately,
  recalibrate the meta-learner periodically, feed a Page-Hinkley drift detector and can trigger
  champion/challenger retraining with rollback.
- **Operable and tested.** Prometheus, Grafana and Alertmanager with runbooks, a CI pipeline with an
  85% coverage gate, a Locust load test, five architecture decision records and a model card per detector.

## Tech stack

| Category | Technology | Purpose |
|---|---|---|
| Streaming | Apache Kafka (KRaft), confluent-kafka | Event transport, dead-letter queue, alert and model-health topics |
| Deep learning | PyTorch | LSTM autoencoder (collective anomalies), bidirectional LSTM classifier with attention |
| Classical ML | scikit-learn, LightGBM, Optuna, SHAP | Isolation Forest, stacking meta-learner, tuning, explanations |
| API | FastAPI, Pydantic v2, uvicorn | Inference, feedback and model-management endpoints, Server-Sent Events |
| Dashboard | Dash, Plotly, dash-bootstrap-components, dash-ag-grid | Overview, warehouse, vehicle, inventory, alerts and model-health pages |
| Observability | Prometheus, Grafana, Alertmanager, structlog | Metrics, dashboards, alert rules, JSON logs |
| Packaging | Docker, Docker Compose | Multi-stage images and a nine-service stack |
| Quality | pytest, Locust, black, ruff, mypy, GitHub Actions | Unit, integration and load tests, linting, CI |
| Docs | MkDocs Material | Architecture, ADRs, model cards, API reference, deployment guide |

## Quick start

You need Docker (with the Compose plugin) and `make`.

```bash
git clone https://github.com/BuildbyArindam/Supply_Chain_Anomaly_Detection_System.git
cd Supply_Chain_Anomaly_Detection_System
make docker-up                        # builds the images, starts every service, waits until they are healthy
curl -s http://localhost:8000/health  # API status
open http://localhost:8050            # dashboard (xdg-open on Linux, or just browse to it)
```

The stack is now generating events at 10x speed, so alerts appear within minutes.

| Service | URL |
|---|---|
| Dashboard | http://localhost:8050 |
| API and interactive docs | http://localhost:8000 and http://localhost:8000/docs |
| Kafka UI | http://localhost:8080 |
| Grafana | http://localhost:3000 (user `admin`, password from `GRAFANA_ADMIN_PASSWORD`, default `admin`) |
| Prometheus / Alertmanager | http://localhost:9090 / http://localhost:9093 |

> **The model registry starts empty.** Trained models are not stored in git, so a fresh stack scores with
> the statistical detector only and `/health` reports `degraded`. That is enough to see alerts, feedback and
> the dashboard working. To run the full ensemble, run notebooks `03`, `04` and `06`, copy
> `model_registry/` into the Docker volume and reload; the steps are in [DOCKER.md](DOCKER.md).

### Try it without Kafka

No Docker? `DEMO_MODE=true` runs the simulator inside the API process and scores one hour of simulated
history at start-up, so the dashboard has alerts on first load. It uses the same scoring path as the
Kafka stack and is what the [Render blueprint](render.yaml) deploys.

```bash
pip install -r requirements.txt
DEMO_MODE=true python -m src.main api &                                  # API on :8000, about 25 s to seed
API_URL=http://localhost:8000 PUBLIC_API_URL=http://localhost:8000 python -m src.main dashboard
```

Open http://localhost:8050. To host it, see [Deploying the live demo](docs/deployment.md#live-demo-render).

Stop everything with `make docker-down`. Local development without Docker for the application (Kafka still
needs it) is described in the [deployment guide](docs/deployment.md#local-development).

## Screenshots

Captured from the Kafka-free demo (`DEMO_MODE=true`) after it had scored one simulated hour, so the
alerts are real output of the scoring path. That demo has no trained models, which is why the status
strip reads **Degraded** and the volume of critical alerts is higher than the trained ensemble produces
(see the note under [Quick start](#quick-start)).

![Overview: KPI cards, live alert feed and severity donut](docs/images/overview.png)
*Overview: active-alert and critical counts, the live alert feed (the green "Live alerts: connected" is the SSE stream) and alerts by severity.*

![Warehouse: humidity series with acceptable-range lines, an anomaly marker and the zone heatmap](docs/images/warehouse.png)
*Warehouse: one sensor's live series with its acceptable range, a flagged anomaly (red marker) and the current-temperature zone heatmap.*

![Alerts: filterable grid with severity, type and feedback controls](docs/images/alerts.png)
*Alerts: the filterable grid, with per-alert details and the false-positive feedback that drives threshold tuning.*

Regenerate them with `python scripts/capture_screenshots.py` against a running dashboard.

## Results

### Detection quality (held-out simulated day)

One day the models never saw (seed 17, 24,888 scored events, 1,297 anomalous events). Every model's
threshold was chosen on a separate segment. Source: notebook `07_full_evaluation_report.ipynb` and the
[model cards](docs/model_cards/index.md).

| Model | F1 | Precision | Recall | False-positive rate |
|---|---|---|---|---|
| **Stacked ensemble (LightGBM)** | **0.644** | 0.930 | 0.492 | 0.2% |
| LSTM classifier | 0.576 | 0.947 | 0.414 | 0.1% |
| Weighted average | 0.562 | 0.787 | 0.436 | 0.7% |
| Statistical | 0.541 | 0.998 | 0.371 | 0.0% |
| Isolation Forest | 0.459 | 0.745 | 0.332 | 0.7% |
| LSTM autoencoder | 0.150 | 0.085 | 0.629 | 39.9% |

The ensemble is precise but misses a lot. Point anomalies are caught almost perfectly (100% recall for the
statistical and stacked models), but **contextual anomalies, which are 60% of the events, are the open
problem**: no model detects more than 23.3% of them at an acceptable false-alarm rate.

### Latency and throughput (Day 25 benchmark)

Measured in-process on 2 CPUs with random-weight LSTMs, so it measures speed and not detection quality.
No Kafka or HTTP hop is included. Source: [docs/slo_report.md](docs/slo_report.md).

| Target | Measured | Status |
|---|---|---|
| p99 latency under 500 ms | 35 ms per event; 954 ms with 32-event batches | Not met when batching |
| Throughput above 500 events/s | 119 events/s (one process, batched) | Not met |
| F1 above 0.8 | 0.644 (stacked, held-out day) | Not met |
| False-positive rate under 15% | 0.2% (stacked, held-out day) | Met |
| Dashboard load under 2 s | Not measured | Needs `make e2e` on a machine with Docker |

The slow part is the LSTM autoencoder's 10 Monte Carlo dropout passes. The proposed fixes (cap the batch
size, run more consumers, cut the passes) are listed in the report and have not been tried yet.
TorchScript was tested and rejected: it changed throughput by less than 1%.

## Project structure

```
src/
  data_simulation/   warehouse, GPS and inventory simulators and the orchestrator
  kafka/             producer, consumer group, windowed aggregation, feature cache, streaming inference
  models/            feature engineering, four detectors, ensemble, evaluator, feedback loop, retraining
  api/               FastAPI app: routers (detection, feedback, models, telemetry), middleware, stores
  dashboard/         Dash app: six pages, shared components, SSE client
  utils/             validated config, structured logging, Prometheus metrics
configs/             config.yaml, Prometheus and Alertmanager rules, Grafana dashboard and provisioning
docker/              Dockerfiles (api, dashboard, simulator), compose files, dev and prod env profiles
notebooks/           01 EDA, 02-05 per-model evaluation, 06 ensemble, 07 final held-out report
scripts/             docker-start.sh, end-to-end test, benchmarks, profiling, API reference generator
tests/               unit/, integration/ (real Kafka via testcontainers), load/ (Locust)
docs/                architecture, ADRs, model cards, API reference, deployment, runbooks, SLO report
```

Dependencies point inward: `api`, `dashboard` and `kafka` depend on `models` and `data_simulation`, which
depend on `utils`. The dashboard talks to the API over HTTP and never imports its internals.

## How it works

Three simulators produce labelled events: temperature and humidity every second per warehouse sensor, a GPS
fix every 10 seconds per vehicle, and stock movements per SKU. A producer wraps each event in an envelope
and publishes it to Kafka keyed by entity, so one sensor, truck or SKU always lands on the same partition
and stays in order. Failed sends are retried with backoff and then written, with the error, to a
dead-letter topic.

The streaming inference engine consumes all three topics. For each event it updates sliding 1, 5 and
15-minute windows per entity, tolerating events up to 30 seconds late, and builds a feature vector of about
30 features: rates of change, z-scores against the entity's own history, distance to the acceptable range,
cyclical time encodings and sensor metadata. The vector goes to four detectors. The statistical detector
combines Z-score, IQR and CUSUM; the Isolation Forest scores the tabular features; the LSTM autoencoder
reconstructs the last 60 steps and flags what it cannot; and the LSTM classifier labels the last 30 steps
as normal, point or contextual. A LightGBM meta-learner combines their scores, and falls back to a
weighted average if it is not available.

A confirmed anomaly becomes an alert with a severity, a recommended action and top contributing features.
Duplicates within five minutes are suppressed and persistent anomalies escalate. Alerts are published to
Kafka, stored, and pushed to the dashboard over Server-Sent Events. Analysts mark alerts as true or false
positives; that adjusts per-entity thresholds at once, recalibrates the ensemble periodically and, if the
feedback pattern shifts, raises a drift alert that can start retraining. A retrained challenger replaces
the champion only if it is clearly better on held-out data.

## Roadmap

1. **Close the SLO gaps.** Key events by entity, run several inference consumers and cut the autoencoder's
   Monte Carlo passes, then re-measure latency, throughput and detection quality.
2. **Fix contextual anomalies.** They are the largest share of events and the weakest result. Candidates are
   richer context features and a sequence model trained specifically for them.
3. **Ship a demo model set.** Register the LSTM classifier (no notebook calls `save` yet) and publish a
   small trained registry so a fresh stack runs the full ensemble.
4. **Real IoT data.** An MQTT-to-Kafka bridge to replace the simulator, then validate on real sensor logs.
5. **Cloud deployment.** The AWS and GCP guides in the deployment docs are designs and have not been
   run. Moving state out of process memory comes first, so the API can scale beyond one replica.

## Contributing

Issues and pull requests are welcome. Before opening one:

```bash
make setup           # virtual environment and pinned dependencies
make format          # black and safe ruff fixes
make lint typecheck  # must pass
make test-unit       # must pass, with at least 85% coverage
```

Keep new modules inside the dependency direction described above and add tests for new behaviour.

## License

Released under the [MIT License](LICENSE).
