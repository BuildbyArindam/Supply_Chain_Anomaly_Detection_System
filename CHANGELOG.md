# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-01

First release. The system streams simulated warehouse, vehicle and inventory events through Kafka, scores
them with a four-detector ensemble, serves alerts through an API and a dashboard, and learns from analyst
feedback. All detection results come from simulated data; see
[ADR-003](docs/adr/ADR-003-simulated-data.md).

### Added

- **Data simulation.** Warehouse temperature and humidity, vehicle GPS and inventory movements, with
  injected point, contextual and collective anomalies and ground-truth labels.
- **Kafka pipeline.** KRaft broker, entity-keyed partitions, retry with exponential backoff, a dead-letter
  topic, manual offset commits and per-partition lag exported to Prometheus.
- **Detection.** A statistical detector, an Isolation Forest, an LSTM autoencoder and an LSTM classifier,
  stacked by a LightGBM meta-learner. On the held-out simulated day the stacked model reaches F1 0.644
  against 0.576 for the best single model.
- **Alerting.** Severity levels weighted by business impact, de-duplication with escalation, SHAP top
  features for the Isolation Forest and a recommended action on every alert.
- **Feedback loop.** Analyst verdicts adjust per-entity thresholds, recalibrate the meta-learner, feed a
  Page-Hinkley drift detector and can trigger retraining through a model registry with versioned promotion.
- **FastAPI service** with REST and server-sent events, rate limiting, an optional admin key and an
  OpenAPI reference ([docs/api_reference.md](docs/api_reference.md)).
- **Six-page Dash dashboard**: overview, warehouse, vehicles, inventory, alerts and model health.
- **Observability.** Prometheus metrics, Grafana dashboards, Alertmanager rules and SLO tracking.
- **Packaging.** Docker images and Compose stacks (`docker/docker-compose.full.yml` runs everything),
  GitHub Actions CI with a coverage gate, and a MkDocs site with architecture notes, ADRs and model cards.
- **Demo mode.** `DEMO_MODE=true` runs the simulator inside the API process with no Kafka broker and
  scores `DEMO_PREPOPULATE_SECONDS` (default one hour) of history at start-up. `/health` reports a `demo`
  check.
- **Hosting.** `render.yaml` Render blueprint for the demo, and the `API_CORS_ORIGINS` environment
  variable (comma-separated) so a separately hosted dashboard can reach the API from the browser.
- **Docs publishing.** `.github/workflows/docs.yml` builds the site with warnings as errors and publishes
  it to the `gh-pages` branch from `main`.
- **Screenshots.** `scripts/capture_screenshots.py` and three dashboard screenshots in the README.

### Changed

- Version set to 1.0.0 (package, API and OpenAPI reference).
- The docs navigation includes the one-page summary, case study, demo script and final validation report.

### Known limitations

- **Contextual anomalies are the open problem.** They are 60% of the simulated anomalous events and no
  model detects more than 23.3% of them at an acceptable false-alarm rate.
- **Service-level objectives.** Of the five targets, false-positive rate (0.2% against under 15%) is met.
  F1 (0.644 against above 0.8), throughput (119 against above 500 events/s) and p99 latency with 32-event
  batches (954 ms against under 500 ms) are not met, and dashboard load time has not been measured. See
  [docs/slo_report.md](docs/slo_report.md).
- **Trained models are not in the repository.** A fresh stack serves the statistical detector only and
  `/health` reports `degraded` until a model registry is loaded ([DOCKER.md](DOCKER.md)).
- **The hosted demo is statistical-only and not persistent.** Its alert volume is higher than the trained
  ensemble's, its Model Health page is empty, and state is lost on restart.

[Unreleased]: https://github.com/BuildbyArindam/Supply_Chain_Anomaly_Detection_System/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/BuildbyArindam/Supply_Chain_Anomaly_Detection_System/releases/tag/v1.0.0
