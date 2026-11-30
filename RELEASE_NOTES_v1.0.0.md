# v1.0.0: Real-Time Supply Chain Anomaly Detection

The first release. Simulated warehouse-sensor, vehicle-GPS and inventory events stream through Kafka, an
ensemble of four detectors scores every event, and alerts reach analysts through an API and a six-page
dashboard. Analyst feedback tunes the thresholds and can trigger retraining.

All detection results come from simulated data, so they show how the models compare with each other, not
how they would perform on real sensors.

## Five key achievements

1. **An ensemble that beats its parts.** The LightGBM-stacked ensemble reaches F1 0.644 on a held-out
   simulated day (24,888 scored events), against 0.576 for the best single model, with a 0.2% false-positive
   rate and 0.930 precision.
2. **Kafka done properly.** Entity-keyed partitions keep each sensor ordered, failed messages retry with
   exponential backoff and then go to a dead-letter topic, offsets commit manually, and per-partition lag is
   exported to Prometheus.
3. **A feedback loop that closes.** False-positive verdicts adjust per-entity thresholds at once,
   recalibrate the meta-learner, feed a Page-Hinkley drift detector and can trigger retraining, with a
   rollback manager watching every promotion.
4. **Tested and gated.** 1,357 unit tests at 95% coverage against an 85% CI gate, with ruff, black and mypy
   clean on the source.
5. **Runs anywhere you can run Docker, and without it.** One Compose file starts the full stack (Kafka,
   API, dashboard, Prometheus, Alertmanager, Grafana). A new `DEMO_MODE=true` runs the simulator inside the
   API process with no broker, and a Render blueprint hosts it.

## Known limitations

- Contextual anomalies, 60% of the simulated anomalous events, are the open problem: no model detects more
  than 23.3% of them at an acceptable false-alarm rate.
- Of five service-level objectives, one is met (false-positive rate). F1 above 0.8, throughput above 500
  events/s and p99 latency under 500 ms with 32-event batches are not met, and dashboard load time is not
  measured. Details and proposed fixes are in [docs/slo_report.md](docs/slo_report.md).
- Trained models are not stored in git. A fresh stack serves the statistical detector only and `/health`
  reports `degraded` until a model registry is loaded ([DOCKER.md](DOCKER.md)).

## Assets

- `docker-compose.full.yml`: the full-stack Compose file, attached for reference. It builds the images
  from the source tree and reads `docker/.env.*`, so run it from a checkout of this tag:
  `docker compose -f docker/docker-compose.full.yml up -d --build`.

Documentation: https://buildbyarindam.github.io/Supply_Chain_Anomaly_Detection_System/

Full list of changes: [CHANGELOG.md](CHANGELOG.md).
