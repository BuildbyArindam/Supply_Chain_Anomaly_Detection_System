# Real-Time Supply Chain Anomaly Detection

**Streaming ML system that flags cold-storage faults, route deviations and inventory discrepancies, and learns from analyst feedback.**

## Summary

Warehouse sensor, vehicle GPS and inventory events stream through Apache Kafka. An ensemble of four
detectors scores each event; alerts carry a severity, a recommended action and the features that drove them,
and appear on a live dashboard. Analyst verdicts adjust thresholds, recalibrate the ensemble and can trigger
retraining. Built in 30 days. All data is simulated, with ground-truth labels.

## Architecture

```
Simulators -> Kafka producer (retry + DLQ) -> Kafka topics -> Consumer group
   -> Windowed features (1/5/15 min) -> Feature pipeline
   -> Ensemble: statistical | Isolation Forest | LSTM autoencoder | LSTM classifier -> LightGBM stacker
   -> Severity scoring + de-duplication -> Alert store + anomaly-alerts topic
   -> FastAPI (REST + SSE) -> Dash dashboard (6 pages)
   Feedback loop: thresholds, recalibration, drift detection, champion/challenger retraining
   Monitoring: Prometheus, Grafana, Alertmanager
```

## Key metrics (simulated held-out day, 24,888 events)

| Metric | Value |
|---|---|
| Stacked ensemble F1 / precision / recall | 0.644 / 0.930 / 0.492 |
| False-positive rate | 0.2% |
| Best single model (LSTM classifier) F1 | 0.576 |
| Point-anomaly recall | 100% (statistical and stacked) |
| Per-event scoring latency | 35 ms (in-process) |
| Throughput, one process, batched | 119 events/s (target 500: not met) |
| Batched p99 latency | 954 ms (target 500 ms: not met) |

Open gap: contextual anomalies (60% of events); no model detects more than 23.3% at an acceptable false-alarm rate.

## Technologies

Python 3.12, Apache Kafka (KRaft), PyTorch, scikit-learn, LightGBM, Optuna, SHAP, FastAPI, Pydantic v2,
Dash and Plotly, Prometheus, Grafana, Alertmanager, Docker Compose, pytest, Locust, GitHub Actions, MkDocs.
About 32,000 lines of source and 19,000 of tests, a nine-service Docker stack, five decision records and four model cards.

**Code and docs:** https://github.com/BuildbyArindam/Supply_Chain_Anomaly_Detection_System | **Author:** Arindam Mahapatra
