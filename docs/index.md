# Supply Chain Anomaly Detection

A real-time system that watches three streams from a supply chain (warehouse temperature and
humidity sensors, vehicle GPS, inventory movements), scores every event with an ensemble of four
detectors, and turns anomalies into severity-ranked alerts that analysts can confirm or reject. The
analysts' answers feed back into the detection thresholds and the ensemble.

The data is simulated, with ground-truth labels, so every result in these pages is a comparison
between models on the simulator and not a prediction for real sensors
([ADR-003](adr/ADR-003-simulated-data.md)).

```mermaid
flowchart LR
    S["Simulator"] --> K[["Kafka"]] --> P["Stream processor<br/>windows + features"] --> E["Ensemble detector<br/>4 models + stacker"] --> A[("Alert store")] --> D["Dashboard"]
    D -- "analyst feedback" --> E
```

## Where to start

<div class="grid cards" markdown>

- **[Architecture](architecture.md)**: components, data flow, technology choices, failure behaviour and known limits.
- **[Decision records](adr/index.md)**: why Kafka, an ensemble, simulated data, Dash and an in-memory cache.
- **[Model cards](model_cards/index.md)**: what each detector is, how it was trained and tested, and where it fails.
- **[API reference](api_reference.md)**: every endpoint, generated from the running application, with the behaviour the schema cannot show.
- **[Deployment](deployment.md)**: local setup, Docker Compose, and a design for AWS, GCP and on-premise.
- **[SLO report](slo_report.md)** and **[alert runbooks](runbooks/alert_runbooks.md)**: measured performance and what to do when an alert fires.

</div>

## Status at a glance

| Area | State |
|---|---|
| Streaming pipeline (Kafka, windowing, features, inference, alerts) | Built and tested, including a full-stack end-to-end run |
| Detection quality | Stacked ensemble F1 0.644 on a held-out simulated day (target 0.80). Contextual anomalies are the weak spot |
| Latency and throughput | Below the targets with trained models on 2 CPUs; see the [SLO report](slo_report.md) |
| Dashboard, feedback loop, retraining pipeline | Built |
| Cloud deployment | Designed in [Deployment](deployment.md), not yet run |

## Reading order for a reviewer

1. [Architecture](architecture.md) for the shape of the system.
2. [ADR-002](adr/ADR-002-ensemble.md) for the main modelling decision and its evidence.
3. [Model cards](model_cards/index.md) for the honest numbers.
4. [SLO report](slo_report.md) for what is and is not met.
