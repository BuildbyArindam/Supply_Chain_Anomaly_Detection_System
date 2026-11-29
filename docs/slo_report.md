# SLO compliance report (Day 25)

| SLO Name | Target | Measured | Status |
|---|---|---|---|
| Detection latency p99 | < 500 ms | 954 ms (batched); 35 ms (single) | FAIL |
| Throughput | > 500 events/s | 119 events/s | FAIL |
| F1 score | > 0.8 | - | NOT MEASURED |
| False-positive rate | < 15% | - | NOT MEASURED |
| Dashboard load | < 2 s | - | NOT MEASURED |

## How each number was obtained

- **Detection latency p99**: in-process scoring only, no Kafka/HTTP; per-event path and 32-event batches
- **Throughput**: one process, best scenario (eager_batched)
- **F1 score**: needs trained models
- **False-positive rate**: needs trained models
- **Dashboard load**: run scripts/e2e_integration_test.py (Docker)

Benchmarks ran on 2 CPUs, torch 2.15.0+cu132, with random-weight LSTMs: they measure speed, not detection quality.

## SLOs not met, and proposed fixes

- **Detection latency p99** (FAIL): A batch of 32 takes about 279 ms to score and every event in it completes with it. Cap the batch size (smaller batches finish sooner; not yet measured) and add consumers so queues stay shallow.
- **Throughput** (FAIL): One process scores 119 events/s; reaching 500 needs about 4.2x. Options, none yet measured: (1) run more inference consumers in the group, up to the topic's partition count, which needs events keyed by entity so each entity's window stays on one consumer (not verified) and as many free cores; (2) cut the autoencoder's 10 MC Dropout passes, its largest cost once batched (see Findings), and re-check that detection quality holds.
- **F1 score** (NOT MEASURED): train models (registry is empty in the compose stack) and run the evaluator
- **False-positive rate** (NOT MEASURED): train models (registry is empty in the compose stack) and run the evaluator
- **Dashboard load** (NOT MEASURED): run scripts/e2e_integration_test.py (Docker)

## Findings

- **Per-event scoring: 49 events/s.** Share of wall time by member: statistical 0%, isolation_forest 49%, lstm_autoencoder 36%, lstm_classifier 12%. The Isolation Forest is the single largest cost because scikit-learn pays a fixed overhead on every call; the two LSTMs together are about half.
- **Batching 32 events (`inference.batch_scoring_min_events`): 119 events/s, +144%**, with identical verdicts. Share of wall time now: statistical 1%, isolation_forest 19%, lstm_autoencoder 60%, lstm_classifier 16%. The LSTM autoencoder (10 MC Dropout passes) is the bottleneck after batching, so the answer to *is LSTM inference the bottleneck* is no per-event and yes once the Isolation Forest is batched.
- **TorchScript is not adopted**: end-to-end throughput change -0.8% per event and -0.2% batched against the 20% bar; isolated LSTM forward speedups (lstm_autoencoder: 6% at best; lstm_classifier: 9% at best). Traces are verified against eager before use, and `inference.torchscript` stays `false`. Why tracing gains so little was not investigated.

## Not run in this environment

The environment these changes were written in has no Docker daemon, so the following were written but **not executed**. Nothing below was measured:

- Full-stack run (`make e2e`): DLQ, consumer lag, detection rate vs ground truth, dashboard load times, Grafana data. The dashboard SLO row stays NOT MEASURED until it runs.
- py-spy on the API container under Locust load (`make profile`): no API profile was taken, so HTTP handling is unprofiled. The only profile is of the benchmark process (`reports/pyspy_inference_batched.collapsed`); it is dominated by the per-event warm-up, where `IsolationForest.score_samples` holds about 57% of non-idle samples.
- Consumer lag during a burst (`make kafka-lag`).
- Kafka before/after latency for each tuned setting (`make bench-kafka`); `configs/kafka_tuning.md` marks every cell NOT MEASURED.
- F1 and false-positive rate: the compose model registry starts empty, so the stack scores statistically only. Train and register models, then write `reports/detection_quality.json` and rerun `make slo-report`.

