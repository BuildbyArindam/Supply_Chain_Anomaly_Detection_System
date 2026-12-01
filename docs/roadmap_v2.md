# Roadmap v2.0

Priorities follow the order requested for Day 30 (P0 real IoT and Kubernetes, P1 modern models, P2
platform features). One block, **P0-0**, was added because v1.0.0 shipped with measurements missing
and every other item is easier to judge once those exist.

Effort is in focused working days for one engineer who already knows the codebase. Impact is the
outcome expected, stated as a hypothesis to test, not a promise. Resources are primary sources worth
reading before starting.

| ID | Item | Effort | Expected impact | Depends on |
|---|---|---|---|---|
| P0-0 | Close the measurement gaps | 3-4 d | Turns 4 unmeasured SLOs into numbers | none |
| P0-1 | MQTT bridge into Kafka | 5-7 d | Real sensor data enters the system | P0-0 |
| P0-2 | Kubernetes deployment with HPA | 8-12 d | Horizontal scale, self-healing | P0-0, state externalised |
| P1-1 | Anomaly Transformer | 8-10 d | Better contextual / collective recall (to be tested) | benchmark harness |
| P1-2 | Graph neural network across sensors | 10-15 d | Correlated, root-cause-aware alerts | P1-1 optional |
| P2-1 | Multi-tenant support | 10-15 d | More than one customer or site per deployment | P0-2 |
| P2-2 | Forecasting for predictive maintenance | 8-12 d | Warnings before thresholds are crossed | P0-1 |

---

## P0 (critical)

### P0-0. Close the measurement gaps (added)

**Description.** v1.0.0 lists F1, in-stack false-positive rate, dashboard load time, the 30-minute
Docker soak, Testcontainers tests and the browser smoke test as not run, because the build sandbox had
no Docker daemon or browser. HTTP throughput (567 vs 800 req/s) was measured with the load generator
and API sharing two CPUs. Run all of these on a machine with Docker, commit one small trained model
set (or a script that trains it in under five minutes) so the stack leaves `degraded`, and re-run
`make slo-report`. Also try the cascade described in the retrospective (statistical gate first,
expensive members only on suspicious events) against the 500 events/s target.

**Effort.** 3-4 days. **Impact.** Converts four NOT MEASURED rows to PASS or FAIL; tells you whether
throughput needs a better design or just better hardware.

**Learn from.** `docs/slo_report.md` and `docs/final_validation_report.md` (the "Not run" sections are
the task list); Locust documentation on distributed load generation.

**Links.** [Locust docs](https://docs.locust.io) · [MLflow model registry](https://mlflow.org/docs/latest/model-registry.html)

### P0-1. Real IoT integration: MQTT bridge to Kafka

**Description.** Replace the simulators as the only producers. Devices publish to an MQTT broker
(Eclipse Mosquitto or EMQX); a bridge service subscribes, validates against the existing Pydantic
schemas, and produces to the same entity-keyed Kafka topics, with the existing retry and dead-letter
path. Decisions to make early: MQTT QoS level (1 is the usual compromise), mapping topic hierarchy to
entity IDs, device authentication (TLS client certificates), handling of retained messages and
duplicate delivery, and timestamp trust (device clocks versus broker receive time; the 30 s clock-skew
tolerance exists already). Keep the simulator as a first-class producer so the demo mode still works.
First real-data milestone: replay a recorded real or public sensor trace through the bridge and
compare detector behaviour with the simulated baseline.

**Effort.** 5-7 days. **Impact.** The first time the system sees data it was not designed around, which
is also the first honest test of the feature pipeline's assumptions (zones, acceptable ranges,
calibration age).

**Learn from.** MQTT 5 specification (OASIS); Eclipse Mosquitto and EMQX documentation; Confluent's
MQTT source connector and Kafka Connect docs (for the build-versus-buy comparison); HiveMQ's MQTT
Essentials series.

**Links.** [MQTT 5.0 spec](https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html) · [Eclipse Mosquitto docs](https://mosquitto.org/documentation/) · [HiveMQ MQTT Essentials](https://www.hivemq.com/mqtt/)

### P0-2. Kubernetes deployment with HPA

**Description.** Helm chart or Kustomize overlays for the API, dashboard, inference consumers,
simulator and monitoring. Scale inference consumers on Kafka consumer lag, not CPU (CPU is a poor
signal for a consumer that is blocked on the broker): KEDA's Kafka scaler or an HPA on a Prometheus
adapter metric, capped at the topic's partition count. Prerequisite that is easy to underestimate: the
feature cache and windowed aggregator are in-memory (ADR-005), so scaling out needs either sticky
entity-to-consumer assignment with state rebuilt on rebalance, or an external store (Redis). Add
readiness probes tied to model load, a PodDisruptionBudget, resource requests from the P0-0
measurements, and a model-registry volume or object store so pods do not start `degraded`.

**Effort.** 8-12 days. **Impact.** Horizontal throughput toward the 500 events/s target and recovery
from node loss; the real test is whether a rebalance mid-window produces duplicate or missed alerts.

**Learn from.** Kubernetes HPA walkthrough and `autoscaling/v2` docs; KEDA Kafka scaler docs; Strimzi
operator for running Kafka on Kubernetes; Confluent documentation on consumer rebalancing and
static membership.

**Links.** [Kubernetes HPA](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/) · [KEDA Apache Kafka scaler](https://keda.sh/docs/latest/scalers/apache-kafka/) · [Strimzi](https://strimzi.io)

---

## P1 (high)

### P1-1. Transformer-based detection (Anomaly Transformer)

**Description.** Implement the Anomaly Transformer (Xu et al., ICLR 2022) as a fifth ensemble member:
anomaly attention with a learned Gaussian prior, trained with the minimax association discrepancy, and
scored as association discrepancy weighted by reconstruction error. Plug it into the existing member
interface (score, confidence, `NaN` when warming up) so the stacking meta-learner and fallback weights
need only a fifth column. Evaluate it on the SMD harness (`scripts/benchmark_smd.py`) before the
simulator, and report raw F1 next to point-adjusted F1: follow-up work (below) shows the reported gains
of this model are sensitive to the point-adjustment protocol. Watch inference cost: self-attention over
60-step windows is comparable to the LSTM autoencoder, so it must fit the batched-inference budget.

**Effort.** 8-10 days. **Impact.** Hypothesis: better recall on contextual and collective anomalies,
the stack's weakest class (23.3% best contextual recall). Treat as unproven until it beats the stack on
held-out simulated data and on SMD with a protocol that does not use labels to pick thresholds.

**Learn from.** Xu et al., "Anomaly Transformer: Time Series Anomaly Detection with Association
Discrepancy" (ICLR 2022) and its reference code; Kim et al., "Towards a Rigorous Evaluation of Time-Series
Anomaly Detection" (AAAI 2022); Wu and Keogh, "Current Time Series Anomaly Detection Benchmarks Are
Flawed and Are Creating the Illusion of Progress" (IEEE TKDE).

**Links.** [Anomaly Transformer (arXiv 2110.02642)](https://arxiv.org/abs/2110.02642) · [Kim et al., AAAI 2022 (arXiv 2109.05257)](https://arxiv.org/abs/2109.05257) · [Wu and Keogh (arXiv 2009.13807)](https://arxiv.org/abs/2009.13807)

### P1-2. Graph neural network for cross-sensor correlation

**Description.** Model sensors as nodes (edges from physical adjacency such as zone and rack, or
learned from data) and detect anomalies as deviations from graph-conditioned forecasts, as in GDN
(Deng and Hooi, AAAI 2021) or MTAD-GAT (Zhao et al., ICDM 2020). Two product-level benefits beyond
F1: grouping co-occurring alerts into one incident (the current system alerts per entity) and
attributing an incident to a likely source node, which feeds the dashboard's detail panel. Start with
the 5x4 warehouse zone grid already shown in the dashboard heatmap; vehicles and inventory have weaker
natural graphs. Needs a data change first: the simulators inject anomalies per entity, so correlated
multi-sensor faults must be added to the generator, or the model has nothing to learn from.

**Effort.** 10-15 days (including the simulator change). **Impact.** Fewer duplicate alerts per
incident and root-cause hints; detection gains only if correlated faults are present in the data.

**Learn from.** Deng and Hooi, "Graph Neural Network-Based Anomaly Detection in Multivariate Time
Series" (AAAI 2021); Zhao et al., "Multivariate Time-series Anomaly Detection via Graph Attention
Network" (ICDM 2020); PyTorch Geometric documentation.

**Links.** [GDN (arXiv 2106.06947)](https://arxiv.org/abs/2106.06947) · [MTAD-GAT (arXiv 2009.02040)](https://arxiv.org/abs/2009.02040) · [PyTorch Geometric docs](https://pytorch-geometric.readthedocs.io)

---

## P2 (medium)

### P2-1. Multi-tenant support

**Description.** Tenant ID as a first-class key: namespaced Kafka topics or a tenant header with
tenant-keyed partitioning, per-tenant model registries and thresholds, per-tenant feedback stores and
retraining, API authentication that carries the tenant, row-level filtering in every dashboard
callback, and per-tenant rate limits (the current token bucket is global per route). Decide isolation
level up front (shared cluster with logical isolation versus separate deployments for large tenants);
the stacking meta-learner and drift detector are per tenant or the feedback of one customer will
retune another's thresholds.

**Effort.** 10-15 days. **Impact.** Makes the system sellable to more than one site; no accuracy
effect. The main risk is data leakage between tenants through shared caches and shared models.

**Learn from.** AWS SaaS Lens / tenant-isolation whitepapers; Kafka multi-tenancy documentation from
Confluent; OWASP guidance on broken object-level authorisation.

**Links.** [AWS SaaS Lens](https://docs.aws.amazon.com/wellarchitected/latest/saas-lens/saas-lens.html) · [OWASP API1:2023, Broken Object Level Authorization](https://owasp.org/API-Security/editions/2023/en/0xa1-broken-object-level-authorization/)

### P2-2. Advanced forecasting for predictive maintenance

**Description.** Move from "this reading is wrong now" to "this sensor is trending toward failure".
Use probabilistic forecasts (quantile or distributional) per sensor and alert when the forecast
interval crosses an operating limit within a horizon; estimate remaining useful life for equipment
with degradation signatures. Candidate models: a global model such as N-HiTS or the Temporal Fusion
Transformer, against seasonal-naive and ETS baselines (beat these first, or the model is not
earning its cost). Requires labelled failures or run-to-failure traces; the simulator's collective
anomalies are linear drifts, which would flatter a forecaster, so do not benchmark on them alone.
NASA's C-MAPSS turbofan dataset is the usual public starting point for remaining-useful-life work.

**Effort.** 8-12 days. **Impact.** Lead time before incidents; a different product from anomaly
detection, with its own metrics (horizon-wise error, lead time, false-warning rate).

**Learn from.** Hyndman and Athanasopoulos, *Forecasting: Principles and Practice* (free online);
Lim et al., "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting";
Challu et al., "N-HiTS"; Nixtla's `neuralforecast` and `statsforecast` libraries.

**Links.** [Forecasting: Principles and Practice](https://otexts.com/fpp3/) · [TFT (arXiv 1912.09363)](https://arxiv.org/abs/1912.09363) · [N-HiTS (arXiv 2201.12886)](https://arxiv.org/abs/2201.12886) · [neuralforecast](https://github.com/Nixtla/neuralforecast)


---

## Suggested sequence

1. P0-0 (measure what v1.0.0 could not). 2. P0-1 and a first run on real or replayed real data.
3. P1-1 on SMD, then the simulator, to see whether modern models help the contextual weakness.
4. P0-2 once the state-externalisation decision is made. 5. P1-2, P2-1, P2-2 as product direction
dictates. Re-estimate effort after P0-0; every estimate above assumes the stack runs cleanly under
Docker, which this build could not verify.
