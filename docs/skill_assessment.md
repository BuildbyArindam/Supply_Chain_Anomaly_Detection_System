# Skill assessment and learning plan (Day 30)

**How to read this.** The ratings are a first draft written from the evidence in the repository, not
from knowing you. Change any number you disagree with; the two learning plans are built from the
lowest-rated areas that matter most for the roadmap, so if you re-rate, re-pick the gaps.

Scale: **1** aware of it, **2** can follow a tutorial, **3** can build and debug a working version
alone, **4** can design it for production and explain the trade-offs, **5** could teach it and has
run it at scale under real load.

| Area | Rating | Evidence in this project | What holds it back |
|---|---|---|---|
| Data engineering | 3 | Three simulators with seeded ground truth, windowed aggregation (1/5/15 min), a feature engineer shared by training and serving, EDA with KDE/ACF/PACF/MI/PCA | Data was synthetic and clean; no schema evolution, backfills, late or out-of-order data from real devices beyond the 30 s skew tolerance, or a warehouse or lake |
| Streaming systems | 3 | Kafka KRaft, entity-keyed partitions, retry/backoff, dead-letter topic, manual commits, lag metrics, consumer-group tests with a mock broker | Never run under real burst load or rebalance; lag under burst, exactly-once semantics, and stateful scaling (the in-memory cache) are untested; Kafka tuning cells are marked NOT MEASURED |
| Deep learning | 3 | LSTM autoencoder with MC Dropout, BiLSTM + attention classifier, temperature scaling, SMOTE and class weighting, early stopping | Only recurrent models; contextual anomalies unsolved; TorchScript gain "not investigated"; no attention or graph models yet; limited ablation of architecture choices |
| MLOps | 2 | Model registry with hot reload, champion/challenger with promote/reject, rollback manager, drift detector, Prometheus metrics, CI with mypy/black/ruff and a coverage gate | Trained models not in git; the stack starts `degraded`; no experiment tracking service, no automated retrain-validate-deploy pipeline run end to end, no Kubernetes, soak and integration tests never executed |
| System design | 3 | Five ADRs with consequences, graceful degradation to the statistical detector, clean module boundaries, SLOs defined up front | SLOs mostly unmet (1 of 5); throughput cost of the design found late; no capacity model; single-process state; no multi-tenancy or security design |
| Dashboard development | 4 | Six Dash pages, clientside `extendData` live updates, ag-grid with server-side filters, SHAP detail modal, feedback actions, empty-data tests that raised page coverage to 81-93% | Load time never measured (SLO NOT MEASURED); no browser smoke test run; no accessibility or large-data virtualisation work |

Strongest overall: dashboard development and the testing and typing discipline around it. Weakest:
MLOps, then the gap between "works in tests" and "survives production load".

---

## Top two gaps

1. **MLOps and production operation (rated 2).** Roadmap items P0-0 and P0-2 both need it, and it is
   where the evidence is thinnest: the pieces exist in code but were never run as a system.
2. **Deep learning for time-series anomaly detection beyond LSTMs (rated 3, but the limiting skill for
   the project's hardest open problem).** Contextual anomalies are 60% of the anomalous events and no
   model finds more than 23.3% of them. P1-1 and P1-2 need attention and graph models and, more
   importantly, evaluation judgement.

(Streaming at scale is a close third; the first plan's Kubernetes and KEDA weeks cover its main
risk, consumer scaling.)

---

## 30-day plan 1: MLOps and production operation

Time budget about 2 hours on weekdays, 4 hours on weekend days. Every week ends with something that
runs and is committed.

**Week 1: make the system reproducible.**
- Days 1-2: install Docker locally; run `make e2e` and the 30-minute soak from
  `docs/final_validation_report.md`; record every failure in an issue.
- Days 3-4: write a `train_and_register.py` that trains all members on a seeded simulated day in under
  five minutes and registers them; make a fresh `docker compose up` leave the `degraded` state.
- Day 5: add MLflow (or Weights & Biases) tracking to the training script: parameters, metrics, model
  artifact, dataset seed.
- Days 6-7: read the MLflow model-registry docs and Google's "Hidden Technical Debt in Machine Learning
  Systems" paper; list which debts this repository has.

**Week 2: automate the model lifecycle.**
- Days 8-10: GitHub Actions workflow: train on schedule, evaluate on a held-out day, fail if F1 or
  FP rate regresses against the champion, upload the candidate as an artifact.
- Days 11-12: wire the existing champion/challenger promote/reject to that workflow's output; test
  the rollback manager by forcing a bad promotion.
- Days 13-14: add data-quality checks (Great Expectations or Pandera) at the Kafka consumer boundary;
  send failures to the dead-letter topic.

**Week 3: deploy on Kubernetes.**
- Days 15-16: work through the official Kubernetes basics tutorial on a local `kind` or `minikube`
  cluster.
- Days 17-19: write the Helm chart for API, dashboard and simulator; model registry on a persistent
  volume; readiness probes tied to model load.
- Days 20-21: deploy Kafka with the Strimzi operator; run the inference consumer as a Deployment.

**Week 4: scale and observe.**
- Days 22-24: install KEDA; scale consumers on lag; generate a burst with the simulator at 10x speed;
  record scale-out time and any duplicate or missed alerts after a rebalance.
- Days 25-26: Grafana dashboards and Alertmanager rules for lag, p99 latency, drift alerts and
  model-degraded state.
- Days 27-28: write a runbook (what to do when lag grows, when a model is rolled back, when the
  registry is empty).
- Days 29-30: write up measured results; close the P0-0 NOT MEASURED rows.

**Done means:** a fresh clone reaches a healthy, non-degraded stack with one command; a scheduled
workflow produces a gated candidate model; consumers scale on lag under a recorded burst test.

**Resources:** Kubernetes documentation (tutorials and HPA); KEDA and Strimzi docs; MLflow docs;
Sculley et al., "Hidden Technical Debt in Machine Learning Systems" (NeurIPS 2015); Chip Huyen,
*Designing Machine Learning Systems*; Google's "Rules of Machine Learning".

**Books and courses (named):** Chip Huyen, *Designing Machine Learning Systems* (O'Reilly), chapters
on deployment, monitoring and continual learning; Burns, Beda and Hightower, *Kubernetes: Up and
Running* (O'Reilly); DataTalks.Club **MLOps Zoomcamp** (free, covers MLflow, orchestration and
monitoring); the **Full Stack Deep Learning** course (deployment and monitoring lectures).

**Capstone project ideas:** (a) an automated champion/challenger pipeline that retrains nightly on the
simulator, gates on held-out F1, and promotes through the existing registry; (b) a chaos test that
kills the broker and a consumer pod mid-burst and records duplicate and missed alerts; (c) a one-page
"production readiness review" of this repository scored against Google's ML Test Score rubric.

---

## 30-day plan 2: deep learning for time-series anomaly detection

Same time budget. The thread running through it is evaluation honesty: every model is scored with raw
and point-adjusted F1, and thresholds are chosen without test labels at least once.

**Week 1: evaluation first.**
- Days 1-2: read Wu and Keogh (TKDE) and Kim et al. (AAAI 2022) on benchmark flaws and point
  adjustment; write down which results in this repository they would change.
- Days 3-4: extend `scripts/benchmark_smd.py` with a label-free threshold (validation-error quantile)
  and report it beside the oracle and point-adjusted numbers.
- Days 5-7: add UCR Anomaly Archive datasets (one anomaly per series, scored by whether the top-scoring
  point falls near it) so there is a benchmark that point adjustment cannot inflate.

**Week 2: attention.**
- Days 8-9: read "Attention Is All You Need" and implement a small encoder block from scratch in PyTorch
  (no library layers) to understand shapes and masking.
- Days 10-12: build a Transformer autoencoder on 60-step windows; compare with the LSTM autoencoder on
  SMD machine subsets, with matched parameter counts.
- Days 13-14: read the Anomaly Transformer paper and its reference code; list what differs from your
  Transformer autoencoder (association discrepancy, minimax training).

**Week 3: Anomaly Transformer.**
- Days 15-19: implement the anomaly attention and association-discrepancy loss; train on three SMD
  machines; reproduce the paper's behaviour or document why it did not reproduce.
- Days 20-21: score with raw and point-adjusted F1 and the label-free threshold; compare against the
  existing ensemble members, not only each other.

**Week 4: graphs and the contextual problem.**
- Days 22-24: work through PyTorch Geometric's introductory tutorials; implement a minimal GDN-style
  forecaster on the 5x4 warehouse zone graph.
- Days 25-27: add correlated multi-sensor faults to the warehouse simulator; test whether the graph
  model beats per-sensor models on those faults.
- Days 28-30: run each new model as a candidate ensemble member; measure contextual recall and
  inference cost per event; write the result up, including negative results.

**Done means:** a fifth ensemble member (or a documented reason there is not one), contextual recall
reported for every candidate, and a benchmark table with oracle, label-free and point-adjusted
columns for each model.

**Resources:** Vaswani et al., "Attention Is All You Need"; Xu et al., "Anomaly Transformer" (ICLR
2022); Deng and Hooi, GDN (AAAI 2021); Wu and Keogh (IEEE TKDE); Kim et al. (AAAI 2022); the TSB-UAD
benchmark and its paper; PyTorch Geometric tutorials; Sebastian Raschka's and Andrej Karpathy's public
from-scratch transformer walkthroughs.

**Books and courses (named):** Stanford **CS224W: Machine Learning with Graphs** (lectures on GNNs and
message passing); fast.ai **Practical Deep Learning for Coders** (part 2 for from-scratch
implementation habits); Andrej Karpathy's **Neural Networks: Zero to Hero** (the transformer
lectures); Hyndman and Athanasopoulos, *Forecasting: Principles and Practice* for baselines to beat.

**Capstone project ideas:** (a) a reproducible benchmark notebook that runs every ensemble member on
SMD and a UCR subset and prints raw, point-adjusted and label-free-threshold F1 side by side; (b) a
correlated-fault generator for the warehouse simulator plus a test that a graph model beats a
per-sensor model on it; (c) a cascade detector (statistical gate, then expensive members) with a
latency-versus-F1 curve.
