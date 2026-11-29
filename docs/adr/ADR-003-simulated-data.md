# ADR-003: Simulated data with ground-truth labels (instead of unsupervised-only on real data)

- **Status:** Accepted
- **Recorded:** 2026-11-29 (Day 26). The decision was taken on Days 2 and 3 when the simulators were built.
- **Related:** `reports/eda/eda_findings.json`, `notebooks/01_eda_supply_chain.ipynb`

## Context

The project needs labelled anomalies to train and honestly evaluate detectors, and a repeatable
data source that anyone can run without access to a real supply chain. Real warehouse, vehicle and
inventory data with trustworthy anomaly labels is not available. Real data that is available is
usually unlabelled, so the only option on it is an unsupervised method that can be neither
validated nor compared on precision and recall.

## Decision

Generate synthetic data with three simulators (warehouse sensors, vehicle GPS, inventory) that
inject point, contextual and collective anomalies at configured rates and attach the ground truth
to every record (`is_anomaly`, `anomaly_type`). The labels travel next to the features and are never
inputs to any model.

Default rates (from `configs/config.yaml`): warehouse 2% point, 1% contextual, 0.5% collective;
vehicle 2% anomaly rate; inventory 1% anomaly rate. The simulation is seeded (`seed: 42`), and
training, tuning and test sets use different seeds and different simulated days.

## Rationale

- **Evaluation needs labels.** F1, precision, recall, time-to-detect and per-type recall can only be
  computed against ground truth. Notebook 07 reports all of them on a held-out day.
- **Supervised and unsupervised models can sit side by side.** The LSTM classifier needs labels. The
  autoencoder and Isolation Forest do not, and are trained on normal data only (autoencoder) or
  unlabelled data (forest), with the labels used only for selection and evaluation.
- **Repeatability.** Seeded runs make notebooks, tests and the demo deterministic.
- **Speed.** The offline dataset builder runs the production path (simulator, windowed aggregator,
  feature engineer) at roughly 10,000 events per second, so large training sets are cheap.
- **Same code for training and serving.** Because the offline data is built with the production
  feature path, there is no train/serve skew.

The class balance of the 24-hour EDA run (seed 42) shows what the models face:

| Source | Rows | Anomaly rate | Point | Contextual | Collective |
|---|---|---|---|---|---|
| Warehouse | 1,036,800 | 3.37% | 19,842 | 10,051 | 5,091 |
| Vehicle | 43,200 | 2.19% | 600 | none | 344 |
| Inventory | 216,098 | 0.87% | 1,243 | 647 | none |

## Consequences

**Positive**

- Every metric in the [model cards](../model_cards/index.md) is computed against exact labels.
- The pipeline can be demonstrated end to end with one command and no external data.

**Negative**

- **Results describe the simulator, not real sensors.** The same generator produces the training
  and test data (with different seeds). Every notebook says so, and the numbers should be read as
  relative guidance. They do not predict performance on real data.
- **The simulator defines the problem.** Contextual anomalies exist only between 00:00 and 05:00 by
  construction, point anomalies last 1-5 readings, and collective anomalies are linear drifts over
  10-30 readings. A model can learn the generator's habits, such as the daily cycle and the
  off-hours window.
- **Anomalies are short.** Most events last one or two scored rows, so metrics such as mean time to
  detect and point-adjusted F1 barely discriminate between models here (notebook 07).
- **Coverage is small.** The default configuration has 2 warehouses, 3 zones, 12 sensors, 5 vehicles
  and 50 SKUs.
- **Label noise is absent.** Real analysts disagree and real labels are late and incomplete. The
  feedback loop is designed for that, but the simulator does not exercise it realistically.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Unsupervised-only on public or real data | No ground truth for the three anomaly types, so quality could not be measured or compared. Day 30's plan includes running the ensemble on a public benchmark (SMD or UCR) as a check on how it behaves outside the simulator; that comparison has not been run yet. |
| Public labelled benchmark as the main dataset | These are mostly server-metric or generic time series and do not have the warehouse, GPS and inventory structure the system is built around. |
| Hand-label a small real dataset | Not available for this project. |
