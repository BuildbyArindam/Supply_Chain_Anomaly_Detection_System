# ADR-002: Ensemble of four detectors (instead of one best model)

- **Status:** Accepted
- **Recorded:** 2026-11-29 (Day 26). The decision was taken on Day 12 and confirmed on Day 13.
- **Related:** [Model cards](../model_cards/index.md), `notebooks/06_ensemble_evaluation.ipynb`,
  `notebooks/07_full_evaluation_report.ipynb`

## Context

The simulator injects three kinds of anomaly, and each is hard for a different kind of model:

- **Point** anomalies are sudden spikes outside the acceptable range.
- **Contextual** anomalies are readings that look plausible but are wrong for the time of day.
- **Collective** anomalies are gradual drifts where every single reading looks unremarkable.

A Z-score sees spikes. A CUSUM sees drift. An Isolation Forest judges a whole feature vector. An
LSTM autoencoder judges the shape of a minute of data. A supervised LSTM classifier learns what a
labelled spike or contextual event looks like. No single one of these covers all three types.

## Decision

Run four detectors in parallel (statistical, Isolation Forest, LSTM autoencoder, LSTM classifier)
and combine their scores with a stacking meta-learner (LightGBM). The meta-learner's input is ten
numbers: the four scores, the four confidences, the entity's historical anomaly rate and the hour
of day. If the meta-learner is not fitted, or fewer than the minimum number of members report, fall
back to a weighted average (statistical 0.2, Isolation Forest 0.3, LSTM autoencoder 0.25, LSTM
classifier 0.25), re-normalised over the members that did report.

## Rationale

The final held-out evaluation (`notebooks/07_full_evaluation_report.ipynb`, one simulated day,
1,384 anomalous rows, thresholds chosen on a separate day) supports the decision:

| Model | F1 | Precision | Recall | False-positive rate | Event recall |
|---|---|---|---|---|---|
| **Stacked (LightGBM)** | **0.644** | 0.930 | 0.492 | 0.2% | 51.7% |
| LSTM classifier | 0.576 | 0.947 | 0.414 | 0.1% | 43.6% |
| Weighted average | 0.562 | 0.787 | 0.436 | 0.7% | 45.9% |
| Statistical | 0.541 | 0.998 | 0.371 | 0.0% | 39.1% |
| Isolation Forest | 0.459 | 0.745 | 0.332 | 0.7% | 35.1% |
| LSTM autoencoder | 0.150 | 0.085 | 0.629 | 39.9% | 64.4% |

- The stacker ranks first on weighted F1, F1, point-adjusted F1, AUC-PR (0.736) and AUC-ROC
  (0.928).
- It is the only model that met all three production constraints set in the notebook: false-positive
  rate at most 1%, event recall at least 50%, and latency at most 50 ms per event.
- The gain comes from the *learned* combination. A plain weighted average of the same four scores
  scored F1 0.562 with three times the false-alarm rate.
- The LSTM autoencoder is unusable alone (39.9% false-positive rate, AUC-PR 0.078) but adds signal
  as a stacker input, so keeping it in the ensemble is justified by the stacker's result, not by the
  autoencoder's own score.
- Each model is better at one thing: the statistical detector is near-perfect on point anomalies
  (F1 0.999, no false positives, 0.03 ms per reading), while the stacker has the best F1 on
  contextual (0.359) and collective (0.237) anomalies.

The meta-learner is fitted on held-out labelled data that the base detectors never saw (20% by
default), with 5-fold cross-validation grouped by sensor. Fitting it on the base detectors' own
training data would teach it to trust whichever detector memorised that data.

## Consequences

**Positive**

- The system degrades gracefully. The statistical detector needs no artefact, so the service keeps
  alerting when no trained model is available (`/health` then reports `degraded`).
- A member that is warming up or fails produces `NaN`, which LightGBM handles natively; the
  meta-learner is trained with random member dropout for the same reason.
- The ensemble can be recalibrated from analyst feedback without retraining the LSTMs.

**Negative**

- **Cost.** Scoring through all four members costs about 1 ms per event in the notebook and was
  measured at 49 events/s per event and 119 events/s batched in the Day 25 benchmark (2 CPUs,
  random-weight LSTMs). This misses the 500 events/s target; see the [SLO report](../slo_report.md).
- **Quality is still below target.** F1 0.644 on the simulator is below the 0.80 F1 SLO. The
  largest remaining gap is contextual anomalies: they are 60% of the events and the best recall on
  them is 23.3%.
- More moving parts: four models to version, a meta-learner to recalibrate, and four sets of
  failure modes.
- The evidence is one simulation per segment with no confidence intervals. The notebook says
  differences of a few points between neighbouring models should not be over-read; the gap between
  the stacker and the rest is the credible part.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Single best model (the LSTM classifier) | Second place on F1 and cannot detect collective drift (recall 15.2%). |
| Statistical detector only | Excellent on point anomalies, but contextual recall is 3.8% and collective recall 10.5%. Kept as the always-on fast path and as the fallback. |
| Weighted average only | Simple and needs no held-out data, but 8 F1 points worse than the stacker with three times the false-alarm rate. Kept as the degraded mode. |
