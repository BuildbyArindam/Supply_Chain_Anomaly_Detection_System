# Model card: Isolation Forest

Code: `src/models/isolation_forest_detector.py` · Notebook: `notebooks/03_isolation_forest_eval.ipynb`
· Tuned parameters: `configs/isolation_forest_best_params.json`

## Model description

`IsolationForestDetector` wraps scikit-learn's `IsolationForest` and scores the **whole engineered
feature vector** of an entity (30 features for a warehouse sensor): rolling statistics, rates of
change, Z-scores against a baseline, distance to the acceptable range, clock encodings, sensor age,
zone one-hots, the entity's 7-day anomaly rate and a reliability score. The raw score (more negative
means more anomalous) is normalised to 0-1, with 0.5 at the decision boundary.

| Setting | Config default | Tuned (Optuna) |
|---|---|---|
| `n_estimators` | 200 | 201 |
| `contamination` | 0.01 | 0.0194 |
| `max_features` | 1.0 | 0.732 |
| `max_samples` | 1.0 | 0.641 |

- **Streaming update.** A reservoir of the most recent 5,000 vectors is refitted every 1,000 scored
  vectors (`reservoir_size`, `refit_every`).
- **Explanations.** `IsolationForestExplainer` computes SHAP values and returns the top contributing
  features, which the dashboard shows in the alert detail modal.
- **Tuning.** 50 Optuna trials (TPE sampler, `MedianPruner`; 22 complete, 28 pruned), maximising
  pooled binary F1 on a validation period. The Optuna importance analysis put `contamination` at
  0.71 of the effect, `max_samples` at 0.20, `n_estimators` at 0.06 and `max_features` at 0.03.

## Intended use

- A cheap detector of **point** anomalies that uses all features at once (0.008 ms per event).
- An input to the stacking ensemble, where it contributes a score, a confidence and SHAP-based
  explanations.
- Not intended as a standalone detector of contextual or collective anomalies.

## Training data

Simulated warehouse sensors (12 sensors), built through the production feature path (simulator,
windowed aggregator, feature engineer), so training and serving share code. Notebook 03 protocol:

| Segment | Period (UTC) | Rows | Anomaly rate | Used for |
|---|---|---|---|---|
| Warm-up / train | 22:00-23:00 | 43,200 | 2.5% | Initial fit (a uniform sample of up to 5,000 rows) |
| Validation | 23:00-01:30 | 108,000 | 5.0% | Optuna tuning |
| Test | 01:30-05:30 | 172,800 | 6.3% | All reported numbers |

The forest is unsupervised: it is fit on unlabelled rows, and labels are used only for tuning and
evaluation. The warm-up hour contains no contextual anomalies, so the model has to catch them
without ever having seen one. The tuned parameters in the JSON file were found on the notebook 03
data (seed 7); the final held-out evaluation in notebook 07 used a contamination of 3%.

## Evaluation results

**Notebook 03 test period, tuned model, static fit after warm-up:**

| Type | Events/rows | Precision | Recall | F1 | AUC-ROC | AUC-PR |
|---|---|---|---|---|---|---|
| Point | 3,351 | 0.677 | 0.974 | 0.799 | 0.998 | 0.931 |
| Contextual | 6,786 | 0.140 | 0.037 | 0.059 | 0.750 | 0.115 |
| Collective | 824 | 0.074 | 0.152 | 0.100 | 0.744 | 0.040 |
| All | 10,961 | 0.700 | 0.332 | 0.451 | 0.826 | 0.484 |

- Tuning raised validation F1 from 0.386 to 0.478 and test F1 from 0.369 to 0.451. The test gain
  came mostly from contextual and collective recall; point F1 fell slightly (0.813 to 0.799).
- Tuning also raised false alarms: 118.5 false-alarm incidents per sensor-day against 22.5 for the
  defaults.
- Against the statistical baseline on the same rows, the forest has higher F1 (0.451 against 0.384)
  but about 3.5 times more false-alarm incidents per sensor-day (118.5 against 34.0).
- **Notebook 07, final held-out day:** F1 0.459, precision 0.745, recall 0.332, false-positive rate
  0.7%, event recall 35.1%; recall 92.8% on point, 1.7% on contextual and 6.7% on collective
  anomalies.

**Static against streaming.** A model frozen after the warm-up (F1 0.451) beat the streaming
reservoir refit (F1 0.413). A variant that kept freshly flagged vectors out of the reservoir was
worse again (F1 0.352, flag rate 18%) and was turned off by default. The streaming refit is
therefore available, but notebook 03 does not show it helping.

## Limitations

- **Weak on contextual and collective anomalies** (1.7% and 6.7% recall on the final day), because a
  single feature vector of a plausible value at an odd hour looks ordinary.
- **Sensitive to `contamination`**, which carries most of the tuning effect. A higher value raises
  recall and false alarms together.
- **Drifting input.** The warm-up hour is evening; the test period is the small hours, and the
  readings follow a daily cycle. A model fitted on an hour of data sees increasingly unfamiliar
  inputs.
- **A small reservoir (5,000) refit every 1,000 vectors** is an untested compromise: refits took
  part of the 1,356 vectors per second throughput in the benchmark.
- **Tuning data and test data come from the same generator**, so tuned values are optimistic for
  real data.
- The reported config default (`contamination: 0.01`) differs from the tuned value (0.0194) stored in
  `isolation_forest_best_params.json`. `best_params_path` in the config points at that file; check
  which values a deployed registry entry was trained with.

## Bias considerations

- **Majority behaviour defines normal.** An isolation forest treats rare feature vectors as
  anomalous. Equipment, zones or sensors that are legitimately unusual (a cold-storage sensor next to
  mostly ambient ones) can be flagged more often. Per-zone and per-sensor error rates are not
  reported in the notebook.
- **Tabular context features can encode history.** `anomaly_rate_7d` and `reliability` make a
  sensor with a history of alerts more likely to be scored as unusual. The `reliability` feature is
  updated from analyst feedback, so analyst behaviour feeds back into the score.
- **The warm-up window decides what is normal.** If the hour used for fitting is unrepresentative
  (a holiday, a night shift), the model's idea of normal is biased until the next refit.
- **No personal data is used.**
