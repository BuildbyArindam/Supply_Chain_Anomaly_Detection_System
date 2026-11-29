# Model card: Statistical detector

Code: `src/models/statistical_detector.py` · Notebook: `notebooks/02_statistical_baseline_eval.ipynb`

## Model description

`UnifiedStatisticalDetector` runs three online detectors on every reading and merges their scores.
None of them needs a training artefact, so this is the detector that keeps working when the model
registry is empty.

| Part | What it does | Parameters in `configs/config.yaml` |
|---|---|---|
| `ZScoreDetector` | Z-score against a running per-entity mean and standard deviation (Welford's algorithm), with per-zone and per-hour-of-day adaptation | `zscore_threshold: 3.0` |
| `IQRDetector` | Rolling inter-quartile fences over the last N samples, with a separate bin per hour of day, which is what lets it flag contextual anomalies | `iqr_window: 1000`, `iqr_multiplier: 1.5` |
| `CUSUMDetector` | Upper and lower cumulative sums of deviation, reset after an alarm with a cool-down | `cusum_k: 0.5`, `cusum_h: 5.0`, `cusum_cooldown_s: 60` |
| Merge | Weighted blend of the three scores, with a vote threshold | `z_weight: 0.4`, `iqr_weight: 0.3`, `cusum_weight: 0.3` |

Every detector reports a score where 0.5 is its own decision boundary. Each returns an
`AnomalyScore` carrying the contributing detectors, so an alert can say *why* it fired (a Z-score, an
IQR fence or a CUSUM drift).

!!! warning "The evaluated settings are not the deployed settings"
    All notebooks (02, 03, 06, 07) evaluate `UnifiedStatisticalDetector.production()`:
    Z-score 3.5, IQR multiplier 2.5, CUSUM k 0.75 / h 10, vote threshold 0.25. The service builds its
    detector from `configs/config.yaml` through `build_statistical_detector()` in `src/api/service.py`,
    which uses the values in the table above (Z-score 3.0, IQR 1.5, CUSUM k 0.5 / h 5.0). The numbers
    on this page describe the `production()` settings. The default settings are noisier: in notebook
    02 they produced 16.7 false-alarm incidents per entity-day for the combined detector. Bring the
    config in line with `production()` before relying on these numbers, or re-evaluate the configured
    values.

## Intended use

- The always-on first line: cheap (0.03 ms per reading), explainable, and independent of any model
  file. It is the only detector that scores a reading before an entity has any warm history.
- Catching sudden spikes and gradual drift in a single signal per entity.
- The fallback when neural models are missing, corrupt or warming up. `/health` reports `degraded`
  in that case.
- An input to the stacking ensemble, which is where its limits on contextual anomalies are
  compensated.

Not intended for: judging a reading by its relationship to other signals, or anything that needs
more than one number per entity.

## Training data

There is nothing to train. The detectors learn online from the stream: after a restart the baselines
start empty and are rebuilt. The `production()` settings were tuned in notebook 02 on one simulated
day (seed 0) and validated on a second (seed 1), choosing the setting with the best F1 subject to at
most 3 false-alarm incidents per entity per day.

Notebook 02 uses a self-contained simulation that mimics the repository simulator's signals (6
entities, 30-second sampling, a diurnal cycle with AR(1) noise, three warm-up days and one scored
day of 17,280 readings, 6.6% anomalous). Notebooks 03 and later use the real simulator.

## Evaluation results

**Notebook 02, scored day, default settings** (per-reading metrics; precision is per type against
normal readings):

| Detector | Pooled precision | Pooled recall | Pooled F1 | Event recall (collective / contextual / point) | False-alarm incidents per entity-day |
|---|---|---|---|---|---|
| Z-score | 0.889 | 0.472 | 0.617 | 100% / 100% / 96.7% | 8.5 |
| IQR | 0.991 | 0.289 | 0.448 | 83.3% / 96.7% / 88.3% | 0.3 |
| CUSUM | 0.397 | 0.742 | 0.517 | 100% / 100% / 56.7% | 9.5 |
| Unified | 0.403 | 0.795 | 0.535 | 100% / 100% / 96.7% | 16.7 |

The unified detector with default settings is sensitive and noisy. Tuning moved the settings to Z 3.5,
IQR 2.5 and CUSUM k 0.75 / h 10 with a vote threshold of 0.25; on the tuning day this gave F1 0.674
(precision 0.649, recall 0.702).

**Notebook 07, final held-out day** (`production()` settings, threshold 0.505 chosen on segment B):

| Metric | Value |
|---|---|
| F1 | 0.541 |
| Precision | 0.998 |
| Recall | 0.371 |
| False-positive rate | 0.0% (6.4% at the default 0.5 boundary) |
| Event recall | 39.1% |
| Point recall / F1 | 100% / 0.999 |
| Contextual recall | 3.8% |
| Collective recall | 10.5% |
| Latency | 0.03 ms per reading |

Median detection delay in notebook 02 was 0 minutes for point and contextual events and 7.8 minutes
for collective drifts (the unified detector).

## Limitations

- **Blind to context beyond the hour of day.** At the tuned threshold, contextual recall is 3.8%.
  Everything the hour-of-day bins cannot express is missed.
- **One signal at a time.** There are no cross-signal checks. Temperature and humidity at the same
  sensor are judged separately.
- **The threshold matters a lot.** At the default 0.5 boundary the false-positive rate is 6.4%; at
  the tuned 0.505 it is 0.0%. The score distribution is steep around the boundary.
- **Slow drift detection.** CUSUM needs the drift to accumulate; the median delay was about 8 minutes
  in notebook 02.
- **Warm-up.** The baselines need history; after a restart they start empty.
- **Tuned on simulated data** with a specific noise model. Re-tune on real data before relying on
  the exact numbers.

## Bias considerations

- **Per-entity baselines inherit the entity's history.** If a sensor was already drifting when the
  detector started, the drifted state becomes its normal. CUSUM can then miss the ongoing fault.
- **Zone and hour adaptation.** Entities and zones with little data have noisier baselines and
  therefore different false-alarm rates. Neither the notebook nor the code reports error rates per
  zone, so the size of this effect is unknown.
- **Feedback can shift behaviour per entity.** The feedback loop raises an entity's threshold after
  repeated false positives, which trades recall on that entity for fewer alerts. The loop caps the
  total raise at 0.3.
- **No demographic data is involved.** The inputs are sensor, vehicle and inventory signals.
  Fairness concerns here are about unequal treatment of sites and equipment, not of people.
