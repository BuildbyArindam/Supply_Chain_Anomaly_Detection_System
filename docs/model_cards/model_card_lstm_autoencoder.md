# Model card: LSTM autoencoder

Code: `src/models/lstm_autoencoder.py` · Notebook: `notebooks/04_lstm_autoencoder_training.ipynb`

## Model description

A sequence autoencoder, written in PyTorch, that learns to reconstruct windows of **normal** data. A
window it reconstructs badly is treated as anomalous. It is meant for **collective** anomalies, the
gradual drifts where no single reading looks wrong.

| Part | Detail (from `configs/config.yaml`) |
|---|---|
| Input | `(batch, 60, n_features)`: 60 consecutive feature vectors of one entity |
| Encoder | 2 stacked LSTM layers, hidden sizes 64 and 128, with LayerNorm after each |
| Bottleneck | Variational, width `latent_dim: 32`, regularised by a KL term |
| Decoder | 2-layer LSTM that rebuilds the sequence from the latent vector |
| Dropout | 0.2 |
| Loss | MSE reconstruction + `0.1 ×` KL divergence |
| Optimiser | Adam, learning rate 1e-3, `ReduceLROnPlateau`, gradient clipping at norm 1.0 |
| Schedule | Max 100 epochs, early stopping with patience 10 on validation loss, batch size 64 |
| Threshold | Mean + 3 standard deviations of reconstruction errors on **normal validation windows** |
| Uncertainty | MC Dropout: 10 stochastic forward passes, returning the mean and spread of the error |

The detector returns a score of 0.5 at the threshold, the reconstruction error, a confidence from the
MC-dropout spread, and `which_features_anomalous` from per-feature thresholds. The clock encodings
(hour, day of week, minute of hour) are excluded from the model's input; see below.

## Intended use

- Flag windows whose shape deviates from normal, in particular slow drifts, and name the features
  responsible (in the notebook, mostly `value__z_baseline`, `value__margin_low` and
  `value__margin_high`, which fits a drift away from baseline).
- An input to the stacking ensemble. **It should not be deployed on its own** (see the results).

Not intended for: low-latency single-reading decisions (8.1 ms per sensor, 72.5 ms for 12 sensors in
the notebook) or for isolating one anomaly type; large spikes dominate the reconstruction error.

## Training data

Simulated warehouse sensors, built through the production feature path. It trains on normal windows
only, and anomalies are used only to evaluate. Notebook 04 protocol: training on the earlier part of
a simulated stream, a normal-only validation period to set the threshold, and a test period of
01:30-05:30 UTC (17,208 windows). 100 epochs took 597 s on 2 CPU threads, and training stopped at the
epoch cap rather than by early stopping (best epoch 99).

**Clock encodings are excluded** (`select_features`). A diagnostic found that the six clock features
made up 34% of the total reconstruction error although they are only 6 of 24 non-constant features,
and `hour_cos` was reconstructed 4.4 times worse than a constant. Being pure functions of the
timestamp, they say nothing about a drifting sensor. The effect of this choice on the final
detection metrics was **not measured**.

The scaler used in training must be deployed with the model; it is stored in the registry entry.

## Evaluation results

**Notebook 04 test period** (threshold 0.4327):

| Metric | Value |
|---|---|
| False-positive rate on fully normal windows | 0.99% (72 of 7,303) |
| Collective windows flagged | 43.2% (35 of 81), AUC 0.884, AP 0.376 |
| Windows with *only* collective rows | 18.6% (8 of 43), AUC 0.796, AP 0.062 |
| Point windows flagged | 83.8% (258 of 308), AUC 0.991 |
| Contextual windows flagged | 34.6% (244 of 706), AUC 0.857 |
| Collective detection when drift fills the smallest / largest share of the window | 14.3% / 59.1% |
| Windows that still contain an anomaly that has just left the newest row | 58.4% still flagged |
| Inference | 8.1 ms per sensor, 72.5 ms for 12 sensors |

**Notebook 07, final held-out day** (threshold chosen on segment B):

| Metric | Value |
|---|---|
| F1 | 0.150 |
| Precision | 0.085 |
| Recall | 0.629 |
| False-positive rate | 39.9% |
| Event recall | 64.4% |
| Collective / contextual recall | 49.5% / 47.5% |
| AUC-PR / AUC-ROC | 0.078 / 0.65 |

The two notebooks disagree sharply on false positives (1% against 40%) because they use different
training schedules and thresholds. Notebook 04 trained for 100 epochs and took its threshold from
normal validation errors. Notebook 07 trained for 15 epochs and picked the F1-optimal threshold on a
mixed set. Neither run is a flaw in the other; they show how much the outcome depends on training
length and threshold choice.

## Limitations

- **Poor ranking quality on the final day** (AUC-PR 0.078). On its own it is unusable: the best-F1
  threshold still gives a 40% false-alarm rate. Its value is the signal it adds to the stacker.
- **Collective detection is weak on isolated drifts.** 18.6% of windows that contained only
  collective rows were flagged. A drift that has just started is nearly invisible (14.3% when it
  occupies the fewest rows of the window).
- **It is not a collective-only detector.** Large spikes dominate the error, so point windows are
  flagged most reliably (83.8%). The "collective" label of its score should not be taken at face
  value.
- **Alerts outlive the anomaly.** A window keeps an anomalous row for up to 60 further rows, and 58%
  of such windows are still flagged. The alert deduplicator has to absorb this.
- **MC-Dropout confidence is a rough indicator, not a probability.** The spread is small (median 1.3%
  of the error). Decisions with confidence below 0.99 were right 59% of the time (n = 71), against
  98.8% above it, and the latter is dominated by easy normal windows.
- **Cold start.** It returns a warm-up result (score 0) until an entity has a full 60-vector
  history.
- **Not trained to convergence.** Training hit the epoch cap in notebook 04 and ran 15 epochs in
  notebook 07. More epochs were not tried.
- **Highest-cost model.** It is the slowest of the four, and the reason the batched throughput
  target (500 events/s) is not met; see the [SLO report](../slo_report.md).

## Bias considerations

- **"Normal" is whatever the training windows looked like.** A drift that was present in the
  training period is learned as normal. Sensors, zones or hours that are rare in the training data
  are reconstructed worse and flagged more.
- **Time-of-day effects.** The clock features were removed, so a model trained on a few hours cannot
  represent hours it has not seen. A daily cycle that is not in the training window can raise errors
  for whole hours of the day.
- **Per-sensor, per-zone and per-hour error rates are not reported** in the notebook. The size of
  any uneven treatment is unknown.
- **Alert persistence changes who gets alerts.** Entities with frequent anomalies stay flagged longer
  because windows retain past events, which makes them look worse than their current state.
- **No personal data is used.**
