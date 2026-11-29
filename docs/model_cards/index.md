# Model cards

One card per detector, following the sections *Model Description, Intended Use, Training Data,
Evaluation Results, Limitations, Bias Considerations*. The stacking meta-learner that combines
them is described in [ADR-002](../adr/ADR-002-ensemble.md).

| Detector | Type | Targets | Needs training | Card |
|---|---|---|---|---|
| Statistical (Z-score + IQR + CUSUM) | Online, per entity | Point; drift via CUSUM | No | [Statistical](model_card_statistical.md) |
| Isolation Forest | Unsupervised, tabular | Point | Yes (1 hour of data) | [Isolation Forest](model_card_isolation_forest.md) |
| LSTM autoencoder | Unsupervised, sequence | Collective | Yes (normal data only) | [LSTM autoencoder](model_card_lstm_autoencoder.md) |
| LSTM classifier | Supervised, sequence | Point, contextual | Yes (labelled) | [LSTM classifier](model_card_lstm_classifier.md) |

## How to read the numbers

!!! warning "All results are on simulated data"
    Every figure on these pages was measured on data from this repository's own simulator
    (see [ADR-003](../adr/ADR-003-simulated-data.md)). They compare the models with each other.
    They do not predict how the models would perform on real sensors.

- **Source.** The numbers come from notebooks `02` to `07` in `notebooks/`. Each card names the
  notebook.
- **Different protocols.** Each notebook uses its own simulated period, seed and split, so numbers
  from different notebooks are not directly comparable. Only the table below is a like-for-like
  comparison: all six rows come from one held-out day, scored once.
- **Single run.** One seed per segment and no confidence intervals. Differences of a few points
  between neighbouring models should not be over-read.

### Final held-out comparison

Notebook `07_full_evaluation_report.ipynb`, test day D (seed 17, 24,888 scored events, 1,384
anomalous rows in 1,297 events). Each model's threshold was chosen on a separate segment B, never on
D. The 24,888 scored events are every 10th row per sensor.

| Model | F1 | Precision | Recall | False-positive rate | Event recall |
|---|---|---|---|---|---|
| Stacked (LightGBM) | **0.644** | 0.930 | 0.492 | 0.2% | 51.7% |
| LSTM classifier | 0.576 | 0.947 | 0.414 | 0.1% | 43.6% |
| Weighted average | 0.562 | 0.787 | 0.436 | 0.7% | 45.9% |
| Statistical | 0.541 | 0.998 | 0.371 | 0.0% | 39.1% |
| Isolation Forest | 0.459 | 0.745 | 0.332 | 0.7% | 35.1% |
| LSTM autoencoder | 0.150 | 0.085 | 0.629 | 39.9% | 64.4% |

Recall by anomaly type on the same day (from the notebook's reading of the results):

| Model | Point | Contextual | Collective |
|---|---|---|---|
| Statistical | 100% | 3.8% | 10.5% |
| Isolation Forest | 92.8% | 1.7% | 6.7% |
| LSTM autoencoder | not stated | 47.5% | 49.5% |
| LSTM classifier | not stated | 10.7% | 15.2% |
| Stacked | 100% | best F1 (0.359) | best F1 (0.237) |

Contextual anomalies are 776 of the 1,297 events (60%), and no model detects more than 23.3% of
them at an acceptable false-alarm rate. That is the largest open gap.
