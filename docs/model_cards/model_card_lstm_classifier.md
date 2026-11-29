# Model card: LSTM classifier

Code: `src/models/lstm_classifier.py` · Notebook: `notebooks/05_lstm_classifier_eval.ipynb`

## Model description

A supervised sequence classifier, written in PyTorch. Given the last 30 feature vectors of an entity,
it says whether the **newest** reading is `normal`, a `point` anomaly or a `contextual` anomaly.

| Part | Detail (from `configs/config.yaml` and the notebook) |
|---|---|
| Input | `(batch, 30, n_features)`; the clock features are kept, because a contextual anomaly is defined by the hour |
| Encoder | 2-layer bidirectional LSTM, hidden size 64 |
| Attention | Additive attention over all 30 time steps (the weights are returned for explanation) |
| Head | `Linear(128, 64)` → ReLU → Dropout 0.3 → `Linear(64, 3)` |
| Loss | Cross-entropy with class weights from the post-SMOTE class frequencies |
| Optimiser | AdamW, learning rate 1e-3, weight decay 1e-4, cosine annealing |
| Schedule | Max 50 epochs, early stopping with patience 8 on validation macro-F1, batch size 64 |
| Calibration | Temperature scaling, one scalar fitted on the validation set |

The detector returns the class probabilities, the predicted class, the attention weights and a
confidence, and runs over a sliding window on the stream.

## Intended use

- Detecting **point** spikes (near-perfect in the notebook) and flagging **contextual** anomalies
  (a plausible value at the wrong hour) with moderate quality.
- A precise input to the stacking ensemble: its precision (0.947) and false-alarm rate (0.1%) are the
  best of the non-statistical models.
- Not intended to detect **collective** drift: windows that end in a collective anomaly are removed
  from training so that a drifting sensor is not taught to look normal. That is the autoencoder's
  job.

## Training data

Twelve simulated hours of 12 warehouse sensors (518,400 events, 30 features) starting at 19:00 so the
stream contains both business hours and the 00:00-05:00 window in which contextual anomalies are
injected. Features come from the production path, so there is no train/serve skew.

- **Labelling.** A window takes the class of its newest row. Windows ending in a collective anomaly
  are dropped (252 windows).
- **Splitting.** Block-wise: whole 5-minute blocks per sensor, with an embargo on windows that
  straddle a block edge (3,480 dropped), because neighbouring windows share 29 of 30 rows. A random
  split would leak near-copies into the test set.
- **Imbalance.** SMOTE is applied to the training split only; the loss weights come from the
  post-SMOTE frequencies (normal 0.53, point 1.78, contextual 1.78). Validation and test keep the
  natural distribution (about 96% normal).

| Split | Normal | Point | Contextual | Total |
|---|---|---|---|---|
| Train (real) | 31,666 | 654 | 654 | 32,974 |
| Train (with SMOTE) | 31,666 | 9,500 | 9,500 | 50,666 |
| Validation | 6,805 | 146 | 125 | 7,076 |
| Test | 6,758 | 145 | 159 | 7,062 |

## Evaluation results

**Notebook 05 test set** (natural class distribution, argmax decision):

| Class | Precision | Recall | F1 | ROC-AUC (one vs rest) |
|---|---|---|---|---|
| Normal | 0.987 | 0.987 | 0.987 | 0.952 |
| Point | 1.000 | 0.993 | 0.997 | 1.000 |
| Contextual | 0.452 | 0.472 | 0.462 | 0.924 |

Macro-F1 0.815, accuracy 0.975, any-anomaly ROC-AUC 0.952 and AP 0.791.

**Calibration.** Temperature scaling found T = 2.50 (the network was over-confident); test NLL fell
from 0.151 to 0.082 and the expected calibration error from 0.021 to 0.005. Training took 242 s for
15 epochs (best epoch 11, validation macro-F1 0.806), with no early stop.

**Notebook 07, final held-out day** (threshold chosen on segment B; 15 epochs, validation macro-F1
0.839):

| Metric | Value |
|---|---|
| F1 | 0.576 |
| Precision | 0.947 |
| Recall | 0.414 |
| False-positive rate | 0.1% (0.7% at the default 0.5 boundary) |
| Event recall | 43.6% |
| Point F1 | 0.966 |
| Contextual recall | 10.7% |
| Collective recall | 15.2% (56 events, so within noise) |
| Latency | 0.08 ms per event |

Contextual precision and recall drop sharply between notebook 05 (F1 0.462, evaluated per window at
natural prevalence in a 12-hour stream) and notebook 07 (recall 10.7%, evaluated on a separate day
with a stricter threshold). The two protocols differ, so treat the 0.462 as the model's ceiling on
the easier task.

## Limitations

- **Contextual detection is the weak point.** Contextual F1 0.46 in notebook 05 and 10.7% recall on
  the final day.
- **Errors cluster after real anomalies.** 99% of the false alarms in notebook 05 fell within 5
  minutes of a real anomaly on the same sensor. The 1-, 5- and 15-minute window features keep
  "remembering" an anomaly after it ended, so windows labelled normal just after an event are
  genuinely ambiguous.
- **Rebalanced training shifts the base rate.** Temperature scaling repairs over-confidence, not a
  shifted base rate. Treat the probability as a ranking feature, not as the true chance of an
  anomaly; the stacking meta-learner is trained on natural-prevalence data to correct for this.
- **Needs labels.** Retraining needs labelled data, which in this system comes from the simulator or
  from analyst feedback.
- **Simulator-specific.** Contextual anomalies exist only between 00:00 and 05:00 by construction. A
  model can learn that rule. Real contextual anomalies will be less regular.
- **Short training.** 15 epochs in both notebooks, on a single seed.
- **Warm-up.** It needs 30 feature vectors per entity before it scores.

## Bias considerations

- **Label bias.** The labels come from the simulator and are exact; real analyst labels are late,
  noisy and incomplete. When feedback becomes the training signal, a model trained on it inherits
  analysts' habits: for example, marking a sensor's alerts as false positives teaches the model to
  distrust that sensor.
- **Oversampling.** SMOTE creates synthetic minority samples in feature space. The 17,692 synthetic
  rows are not real events, and a model can overfit to the synthetic neighbourhood. Validation and
  test were kept real.
- **Class and type imbalance.** About 4% of windows are anomalous. Contextual anomalies are 159 test
  windows, so per-class numbers are noisy.
- **Group leakage was actively avoided** by block-wise splitting, but there are only 12 sensors; the
  notebook reports no per-sensor breakdown.
- **Clock features are used, so the model is time-of-day aware.** Hours with few anomalies in
  training will be treated as less suspicious than the hours around them.
- **No personal data is used.**
