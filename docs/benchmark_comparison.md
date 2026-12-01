# Benchmark comparison on the Server Machine Dataset (Day 30)

**Bottom line.** On SMD, the project's detectors, adapted with no tuning on SMD, reach **raw F1 0.48**
for the ensemble and **0.49** for the LSTM autoencoder alone (best-threshold, per-machine, averaged
over 28 machines). That is well above a random scorer (0.08) and far from the published
point-adjusted figures of 85 and above. Under the protocol those published figures use, a **random
scorer reaches F1 0.78** in this same run, so the published numbers cannot be used to rank detectors,
and this system's 0.91 under that protocol should not be read as "beats OmniAnomaly". The ensemble did
not clearly beat its best member here.

Everything in this document was produced by `scripts/benchmark_smd.py` and is stored in
`reports/smd_benchmark/results.json`. The per-machine score arrays (about 18 MB) regenerate in about
35 minutes on 2 CPUs and should not be committed.

---

## 1. What was run

**Data.** SMD (Su et al., KDD 2019, the dataset of OmniAnomaly): 28 machines, 38 metrics per machine
sampled each minute, a training split without labels, and a labelled test split of the same size
(23,694 to 28,479 rows per machine). Downloaded from the `ServerMachineDataset` folder of the
OmniAnomaly repository. The UCR Anomaly Archive was **not** run; only SMD was.

**Adaptation.** The production feature pipeline is built around warehouse sensors (zones, acceptable
ranges, calibration age), so it was not used. The detector classes were reused unchanged:

| Member | How it was applied to SMD |
|---|---|
| Statistical (`UnifiedStatisticalDetector.production()`) | One instance per machine, one entity per channel; a minute's score is the maximum severity over the 38 channels. The last 3,000 training rows warm it up. |
| Isolation Forest (`IsolationForestDetector`) | 114 features per minute: value, 1-step difference and deviation from the trailing 15-minute mean, for each channel. Fitted on the unlabelled training split, defaults otherwise (200 trees, contamination 0.01). |
| LSTM autoencoder (`LSTMAutoencoder`, trainer, `AnomalyThresholdCalibrator`) | 60-minute windows, default architecture, trained on the machine's own training split (85/15 train/validation, stride 5, up to 30 epochs, early stopping patience 5; 22.4 epochs on average), deterministic scoring (no MC Dropout), window ending at the scored minute. |
| Ensemble | Weighted average using the repo's fallback weights (statistical 0.2, Isolation Forest 0.3, autoencoder 0.25, renormalised). The LightGBM stacker and the LSTM classifier were **not** used: SMD's training split has no labels. |
| Random | Uniform random scores, as a floor. |

No test label was used for training, tuning or calibration. Labels are used only in the evaluation
step, and four protocols are reported (section 2). Single seed (42); no repeated runs, so no
confidence intervals.

**Preprocessing.** Per-machine standardisation with the training mean and standard deviation (standard
deviation floored at 0.01 because SMD is min-max scaled and some channels are constant in training),
values clipped to +-10.

## 2. Protocols

| Name | Threshold | Point adjustment | What it measures |
|---|---|---|---|
| **Oracle raw** | Best F1 over all thresholds, per machine, using test labels | No | Ranking quality of the scores; the most honest of the four, but optimistic because the threshold sees the labels |
| **Oracle PA** | Same | Yes | The protocol closest to the published tables; also the most inflated |
| **Native raw** | The member's own decision boundary (score >= 0.5), no labels | No | What a deployed detector would do untuned |
| **Native PA** | Same | Yes | Same, with point adjustment |

Point adjustment counts a whole anomalous segment as detected if any point in it is flagged (introduced
by Xu et al., WWW 2018, and used by OmniAnomaly and later papers). F1 is computed per machine and averaged
over machines.

## 3. Results (28 machines)

F1, mean over machines. Range across machines in brackets for the headline column.

| Member | **Oracle raw** | Oracle PA | Native raw | Native PA |
|---|---|---|---|---|
| Random scores | 0.080 | 0.783 | 0.073 | 0.140 |
| Statistical | 0.120 | 0.154 | 0.079 | 0.079 |
| Isolation Forest | 0.403 | **0.945** | 0.272 | 0.677 |
| LSTM autoencoder | **0.491** [0.14 to 0.89] | 0.736 | 0.203 | 0.279 |
| Ensemble (weighted average) | 0.478 [0.14 to 0.95] | 0.908 | 0.255 | 0.461 |

Per-machine comparisons on oracle raw F1: the ensemble is at least as good as the autoencoder on 15 of
28 machines and as the Isolation Forest on 23 of 28; the autoencoder beats the Isolation Forest on 20
of 28. Median oracle raw F1: statistical 0.10, Isolation Forest 0.37, autoencoder 0.42, ensemble 0.43.

Precision and recall behind the headline numbers (mean over machines): oracle raw, ensemble P 0.50 /
R 0.53; autoencoder P 0.54 / R 0.54; Isolation Forest P 0.41 / R 0.48.

Mean time per machine on 2 CPUs: statistical 27 s, Isolation Forest 1 s, autoencoder training and
scoring 125 s.

### What the table shows

1. **Point adjustment makes the ranking meaningless.** Under oracle PA a random scorer gets 0.78 and
   the Isolation Forest 0.945, yet on raw F1 the Isolation Forest (0.40) is clearly worse than the
   autoencoder (0.49), and under oracle PA the order flips (0.945 vs 0.736). The same finding is in
   the literature: Doshi et al. report a random guess reaching 93.39 F1 on SMD under the adjusted
   protocol, and Kim et al. (AAAI 2022) and Wu and Keogh (TKDE) document the effect more broadly.
   Long anomalous segments plus a free threshold are enough.
2. **On raw F1, learned sequence structure matters most.** The autoencoder, which sees 60 minutes of
   context, beats the point-wise Isolation Forest and the per-channel statistical detector. That agrees
   with the project's own simulated-data result that single-point detectors miss non-point anomalies.
3. **The ensemble did not clearly beat its best member.** Its 0.478 is below the autoencoder's 0.491.
   Reasons I believe contribute, none tested: the weighted average uses fixed weights that were chosen
   for the warehouse problem, one of the three members (statistical) is close to useless here and still
   receives weight 0.2, and the LightGBM stacker, the part that beat the best single model on
   simulated data (F1 0.644 vs 0.576), was not available.
4. **The statistical detector fails here for a structural reason, not because Z-score and CUSUM are
   weak.** With the maximum taken over 38 channels, some channel is almost always beyond 3.5 sigma, so at
   its own threshold it flags nearly every minute (native recall 1.0, precision 0.042, which equals
   the base rate). A fairer adaptation would need a per-machine alert rule, such as requiring several
   channels together. I did not build one.
5. **Untuned thresholds are far from oracle.** Native raw F1 is 0.20 to 0.27 for the learned members
   against 0.40 to 0.49 with an oracle threshold. A deployed detector on this data would need a
   threshold-setting procedure that this benchmark did not include.

## 4. Published baselines

Published SMD results use the point-adjusted protocol, and the papers differ in how they choose
thresholds, so they are context, not like-for-like comparisons.

| Method | P | R | F1 | Source and protocol |
|---|---|---|---|---|
| OmniAnomaly | 83.68 | 86.82 | 85.22 | MEMTO (arXiv 2312.02530), Table 1; point-adjusted, threshold = top 0.5% of combined scores on SMD |
| THOC | 79.76 | 90.95 | 84.99 | same table |
| LSTM-VAE | 75.76 | 90.08 | 82.30 | Doshi et al., "Reward Once, Penalize Once", Table I; adjusted protocol |
| DAGMM | 67.30 | 49.89 | 57.30 | MEMTO Table 1; also in Doshi et al. |
| Random guess | - | - | 93.39 | Doshi et al., Table I, adjusted protocol |
| LSTM-NDT | not verified | | | **Fill in from the OmniAnomaly paper's results table before publishing.** I could not retrieve SMD figures for it from a source I could read, and I have not quoted them from memory. |
| SPOT / DSPOT | not verified | | | Same. Note SPOT is a thresholding method, often used on top of another scorer, so the SMD figure depends on what it was paired with. |

Where numbers can be compared at all, the closest row of section 3 is **oracle PA** (point-adjusted,
best threshold): ensemble 90.8, Isolation Forest 94.5, autoencoder 73.6. The oracle gives this system
an advantage over published methods that fixed a threshold without seeing test labels, and a random
scorer scores 78.3 on the same row, so the right reading is "not distinguishable from the published
methods by this protocol", not "better".

## 5. Where this system wins and where it falls short

**Wins.**
- Streaming-friendly: all members score one event or a window as it arrives, with no look-ahead, and
  the benchmark ran unmodified detector classes on a new domain after only a feature-adaptation step.
- Cheap members are competitive on ranking quality: the Isolation Forest fits in about one second per
  machine and reaches 0.40 raw F1, 5x random; the autoencoder is about 6x random.
- The ensemble is a safe default across machines: it matches or beats the Isolation Forest on 23 of 28
  machines and the autoencoder on 15 of 28, its worst machine (0.14) is about the same as the
  autoencoder's, and the weighted-average form needs no labels.

**Falls short.**
- Raw F1 around 0.5 means roughly half the flagged minutes are false alarms and half the anomalous
  minutes are missed, even with the best possible threshold. That is a long way from the project's
  own 0.80 target (unmet on simulated data too: 0.644).
- The ensemble's benefit over its parts, the main architectural claim, did not reproduce on SMD without
  the stacker. This is an honest limit on the claim, not evidence the stacker fails: it was untestable
  here.
- Native thresholds do not transfer between domains. The Isolation Forest's contamination setting and
  the autoencoder's mean + 3 sigma rule were designed for sensor feeds with a roughly known anomaly
  rate.
- Per-machine variance is large (oracle raw F1 from 0.14 to 0.95 for the ensemble), so a single mean is
  a weak summary.

## 6. Limitations of this benchmark

- One seed, no tuning on SMD, no confidence intervals.
- Autoencoder trained for at most 30 epochs on CPU; a longer or tuned run might close part of the gap
  to published deep models.
- The statistical member's adaptation is crude (section 3, point 4), which drags the ensemble.
- Oracle thresholds use test labels, so oracle columns are upper bounds for each member.
- F1 is averaged per machine; published tables may pool differently.
- UCR Anomaly Archive not run; LSTM-NDT and SPOT baselines not verified.

## 7. Reproduce

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/NetManAIOps/OmniAnomaly.git /tmp/omni
git -C /tmp/omni sparse-checkout set ServerMachineDataset
python scripts/benchmark_smd.py run  --data /tmp/omni/ServerMachineDataset --out reports/smd_benchmark
python scripts/benchmark_smd.py eval --out reports/smd_benchmark     # writes results.json
```

`run` skips machines already scored, so it can be resumed. About 35 minutes on 2 CPUs using two
parallel workers over disjoint `--machines` lists.

## 8. Next steps from this result

1. Re-run with a label-free threshold (validation-error quantile) so a deployable number exists
   (also on the learning plan).
2. Replace the max-over-channels rule with a multi-channel alert rule for the statistical member.
3. Run the UCR Anomaly Archive, where each series has one anomaly and point adjustment cannot help.
4. Re-test the stacker by giving it a small labelled subset of SMD's test data, kept disjoint from the
   evaluation windows.

## Sources

- Su et al., "Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural
  Network", KDD 2019 (SMD, OmniAnomaly); dataset in https://github.com/NetManAIOps/OmniAnomaly
- MEMTO: https://arxiv.org/pdf/2312.02530 (Table 1)
- Doshi et al., "Reward Once, Penalize Once: Rectifying Time Series Anomaly Detection": https://par.nsf.gov/servlets/purl/10340917
- Kim et al., "Towards a Rigorous Evaluation of Time-Series Anomaly Detection", AAAI 2022
- Wu and Keogh, "Current Time Series Anomaly Detection Benchmarks Are Flawed and Are Creating the
  Illusion of Progress", IEEE TKDE
