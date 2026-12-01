# Building a Production-Ready Real-Time Anomaly Detection System for Supply Chains

*What a thirty-day build taught me about ensembles, feedback loops and evaluation honesty.*

## The Problem

A warehouse temperature sensor drifts two degrees over an afternoon. A truck leaves its route for
nine minutes. A SKU's stock level falls in a pattern no demand curve explains. None of these is
dramatic, all of them cost money, and each is a different kind of anomaly: a point outlier, a
reading that is normal overall but wrong for 3 a.m., a slow collective drift.

I wanted to build the whole path from raw events to an analyst's decision: stream, score, alert, learn
from the analyst's verdict. Three requirements shaped everything. Detection had to be **streaming**,
scoring each event as it arrives with no look-ahead. It had to **degrade gracefully**, because models
fail and sensors go quiet. And it had to **learn from feedback**, because a detector analysts stop
trusting is switched off within a week.

The data is simulated, deliberately. Labelled supply-chain anomalies do not exist in public, and
without labels you cannot compute F1, per-type recall or time-to-detect. The simulators inject point,
contextual and collective anomalies and attach ground truth to every record. Every number below
describes that simulator unless I say otherwise, and I come back to what that does to the results.

## System Architecture

```mermaid
flowchart LR
  S[Simulators<br/>warehouse / GPS / inventory] -->|entity-keyed| K[(Kafka)]
  K --> C[Consumer group<br/>windows 1/5/15 min]
  C --> F[Feature engineer<br/>+ cache]
  F --> D[Detectors<br/>statistical, IF, LSTM-AE, LSTM-clf]
  D --> E[Stacking ensemble<br/>LightGBM + fallback]
  E --> A[FastAPI<br/>alerts, feedback]
  A --> UI[Dash dashboard]
  UI -->|verdicts| A
  A --> FB[Feedback loop<br/>thresholds, retrain, drift]
  FB --> E
  K -. retries, DLQ .-> X[(Dead-letter topic)]
```

Events are keyed by entity ID, so one sensor's readings always land on one partition and stay ordered.
That matters because the windowed aggregator needs ordering for its 1-, 5- and 15-minute statistics.
Failed messages retry with exponential backoff, then go to a dead-letter topic; offsets commit
manually after processing; per-partition lag goes to Prometheus.

One decision I would repeat: **the offline dataset builder runs the same simulator, aggregator and
feature engineer as production**. There is no separate training pipeline, so there is no train/serve
skew to hunt. When a metric looked wrong, the model was the suspect, never the plumbing.

The last mile is the analyst's screen, and it is where trust is won or lost. The dashboard has six
pages (overview, warehouse, vehicles, inventory, alerts, model health). Live charts update through a
clientside callback that appends points rather than redrawing the figure, so a sensor feed stays smooth.
An alert opens a detail view with the top five SHAP contributions, so "the model says so" becomes
"the model says so, mostly because of these five features". Bulk
false-positive marking posts to the same feedback endpoint that drives the loop described below, so the
act of cleaning up the alert list is also the act of training the system.

## The Three-Layer Detection Approach

**Layer 1: statistical detectors.** Z-score with an hour-of-day baseline, IQR, and CUSUM, combined by
a weighted vote. They need no training, work from the first minutes, and catch every point anomaly in
my held-out day. They also freeze their baselines while flagging, up to a maximum run, so a long
anomaly cannot teach them that it is normal.

**Layer 2: learned detectors.** An Isolation Forest on feature vectors, an LSTM autoencoder
(reconstruction error with MC Dropout for a confidence estimate), and a bidirectional LSTM classifier
with attention. The forest refits on a reservoir of recent vectors, which creates its own trap. If
flagged vectors are excluded from the reservoir, the contamination quantile makes the flag rate
creep upwards; if included, long anomalies become normal. The detector keeps them by default, and
if you do exclude them, an entity's vectors are re-admitted after a maximum run of consecutive flags.

**Layer 3: a stacking ensemble that expects missing members.** A LightGBM meta-learner takes member
scores, member confidences, the entity's recent anomaly rate and the hour. Members that are warming
up or have crashed contribute `NaN`, and the meta-learner is trained on augmented rows with members
randomly blanked:

```python
drop = rng.random((n_extra, N_MEMBERS)) < 0.35
drop[drop.all(axis=1), int(rng.integers(0, N_MEMBERS))] = False   # at least one stays
for member in range(N_MEMBERS):
    extra[drop[:, member], member] = np.nan
    extra[drop[:, member], N_MEMBERS + member] = np.nan
```

When too few members are usable, a weighted average over whatever exists takes over:

```python
usable = ~np.isnan(s)
weighted_sum = np.where(usable, s * self._weights, 0.0).sum(axis=1)
weight_sum   = np.where(usable, self._weights, 0.0).sum(axis=1)
average = np.divide(weighted_sum, weight_sum, out=np.zeros(len(s)), where=weight_sum > 0)
```

The result is as much a resilience mechanism as an accuracy one. A corrupt model file does not take the
service down: it falls back to the statistical layer, `/health` reports `degraded`, and `/predict`
keeps returning 200.

## The Feedback Loop Challenge

Analysts mark alerts as true or false positives, and the system has to use that without becoming
unstable. Learning too eagerly from a burst of verdicts retunes the model around one bad afternoon;
learning too slowly means analysts see the same false alarm all week. I split the loop into stages with
different speeds.

**Fast: per-entity thresholds.** An exponential moving average tracks each entity's false-positive
rate, and a burst of false positives inside a time window raises that entity's threshold by a small,
capped step:

```python
state.fp_rate = (1 - a) * state.fp_rate + a * float(is_fp)
...
if len(state.fp_times) > self.fp_burst_count:
    state.adjustment = min(state.adjustment + self.fp_threshold_raise, self.max_raise)
    state.fp_times.clear()
```

Missed detections lower the threshold the same way, with their own cap. Final thresholds are clamped
to [0.05, 0.95] so no sequence of verdicts can silence or saturate an entity.

**Medium: meta-learner recalibration.** The stacker is refit on a challenger copy, weighted by recency
and class balance, and kept only if it is not worse than the current one on held-out verdicts.

**Slow: drift detection and retraining.** A Page-Hinkley test watches the stream of verdicts. When the
false-positive rate shifts, it raises a drift alert that says the models need a full retrain, and a
rollback manager watches every promotion afterwards.

The design rule that made this safe: each stage is a separate, unit-testable component with a cap on
how far it can move the system. The loop can be wrong, but it cannot be catastrophically wrong.

## Results and Lessons Learned

On a held-out simulated day of 24,888 scored events, the stack reached **F1 0.644** (precision 0.930,
recall 0.492, false-positive rate 0.2%) against 0.576 for the best single model. I did not hit my 0.80
target, and the reason is specific: contextual anomalies are 60% of the anomalous events and no model
detects more than 23.3% of them. Throughput with all models is 119 events/s batched against a 500 target
(49 per event; the Isolation Forest's per-call overhead was the first bottleneck, and batching 32
events gave +144%, after which the autoencoder's 10 MC passes became the bottleneck). Of five SLOs, one
is met. Five things I would pass on:

**1. A simulator-only result is a relative result.** To test that, I ran the same detector classes on
the Server Machine Dataset (28 machines, 38 metrics each) with no tuning. Raw F1 with a best-possible
threshold: LSTM autoencoder 0.49, ensemble 0.48, Isolation Forest 0.40, random 0.08. The ensemble's
edge over its parts, the headline claim of the project, did not reproduce there, though the stacker could
not be used without labels.

**2. Point-adjusted F1 will flatter anything.** Under the protocol most published results use (an
anomalous segment counts as caught if any point in it fires), the same run gave a **random scorer F1
0.78** and the Isolation Forest 0.945, with the ranking of models reversed relative to raw F1. Published
SMD numbers in the mid-80s are therefore not evidence of a better detector than mine. I now report raw
and adjusted F1 together and say how the threshold was chosen.

**3. Profile, then profile again.** The bottleneck moved after the first fix, and the optimisation
everyone recommends, TorchScript, changed end-to-end throughput by under 1%.

**Streaming code fails in boring ways that no model metric shows.** Cold start (a window that is only
half full), clock skew (events up to 30 seconds late are accepted), a sensor that goes silent, a model
file that will not load: each produced a bug or a missing test. The dropout case was a real leak. The
aggregator, feature cache and alert deduplicator all had idle-entity cleanup, but nothing on the running
inference path called it, so a silent sensor stayed in memory until a hard cap evicted it. The fix was
a housekeeping call on a timer, and a test that fails if you revert it. Turning on `mypy --strict` on
the last days cost 108 errors in 26 files, and fixing them produced real types instead of suppressions;
I would turn it on from day one. The final suite is 1,343 tests at 95% coverage, which is why those
late changes felt safe.

**4. Write down what you could not measure.** My sandbox had no Docker daemon, so the soak test, the
integration tests and the dashboard load time are marked NOT MEASURED, not guessed. That discipline
also exposed real bugs late in the project: a sensor-dropout memory leak and a dead-letter publisher
that gave up on the first full queue.

If I started again I would set per-anomaly-type targets before writing a model, put a Docker daemon in
the loop on day one, and test a cheap-gate-first cascade to hit the throughput target. Next on the
roadmap is real MQTT data, a Kubernetes deployment that scales consumers on lag, and an Anomaly
Transformer member for the contextual problem, evaluated with the protocols above. The code, model
cards and ADRs are in the repository.

---

*Draft notes for the author:* word count is about 1,480 excluding code and these notes. Check the repository URL, add a
real architecture image if you prefer one over Mermaid (Medium does not render Mermaid), and consider
adding one screenshot of the Model Health page. Replace the final sentence with your live-demo link only
if the deployment is actually up.
