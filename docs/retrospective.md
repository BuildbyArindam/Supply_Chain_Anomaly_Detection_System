# Project retrospective (Day 30)

Thirty days, one system: simulated warehouse, vehicle and inventory events flow through Kafka, four
detectors and a stacking meta-learner score them, and analysts see and correct the alerts in a
six-page dashboard. This retrospective is written from what the repository and its reports actually
show. Every number below is traceable to a file named next to it.

**Scorecard at v1.0.0**

| Area | Result | Source |
|---|---|---|
| Held-out F1 (stacked ensemble, simulated day) | 0.644 (P 0.930, R 0.492) vs 0.80 target | `docs/model_cards/index.md` |
| Best single model | LSTM classifier, F1 0.576 | same |
| False-positive rate | 0.2% (target < 15%) | same |
| Tests / coverage | 1,343 unit + in-process tests, 95.0% (gate 85%) | `docs/final_validation_report.md` |
| Static checks | mypy `--strict` on 72 files, black, ruff clean | same |
| SLOs met | 1 of 5 | `docs/slo_report.md`, `RELEASE_NOTES_v1.0.0.md` |
| Throughput with ML models | 119 events/s (target 500) | `docs/slo_report.md` |

---

## What went well: five decisions that paid off

**1. Simulated data with ground-truth labels (ADR-003).** Real supply-chain data with trustworthy
anomaly labels does not exist for a portfolio project, and without labels there is no F1, no
per-type recall and no time-to-detect. Generating data with `is_anomaly` and `anomaly_type` attached
to every record, and keeping those labels out of every model's inputs, made every later claim
checkable. It also made the weak spot visible instead of averaged away: contextual anomalies are 60%
of the anomalous events (776 of 1,297 on the held-out day) and no model finds more than 23.3% of them.

**2. One feature path for training and serving.** The offline dataset builder runs the production
simulator, windowed aggregator and feature engineer (about 10,000 events/s), so there is no
train/serve skew to debug. Whenever a number looked strange, the question was "is the model wrong?",
never "is the pipeline different in production?".

**3. A stacking ensemble that tolerates missing members.** Members that are warming up or have failed
emit `NaN`; LightGBM handles `NaN` natively, the meta-learner is trained with random member dropout
so it has seen missing inputs, and a weighted average (0.2 / 0.3 / 0.25 / 0.25) is the fallback. The
stack beat its best member (0.644 vs 0.576) at a 0.2% false-positive rate, and the same design means a
corrupt model file degrades the service to the statistical detector instead of taking it down
(`ActiveModels.degraded`, tested end to end, `/predict` still returns 200).

**4. Kafka semantics chosen on purpose (ADR-001).** Entity-keyed partitions keep each sensor's events
ordered, which sliding windows depend on. Manual offset commits, exponential-backoff retries, a
dead-letter topic and per-partition lag exported to Prometheus mean a bad message is recorded rather
than silently lost or blocking the partition.

**5. Writing "NOT MEASURED" instead of a guess.** The SLO report lists F1, FP rate and dashboard load
as not measured when the environment could not measure them, and the validation report has a "Not
run" section (no Docker daemon, no browser). That discipline is why the release notes can say
"one of five SLOs met" and be believed. It also surfaced real defects: the Day 28 audit found a
sensor-dropout memory leak (idle-entity cleanup existed but nothing on the inference path called it)
and a dead-letter publisher that gave up on the first full producer queue.

## Challenges overcome: top three technical problems

**1. Inference throughput.** Per-event scoring ran at 49 events/s. Profiling showed the Isolation
Forest was the largest cost (49% of wall time) because scikit-learn pays a fixed overhead on every
call. Scoring in batches of 32 raised throughput to 119 events/s (+144%) with identical verdicts,
after which the LSTM autoencoder's 10 MC-Dropout passes became the bottleneck (60% of time). The
target of 500 events/s is still not met, so this is "diagnosed and half-fixed", not solved.

**2. Self-poisoning of the Isolation Forest.** The forest refits on a reservoir of recent vectors. If
flagged vectors are excluded from it, the contamination quantile makes the flag rate drift upwards
over time; if they are included, a long anomaly teaches the model that it is normal. The detector
keeps flagged vectors by default (`exclude_flagged=False`); when exclusion is switched on, an entity's
vectors are re-admitted after `max_flag_run` consecutive flags. The trade-off is documented in the
module. Related guard: the statistical
detectors freeze baseline updates while flagging, up to a maximum run length.

**3. Closing the feedback loop without letting it destabilise the system.** Analyst verdicts adjust
per-entity thresholds immediately, recalibrate the meta-learner on a challenger copy, feed a
Page-Hinkley drift detector and can trigger retraining, with a rollback manager watching each
promotion. Keeping these as separate, individually testable stages (validation, calibration,
recalibration, drift) is what made the loop safe to automate.

## What I'd do differently

- **Fix the evaluation target before building models.** The 0.80 F1 target was set on Day 1 against a
  simulator I had not built yet. Contextual anomalies exist only between 00:00 and 05:00 by
  construction (ADR-003), so a model could score well by learning the simulator's clock. I would have
  set targets per anomaly type and validated on an external dataset from week one. Day 30's SMD run
  (see `benchmark_comparison.md`) is that check, done last instead of first.
- **Measure inference cost before choosing four models.** The ensemble costs 119 events/s batched
  because it runs two LSTMs (one with 10 MC-Dropout passes) plus a forest on every event. A cascade
  (cheap statistical gate first, expensive members only on suspicious events) was never tried and
  would likely have met the throughput SLO. I picked accuracy members first and discovered their cost
  on Day 25.
- **Get a Docker daemon into the loop early.** Every stack-level check (30-minute soak, Testcontainers,
  consumer-lag under burst, dashboard load) was written but not executed in the sandbox I built in.
  The late-found dropout leak is exactly what a soak test finds on Day 10 rather than Day 28.
- **Commit one small trained model to the registry.** A fresh stack serves the statistical detector
  only and reports `degraded` until models are loaded. That is a poor first impression for anyone
  cloning the repository, and it left F1 and FP rate unmeasurable inside the stack.
- **Use the cache honestly.** ADR-005 chose an in-memory feature cache with a Redis-compatible
  interface. That is fine for one process, but it means horizontal scaling (the P0 Kubernetes item)
  needs real work: entity-keyed partitions only help if each entity's window state follows it.

## Key learnings

1. **Point-adjusted F1 flatters detectors.** Counting a whole anomalous segment as detected when any
   point in it fires lets even a random scorer look strong when the threshold is chosen with labels
   (measured on SMD in `benchmark_comparison.md`). I now report raw and point-adjusted F1 together, and
   say which threshold protocol was used.
2. **Profile before optimising, and re-profile after.** The bottleneck moved from the forest to the
   autoencoder as soon as the first fix landed. The first fix was a 2.4x gain; the TorchScript idea
   everyone recommends gave under 1%.
3. **Windowed feature pipelines need the same cold-start story as models.** Warm-up, clock skew
   (30 s late tolerance), sensor dropout and idle-entity eviction each produced bugs that no model
   metric would ever show.
4. **Stacking needs an explicit missing-member story.** Training with random member dropout and
   keeping a weighted-average fallback made the ensemble a graceful-degradation mechanism as much as
   an accuracy one.
5. **Type-checking strictly pays for itself late.** Turning on `mypy --strict` on Day 28 meant 108
   errors in 26 files, and fixing them produced real annotations (`TypedDict`, `TypeGuard`) rather
   than suppressions. It would have been cheaper turned on from Day 1.

## Surprising discoveries

- **TorchScript did almost nothing.** End-to-end throughput changed by -0.8% per event and -0.2%
  batched against a 20% bar; isolated LSTM forwards sped up 6-9% at best. Why tracing helped so little
  was not investigated, so it stays an open question rather than a conclusion.
- **Batching changed the answer to "is LSTM inference the bottleneck?"** No per event (the forest was),
  yes once batched.
- **The simulator dominates the result.** The notebooks' relative ranking of models is informative,
  but absolute numbers describe the generator. The benchmark comparison shows the same detectors
  behave very differently on data they were not designed around.
- **The sandbox, not the code, set the HTTP throughput number.** 567 req/s against an 800 target was
  identical before and after Day 28 (566), with the load generator and API sharing two CPUs, so the
  FAIL is not attributed to the service until it is re-run on separate hardware.

## Open items carried into v2.0

Contextual-anomaly recall; F1 above 0.80; throughput above 500 events/s with ML models; p99 below
500 ms with batches; dashboard load time, FP rate inside the stack, soak test and Testcontainers runs
(all unmeasured). Prioritised in [`roadmap_v2.md`](roadmap_v2.md).
