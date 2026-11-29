# Alert runbooks

One section per alert in `configs/alert_rules.yml`. Each alert's `runbook` annotation links here.
Dashboard panels refer to the Grafana dashboard **SCAD / Supply Chain Anomaly Detection - System
Health** (http://localhost:3000 in the compose stack; source: `configs/grafana/dashboard.json`).

| Alert | Severity | Fires when | Panel |
|---|---|---|---|
| [HighDetectionLatency](#highdetectionlatency) | critical | p99 latency > 500 ms for 5 min | Detection latency P50 / P95 / P99 |
| [DetectionLatencyFastBurn](#detectionlatencyfastburn) | critical | error budget burning > 14.4x (5 m and 1 h) | Error-budget burn rate |
| [InferenceBackpressureSustained](#inferencebackpressuresustained) | warning | engine sampling events for 5 min | Detection latency P50 / P95 / P99 |
| [KafkaLagHigh](#kafkalaghigh) | critical | lag > 10000 messages on a topic for 2 min | Kafka consumer lag per topic |
| [ModelF1Degradation](#modelf1degradation) | warning | a loaded model's saved F1 < 0.7 for 10 min | False positive rate (rolling 1 h) |
| [HighFalsePositiveRate](#highfalsepositiverate) | warning | > 15% of verdicts in the last hour are false positives | False positive rate (rolling 1 h) |
| [ApiDown](#apidown) | critical | Prometheus cannot scrape the API for 1 min | (Prometheus > Status > Targets) |

**Escalation path (all alerts).** 1. On-call engineer (acknowledge within 15 min for critical,
2 h for warning). 2. If not mitigated in 30 min (critical) or one working day (warning): the
service owner of the pipeline (Kafka / inference / ML). 3. If customer-visible detection is stopped
for more than 1 h: incident lead. Fill in the contacts for your team before using this in
production; this repository does not define them.

**Useful first commands** (from the project root, compose stack running):

```bash
docker compose -f docker/docker-compose.full.yml ps
docker compose -f docker/docker-compose.full.yml logs --tail=200 api
curl -s localhost:8000/health
curl -s localhost:9090/api/v1/alerts          # what Prometheus thinks is firing
docker compose -f docker/docker-compose.full.yml exec alert-webhook tail -n 20 /var/log/scad-alerts/alerts.jsonl
```

---

## HighDetectionLatency

**What it means.** The 99th percentile of `scad_detection_latency_seconds` (producer timestamp to
verdict, or to alert publication) has been above the 500 ms SLO for 5 minutes. Some alerts reach
analysts late.

**Immediate actions**
1. Open *Detection latency P50 / P95 / P99*. If P50 is also high, the whole pipeline is slow; if
   only P99 is high, a few events are slow (look for a hot entity or a retraining run).
2. Check *Kafka consumer lag*. Rising lag means the consumers cannot keep up: see [KafkaLagHigh](#kafkalaghigh).
3. Check *Model inference duration per model*. One model far above the others (usually an LSTM)
   points at a model problem, for example a freshly promoted model that is slower.
4. Check `scad_inference_queue_depth` and `scad_backpressure_active` in Prometheus. Backpressure
   means the engine is already shedding load: see [InferenceBackpressureSustained](#inferencebackpressuresustained).
5. Look at host resources (`docker stats`): CPU saturation of the `api` container is the usual cause.
6. If it started right after a model promotion, roll back with `POST /api/v1/models/reload` after
   restoring the previous version in the registry, or wait for the automatic rollback watch.

**Escalate** if p99 stays above 500 ms 30 min after you scaled consumers or rolled back a model.

## DetectionLatencyFastBurn

**What it means.** The latency SLO is "99% of events scored within 500 ms", i.e. a 1% error budget.
This alert fires when the budget is being spent more than 14.4 times faster than allowed over both
the last 5 minutes and the last hour (at that rate 2% of a 30-day budget is gone within an hour).
It is more sensitive to a sudden regression than HighDetectionLatency and suppresses it while firing.

**Immediate actions**
1. Open *Error-budget burn rate* and *Events within 500 ms (1 h)*. Note when the burn started.
2. Match that time to a deploy, a model promotion (`retraining_runs_total` in Prometheus), a traffic
   spike (*Anomalies per minute*) or a Kafka lag increase.
3. Follow steps 2 to 6 of [HighDetectionLatency](#highdetectionlatency).

**Escalate** immediately if *Error budget remaining* is below 25%: further slow minutes will exhaust it.

## InferenceBackpressureSustained

**What it means.** For 5 minutes the inference queue stayed above its limit, so the engine has
been sampling events (non-critical events are skipped; critical ones are still scored). Detection
coverage is reduced, even if latency looks fine.

**Immediate actions**
1. Check the event rate against `observability.slo.min_throughput_events_per_s` (500 events/s).
   Is the simulator or an upstream source sending far more than usual?
2. Check *Model inference duration*; a slow model reduces throughput.
3. Add capacity: raise the inference worker count in `configs/config.yaml` (`inference` section) and
   restart `api`, or reduce the simulator speed in a test environment.

**Escalate** if backpressure persists for an hour or the sampled share keeps growing.

## KafkaLagHigh

**What it means.** The consumer group is more than 10000 messages behind the end of a topic
(`scad_kafka_consumer_lag`, label `topic`) for 2 minutes. Events are processed late, so latency and
alert freshness suffer, and a long backlog can outlast topic retention (7 days).

**Immediate actions**
1. Open *Kafka consumer lag per topic* to see which topic. Open Kafka UI (http://localhost:8080) and
   check the consumer group's per-partition lag: one stuck partition vs. all partitions.
2. `docker compose ... logs api` and look for `consumer_worker_restarts`, commit failures
   (`scad_consumer_commit_failures_total`) or repeated rebalances (`scad_consumer_rebalances_total`).
3. Check that the broker is healthy: `docker compose ... ps kafka`.
4. If the consumers are healthy but slow, treat it as a capacity problem (see HighDetectionLatency
   step 5). If a poison message loops, check the `dlq-events` topic.
5. Do not delete the consumer group offsets unless you accept losing the backlog.

**Escalate** if lag is still growing 30 min after a restart of `api`.

## ModelF1Degradation

**What it means.** The F1 stored with the currently loaded version of a model
(`scad_model_f1_score{model=...}`, taken from its registry `metadata.json`) is below 0.7 for
10 minutes. The model is weaker than its quality floor (the project SLO is 0.80).

**Immediate actions**
1. Read the `model` label to see which model, then list its versions in the model registry and compare
   the stored F1 with the previous version.
2. If a recent version is worse, restore the previous version as the latest and call
   `POST /api/v1/models/reload` (needs `API_ADMIN_KEY` when it is set).
3. Check *False positive rate (rolling 1 h)*: a degrading model usually shows up there first.
4. Trigger retraining (the feedback-volume and drift triggers, or manually) and watch
   `scad_retraining_runs_total{outcome}`.

**Note.** This alert reflects the offline F1 the model was saved with, not live accuracy. Live
quality is covered by [HighFalsePositiveRate](#highfalsepositiverate).

**Escalate** to the ML owner if no version above 0.7 is available.

## HighFalsePositiveRate

**What it means.** More than 15% (SLO `max_false_positive_rate`) of analyst true/false-positive
verdicts in the last hour were false positives, with at least 20 verdicts in that hour. Analysts
are being flooded with bad alerts.

**Immediate actions**
1. Open *False positive rate (rolling 1 h)* and the dashboard's Model Health page to see which
   entities or models are noisy.
2. Check whether the per-entity thresholds are being recalibrated (feedback analytics at
   `GET /api/v1/feedback/analytics`) and whether a drift alert was published on `model-health`.
3. If one source dominates (for example one warehouse), check for a faulty sensor or a data change
   rather than a model fault.
4. If it is broad, trigger retraining or recalibration (`POST /api/v1/feedback/recalibrate`).

**Escalate** to the ML owner if the rate stays above 15% for a day.

## ApiDown

**What it means.** Prometheus could not scrape `api:8000/metrics` for a minute. The API and the
streaming inference engine run in one process, so detection has probably stopped. Latency and lag
alerts are inhibited while this one is firing.

**Immediate actions**
1. `docker compose ... ps api` and `curl -s localhost:8000/health`.
2. `docker compose ... logs --tail=200 api` for a crash or a failed model load.
3. Restart: `docker compose -f docker/docker-compose.full.yml restart api` (allow 45 s for graceful shutdown).
4. If it crash-loops after a model change, restore the previous model version in the registry volume.

**Escalate** at once if the API does not come back within 10 minutes.

---

## Testing the alert path

To check that notifications reach the webhook without breaking anything:

```bash
curl -s -XPOST localhost:9093/api/v2/alerts -H 'Content-Type: application/json' \
  -d '[{"labels":{"alertname":"TestAlert","severity":"warning"},"annotations":{"summary":"manual test"}}]'
docker compose -f docker/docker-compose.full.yml exec alert-webhook tail -n 1 /var/log/scad-alerts/alerts.jsonl
```

Notification appears after `group_wait` (10 s).
