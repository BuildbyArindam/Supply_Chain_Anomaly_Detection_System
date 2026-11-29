# Case study: real-time anomaly detection for supply chains

## The problem

A cold-storage compressor degrades over an afternoon. A truck leaves its route and stops. A stock count
drops by forty units with no matching order. None of these is hard to see afterwards. They are hard to see
while they are happening, across three streams with different shapes and failure modes, where an alert
system that cries wolf gets switched off within a week.

I set out to build the whole path from raw events to an analyst's decision: ingest, detect, explain, collect
feedback and learn from it. The goal was a system someone could run, watch and trust, with measured results.

## Approach

**Simulate with ground truth.** I had no real sensor logs, so I wrote simulators for warehouse
temperature and humidity, vehicle GPS and inventory movements, each injecting point, contextual and
collective anomalies at known rates. Every event carries a hidden label. That is the central trade-off
([ADR-003](adr/ADR-003-simulated-data.md)): I can measure precision and recall exactly, but the results
describe my simulator, not the world, and I say so wherever I quote a number.

**Stream with Kafka.** Events flow through Kafka, keyed by entity so each sensor, truck or SKU stays in order
on one partition. The producer retries with backoff and routes failures to a dead-letter topic, the consumer
commits offsets manually and exports lag, and windowed aggregation builds 1, 5 and 15-minute features.

**Ensemble four detectors.** No single method suited all three anomaly types, so I combined four. A
statistical detector (Z-score, IQR and CUSUM) is fast and exact on spikes. An Isolation Forest handles
tabular feature combinations. An LSTM autoencoder flags sequences it cannot reconstruct, aimed at slow
drifts. A bidirectional LSTM classifier learns point and contextual signatures from labels. A LightGBM meta-learner stacks their scores, with a weighted-average
fallback if it is missing ([ADR-002](adr/ADR-002-ensemble.md)).

**Close the loop.** Analysts mark alerts as true or false positives. A false-positive burst raises that
entity's threshold immediately; the meta-learner is recalibrated periodically; a Page-Hinkley test watches
for a shift in feedback and can trigger retraining. A retrained challenger replaces the champion only if it
beats it on held-out data.

**Make it operable.** A FastAPI service exposes prediction, feedback and model management, and a six-page
Dash dashboard shows live alerts, sensor charts, a vehicle map and model health. Docker Compose runs nine
services including Prometheus, Grafana and Alertmanager, with runbooks for each alert.

## Challenges

**Evaluation that does not flatter the model.** The LSTM classifier scored a contextual F1 of 0.46 in its own notebook, yet on the final
held-out day its contextual recall was 10.7%. The LSTM autoencoder ranked collective windows reasonably
well, but at its best threshold it raised false alarms on 39.9% of normal readings. So the final comparison
uses one protocol: each model's threshold is chosen on a separate segment, then scored once on a day it
never saw. I would rather publish those numbers.

**Batch versus stream.** Isolation Forest scoring paid a fixed cost per call. Scoring 32 events at a time
raised throughput from 49 to 119 events per second with identical verdicts, but each event now waits for its
batch, and p99 latency rose to 954 ms against a 500 ms target. I documented that trade-off.

**A fix that did not help.** TorchScript is the textbook answer to slow LSTM inference. I tested it end to
end and it changed throughput by under 1%, so I did not adopt it. I did not investigate why.

## Results

On a held-out simulated day of 24,888 scored events, the stacked ensemble reached **F1 0.644** with 0.930
precision, 0.492 recall and a 0.2% false-positive rate. The best single model, the LSTM classifier, reached
0.576. The statistical and stacked models catch every point anomaly.

Three targets are not met: F1 reached 0.644 against 0.8, throughput 119 events per second against 500,
and batched p99 latency 954 ms against 500 ms (35 ms per event). The false-positive target is met. Dashboard
load time is unmeasured: the benchmark environment had no Docker daemon, so the full-stack run is pending.

## What it taught me

Contextual anomalies, such as a reading that is normal at noon and alarming at 3 a.m., are 60% of the events
in my data and the weakest result: no model detects more than 23.3% of them at an acceptable false-alarm
rate. That is where the next effort belongs, ahead of any new architecture.

I also learned how much of an ML system is not the model. The feedback loop, the dead-letter queue and the
evaluation protocol took more thought than any network layer, and they separate a demo from something you
could put on call.

## Impact and next steps

The result is a complete path from raw events to analyst feedback (about 32,000 lines of source, 19,000 of
tests, five decision records, a model card per detector) and a measured baseline to improve.
Next: close the throughput gap with parallel consumers and fewer Monte Carlo passes, improve contextual
detection, then validate on real sensor data.
