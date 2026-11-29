# Architecture Decision Records

An ADR records one significant design decision: the situation that forced it, what was decided, why,
and what it costs. Each record here has the sections **Context, Decision, Rationale, Consequences**,
plus the alternatives that were considered.

| ADR | Decision | Status |
|---|---|---|
| [ADR-001](ADR-001-kafka.md) | Kafka for streaming, instead of in-process Python queues | Accepted |
| [ADR-002](ADR-002-ensemble.md) | An ensemble of four detectors with a stacking meta-learner, instead of one best model | Accepted |
| [ADR-003](ADR-003-simulated-data.md) | Simulated data with ground-truth labels, instead of unsupervised-only on real data | Accepted |
| [ADR-004](ADR-004-dash.md) | Dash for the analyst dashboard, instead of React or Grafana | Accepted |
| [ADR-005](ADR-005-in-memory-cache.md) | An in-memory feature cache, instead of Redis | Accepted for a single process; revisit before scaling out |

The decisions were taken while the system was built (Days 2 to 18 of the project plan) and written up
on Day 26. Where a record cites a measurement, the notebook or report it came from is named, so a
number can be traced and re-run.

## Writing a new record

Copy an existing file, give it the next number, and keep the same sections. Record the status as
*Proposed*, *Accepted*, or *Superseded by ADR-nnn*. Do not edit an accepted record to change its
decision: add a new record that supersedes it and update the old one's status.
