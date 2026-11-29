# ADR-005: In-memory feature cache (instead of Redis)

- **Status:** Accepted for the current single-process deployment. Revisit before running more than one API replica.
- **Recorded:** 2026-11-29 (Day 26). The decision was taken on Day 5.
- **Related:** `src/kafka/feature_cache.py`, [DOCKER.md scaling notes](https://github.com/BuildbyArindam/Supply_Chain_Anomaly_Detection_System/blob/main/DOCKER.md)

## Context

The windowed features of every sensor, vehicle and SKU have to be readable at scoring time: the
LSTM models need the last 30 to 60 feature vectors of an entity, and the dashboard reads recent
readings for its time-series charts. The data is small and short-lived. The stream is keyed by
entity, so each entity's data is written by one consumer.

## Decision

Implement a thread-safe, dict-based `FeatureCache` that satisfies a small `FeatureStore` protocol
(`store_features`, `get_features`, `get_history`). Every stored value is a JSON-serialisable
`WindowedFeatures`, and each operation maps onto a Redis command (`LPUSH` + `LTRIM`, `LINDEX 0`,
`LRANGE`, `EXPIRE`), so a Redis implementation can replace it without changing any caller.

Behaviour: each entity keeps one bounded history per window length (default 256 entries); an entity
expires one hour (`features.cache_ttl_s`) after its last update; expired data is purged lazily and in
bulk; `max_entities` bounds memory by dropping the entity stored longest ago.

## Rationale

- **No extra service.** One process, one container. The development loop stays `make run-streaming`
  with no Redis to start.
- **Latency.** A dict lookup under a lock is cheaper than a network round trip, and the scoring path
  reads the cache for every event.
- **Low risk.** The interface is the contract. The ensemble, the sequence builder and the dashboard
  depend on `FeatureStore`, not on the dict.
- **Right-sized.** At the default scale (12 sensors, 5 vehicles, 50 SKUs, three window lengths) the
  data fits in memory many times over.

## Consequences

**Positive**

- Simple to run, test and reason about. The test suite uses the same class.
- Reads from the dashboard's telemetry endpoints do not count as cache hits or misses, so the
  `scad_cache_hit_ratio` metric stays meaningful.

**Negative**

- **State is lost on restart.** After a restart, every entity needs its warm-up period again: the
  LSTM autoencoder returns a warm-up result (score 0) until an entity has enough warm history. In
  the autoencoder notebook, all 12 sensors were still warming up after 5 minutes of stream and
  none after 20.
- **Not shareable.** Each API replica would hold its own cache, its own alert store and its own
  feedback store, so the dashboard would see only the replica it talks to. The API therefore runs
  as a single replica. Scaling out needs the cache, the `AnomalyStore` and the `FeedbackStore` moved
  to shared storage, and events to be keyed so each entity stays on one consumer.
- **The statistical baselines are in memory too.** They are online learners kept in the service and
  are rebuilt after a restart.
- **Memory is bounded by configuration only.** `max_entities` and the history length protect it, but
  a large increase in entities needs them revisited.
- **Not durable.** The alert store snapshots to JSON every 5 minutes and the feedback store writes
  atomically on change, but the cache itself has no persistence.

## Alternatives considered

| Alternative | Why not now |
|---|---|
| Redis in development and production | Adds a service and a network hop for no benefit at one process and 67 entities. The interface was designed so this stays a drop-in change. |
| Persist the cache to disk | Would shorten the post-restart warm-up but adds write load to the hot path. Not needed while restarts are rare and warm-up takes minutes. |
| Recompute features from Kafka on start-up | Possible because topics retain 7 days, and a replay would rebuild the windows exactly. Not implemented. |
