# ADR-001: Kafka for streaming (instead of in-process Python queues)

- **Status:** Accepted
- **Recorded:** 2026-11-29 (Day 26). The decision was taken on Day 4 when the Kafka layer was built.
- **Related:** [ADR-005](ADR-005-in-memory-cache.md), [Architecture](../architecture.md)

## Context

The system ingests three event streams with different rates: warehouse sensors (one reading per
second per sensor), vehicle GPS (every 10 seconds) and inventory events (every 5 seconds). The
detectors depend on per-entity order, because the windowed aggregates and the online statistical
baselines are stateful. The system also needs to replay data, absorb bursts without losing
events, and run producers and consumers as separate processes.

The simplest alternative is to have the simulator hand events to the detector through a Python
`queue.Queue` or `asyncio.Queue` inside one process.

## Decision

Use Apache Kafka (KRaft mode, `confluentinc/cp-kafka:7.6.0`) as the transport between the
producers and the inference engine, with one topic per source type, `entity_id` as the partition
key, and a dead-letter topic for failed messages. Use the `confluent-kafka` client.

## Rationale

- **Per-entity ordering.** Keying by `entity_id` puts every reading of one sensor on one
  partition. The stream processor and the online detectors rely on that order.
- **Decoupling.** The simulator, the inference engine and the dashboard are separate containers.
  An in-process queue would force them into one process and make the producer side impossible to
  swap for real devices.
- **Burst absorption and replay.** Topics retain 7 days of data. When the inference engine falls
  behind, the backlog stays in Kafka, not in memory. The engine's backpressure code relies on this:
  when its internal queues fill, it blocks the consumer thread and the backlog stays in the log.
- **Offsets and delivery semantics.** Consumer groups with manual offset commits give at-least-once
  delivery; duplicates are dropped by `message_id`.
- **A realistic production shape.** A Kafka topic layout is what the portfolio goal needs to show,
  and it maps directly to managed services such as MSK.
- **Operational visibility.** Consumer lag is a first-class signal. It is exported as
  `scad_kafka_consumer_lag` and drives the `KafkaLagHigh` alert.

## Consequences

**Positive**

- Producers and consumers scale and fail independently.
- Failed messages are inspectable in `dlq-events` instead of being lost.
- The same pipeline can score live traffic or replayed history.

**Negative**

- A broker is another thing to run, size and secure. The Docker stack runs a single node with
  replication factor 1, so there is no failover and a broker loss loses unconsumed data.
- The clients are configured for plaintext only. Connecting to a secured cluster (for example
  Amazon MSK with TLS or SASL) needs configuration keys the code does not expose yet.
- Offsets are committed when an event is *queued*, not when it is scored. After a crash, events
  that were queued but not yet scored are not rescored (see the delivery notes in
  `src/kafka/streaming_inference.py`).
- The inference engine still uses in-process asyncio queues after the consumer, so Kafka removes
  the producer/consumer coupling but not the need to handle backpressure inside the engine.
- The Kafka tuning changes (`batch.size`, `linger.ms`, compression, fetch settings) were applied
  but their before/after latency was never measured; see `configs/kafka_tuning.md`.

## Alternatives considered

| Alternative | Why not |
|---|---|
| `queue.Queue` / `asyncio.Queue` in one process | No replay, no durability, no separation of producer and consumer, and nothing to monitor lag on. Fine for a unit test (the test suite uses an in-memory broker for exactly that), wrong for the system. |
| Redis Streams | Would also give ordered, consumer-group reads. It was not chosen because Kafka's partitioned log, retention-based replay and lag tooling are the more standard fit for this kind of pipeline, and the portfolio goal is to show Kafka. Redis Streams would be a reasonable choice for a smaller deployment. |
