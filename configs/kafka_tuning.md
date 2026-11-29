# Kafka tuning guide (Day 25)

Applied in `configs/config.yaml` (and the defaults in `src/utils/config.py`). Every value can be
overridden per environment (`KAFKA_PRODUCER_BATCH_SIZE`, `KAFKA_PRODUCER_LINGER_MS`,
`KAFKA_PRODUCER_COMPRESSION`, `KAFKA_CONSUMER_MAX_POLL_RECORDS`, `KAFKA_CONSUMER_FETCH_MIN_BYTES`,
`KAFKA_CONSUMER_FETCH_WAIT_MAX_MS`).

## Status of the measurements

**The before/after latency numbers have not been measured yet.** The sandbox these changes were
written in has no Docker daemon and no broker, so the harness is written and unit-checked but was
not run against Kafka. Run it on the Docker stack and paste the output into the table below:

```bash
docker compose -f docker/docker-compose.full.yml up -d kafka kafka-init
python scripts/benchmark_kafka.py --bootstrap localhost:9092 --messages 20000 --rate 2000
python scripts/benchmark_kafka.py --bootstrap localhost:9092 --messages 50000 --burst
```

The harness measures each setting **on its own** against the baseline (Kafka client defaults:
`batch.size=16384`, `linger.ms=0`, no compression, `fetch.min.bytes=1`, 100 messages per poll), then
all of them together, reporting the median-by-p99 of 3 runs. The values below are the settings
asked for in the Day 25 brief; the "expected" column is reasoning, not a result.

## Producer

| Setting | Value | Why | Expected effect | Measured (p50 / p99, msg/s) |
|---|---|---|---|---|
| `batch.size` | 65536 | Sensor events are ~300 B; the default 16 KB batch holds ~50. A 64 KB batch lets a burst fill fewer, larger requests | Higher throughput under burst; no effect at low rate (batches are sent when `linger.ms` expires) | NOT MEASURED |
| `linger.ms` | 5 | Waits up to 5 ms to fill a batch instead of sending every message alone | Adds up to 5 ms to produce latency at low rate; fewer requests at high rate | NOT MEASURED |
| `compression.type` | snappy | Cheap CPU, ~2-3x smaller JSON on the wire; compresses whole batches, so it pairs with the two settings above | Less network and broker disk; neutral or slightly positive on latency over a real network, slightly negative on loopback | NOT MEASURED |

The 5 ms of `linger.ms` is the only change that can only *add* latency; the p99 budget is 500 ms, so
the cost is about 1% of it. Remove it if the measured produce p99 rises by more than that.

## Consumer

| Setting | Value | Why | Expected effect | Measured |
|---|---|---|---|---|
| `fetch.min.bytes` | 1024 | The broker holds a fetch until 1 KB is ready, so the consumer receives fewer, fuller responses | Fewer fetch round trips under load | NOT MEASURED |
| `fetch.wait.max.ms` | 50 (new, see below) | Caps how long the broker may hold a fetch waiting for `fetch.min.bytes` | Bounds the latency that `fetch.min.bytes` can add | NOT MEASURED |
| `max.poll.records` | 500 | Upper bound of records handled per poll (`num_messages` of `consume()`; librdkafka has no property of this name) | Fewer polls per burst; larger scoring batches for the streaming engine | NOT MEASURED |

### Why `fetch.wait.max.ms=50` was added

`fetch.min.bytes=1024` on its own has a latency trap. At a low rate (a quiet warehouse at night)
1 KB of events takes a long time to accumulate, and the broker will hold the fetch for
`fetch.wait.max.ms`, which defaults to 500 ms. That alone would consume the entire p99 budget. With
the cap at 50 ms a quiet stream pays at most 50 ms and a busy stream pays nothing, because the 1 KB
threshold is met immediately. This is the one setting in this change that was not in the brief.

## Related inference settings (same change)

| Setting | Value | Notes |
|---|---|---|
| `inference.batch_scoring_min_events` | 8 | The streaming engine scores a backlog of at least this many queued events in one `EnsembleDetector.detect_many` call per source type instead of one by one. Events of the same entity are split into waves so per-entity order is preserved. Active only when trained models are loaded. Set `0` to disable |
| `inference.torchscript` | see `docs/slo_report.md` | LSTM members run through verified `torch.jit.trace` modules. Off unless the end-to-end speedup exceeds 20% |

## Reading consumer lag during a burst

```bash
scripts/kafka_lag.sh 2 30      # every 2 s for 30 s while `start_simulation.py --no-throttle` runs
```

`kafka-consumer-groups --describe --group anomaly-detector-inference` is what the script runs. Lag
that grows during the burst and returns to 0 afterwards means the consumer keeps up on average;
lag that never returns to 0 means the scoring stage is the bottleneck (see the SLO report).
