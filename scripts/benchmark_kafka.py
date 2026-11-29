"""Before/after Kafka tuning benchmark against a real broker (Day 25).

Produces ``--messages`` events at ``--rate`` msg/s into a scratch topic and consumes them, one
variant at a time, recording **produce-to-consume latency** (p50/p95/p99) and consumer throughput.
Each tuned setting is measured on its own against the baseline, then all together, so every change
in ``configs/kafka_tuning.md`` can be justified by its own numbers.

Baseline = the Kafka client defaults (batch.size 16384, linger.ms 0, no compression,
fetch.min.bytes 1, 100 messages per poll). It does not run without a broker:

    python scripts/benchmark_kafka.py --bootstrap localhost:9092 --messages 20000 --rate 2000
    python scripts/benchmark_kafka.py --bootstrap localhost:9092 --burst   # as fast as possible
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

BASELINE_PRODUCER: dict[str, Any] = {
    "batch.size": 16384,
    "linger.ms": 0,
    "compression.type": "none",
}
BASELINE_CONSUMER: dict[str, Any] = {"fetch.min.bytes": 1, "fetch.wait.max.ms": 500}
BASELINE_POLL = 100


@dataclass(frozen=True)
class Variant:
    """A named combination of producer / consumer settings."""

    name: str
    producer: dict[str, Any] = field(default_factory=dict)
    consumer: dict[str, Any] = field(default_factory=dict)
    poll: int = BASELINE_POLL


VARIANTS: tuple[Variant, ...] = (
    Variant("baseline"),
    Variant("batch.size=65536", producer={"batch.size": 65536}),
    Variant("linger.ms=5", producer={"linger.ms": 5}),
    Variant("compression=snappy", producer={"compression.type": "snappy"}),
    Variant("fetch.min.bytes=1024", consumer={"fetch.min.bytes": 1024}),
    Variant(
        "fetch.min.bytes=1024 + wait 50ms",
        consumer={"fetch.min.bytes": 1024, "fetch.wait.max.ms": 50},
    ),
    Variant("max.poll.records=500", poll=500),
    Variant(
        "all tuned",
        producer={"batch.size": 65536, "linger.ms": 5, "compression.type": "snappy"},
        consumer={"fetch.min.bytes": 1024, "fetch.wait.max.ms": 50},
        poll=500,
    ),
)


def summarize(latencies_s: Sequence[float], wall_s: float, received: int) -> dict[str, float]:
    """Latency percentiles (ms) and throughput for one variant."""
    if not len(latencies_s):
        return {"received": 0, "throughput_mps": 0.0}
    ms = np.asarray(latencies_s) * 1000.0
    p50, p95, p99 = (float(v) for v in np.percentile(ms, [50, 95, 99], method="higher"))
    return {
        "received": received,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "max_ms": float(np.max(ms)),
        "throughput_mps": received / wall_s if wall_s > 0 else 0.0,
    }


def run_variant(
    bootstrap: str, variant: Variant, messages: int, rate: float, payload: int
) -> dict[str, Any]:
    """Produce and consume ``messages`` messages with ``variant``'s settings."""
    from confluent_kafka import Consumer, Producer  # imported late: only needed with a broker
    from confluent_kafka.admin import AdminClient, NewTopic

    topic = f"bench-{uuid.uuid4().hex[:8]}"
    admin = AdminClient({"bootstrap.servers": bootstrap})
    for future in admin.create_topics(
        [NewTopic(topic, num_partitions=3, replication_factor=1)]
    ).values():
        future.result(30)
    producer = Producer({"bootstrap.servers": bootstrap, **BASELINE_PRODUCER, **variant.producer})
    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap,
            "group.id": f"bench-{uuid.uuid4().hex[:8]}",
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
            **BASELINE_CONSUMER,
            **variant.consumer,
        }
    )
    consumer.subscribe([topic])
    consumer.poll(5)  # join the group before the timed region
    filler = "x" * payload
    latencies: list[float] = []
    received = 0
    started = time.perf_counter()
    interval = 1.0 / rate if rate > 0 else 0.0
    next_send = started
    sent = 0
    while received < messages and time.perf_counter() - started < 120:
        while sent < messages and time.perf_counter() >= next_send:
            body = json.dumps({"t": time.time(), "pad": filler}).encode()
            producer.produce(topic, body, key=str(sent % 64).encode())
            producer.poll(0)
            sent += 1
            next_send += interval
        for message in consumer.consume(num_messages=variant.poll, timeout=0.05):
            if message.error():
                continue
            latencies.append(time.time() - json.loads(message.value() or b"{}")["t"])
            received += 1
    wall = time.perf_counter() - started
    producer.flush(10)
    consumer.close()
    admin.delete_topics([topic])
    return {"variant": variant.name, **summarize(latencies, wall, received)}


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bootstrap", default="localhost:9092")
    parser.add_argument("--messages", type=int, default=20000)
    parser.add_argument("--rate", type=float, default=2000.0, help="msg/s; 0 = as fast as possible")
    parser.add_argument("--burst", action="store_true", help="shorthand for --rate 0")
    parser.add_argument("--payload", type=int, default=300, help="bytes of padding per message")
    parser.add_argument(
        "--repeats", type=int, default=3, help="runs per variant (median is reported)"
    )
    parser.add_argument("--out", default="reports/benchmark_kafka.json")
    args = parser.parse_args(argv)
    rate = 0.0 if args.burst else args.rate
    results: list[dict[str, Any]] = []
    for variant in VARIANTS:
        runs = [
            run_variant(args.bootstrap, variant, args.messages, rate, args.payload)
            for _ in range(args.repeats)
        ]
        runs.sort(key=lambda r: r.get("p99_ms", float("inf")))
        results.append({**runs[len(runs) // 2], "runs": len(runs)})  # median run by p99
        r = results[-1]
        print(
            f"{r['variant']:<36} p50 {r.get('p50_ms', 0):7.1f} ms  "
            f"p99 {r.get('p99_ms', 0):7.1f} ms  {r['throughput_mps']:8.0f} msg/s"
        )
    out = {
        "rate": rate,
        "messages": args.messages,
        "payload_bytes": args.payload,
        "results": results,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
