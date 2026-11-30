"""Day 28 hardening tests: dropped-out sensors, clock skew, cold start and a full DLQ queue.

These cover the edge cases that earlier days left to chance: nothing used to call the idle
cleanups on the running inference path, and the dead-letter publisher gave up on the first full
producer queue.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest
from confluent_kafka import KafkaException

from src.api.service import InferenceService
from src.kafka.pipeline import DeadLetterPublisher
from src.kafka.streaming_inference import StreamingInferenceEngine
from src.models.model_registry import ModelRegistry
from src.utils.config import AppConfig
from tests.unit.test_streaming_inference import Rig, make_config, warehouse

SENSOR_A = "wh1-A-temp-01"
SENSOR_B = "wh1-A-temp-02"


def make_service(tmp_path: Path) -> InferenceService:
    """A service with an empty model registry (statistical detector only)."""
    service = InferenceService(make_config(tmp_path), ModelRegistry(tmp_path / "registry"))
    service.start()
    return service


def score(service: InferenceService, offset_s: float, value: float, sensor: str) -> Any:
    """Score one cold-storage reading ``offset_s`` seconds after the test epoch."""
    message = warehouse(int(offset_s), value, sensor)
    return service.evaluate(message, message.payload.model_dump())


# --------------------------------------------------------------------------- #
# Sensor dropout: silent entities age out and may come back
# --------------------------------------------------------------------------- #
def test_housekeeping_forgets_a_sensor_that_stopped_sending(tmp_path):
    service = make_service(tmp_path)
    for i in range(30):
        score(service, i, 3.0, SENSOR_A)
    assert service.aggregator.entity_count == 1

    # Sensor B keeps reporting an hour later; sensor A has been silent since.
    for i in range(10):
        score(service, 3600 + i, 3.0, SENSOR_B)
    assert service.aggregator.entity_count == 2

    removed = service.housekeeping()

    assert removed["aggregator"] == 1
    assert service.aggregator.entity_count == 1


def test_housekeeping_on_a_fresh_service_is_a_no_op(tmp_path):
    removed = make_service(tmp_path).housekeeping()
    assert removed == {"aggregator": 0, "cache": 0, "dedup": 0}


def test_an_entity_can_return_after_it_was_forgotten(tmp_path):
    service = make_service(tmp_path)
    for i in range(30):
        score(service, i, 3.0, SENSOR_A)
    for i in range(10):
        score(service, 3600 + i, 3.0, SENSOR_B)
    service.housekeeping()

    result = score(service, 3700, 3.1, SENSOR_A)  # A is back: a cold start again, not a crash

    assert result.score.entity_id == SENSOR_A
    assert service.aggregator.entity_count == 2


def test_one_failing_cleanup_does_not_stop_the_others(tmp_path, monkeypatch):
    service = make_service(tmp_path)
    for i in range(30):
        score(service, i, 3.0, SENSOR_A)
    for i in range(10):
        score(service, 3600 + i, 3.0, SENSOR_B)

    def boom() -> int:
        raise RuntimeError("cache exploded")

    monkeypatch.setattr(service.cache, "purge_expired", boom)

    removed = service.housekeeping()

    assert removed["cache"] == 0
    assert removed["aggregator"] == 1  # the step after the failing one still ran


def test_the_engine_monitor_runs_housekeeping_and_survives_its_failure(tmp_path):
    cfg = make_config(tmp_path)
    cfg = cfg.model_copy(
        update={"inference": cfg.inference.model_copy(update={"housekeeping_interval_s": 0.05})}
    )
    service = InferenceService(cfg, ModelRegistry(tmp_path / "registry"))
    service.start()
    calls: list[float] = []

    def flaky_housekeeping() -> dict[str, int]:
        calls.append(time.monotonic())
        raise RuntimeError("housekeeping exploded")

    service.housekeeping = flaky_housekeeping  # type: ignore[method-assign]
    engine = StreamingInferenceEngine.from_config(service, snapshots=False, monitor_interval_s=0.02)

    async def go() -> None:
        await engine.start()
        await asyncio.sleep(0.5)
        await engine.stop()

    asyncio.run(go())

    assert len(calls) >= 2  # it kept being scheduled after the first failure


def test_housekeeping_can_be_switched_off(tmp_path):
    cfg = make_config(tmp_path)
    cfg = cfg.model_copy(
        update={"inference": cfg.inference.model_copy(update={"housekeeping_interval_s": 0})}
    )
    service = InferenceService(cfg, ModelRegistry(tmp_path / "registry"))
    service.start()
    calls: list[int] = []
    service.housekeeping = lambda: calls.append(1) or {}  # type: ignore[method-assign,return-value]
    engine = StreamingInferenceEngine.from_config(service, snapshots=False, monitor_interval_s=0.02)

    async def go() -> None:
        await engine.start()
        await asyncio.sleep(0.2)
        await engine.stop()

    asyncio.run(go())

    assert calls == []


def test_housekeeping_interval_must_not_be_negative():
    with pytest.raises(ValueError):
        AppConfig.model_validate({"inference": {"housekeeping_interval_s": -1}})


# --------------------------------------------------------------------------- #
# Clock skew and cold start on the scoring path
# --------------------------------------------------------------------------- #
def test_cold_start_scores_the_first_events_without_alerting(tmp_path):
    service = make_service(tmp_path)
    for i in range(5):
        result = score(service, i, 3.0, SENSOR_A)
        assert result.alert is None


def test_events_up_to_30_seconds_late_are_scored_and_later_ones_do_not_crash(tmp_path):
    service = make_service(tmp_path)
    for i in range(0, 120):
        score(service, i, 3.0, SENSOR_A)

    within = score(service, 100, 3.0, SENSOR_A)  # 19 s behind the newest event: accepted
    far_behind = score(service, 10, 3.0, SENSOR_A)  # 109 s behind: dropped by the watermark

    assert within.outcome.status in {"emitted", "late_accepted"}
    assert far_behind.outcome.status == "dropped_late"
    # Both were still scored and reported, so an out-of-order stream never raises.
    assert within.score.entity_id == far_behind.score.entity_id == SENSOR_A


def test_a_stream_shuffled_within_the_tolerance_never_raises(tmp_path):
    service = make_service(tmp_path)
    order = list(range(60))
    for start in range(0, 60, 10):  # reverse every block of ten seconds
        order[start : start + 10] = reversed(order[start : start + 10])
    for second in order:
        assert score(service, second, 3.0, SENSOR_A).score is not None


# --------------------------------------------------------------------------- #
# Dead-letter publisher: a full producer queue is retried once
# --------------------------------------------------------------------------- #
class StubProducer:
    """A producer whose ``produce`` fails a configurable number of times."""

    def __init__(self, failures: list[BaseException]) -> None:
        self.failures = list(failures)
        self.sent: list[bytes] = []
        self.polls: list[float] = []

    def produce(self, topic: str, value: bytes, key: Any = None) -> None:
        if self.failures:
            raise self.failures.pop(0)
        self.sent.append(value)

    def poll(self, timeout: float = 0) -> int:
        self.polls.append(timeout)
        return 0

    def flush(self, timeout: float | None = None) -> int:
        return 0


def consumed() -> Any:
    from src.kafka.consumer import ConsumedMessage

    return ConsumedMessage(
        topic="warehouse-sensors",
        partition=0,
        offset=7,
        key="k",
        value=b"{not json",
        timestamp_ms=0,
    )


def test_dead_letter_retries_once_when_the_producer_queue_is_full():
    producer = StubProducer([BufferError("queue full")])

    DeadLetterPublisher(producer, "dlq-events")(consumed(), ValueError("bad"), 1)

    assert len(producer.sent) == 1
    assert producer.polls[0] > 0  # it served delivery callbacks before the retry


def test_dead_letter_raises_when_the_queue_stays_full():
    producer = StubProducer([BufferError("full"), BufferError("still full")])

    with pytest.raises(BufferError):
        DeadLetterPublisher(producer, "dlq-events")(consumed(), ValueError("bad"), 1)

    assert producer.sent == []


def test_dead_letter_reraises_kafka_errors_so_the_consumer_can_log_the_loss():
    producer = StubProducer([KafkaException("broker gone")])

    with pytest.raises(KafkaException):
        DeadLetterPublisher(producer, "dlq-events")(consumed(), ValueError("bad"), 1)


def test_rig_fixture_still_builds(tmp_path):
    """Guards the helper import: the shared test rig must stay constructible."""
    assert Rig(tmp_path).service.models.is_loaded
