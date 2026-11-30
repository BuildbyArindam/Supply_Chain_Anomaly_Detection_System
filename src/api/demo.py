"""Demo mode: run the simulator inside the API process, with no Kafka (Day 29).

The full system streams events through Kafka. A public live demo cannot rely on that: free hosting
tiers do not offer a Kafka broker, and Upstash, the free option the plan originally suggested,
deprecated its Kafka product in September 2024 and no longer accepts new users.
``DEMO_MODE=true`` replaces the broker with a background
thread that feeds the same :meth:`InferenceService.evaluate` path the stream engine uses, so the
alerts, telemetry, feedback and model-health endpoints behave exactly as they do in the full stack.

What the thread does:

1. Starts the simulation ``DEMO_PREPOPULATE_SECONDS`` (default one hour) in the past and scores
   that history as fast as the CPU allows, so the dashboard has alerts and charts on first load.
2. Catches up to the wall clock, then keeps going in real time (one simulated second per second),
   so event timestamps never run ahead of "now".

The data is simulated, like everything else in this project; the README says so.

Environment variables:

* ``DEMO_MODE``: ``1`` / ``true`` / ``yes`` / ``on`` turns it on (default off).
* ``DEMO_PREPOPULATE_SECONDS``: simulated history to score at start-up (default ``3600``;
  ``0`` skips it).
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Final

from src.data_simulation.orchestrator import SimulationEvent, SimulationOrchestrator
from src.kafka.schemas import PAYLOAD_MODELS, KafkaMessage
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from src.api.service import InferenceService
    from src.utils.config import AppConfig

DEMO_MODE_ENV: Final = "DEMO_MODE"
PREPOPULATE_ENV: Final = "DEMO_PREPOPULATE_SECONDS"
DEFAULT_PREPOPULATE_S: Final = 3600.0

#: Sources that have an ensemble. Order events are not scored by any detector.
SCORED_SOURCES: Final = frozenset({"warehouse", "vehicle", "inventory"})

_TRUE: Final = frozenset({"1", "true", "yes", "on"})
_FALSE: Final = frozenset({"", "0", "false", "no", "off"})
_log = get_logger(__name__)


@dataclass(frozen=True)
class DemoSettings:
    """Demo-mode switches read from the environment."""

    enabled: bool = False
    prepopulate_s: float = DEFAULT_PREPOPULATE_S

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> DemoSettings:
        """Parse :data:`DEMO_MODE_ENV` and :data:`PREPOPULATE_ENV`.

        Raises:
            ValueError: A variable has a value that is neither a recognised flag nor, for the
                history length, a non-negative number. Failing at start-up beats silently running
                a demo the operator did not ask for.
        """
        flag = environ.get(DEMO_MODE_ENV, "").strip().lower()
        if flag in _TRUE:
            enabled = True
        elif flag in _FALSE:
            enabled = False
        else:
            raise ValueError(f"{DEMO_MODE_ENV} must be true or false, got {flag!r}")

        raw = environ.get(PREPOPULATE_ENV, "").strip()
        if not raw:
            return cls(enabled=enabled)
        try:
            seconds = float(raw)
        except ValueError:
            raise ValueError(f"{PREPOPULATE_ENV} must be a number, got {raw!r}") from None
        if seconds < 0 or math.isnan(seconds):
            raise ValueError(f"{PREPOPULATE_ENV} must be >= 0, got {raw!r}")
        return cls(enabled=enabled, prepopulate_s=seconds)


class DemoFeeder:
    """Background thread that scores simulated events in the API process."""

    def __init__(
        self,
        service: InferenceService,
        cfg: AppConfig,
        settings: DemoSettings,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        """Create the feeder (call :meth:`start` to run it).

        Args:
            service: The service whose :meth:`~InferenceService.evaluate` scores each event.
            cfg: Application config; ``simulation`` shapes the simulators.
            settings: How much history to seed.
            now: UTC wall clock (injectable for tests).
        """
        self._service = service
        self._cfg = cfg
        self._settings = settings
        self._now = now
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._state = "idle"
        self._scored = 0
        self._errors = 0

    # ------------------------------------------------------------------ #
    # Status
    # ------------------------------------------------------------------ #
    @property
    def state(self) -> str:
        """``idle``, ``seeding`` (scoring history), ``running``, ``stopped`` or ``failed``."""
        with self._lock:
            return self._state

    @property
    def events_scored(self) -> int:
        """Events scored so far."""
        with self._lock:
            return self._scored

    @property
    def errors(self) -> int:
        """Events that raised while being scored (they are skipped, not retried)."""
        with self._lock:
            return self._errors

    def _set_state(self, state: str) -> None:
        with self._lock:
            self._state = state

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        """Start the thread; calling it twice is a no-op."""
        if self._thread is not None:
            return
        self._set_state("seeding" if self._settings.prepopulate_s > 0 else "running")
        self._thread = threading.Thread(target=self._run, name="scad-demo-feeder", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Ask the thread to stop and wait up to ``timeout`` seconds for it."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        if self.state != "failed":
            self._set_state("stopped")

    # ------------------------------------------------------------------ #
    # The feed loop
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        try:
            start = self._now() - timedelta(seconds=self._settings.prepopulate_s)
            orchestrator = SimulationOrchestrator.from_config(
                self._cfg.simulation, start_time=start, include_orders=False
            )
            _log.info(
                "demo_feeder_started",
                prepopulate_s=self._settings.prepopulate_s,
                start=start.isoformat(),
            )
            began = time.monotonic()
            # One unthrottled stream. Events at or before "now" are history and are scored at
            # once; the first event in the future switches to live mode and waits for its time,
            # so simulated time stays aligned with the wall clock however long seeding took.
            for event in orchestrator.stream(None, throttle=False):
                if self._stop.is_set():
                    return
                delay = (_event_time(event) - self._now()).total_seconds()
                if delay > 0:
                    if self.state == "seeding":
                        self._set_state("running")
                        _log.info(
                            "demo_seeding_done",
                            events=self.events_scored,
                            seconds=round(time.monotonic() - began, 1),
                            errors=self.errors,
                        )
                    if self._stop.wait(delay):
                        return
                self._feed(event)
        except Exception as error:  # noqa: BLE001 - a dead demo thread must not take the API down
            self._set_state("failed")
            _log.error("demo_feeder_failed", error=repr(error), exc_info=error)

    def _feed(self, event: SimulationEvent) -> None:
        """Score one event; a failing event is counted and skipped."""
        source = event["source_type"]
        if source not in SCORED_SOURCES:
            return
        payload: dict[str, Any] = event["payload"]
        try:
            message = KafkaMessage(
                source_type=source,
                entity_id=event["entity_id"],
                timestamp=event["timestamp"],
                payload=PAYLOAD_MODELS[source].model_validate(payload),  # type: ignore[arg-type]
            )
            self._service.evaluate(message, dict(payload))
        except Exception as error:  # noqa: BLE001 - one bad event must not stop the demo
            with self._lock:
                self._errors += 1
                first = self._errors == 1
            if first:
                _log.warning("demo_event_failed", entity=event["entity_id"], error=repr(error))
            return
        with self._lock:
            self._scored += 1


def _event_time(event: SimulationEvent) -> datetime:
    """Parse the ISO 8601 timestamp of an event (``Z`` suffix included)."""
    return datetime.fromisoformat(event["timestamp"])
