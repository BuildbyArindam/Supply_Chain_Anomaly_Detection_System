"""Tests of DEMO_MODE (Day 29): settings parsing, the feeder thread and the /health report."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from prometheus_client import CollectorRegistry

from src.api.demo import DemoFeeder, DemoSettings
from src.api.main import create_app
from src.api.service import InferenceService
from src.models.model_registry import ModelRegistry
from src.utils.config import AppConfig

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _config(tmp_path: Path) -> AppConfig:
    """A config whose persisted state (alert snapshots, feedback) lives under ``tmp_path``.

    Without this the service restores whatever an earlier local run left in the working directory.
    """
    cfg = AppConfig()
    paths = cfg.paths.model_copy(
        update={
            "anomaly_snapshots": str(tmp_path / "snapshots"),
            "feedback_store": str(tmp_path / "feedback.json"),
        }
    )
    return cfg.model_copy(update={"paths": paths})


def _service(tmp_path: Path) -> tuple[AppConfig, InferenceService]:
    cfg = _config(tmp_path)
    service = InferenceService(cfg, ModelRegistry(tmp_path / "registry"))
    service.start()  # empty registry: statistical fallback
    return cfg, service


def _wait_for(predicate, timeout: float = 60.0) -> bool:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def test_demo_is_off_by_default() -> None:
    settings = DemoSettings.from_env({})
    assert not settings.enabled
    assert settings.prepopulate_s == 3600.0


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "on"])
def test_truthy_flags_enable_demo(value: str) -> None:
    assert DemoSettings.from_env({"DEMO_MODE": value}).enabled


@pytest.mark.parametrize("value", ["", "0", "false", "No", "off"])
def test_falsy_flags_disable_demo(value: str) -> None:
    assert not DemoSettings.from_env({"DEMO_MODE": value}).enabled


def test_unrecognised_flag_fails_at_startup() -> None:
    with pytest.raises(ValueError, match="DEMO_MODE"):
        DemoSettings.from_env({"DEMO_MODE": "maybe"})


def test_prepopulate_seconds_is_parsed() -> None:
    settings = DemoSettings.from_env({"DEMO_MODE": "true", "DEMO_PREPOPULATE_SECONDS": "90"})
    assert settings.prepopulate_s == 90.0
    assert DemoSettings.from_env({"DEMO_PREPOPULATE_SECONDS": "0"}).prepopulate_s == 0.0


@pytest.mark.parametrize("value", ["abc", "-5", "nan"])
def test_bad_prepopulate_seconds_fail(value: str) -> None:
    with pytest.raises(ValueError, match="DEMO_PREPOPULATE_SECONDS"):
        DemoSettings.from_env({"DEMO_PREPOPULATE_SECONDS": value})


# --------------------------------------------------------------------------- #
# Feeder
# --------------------------------------------------------------------------- #
def test_feeder_seeds_history_then_goes_live(tmp_path: Path) -> None:
    cfg, service = _service(tmp_path)
    feeder = DemoFeeder(service, cfg, DemoSettings(enabled=True, prepopulate_s=300.0))
    assert feeder.state == "idle"
    feeder.start()
    try:
        assert _wait_for(lambda: feeder.state == "running"), "seeding never finished"
        assert feeder.events_scored > 1000  # five simulated minutes of three sources
        assert feeder.errors == 0
        # the seeded history reached the service: telemetry exists and alerts were raised
        assert len(service.anomaly_store) > 0
    finally:
        feeder.stop()
    assert feeder.state == "stopped"


def test_feeder_start_twice_is_harmless(tmp_path: Path) -> None:
    cfg, service = _service(tmp_path)
    feeder = DemoFeeder(service, cfg, DemoSettings(enabled=True, prepopulate_s=0.0))
    feeder.start()
    feeder.start()
    feeder.stop()
    assert feeder.state == "stopped"


def test_zero_prepopulate_goes_straight_to_live(tmp_path: Path) -> None:
    cfg, service = _service(tmp_path)
    feeder = DemoFeeder(service, cfg, DemoSettings(enabled=True, prepopulate_s=0.0))
    feeder.start()
    try:
        assert feeder.state == "running"
        assert _wait_for(lambda: feeder.events_scored > 0, timeout=10.0)
    finally:
        feeder.stop()


def test_events_are_timestamped_up_to_now_and_never_after(tmp_path: Path) -> None:
    cfg, service = _service(tmp_path)
    frozen = datetime(2026, 11, 30, 12, 0, 0, tzinfo=UTC)
    feeder = DemoFeeder(
        service, cfg, DemoSettings(enabled=True, prepopulate_s=120.0), now=lambda: frozen
    )
    feeder.start()
    try:
        assert _wait_for(lambda: feeder.state == "running")
    finally:
        feeder.stop()
    latest = max(
        (
            datetime.fromisoformat(str(a.timestamp))
            if not isinstance(a.timestamp, datetime)
            else a.timestamp
        )
        for a in service.anomaly_store.filter()
    )
    assert latest <= frozen


def test_a_failing_event_is_counted_and_skipped(tmp_path: Path) -> None:
    cfg, service = _service(tmp_path)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("scoring blew up")

    service.evaluate = boom  # type: ignore[method-assign]
    feeder = DemoFeeder(service, cfg, DemoSettings(enabled=True, prepopulate_s=30.0))
    feeder.start()
    try:
        assert _wait_for(lambda: feeder.state == "running")
        assert feeder.errors > 0
        assert feeder.events_scored == 0
    finally:
        feeder.stop()


def test_a_crashed_thread_reports_failed(tmp_path: Path) -> None:
    cfg, service = _service(tmp_path)

    def broken_clock() -> datetime:
        raise RuntimeError("clock broke")

    feeder = DemoFeeder(
        service, cfg, DemoSettings(enabled=True, prepopulate_s=30.0), now=broken_clock
    )
    feeder.start()
    assert _wait_for(lambda: feeder.state == "failed", timeout=10.0)
    feeder.stop()
    assert feeder.state == "failed"  # stop() does not hide the failure


# --------------------------------------------------------------------------- #
# API integration
# --------------------------------------------------------------------------- #
async def _health(app) -> dict:  # type: ignore[no-untyped-def]
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return (await client.get("/health")).json()


async def test_health_reports_the_demo_feeder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("DEMO_PREPOPULATE_SECONDS", "60")
    cfg = _config(tmp_path)
    app = create_app(
        cfg,
        registry=ModelRegistry(tmp_path / "registry"),
        metrics_registry=CollectorRegistry(),
    )
    async with app.router.lifespan_context(app):
        body = await _health(app)
        assert body["checks"]["demo"] in {"seeding", "running"}
        assert app.state.demo is not None
        assert _wait_for(lambda: app.state.demo.state == "running")
        body = await _health(app)
        assert body["checks"]["demo"] == "running"
        assert body["stored_anomalies"] > 0
    assert app.state.demo.state == "stopped"


async def test_health_has_no_demo_check_when_demo_is_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEMO_MODE", raising=False)
    app = create_app(
        _config(tmp_path),
        registry=ModelRegistry(tmp_path / "registry"),
        metrics_registry=CollectorRegistry(),
    )
    async with app.router.lifespan_context(app):
        assert "demo" not in (await _health(app))["checks"]
    assert app.state.demo is None
