"""Day 25: batch scoring, TorchScript acceleration, and the integration/profiling tooling."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.lstm_autoencoder import (
    AnomalyThresholdCalibrator,
    LSTMAutoencoder,
    LSTMAutoencoderDetector,
)
from src.models.torchscript_accel import accelerate_detector, trace_autoencoder
from src.utils.config import AppConfig, load_config

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _script(name: str):
    return importlib.import_module(name)


# --------------------------------------------------------------------------- config
def test_kafka_tuning_defaults_match_the_brief():
    cfg = load_config()
    assert cfg.kafka.producer.batch_size == 65_536
    assert cfg.kafka.producer.compression_type == "snappy"
    assert cfg.kafka.producer.linger_ms == 5
    assert cfg.kafka.consumer.fetch_min_bytes == 1_024
    assert cfg.kafka.consumer.max_poll_records == 500
    assert cfg.kafka.consumer.fetch_wait_max_ms <= 100  # bounds what fetch.min.bytes can add


def test_new_env_overrides_apply(monkeypatch):
    monkeypatch.setenv("KAFKA_CONSUMER_FETCH_WAIT_MAX_MS", "25")
    monkeypatch.setenv("INFERENCE_TORCHSCRIPT", "true")
    cfg: AppConfig = load_config()
    assert cfg.kafka.consumer.fetch_wait_max_ms == 25
    assert cfg.inference.torchscript is True


# --------------------------------------------------------------------- TorchScript
@pytest.fixture(scope="module")
def autoencoder() -> LSTMAutoencoder:
    torch.manual_seed(0)
    return LSTMAutoencoder(6, seq_len=10, hidden_sizes=(8, 16), latent_dim=4, dropout=0.2).eval()


def test_deterministic_trace_matches_eager(autoencoder):
    traced = trace_autoencoder(autoencoder, mc_dropout=False)
    x = torch.randn(5, 10, 6)
    with torch.no_grad():
        eager = autoencoder(x)[0]
        fast = traced(x)
    fast = fast[0] if isinstance(fast, tuple) else fast
    assert torch.allclose(eager, fast, atol=1e-4)


def test_tracing_never_modifies_the_live_model(autoencoder):
    before = {k: v.clone() for k, v in autoencoder.state_dict().items()}
    modes = [m.training for m in autoencoder.modules()]
    trace_autoencoder(autoencoder, mc_dropout=True)
    assert [m.training for m in autoencoder.modules()] == modes
    assert all(torch.equal(before[k], v) for k, v in autoencoder.state_dict().items())


def _detector(autoencoder: LSTMAutoencoder) -> LSTMAutoencoderDetector:
    names = [f"f{i}" for i in range(6)]
    detector = LSTMAutoencoderDetector(
        autoencoder, AnomalyThresholdCalibrator(3.0), names, source_type="warehouse", mc_passes=4
    )
    detector.calibrate(torch.randn(32, 10, 6, generator=torch.Generator().manual_seed(1)))
    return detector


def test_accelerated_detector_scores_like_eager(autoencoder):
    detector = _detector(autoencoder)
    x = torch.randn(9, 10, 6, generator=torch.Generator().manual_seed(2))
    eager = detector.score_sequences(x)
    result = accelerate_detector(detector)
    assert result.accelerated, result.detail
    assert detector.uses_fast_forward
    fast = detector.score_sequences(x)
    np.testing.assert_allclose(np.asarray(fast.score), np.asarray(eager.score), rtol=0.5, atol=0.1)
    assert list(fast.is_anomaly) == list(eager.is_anomaly)


# ----------------------------------------------------------------- tooling: e2e logic
def test_parse_group_lag_sums_partitions():
    e2e = _script("e2e_integration_test")
    table = (
        "GROUP TOPIC PARTITION CURRENT-OFFSET LOG-END-OFFSET LAG CONSUMER-ID HOST CLIENT-ID\n"
        "g warehouse-sensors 0 10 10 0 c /h cl\n"
        "g warehouse-sensors 1 10 14 4 c /h cl\n"
    )
    assert e2e.parse_group_lag(table) == 4
    assert e2e.parse_group_lag("no table here") is None


def test_parse_group_lag_unassigned_partition_is_unknown_not_zero():
    e2e = _script("e2e_integration_test")
    table = "GROUP TOPIC PARTITION CURRENT-OFFSET LOG-END-OFFSET LAG CONSUMER-ID\ng t 0 - 5 - - \n"
    assert e2e.parse_group_lag(table) is None


def test_parse_topic_message_count_and_counter():
    e2e = _script("e2e_integration_test")
    assert e2e.parse_topic_message_count("dlq-events:0:0\ndlq-events:1:0\n") == 0
    assert e2e.parse_topic_message_count("dlq-events:0:3\ndlq-events:1:2\n") == 5
    assert e2e.parse_topic_message_count("") is None
    text = (
        'scad_anomalies_detected_total{source="a"} 3\n'
        'scad_anomalies_detected_total{source="b"} 4.0\n'
    )
    assert e2e.parse_prometheus_counter(text, "scad_anomalies_detected_total") == 7.0


def test_detection_rate_check_boundaries():
    e2e = _script("e2e_integration_test")
    assert e2e.detection_rate_check(530, 10_000, 500, 0.05).status == e2e.PASS
    assert e2e.detection_rate_check(1100, 10_000, 500, 0.05).status == e2e.FAIL
    assert e2e.detection_rate_check(None, 10_000, 500, 0.05).status == e2e.NOT_MEASURED
    assert e2e.detection_rate_check(5, 0, 500, 0.05).status == e2e.NOT_MEASURED


def test_not_measured_never_counts_as_passed():
    e2e = _script("e2e_integration_test")
    ok = e2e.Check("a", e2e.PASS, "")
    assert e2e.all_passed([ok])
    assert not e2e.all_passed([ok, e2e.Check("b", e2e.NOT_MEASURED, "")])
    assert not e2e.all_passed([])


def test_ground_truth_parse():
    e2e = _script("e2e_integration_test")
    out = "Streamed 1200 events; 0 unflushed.\nGround-truth anomalies injected: 37\n"
    assert e2e.count_ground_truth(out) == (1200, 37)


# --------------------------------------------------------- tooling: profiling and SLO
def test_pyspy_top_ranks_by_own_time(tmp_path):
    top = _script("pyspy_top")
    own, total, samples = top.parse_collapsed(["a;b;c 6", "a;b 2", "a;d 2", "junk"])
    assert samples == 10
    assert own.most_common(1) == [("c", 6)]
    assert total["a"] == 10 and total["b"] == 8


def test_slo_rows_statuses():
    slo = _script("generate_slo_report")
    bench = {
        "scenarios": {"eager_single": {"latency_ms": {"p99": 40.0}, "throughput_eps": 47.0}},
        "decision": {"recommend_torchscript": False},
    }
    targets = {
        "detection_latency_p99_ms": 500,
        "min_throughput_events_per_s": 500,
        "min_f1": 0.8,
        "max_false_positive_rate": 0.15,
        "max_dashboard_load_s": 2.0,
    }
    rows = {r.name: r for r in slo.build_rows(targets, bench, None, None)}
    assert rows["Detection latency p99"].status == slo.PASS
    assert (
        rows["Throughput"].status == slo.FAIL
        and "more inference consumers" in rows["Throughput"].fix
    )
    assert rows["F1 score"].status == slo.NOT_MEASURED
    assert rows["Dashboard load"].status == slo.NOT_MEASURED


def test_kafka_summary_percentiles():
    kb = _script("benchmark_kafka")
    s = kb.summarize([0.01] * 99 + [1.0], 2.0, 100)
    assert s["p50_ms"] == pytest.approx(10.0) and s["p99_ms"] == pytest.approx(1000.0)
    assert s["max_ms"] == pytest.approx(1000.0) and s["throughput_mps"] == 50.0


# ------------------------------------------------------- batch scoring equivalence
def test_evaluate_batch_matches_evaluate_in_order(tmp_path):
    """Batched scoring must give exactly the per-event verdicts, including repeated entities."""
    bench = _script("benchmark_inference")
    cfg = load_config()
    stream = bench.build_stream(cfg, 400.0, seed=3)[:1500]
    root = tmp_path / "registry"
    root.mkdir()

    def run(batched: bool) -> list[tuple[bool, float]]:
        service = bench.make_service(
            cfg, root, tmp_path / ("b" if batched else "s"), torchscript=False
        )
        items = [(m, m.payload.model_dump()) for m in stream]
        if batched:
            results = []
            for lo in range(0, len(items), 32):
                results += service.evaluate_batch(items[lo : lo + 32])
        else:
            results = [service.evaluate(m, raw) for m, raw in items]
        assert not any(isinstance(r, Exception) for r in results)
        return [
            (bool(r.score.is_anomaly), round(float(r.score.ensemble_score), 6)) for r in results
        ]

    assert run(True) == run(False)


# ------------------------------------------- TorchScript: classifier, fallbacks, benchmark
def _classifier_detector():
    from src.models.lstm_classifier import LSTMClassifier, LSTMClassifierDetector

    cls_cfg = load_config().models.lstm_classifier
    names = [f"f{i}" for i in range(6)]
    model = LSTMClassifier.from_config(cls_cfg, len(names))
    return LSTMClassifierDetector(
        model, names, class_names=cls_cfg.class_names, source_type="warehouse"
    )


def test_classifier_trace_is_enabled_and_matches_eager():
    detector = _classifier_detector()
    x = torch.randn(7, detector.model.seq_len, 6, generator=torch.Generator().manual_seed(4))
    eager = detector.classify_sequences(x)
    result = accelerate_detector(detector)
    assert result.accelerated and detector.uses_fast_forward, result.detail
    fast = detector.classify_sequences(x)
    assert list(fast.predicted) == list(eager.predicted)


def test_unfrozen_trace_and_freeze_failure_fall_back_to_the_plain_trace(monkeypatch):
    from src.models import torchscript_accel as accel

    detector = _classifier_detector()
    assert accel.trace_classifier(detector.model, freeze=False) is not None

    def broken(_: object) -> object:
        raise RuntimeError("cannot freeze")

    monkeypatch.setattr(torch.jit, "freeze", broken)
    assert accel.trace_classifier(detector.model, freeze=True) is not None


def test_failed_trace_leaves_the_detector_on_eager(monkeypatch, autoencoder):
    from src.models import torchscript_accel as accel

    def broken(*_: object, **__: object) -> object:
        raise RuntimeError("trace exploded")

    monkeypatch.setattr(accel, "trace_autoencoder", broken)
    detector = _detector(autoencoder)
    result = accelerate_detector(detector)
    assert not result.accelerated and "trace failed" in result.detail
    assert not detector.uses_fast_forward


def test_parity_failure_keeps_eager(monkeypatch, autoencoder):
    from src.models import torchscript_accel as accel

    class Wrong(torch.nn.Module):
        def forward(self, x):  # a trace that disagrees with eager
            return x * 0.0 + 5.0

    monkeypatch.setattr(accel, "trace_autoencoder", lambda *a, **k: Wrong())
    detector = _detector(autoencoder)
    result = accelerate_detector(detector)
    assert not result.accelerated and "differs from eager" in result.detail
    assert not detector.uses_fast_forward


def test_mc_trace_that_is_deterministic_is_rejected(monkeypatch, autoencoder):
    from src.models import torchscript_accel as accel

    real = accel.trace_autoencoder
    # an "MC" trace that is really the deterministic one: Dropout never fires
    monkeypatch.setattr(
        accel, "trace_autoencoder", lambda m, mc_dropout=False, **k: real(m, mc_dropout=False)
    )
    detector = _detector(autoencoder)
    result = accelerate_detector(detector)
    assert not result.accelerated and "Dropout was not kept active" in result.detail


def test_classifier_parity_failure_keeps_eager(monkeypatch):
    from src.models import torchscript_accel as accel

    class Wrong(torch.nn.Module):
        def forward(self, x):
            return x[:, 0, :3] * 0.0 + 9.0, x[:, :, 0] * 0.0 + 9.0

    monkeypatch.setattr(accel, "trace_classifier", lambda *a, **k: Wrong())
    detector = _classifier_detector()
    result = accelerate_detector(detector)
    assert not result.accelerated and not detector.uses_fast_forward


def test_accelerating_an_unsupported_object_raises():
    with pytest.raises(TypeError):
        accelerate_detector(object())  # type: ignore[arg-type]


def test_benchmark_forward_and_result_properties(autoencoder):
    from src.models.torchscript_accel import BenchmarkResult, benchmark_forward

    traced = trace_autoencoder(autoencoder, mc_dropout=False)
    result = benchmark_forward(
        lambda x: autoencoder(x), traced, n_features=6, seq_len=10, batch=4, repeats=3, warmup=1
    )
    assert isinstance(result, BenchmarkResult) and result.batch == 4
    assert result.eager_ms > 0 and result.fast_ms > 0
    assert result.speedup == pytest.approx(result.eager_ms / result.fast_ms)
    assert result.improvement_pct == pytest.approx(100 * (1 - result.fast_ms / result.eager_ms))
    zero = BenchmarkResult(batch=1, eager_ms=0.0, fast_ms=0.0)
    assert zero.speedup == float("inf") and zero.improvement_pct == 0.0


def test_evaluate_batch_matches_evaluate_with_trained_members(tmp_path):
    """With an Isolation Forest loaded (the batched members path), verdicts still match exactly."""
    bench = _script("benchmark_inference")
    cfg = load_config()
    root = tmp_path / "registry"
    bench.build_registry(root, cfg, seed=5)
    stream = bench.build_stream(cfg, 400.0, seed=5)[:900]  # repeated entities, windows still cold

    def run(batched: bool) -> tuple[list[tuple[bool, float]], bool]:
        service = bench.make_service(cfg, root, tmp_path / str(batched), torchscript=False)
        items = [(m, m.payload.model_dump()) for m in stream]
        if batched:
            results: list = []
            for lo in range(0, len(items), 32):
                results += service.evaluate_batch(items[lo : lo + 32])
        else:
            results = [service.evaluate(m, raw) for m, raw in items]
        assert not any(isinstance(r, Exception) for r in results)
        out = [(bool(r.score.is_anomaly), round(float(r.score.ensemble_score), 6)) for r in results]
        return out, service.batch_scoring_available

    batched, available = run(True)
    single, _ = run(False)
    assert available  # trained members loaded, so the engine would batch
    assert batched == single


def _small_service(tmp_path, *, torchscript: bool = False, registry: bool = False):
    bench = _script("benchmark_inference")
    cfg = load_config()
    root = tmp_path / "registry"
    root.mkdir(parents=True, exist_ok=True)
    if registry:
        bench.build_registry(root, cfg, seed=3)
    return bench, cfg, bench.make_service(cfg, root, tmp_path / "svc", torchscript=torchscript)


def test_an_event_that_fails_to_ingest_is_reported_in_its_slot(tmp_path, monkeypatch):
    bench, cfg, service = _small_service(tmp_path)
    stream = bench.build_stream(cfg, 120.0, seed=2)[:40]
    real = service._ingest
    victim = stream[3]

    def flaky(message):
        if message is victim:
            raise ValueError("cannot ingest")
        return real(message)

    monkeypatch.setattr(service, "_ingest", flaky)
    results = service.evaluate_batch([(m, m.payload.model_dump()) for m in stream])
    assert len(results) == len(stream)
    assert isinstance(results[3], ValueError)
    assert sum(isinstance(r, Exception) for r in results) == 1


def test_detect_many_failure_falls_back_to_per_event_detect(tmp_path, monkeypatch):
    from src.models.ensemble_detector import EnsembleDetector

    bench, cfg, service = _small_service(tmp_path)
    stream = bench.build_stream(cfg, 120.0, seed=2)[:40]

    def boom(self, *args, **kwargs):
        raise RuntimeError("batched member exploded")

    monkeypatch.setattr(EnsembleDetector, "detect_many", boom)
    results = service.evaluate_batch([(m, m.payload.model_dump()) for m in stream])
    assert not any(isinstance(r, Exception) for r in results)
    assert len(results) == len(stream)


def test_service_with_torchscript_enabled_traces_the_loaded_lstms(tmp_path):
    from src.models.ensemble_detector import LSTM_AUTOENCODER, LSTM_CLASSIFIER

    _, _, service = _small_service(tmp_path, torchscript=True, registry=True)
    members = service.models.active.ensembles["warehouse"].members
    assert members[LSTM_AUTOENCODER].uses_fast_forward
    assert members[LSTM_CLASSIFIER].uses_fast_forward
    _, _, plain = _small_service(tmp_path / "plain", torchscript=False, registry=True)
    plain_members = plain.models.active.ensembles["warehouse"].members
    assert not plain_members[LSTM_AUTOENCODER].uses_fast_forward
