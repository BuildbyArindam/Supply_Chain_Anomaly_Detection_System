"""Benchmark the scoring path with all four ensemble members loaded (Day 25).

Answers three questions with measurements instead of guesses:

1. **Is the LSTM the bottleneck?** Per-member time (``scad_model_inference_duration_seconds``) as a
   share of wall time, in a realistic warehouse / vehicle / inventory event mix.
2. **Does TorchScript help?** The same stream scored with eager LSTMs and with verified TorchScript
   traces (``src/models/torchscript_accel.py``), per event and in batches of 32.
3. **Does batching help?** ``InferenceService.evaluate_batch`` against one ``evaluate`` per event.

What is real and what is not
----------------------------
The models are built with the **production architectures and configuration**
(``configs/config.yaml``) and registered in a temporary model registry, so the service loads
them through the same code path as in production. Their **weights are random** (the Isolation
Forest is fitted on simulated data), because inference time does not depend on the weights.
Verdict quality (F1, false positives) is therefore NOT measured here: that needs trained
models (see ``docs/slo_report.md``).

Every scenario starts from a fresh service and replays the same warm-up (the LSTMs only score once
an entity's 15-minute window is warm), then times the rest of the stream.

Examples::

    python scripts/benchmark_inference.py                   # all scenarios, writes the JSON report
    python scripts/benchmark_inference.py --scenario eager_single --cprofile   # top-10 hotspots
    py-spy record -o prof.svg -- python scripts/benchmark_inference.py --scenario eager_single
    python scripts/benchmark_inference.py --quick           # smaller stream, for a smoke test

Exit codes: 0 done, 1 a scenario could not run, 2 bad arguments.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import platform
import pstats
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # allow `python scripts/benchmark_inference.py`
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from src.api.service import InferenceService  # noqa: E402
from src.data_simulation.orchestrator import SimulationOrchestrator  # noqa: E402
from src.kafka.schemas import KafkaMessage  # noqa: E402
from src.models.ensemble_detector import (  # noqa: E402
    LSTM_AUTOENCODER,
    LSTM_CLASSIFIER,
    MEMBERS,
    EnsembleDetector,
)
from src.models.isolation_forest_detector import IsolationForestDetector  # noqa: E402
from src.models.lstm_autoencoder import (  # noqa: E402
    AnomalyThresholdCalibrator,
    LSTMAutoencoder,
    LSTMAutoencoderDetector,
)
from src.models.lstm_classifier import LSTMClassifier, LSTMClassifierDetector  # noqa: E402
from src.models.model_registry import ModelRegistry  # noqa: E402
from src.models.offline_dataset import simulate_labeled_features  # noqa: E402
from src.utils.config import AppConfig, load_config  # noqa: E402
from src.utils.logger import configure_logging  # noqa: E402

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "benchmark_inference.json"
SPEEDUP_THRESHOLD_PCT = 20.0  # the Day 25 rule: swap to TorchScript above this gain
BATCH = 32
MICRO_BATCHES = (1, 8, BATCH)


@dataclass(frozen=True)
class Scenario:
    """One way of scoring the stream."""

    name: str
    torchscript: bool
    batched: bool


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in (
        Scenario("eager_single", torchscript=False, batched=False),
        Scenario("eager_batched", torchscript=False, batched=True),
        Scenario("torchscript_single", torchscript=True, batched=False),
        Scenario("torchscript_batched", torchscript=True, batched=True),
    )
}


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
def build_registry(root: Path, cfg: AppConfig, *, seed: int = 7) -> tuple[str, ...]:
    """Register the four warehouse members (production architecture) in a registry at ``root``.

    Returns the feature names of the warehouse vectors.
    """
    data = simulate_labeled_features(1800, sources=("warehouse",), seed=seed)["warehouse"]
    names = data.feature_names
    registry = ModelRegistry(root)
    iforest = cfg.models.isolation_forest
    forest = IsolationForestDetector(
        names,
        source_type="warehouse",
        n_estimators=iforest.n_estimators,
        contamination=iforest.contamination,
        max_features=iforest.max_features,
        max_samples=iforest.max_samples,
        reservoir_size=iforest.reservoir_size,
        refit_every=iforest.refit_every,
        random_state=iforest.random_state,
    ).fit(data.X[data.warm])
    registry.save(
        "isolation_forest_warehouse",
        forest,
        metrics={"note": "benchmark fixture"},
        hyperparams=forest.get_params(),
    )

    generator = torch.Generator().manual_seed(seed)
    ae_cfg = cfg.models.lstm_autoencoder
    autoencoder = LSTMAutoencoderDetector(
        LSTMAutoencoder.from_config(ae_cfg, len(names)),
        AnomalyThresholdCalibrator(ae_cfg.threshold_sigma),
        names,
        source_type="warehouse",
        mc_passes=ae_cfg.mc_dropout_passes,
    )
    autoencoder.calibrate(torch.randn(64, ae_cfg.seq_len, len(names), generator=generator))
    autoencoder.save(registry, metrics={"note": "benchmark fixture, random weights"})

    cls_cfg = cfg.models.lstm_classifier
    classifier = LSTMClassifierDetector(
        LSTMClassifier.from_config(cls_cfg, len(names)),
        names,
        class_names=cls_cfg.class_names,
        source_type="warehouse",
    )
    classifier.save(registry, metrics={"note": "benchmark fixture, random weights"})
    return tuple(names)


def make_service(cfg: AppConfig, registry_root: Path, scratch: Path, *, torchscript: bool) -> Any:
    """Create and start a fresh :class:`InferenceService` that loads the registry's models."""
    paths = cfg.paths.model_copy(
        update={
            "model_registry": str(registry_root),
            "feedback_store": str(scratch / "feedback.json"),
            "anomaly_snapshots": str(scratch / "snapshots"),
        }
    )
    inference = cfg.inference.model_copy(update={"torchscript": torchscript})
    service = InferenceService(
        cfg.model_copy(update={"paths": paths, "inference": inference}),
        ModelRegistry(registry_root),
    )
    service.start()
    return service


def build_stream(cfg: AppConfig, duration_s: float, seed: int) -> list[KafkaMessage]:
    """Simulate ``duration_s`` seconds of all three sources, in event-time order."""
    sim = cfg.simulation.model_copy(update={"seed": seed})
    events = SimulationOrchestrator.from_config(sim, include_orders=False).run_batch(duration_s)
    return [
        KafkaMessage.from_payload(e["source_type"], dict(e["payload"]))
        for e in events
        if e["source_type"] != "order"
    ]


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
_MEMBER_TOTALS: dict[str, float] = dict.fromkeys(MEMBERS, 0.0)


def _install_member_timer() -> None:
    """Record each member's *total* wall time.

    ``scad_model_inference_duration_seconds`` observes one amortised per-event value per batched
    call, so its sum under-counts batched scoring by about the batch size. The totals are taken
    at the same call site instead (seconds x events), and the metric is still fed.
    """
    original = EnsembleDetector._observe_member

    def observe(name: str, seconds: float, events: int) -> None:
        if events > 0:
            _MEMBER_TOTALS[name] = _MEMBER_TOTALS.get(name, 0.0) + seconds
        original(name, seconds, events)

    EnsembleDetector._observe_member = staticmethod(observe)  # type: ignore[method-assign]


def _member_seconds() -> dict[str, float]:
    return {name: _MEMBER_TOTALS.get(name, 0.0) for name in MEMBERS}


def percentiles_ms(seconds: Sequence[float]) -> dict[str, float]:
    """p50 / p95 / p99 / max / mean of ``seconds``, in milliseconds."""
    if not len(seconds):
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    data = np.asarray(seconds, dtype=float) * 1000.0
    p50, p95, p99 = (float(v) for v in np.percentile(data, [50, 95, 99], method="higher"))
    return {
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "max": float(np.max(data)),
        "mean": float(data.mean()),
    }


def run_scenario(
    scenario: Scenario,
    cfg: AppConfig,
    registry_root: Path,
    stream: Sequence[KafkaMessage],
    warm_events: int,
    *,
    profile: bool = False,
) -> dict[str, Any]:
    """Warm a fresh service up with ``stream[:warm_events]``, then time the rest."""
    with tempfile.TemporaryDirectory(prefix="scad-bench-") as scratch:
        service = make_service(cfg, registry_root, Path(scratch), torchscript=scenario.torchscript)
        for message in stream[:warm_events]:
            service.evaluate(message, message.payload.model_dump())
        measured = stream[warm_events:]
        raws = [m.payload.model_dump() for m in measured]  # outside the timed region
        before = _member_seconds()
        durations: list[float] = []
        verdicts: list[bool] = []
        lstm_scored = 0
        errors = 0

        def record(evaluation: Any) -> None:
            nonlocal lstm_scored
            scores = evaluation.score
            verdicts.append(bool(scores.is_anomaly))
            if LSTM_AUTOENCODER in scores.individual_scores or (
                LSTM_CLASSIFIER in scores.individual_scores
            ):
                lstm_scored += 1

        def drive() -> float:
            nonlocal errors
            started = time.perf_counter()
            if scenario.batched:
                for lo in range(0, len(measured), BATCH):
                    chunk = list(zip(measured[lo : lo + BATCH], raws[lo : lo + BATCH], strict=True))
                    t0 = time.perf_counter()
                    results = service.evaluate_batch(chunk)
                    elapsed = time.perf_counter() - t0
                    for result in results:
                        durations.append(elapsed)  # every event of a batch completes with it
                        if isinstance(result, Exception):
                            errors += 1
                        else:
                            record(result)
            else:
                for message, raw in zip(measured, raws, strict=True):
                    t0 = time.perf_counter()
                    try:
                        result = service.evaluate(message, raw)
                    except Exception:  # noqa: BLE001 - counted, like the engine does
                        errors += 1
                        durations.append(time.perf_counter() - t0)
                        continue
                    durations.append(time.perf_counter() - t0)
                    record(result)
            return time.perf_counter() - started

        if profile:
            profiler = cProfile.Profile()
            wall = profiler.runcall(drive)
            _print_hotspots(profiler, scenario.name)
        else:
            wall = drive()
        after = _member_seconds()
        accelerated = {
            name: bool(getattr(member, "uses_fast_forward", False))
            for name, member in service.models.active.ensembles["warehouse"].members.items()
            if name in (LSTM_AUTOENCODER, LSTM_CLASSIFIER) and member is not None
        }
        members_loaded = sorted(
            name
            for name, member in service.models.active.ensembles["warehouse"].members.items()
            if member is not None
        )
    member_s = {name: after[name] - before[name] for name in MEMBERS}
    lstm_s = member_s[LSTM_AUTOENCODER] + member_s[LSTM_CLASSIFIER]
    return {
        "scenario": scenario.name,
        "torchscript": scenario.torchscript,
        "batched": scenario.batched,
        "members_loaded": members_loaded,
        "lstm_accelerated": accelerated,
        "events": len(measured),
        "errors": errors,
        "wall_s": wall,
        "throughput_eps": len(measured) / wall if wall > 0 else 0.0,
        "latency_ms": percentiles_ms(durations),
        "member_seconds": member_s,
        "member_share_of_wall": {k: v / wall if wall > 0 else 0.0 for k, v in member_s.items()},
        "lstm_share_of_wall": lstm_s / wall if wall > 0 else 0.0,
        "lstm_scored_events": lstm_scored,
        "anomaly_verdicts": int(sum(verdicts)),
        "_verdicts": verdicts,
    }


def _print_hotspots(profiler: cProfile.Profile, label: str, top: int = 10) -> None:
    """Print the ``top`` functions by own time (what py-spy's flat view shows)."""
    stats = pstats.Stats(profiler).sort_stats("tottime")
    print(f"\n--- top {top} hotspots by own time ({label}) ---")
    stats.print_stats(top)


def micro_benchmarks(
    cfg: AppConfig, registry_root: Path, scratch: Path, *, repeats: int
) -> dict[str, Any]:
    """Time one LSTM scoring call, eager against TorchScript, for batches of 1, 8 and 32 windows."""
    eager = make_service(cfg, registry_root, scratch / "eager", torchscript=False)
    fast = make_service(cfg, registry_root, scratch / "fast", torchscript=True)
    eager_members = eager.models.active.ensembles["warehouse"].members
    fast_members = fast.models.active.ensembles["warehouse"].members
    out: dict[str, Any] = {}
    generator = torch.Generator().manual_seed(11)
    for key in (LSTM_AUTOENCODER, LSTM_CLASSIFIER):
        eager_det, fast_det = eager_members[key], fast_members[key]
        if eager_det is None or fast_det is None:
            continue
        score = (
            (lambda d, x: d.score_sequences(x))
            if key == LSTM_AUTOENCODER
            else (lambda d, x: d.classify_sequences(x))
        )
        rows: list[dict[str, float]] = []
        for batch in MICRO_BATCHES:
            x = torch.randn(
                batch, eager_det.seq_len, eager_det.model.n_features, generator=generator
            )
            for _ in range(5):
                score(eager_det, x)
                score(fast_det, x)
            eager_t: list[float] = []
            fast_t: list[float] = []
            for _ in range(repeats):  # alternate, so machine noise hits both variants alike
                t0 = time.perf_counter()
                score(eager_det, x)
                eager_t.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                score(fast_det, x)
                fast_t.append(time.perf_counter() - t0)
            e_ms, f_ms = 1000 * float(np.median(eager_t)), 1000 * float(np.median(fast_t))
            rows.append(
                {
                    "batch": batch,
                    "eager_ms": e_ms,
                    "torchscript_ms": f_ms,
                    "eager_ms_per_window": e_ms / batch,
                    "torchscript_ms_per_window": f_ms / batch,
                    "improvement_pct": 100.0 * (1.0 - f_ms / e_ms),
                }
            )
        out[key] = {"uses_fast_forward": bool(fast_det.uses_fast_forward), "batches": rows}
    return out


def improvement_pct(baseline: dict[str, Any], candidate: dict[str, Any]) -> float:
    """Throughput gain of ``candidate`` over ``baseline`` in percent."""
    base = baseline["throughput_eps"]
    return 100.0 * (candidate["throughput_eps"] / base - 1.0) if base > 0 else 0.0


def decide(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply the Day 25 rule: enable TorchScript only above a 20% end-to-end gain."""
    gains: dict[str, float] = {}
    for mode in ("single", "batched"):
        eager, fast = results.get(f"eager_{mode}"), results.get(f"torchscript_{mode}")
        if eager and fast:
            gains[mode] = improvement_pct(eager, fast)
    single, batched = results.get("eager_single"), results.get("eager_batched")
    batching_gain = improvement_pct(single, batched) if single and batched else None
    verdict = None if "single" not in gains else gains["single"] > SPEEDUP_THRESHOLD_PCT
    return {
        "rule": f"enable inference.torchscript when per-event throughput gains > "
        f"{SPEEDUP_THRESHOLD_PCT:.0f}% end to end",
        "torchscript_throughput_gain_pct": gains,
        "batching_throughput_gain_pct": batching_gain,
        "recommend_torchscript": verdict,
    }


def agreement(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    """Share of events on which two scenarios reached the same anomaly verdict."""
    va, vb = a.get("_verdicts"), b.get("_verdicts")
    if not va or not vb or len(va) != len(vb):
        return None
    return float(np.mean([x == y for x, y in zip(va, vb, strict=True)]))


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="benchmark_inference.py", description="Benchmark the scoring path (Day 25)."
    )
    parser.add_argument("--config", type=Path, default=None, help="path to a config YAML file")
    parser.add_argument(
        "--scenario", choices=[*SCENARIOS, "all"], default="all", help="what to run"
    )
    parser.add_argument("--duration", type=float, default=1350.0, help="simulated seconds")
    parser.add_argument(
        "--warm-fraction",
        type=float,
        default=0.72,
        help="share of the stream used to warm the windows up (must cover 15 simulated minutes)",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=40, help="timed calls per micro benchmark")
    parser.add_argument(
        "--skip-micro", action="store_true", help="skip the per-model micro benchmark"
    )
    parser.add_argument("--cprofile", action="store_true", help="print the top-10 hotspots")
    parser.add_argument("--quick", action="store_true", help="short stream and few repeats")
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT, help="JSON report path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        return EXIT_USAGE if exit_.code else EXIT_OK
    if not 0.1 <= args.warm_fraction < 0.95:
        print("error: --warm-fraction must be in [0.1, 0.95)", file=sys.stderr)
        return EXIT_USAGE
    if args.quick:
        args.duration, args.repeats = min(args.duration, 1100.0), min(args.repeats, 10)
    cfg = load_config(args.config)
    _install_member_timer()
    configure_logging("WARNING", "console", "scad-bench")
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]

    print(f"building the registry and a {args.duration:.0f} s event stream ...", flush=True)
    with tempfile.TemporaryDirectory(prefix="scad-bench-registry-") as tmp:
        root = Path(tmp)
        build_registry(root / "registry", cfg, seed=args.seed)
        stream = build_stream(cfg, args.duration, args.seed)
        warm = int(len(stream) * args.warm_fraction)
        print(f"{len(stream)} events: {warm} warm-up, {len(stream) - warm} timed", flush=True)

        results: dict[str, dict[str, Any]] = {}
        try:
            for name in names:
                print(f"scenario {name} ...", flush=True)
                result = run_scenario(
                    SCENARIOS[name],
                    cfg,
                    root / "registry",
                    stream,
                    warm,
                    profile=args.cprofile,
                )
                results[name] = result
                print(
                    f"  {result['throughput_eps']:.0f} events/s, p99 "
                    f"{result['latency_ms']['p99']:.1f} ms, LSTM share of wall time "
                    f"{result['lstm_share_of_wall']:.0%}, LSTM-scored "
                    f"{result['lstm_scored_events']}/{result['events']}",
                    flush=True,
                )
        except Exception as error:  # noqa: BLE001 - report which scenario broke
            print(f"scenario failed: {error!r}", file=sys.stderr)
            return EXIT_FAILURE

        micro: dict[str, Any] = {}
        if not args.skip_micro and args.scenario == "all":
            print("micro benchmarks ...", flush=True)
            micro = micro_benchmarks(cfg, root / "registry", root / "micro", repeats=args.repeats)

    agreements = {}
    if "eager_single" in results:
        for name, result in results.items():
            if name != "eager_single":
                agreements[name] = agreement(results["eager_single"], result)
    for result in results.values():
        result.pop("_verdicts", None)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpus": __import__("os").cpu_count(),
            "platform": platform.platform(),
        },
        "caveats": [
            "LSTM weights are random: this measures speed, not detection quality.",
            "Single process, event scoring only: no Kafka transport and no HTTP.",
        ],
        "stream": {"events": len(stream), "warm_events": warm, "duration_s": args.duration},
        "scenarios": results,
        "micro": micro,
        "verdict_agreement_with_eager_single": agreements,
        "decision": decide(results),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"\nreport written to {args.out}")
    decision = report["decision"]
    print(json.dumps(decision, indent=2))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
