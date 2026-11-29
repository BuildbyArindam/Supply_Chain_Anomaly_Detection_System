"""Generate ``docs/slo_report.md`` from measured results (Day 25).

Inputs (all optional; a missing input yields ``NOT MEASURED``, never a pass):

* ``reports/benchmark_inference.json``  scoring latency and throughput (``benchmark_inference.py``)
* ``reports/e2e_integration_report.json``  dashboard load, DLQ, lag (``e2e_integration_test.py``)
* ``reports/detection_quality.json``  ``{"f1", "false_positive_rate", "source"}`` from a
  run of the evaluator on *trained* models

Targets come from ``observability.slo`` in ``configs/config.yaml``.

    python scripts/generate_slo_report.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPORTS = PROJECT_ROOT / "reports"
OUT = PROJECT_ROOT / "docs" / "slo_report.md"
PASS, FAIL, NOT_MEASURED = "PASS", "FAIL", "NOT MEASURED"


@dataclass(frozen=True)
class SloRow:
    """One row of the report."""

    name: str
    target: str
    measured: str
    status: str
    basis: str
    fix: str = ""


def load_json(path: Path) -> dict[str, Any] | None:
    """Parse a JSON report, or ``None`` if it is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def chosen_scenario(bench: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Pick the scenario matching production config (TorchScript only if recommended)."""
    scenarios = bench.get("scenarios", {})
    fast = bool(bench.get("decision", {}).get("recommend_torchscript"))
    for key in ("torchscript_single" if fast else "eager_single", "eager_single"):
        if key in scenarios:
            return key, scenarios[key]
    return None


def _status(ok: bool) -> str:
    return PASS if ok else FAIL


def latency_row(bench: dict[str, Any] | None, target_ms: float) -> SloRow:
    """Build the detection-latency p99 row from every scenario of the production configuration.

    The per-event path is fast but slow in throughput; the batched path is what the engine falls
    back to under a burst, and its latency is the time to score a whole batch. The SLO has to
    hold at both operating points, so the worst p99 decides the status.
    """
    name, target = "Detection latency p99", f"< {target_ms:g} ms"
    scenarios = (bench or {}).get("scenarios", {})
    fast = bool((bench or {}).get("decision", {}).get("recommend_torchscript"))
    prefix = "torchscript_" if fast else "eager_"
    picked = {k[len(prefix) :]: v for k, v in scenarios.items() if k.startswith(prefix)}
    if not picked:
        return SloRow(name, target, "-", NOT_MEASURED, "run scripts/benchmark_inference.py")
    p99 = {mode: r["latency_ms"]["p99"] for mode, r in picked.items()}
    worst = max(p99.values())
    measured = "; ".join(f"{v:.0f} ms ({mode})" for mode, v in sorted(p99.items()))
    fix = ""
    if worst >= target_ms:
        fix = (
            "A batch of 32 takes about "
            f"{picked.get('batched', {}).get('latency_ms', {}).get('p50', 0):.0f} ms to score "
            "and every event in it completes with it. Cap the batch size (smaller batches finish "
            "sooner; not yet measured) and add consumers so queues stay shallow."
        )
    return SloRow(
        name,
        target,
        measured,
        _status(worst < target_ms),
        "in-process scoring only, no Kafka/HTTP; per-event path and 32-event batches",
        fix,
    )


def throughput_row(bench: dict[str, Any] | None, target_eps: float) -> SloRow:
    """Sustained throughput of one scoring process."""
    name, target = "Throughput", f"> {target_eps:g} events/s"
    scenarios = (bench or {}).get("scenarios", {})
    if not scenarios:
        return SloRow(name, target, "-", NOT_MEASURED, "run scripts/benchmark_inference.py")
    key, best = max(scenarios.items(), key=lambda kv: kv[1]["throughput_eps"])
    eps = best["throughput_eps"]
    fix = ""
    if eps <= target_eps:
        fix = (
            f"One process scores {eps:.0f} events/s; reaching {target_eps:g} needs about "
            f"{target_eps / max(eps, 1e-9):.1f}x. Options, none yet measured: (1) run more "
            "inference "
            "consumers in the group, up to the topic's partition count, which needs events keyed "
            "by entity so each entity's window stays on one consumer (not verified) and as many "
            "free cores; (2) cut the autoencoder's 10 MC Dropout passes, its largest cost once "
            "batched (see Findings), and re-check that detection quality holds."
        )
    return SloRow(name, target, f"{eps:.0f} events/s", _status(eps > target_eps),
                  f"one process, best scenario ({key})", fix)  # fmt: skip


def quality_rows(quality: dict[str, Any] | None, min_f1: float, max_fp: float) -> list[SloRow]:
    """F1 and false-positive rate, from an evaluation on trained models."""
    out = []
    fix = "train models (registry is empty in the compose stack) and run the evaluator"
    for label, key, target, ok in (
        ("F1 score", "f1", f"> {min_f1:g}", lambda v: v > min_f1),
        ("False-positive rate", "false_positive_rate", f"< {max_fp:.0%}", lambda v: v < max_fp),
    ):
        value = None if not quality else quality.get(key)
        if value is None:
            out.append(SloRow(label, target, "-", NOT_MEASURED, "needs trained models", fix))
        else:
            shown = f"{value:.3f}" if key == "f1" else f"{value:.1%}"
            out.append(
                SloRow(
                    label, target, shown, _status(ok(value)), str((quality or {}).get("source", ""))
                )
            )
    return out


def dashboard_row(e2e: dict[str, Any] | None, max_s: float) -> SloRow:
    """Slowest dashboard page in the end-to-end run."""
    name, target = "Dashboard load", f"< {max_s:g} s"
    check = next((c for c in (e2e or {}).get("checks", []) if "dashboard" in c["name"]), None)
    seconds = (check or {}).get("data", {}).get("seconds")
    if not seconds:
        return SloRow(
            name, target, "-", NOT_MEASURED, "run scripts/e2e_integration_test.py (Docker)"
        )
    if any(v is None for v in seconds.values()):
        return SloRow(name, target, "page failed", FAIL, "a page did not answer 200")
    worst = max(seconds.values())
    return SloRow(
        name, target, f"{worst:.2f} s (slowest page)", _status(worst < max_s), "end-to-end run"
    )


def build_rows(slo: dict[str, Any], bench: Any, e2e: Any, quality: Any) -> list[SloRow]:
    """All five SLO rows, in the order of the Day 25 brief."""
    return [
        latency_row(bench, slo["detection_latency_p99_ms"]),
        throughput_row(bench, slo["min_throughput_events_per_s"]),
        *quality_rows(quality, slo["min_f1"], slo["max_false_positive_rate"]),
        dashboard_row(e2e, slo["max_dashboard_load_s"]),
    ]


def _shares(result: dict[str, Any]) -> str:
    wall = result["wall_s"]
    parts = [f"{m} {100 * t / wall:.0f}%" for m, t in result["member_seconds"].items() if t > 0]
    return ", ".join(parts)


def findings(bench: dict[str, Any] | None) -> list[str]:
    """Bottleneck, batching and TorchScript findings, computed from the benchmark JSON."""
    sc = (bench or {}).get("scenarios", {})
    if "eager_single" not in sc:
        return ["No benchmark results available."]
    single, out = sc["eager_single"], []
    out.append(
        f"- **Per-event scoring: {single['throughput_eps']:.0f} events/s.** Share of wall time by "
        f"member: {_shares(single)}. The Isolation Forest is the single largest cost because "
        "scikit-learn pays a fixed overhead on every call; the two LSTMs together are about half."
    )
    if "eager_batched" in sc:
        b = sc["eager_batched"]
        gain = bench["decision"].get("batching_throughput_gain_pct") or 0.0
        agree = (bench.get("verdict_agreement_with_eager_single") or {}).get("eager_batched")
        out.append(
            f"- **Batching 32 events (`inference.batch_scoring_min_events`): "
            f"{b['throughput_eps']:.0f} events/s, {gain:+.0f}%**, with "
            f"{'identical' if agree == 1.0 else f'{agree:.1%} matching'} verdicts. Share of wall "
            f"time now: {_shares(b)}. The LSTM autoencoder (10 MC Dropout passes) is the "
            "bottleneck after batching, so the answer to *is LSTM inference the bottleneck* is "
            "no per-event and yes once the Isolation Forest is batched."
        )
    gains = bench["decision"].get("torchscript_throughput_gain_pct", {})
    micro = bench.get("micro", {})
    best = [
        f"{m}: {max(x['improvement_pct'] for x in d['batches']):.0f}% at best"
        for m, d in micro.items()
    ]
    verdict = bench["decision"].get("recommend_torchscript")
    out.append(
        "- **TorchScript is "
        + ("adopted" if verdict else "not adopted")
        + f"**: end-to-end throughput change {gains.get('single', 0):+.1f}% per event and "
        f"{gains.get('batched', 0):+.1f}% batched against the 20% bar; isolated LSTM forward "
        f"speedups ({'; '.join(best)}). Traces are verified against eager before use, and "
        "`inference.torchscript` stays `false`. Why tracing gains so little was not investigated."
    )
    return out


def not_measured_section() -> list[str]:
    """List what this environment could not run, and how to run it."""
    return [
        "## Not run in this environment",
        "",
        "The environment these changes were written in has no Docker daemon, so the following were "
        "written but **not executed**. Nothing below was measured:",
        "",
        "- Full-stack run (`make e2e`): DLQ, consumer lag, detection rate vs ground truth, "
        "dashboard "
        "load times, Grafana data. The dashboard SLO row stays NOT MEASURED until it runs.",
        "- py-spy on the API container under Locust load (`make profile`): no API profile was "
        "taken, "
        "so HTTP handling is unprofiled. The only profile is of the benchmark process "
        "(`reports/pyspy_inference_batched.collapsed`); it is dominated by the per-event warm-up, "
        "where `IsolationForest.score_samples` holds about 57% of non-idle samples.",
        "- Consumer lag during a burst (`make kafka-lag`).",
        "- Kafka before/after latency for each tuned setting (`make bench-kafka`); "
        "`configs/kafka_tuning.md` marks every cell NOT MEASURED.",
        "- F1 and false-positive rate: the compose model registry starts empty, so the stack "
        "scores "
        "statistically only. Train and register models, then write "
        "`reports/detection_quality.json` and rerun `make slo-report`.",
        "",
    ]


def render(rows: list[SloRow], bench: dict[str, Any] | None) -> str:
    """Render the Markdown report."""
    host = (bench or {}).get("host", {})
    lines = [
        "# SLO compliance report (Day 25)",
        "",
        "| SLO Name | Target | Measured | Status |",
        "|---|---|---|---|",
        *[f"| {r.name} | {r.target} | {r.measured} | {r.status} |" for r in rows],
        "",
        "## How each number was obtained",
        "",
        *[f"- **{r.name}**: {r.basis}" for r in rows],
        "",
        f"Benchmarks ran on {host.get('cpus', '?')} CPUs, torch {host.get('torch', '?')}, with "
        "random-weight LSTMs: they measure speed, not detection quality.",
        "",
        "## SLOs not met, and proposed fixes",
        "",
    ]
    open_items = [r for r in rows if r.status != PASS]
    if not open_items:
        lines.append("All SLOs met.")
    for r in open_items:
        lines.append(f"- **{r.name}** ({r.status}): {r.fix or r.basis}")
    lines += ["", "## Findings", "", *findings(bench), "", *not_measured_section()]
    return "\n".join(lines) + "\n"


def main() -> int:
    """Entry point."""
    from src.utils.config import load_config

    slo = load_config().observability.slo.model_dump()
    rows = build_rows(
        slo,
        load_json(REPORTS / "benchmark_inference.json"),
        load_json(REPORTS / "e2e_integration_report.json"),
        load_json(REPORTS / "detection_quality.json"),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(rows, load_json(REPORTS / "benchmark_inference.json")), encoding="utf-8")
    print(OUT.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
