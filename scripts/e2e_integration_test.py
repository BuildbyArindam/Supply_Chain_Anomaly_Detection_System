"""End-to-end integration run of the full Docker stack (Day 25).

Brings up ``docker/docker-compose.full.yml`` (without the long-running simulator), streams **one
simulated hour at 10x speed** through Kafka with a bounded simulator container, waits for the
pipeline to drain, and checks:

1. every event was consumed: dead-letter topic empty, consumer-group lag 0, engine counters
   ``received == processed`` with nothing failed or rejected;
2. the detection rate matches ground truth within 5 percentage points. Ground truth is the
   simulator's own ``is_anomaly`` label, counted from the simulator's output; detections come from
   ``scad_anomalies_detected_total``;
3. every dashboard page answers in under 2 s;
4. Grafana is healthy and Prometheus holds ``scad_*`` series (so the Grafana panels have data).

It writes ``reports/e2e_integration_report.json`` and ``.md`` and exits 0 only if every check
passed. A check that could not be evaluated is reported as ``NOT MEASURED`` and fails the run, so a
missing measurement can never read as a pass.

Needs Docker with the compose plugin. It does not run in environments without a Docker daemon.

    python scripts/e2e_integration_test.py                  # full run
    python scripts/e2e_integration_test.py --keep-up        # leave the stack running afterwards
    python scripts/e2e_integration_test.py --no-start       # test a stack that is already up
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = PROJECT_ROOT / "docker" / "docker-compose.full.yml"
REPORT_JSON = PROJECT_ROOT / "reports" / "e2e_integration_report.json"
REPORT_MD = PROJECT_ROOT / "reports" / "e2e_integration_report.md"

API_URL = "http://localhost:8000"
DASHBOARD_URL = "http://localhost:8050"
PROMETHEUS_URL = "http://localhost:9090"
GRAFANA_URL = "http://localhost:3000"
DASHBOARD_PAGES = ("/", "/warehouse", "/vehicles", "/inventory", "/alerts", "/model-health")
BOOTSTRAP = "kafka:29092"
DLQ_TOPIC = "dlq-events"
INFERENCE_GROUP = "anomaly-detector-inference"

DETECTION_TOLERANCE = 0.05  # absolute, on the detection rate (share of events flagged)
PAGE_BUDGET_S = 2.0
PASS, FAIL, NOT_MEASURED = "PASS", "FAIL", "NOT MEASURED"


# --------------------------------------------------------------------------- #
# Pure logic (unit-tested without Docker)
# --------------------------------------------------------------------------- #
@dataclass
class Check:
    """One assertion of the run."""

    name: str
    status: str
    detail: str
    data: dict[str, Any] = field(default_factory=dict)


def parse_group_lag(output: str) -> int | None:
    """Total lag from ``kafka-consumer-groups --describe`` output; ``None`` if unparseable.

    The table has a header with ``LAG`` and one row per partition; rows without an assignment show
    ``-``. Returns ``None`` when no partition row could be read.
    """
    lag_col: int | None = None
    total, seen = 0, False
    for line in output.splitlines():
        cells = line.split()
        if "LAG" in cells and "GROUP" in cells:
            lag_col = cells.index("LAG")
            continue
        if lag_col is None or len(cells) <= lag_col:
            continue
        cell = cells[lag_col]
        if cell.isdigit():
            total += int(cell)
            seen = True
        elif cell == "-":
            seen = True  # partition with no committed offset yet counts as unread, not lag 0
            return None
    return total if seen else None


def parse_topic_message_count(output: str) -> int | None:
    """Sum of end offsets from ``kafka-get-offsets`` (``topic:partition:offset`` per line)."""
    total, seen = 0, False
    for line in output.splitlines():
        match = re.fullmatch(r"\s*[\w.\-]+:(\d+):(\d+)\s*", line)
        if match:
            total += int(match.group(2))
            seen = True
    return total if seen else None


def parse_prometheus_counter(text: str, name: str) -> float:
    """Sum every sample of the counter ``name`` in Prometheus text format (0 if absent)."""
    total = 0.0
    pattern = re.compile(rf"^{re.escape(name)}(?:\{{[^}}]*\}})?\s+([0-9.eE+\-]+|NaN)\s*$")
    for line in text.splitlines():
        match = pattern.match(line)
        if match and match.group(1) != "NaN":
            total += float(match.group(1))
    return total


def detection_rate_check(
    detected: float | None, events: int | None, truth: int | None, tolerance: float
) -> Check:
    """Compare the share of events flagged with the share that were truly anomalous."""
    name = f"detection rate within {tolerance:.0%} of ground truth"
    if detected is None or not events or truth is None:
        return Check(name, NOT_MEASURED, "detections, event count or ground truth unavailable")
    flagged_rate, truth_rate = detected / events, truth / events
    gap = abs(flagged_rate - truth_rate)
    data = {
        "events": events,
        "flagged": detected,
        "flagged_rate": flagged_rate,
        "ground_truth_anomalies": truth,
        "ground_truth_rate": truth_rate,
        "gap": gap,
    }
    detail = f"flagged {flagged_rate:.2%} vs truth {truth_rate:.2%} (gap {gap:.2%})"
    return Check(name, PASS if gap <= tolerance else FAIL, detail, data)


def all_passed(checks: Sequence[Check]) -> bool:
    """Return True only if every check is PASS (NOT MEASURED counts as not passed)."""
    return bool(checks) and all(c.status == PASS for c in checks)


def render_markdown(checks: Sequence[Check], meta: dict[str, Any]) -> str:
    """Human-readable report."""
    lines = [
        "# End-to-end integration report (Day 25)",
        "",
        f"Run at {meta.get('finished_at', '?')} · simulated {meta.get('simulated_s', '?')} s at "
        f"{meta.get('speed', '?')}x · overall **{'PASS' if all_passed(checks) else 'NOT PASSED'}**",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    lines += [f"| {c.name} | {c.status} | {c.detail} |" for c in checks]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Docker / HTTP plumbing
# --------------------------------------------------------------------------- #
def run(cmd: Sequence[str], *, timeout: float = 600.0) -> subprocess.CompletedProcess[str]:
    """Run a command, capturing text output."""
    return subprocess.run(
        list(cmd), capture_output=True, text=True, timeout=timeout, cwd=PROJECT_ROOT, check=False
    )


def compose(*args: str, timeout: float = 900.0) -> subprocess.CompletedProcess[str]:
    """``docker compose -f docker-compose.full.yml ...``."""
    return run(["docker", "compose", "-f", str(COMPOSE_FILE), *args], timeout=timeout)


def http_get(url: str, timeout: float = 10.0) -> tuple[int, str, float]:
    """GET ``url`` and return (status, body, seconds); status 0 on a connection error."""
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
            body = response.read().decode("utf-8", "replace")
            return response.status, body, time.perf_counter() - started
    except urllib.error.HTTPError as error:
        return error.code, "", time.perf_counter() - started
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, "", time.perf_counter() - started


def wait_for(predicate: Callable[[], bool], timeout: float, interval: float = 5.0) -> bool:
    """Poll ``predicate`` until it is true or ``timeout`` seconds pass."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def count_ground_truth(simulator_output: str) -> tuple[int | None, int | None]:
    """(events sent, anomalies among them) from the simulator's summary lines."""
    sent = re.search(r"Streamed (\d+) events", simulator_output)
    truth = re.search(r"Ground-truth anomalies injected: (\d+)", simulator_output)
    return (int(sent.group(1)) if sent else None, int(truth.group(1)) if truth else None)


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
def drained(group_lag: Callable[[], int | None]) -> bool:
    """Return True once the inference consumer group has no lag."""
    return group_lag() == 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description="End-to-end Docker integration run (Day 25).")
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--simulated-seconds", type=float, default=3600.0)
    parser.add_argument("--drain-timeout", type=float, default=300.0)
    parser.add_argument("--no-start", action="store_true", help="stack already running")
    parser.add_argument("--keep-up", action="store_true", help="do not tear the stack down")
    args = parser.parse_args(argv)

    if run(["docker", "info"], timeout=30).returncode != 0:
        print(
            "error: no Docker daemon reachable; the end-to-end run needs Docker.", file=sys.stderr
        )
        return 2

    checks: list[Check] = []
    sim_output = ""
    try:
        if not args.no_start:
            up = compose("up", "-d", "--build", "--scale", "simulator=0")
            if up.returncode != 0:
                print(up.stderr, file=sys.stderr)
                return 1
        if not wait_for(lambda: http_get(f"{API_URL}/health")[0] == 200, 180):
            print("error: the API never became healthy", file=sys.stderr)
            return 1

        sim = compose(
            "run", "--rm", "--no-deps", "simulator", "python", "scripts/start_simulation.py",
            "--speed", str(args.speed), "--duration", str(int(args.simulated_seconds)),
            timeout=args.simulated_seconds / args.speed + 600,
        )  # fmt: skip
        sim_output = sim.stdout + sim.stderr

        def group_lag() -> int | None:
            out = compose(
                "exec", "-T", "kafka", "kafka-consumer-groups", "--bootstrap-server", BOOTSTRAP,
                "--describe", "--group", INFERENCE_GROUP,
            )  # fmt: skip
            return parse_group_lag(out.stdout)

        drained_ok = wait_for(lambda: drained(group_lag), args.drain_timeout)
        lag = group_lag()

        dlq_out = compose(
            "exec", "-T", "kafka", "kafka-get-offsets", "--bootstrap-server", BOOTSTRAP,
            "--topic", DLQ_TOPIC,
        )  # fmt: skip
        dlq = parse_topic_message_count(dlq_out.stdout)
        stats_code, stats_body, _ = http_get(f"{API_URL}/api/v1/pipeline/stats")
        stats = json.loads(stats_body) if stats_code == 200 and stats_body else {}
        engine = stats.get("engine", stats)

        received, processed = engine.get("received"), engine.get("processed")
        lost = (engine.get("failed") or 0) + (engine.get("rejected") or 0)
        checks.append(
            Check(
                "all events consumed, 0 in DLQ",
                (
                    PASS
                    if (
                        dlq == 0 and lag == 0 and drained_ok and lost == 0 and received == processed
                    )
                    else (FAIL if dlq is not None and lag is not None else NOT_MEASURED)
                ),
                f"DLQ={dlq} lag={lag} received={received} processed={processed} lost={lost}",
                {"dlq": dlq, "lag": lag, "engine": engine},
            )
        )

        _, metrics_body, _ = http_get(f"{API_URL}/metrics")
        flagged = parse_prometheus_counter(metrics_body, "scad_anomalies_detected_total") or None
        sent, truth = count_ground_truth(sim_output)
        checks.append(detection_rate_check(flagged, sent, truth, DETECTION_TOLERANCE))

        timings: dict[str, float] = {}
        for page in DASHBOARD_PAGES:
            status, _, seconds = http_get(f"{DASHBOARD_URL}{page}")
            timings[page] = seconds if status == 200 else float("inf")
        worst = max(timings.values())
        checks.append(
            Check(
                f"all dashboard pages load within {PAGE_BUDGET_S:.0f} s",
                PASS if worst < PAGE_BUDGET_S else FAIL,
                ", ".join(f"{p} {t:.2f}s" for p, t in timings.items()),
                {"seconds": {p: (t if t != float("inf") else None) for p, t in timings.items()}},
            )
        )

        g_status, _, _ = http_get(f"{GRAFANA_URL}/api/health")
        q = urllib.parse.quote('count({__name__=~"scad_.*"})')
        p_status, p_body, _ = http_get(f"{PROMETHEUS_URL}/api/v1/query?query={q}")
        series = 0.0
        try:
            result = json.loads(p_body)["data"]["result"]
            series = float(result[0]["value"][1]) if result else 0.0
        except (KeyError, ValueError, IndexError):
            pass
        checks.append(
            Check(
                "Grafana shows data",
                PASS if g_status == 200 and series > 0 else FAIL,
                f"grafana HTTP {g_status}, prometheus holds {series:.0f} scad_* series",
                {"grafana_status": g_status, "scad_series": series, "prometheus_status": p_status},
            )
        )
    finally:
        if not args.keep_up and not args.no_start:
            compose("down", timeout=300)

    meta = {
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "speed": args.speed,
        "simulated_s": args.simulated_seconds,
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps({"meta": meta, "checks": [asdict(c) for c in checks]}, indent=2, default=str),
        encoding="utf-8",
    )
    REPORT_MD.write_text(render_markdown(checks, meta), encoding="utf-8")
    print(render_markdown(checks, meta))
    return 0 if all_passed(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
