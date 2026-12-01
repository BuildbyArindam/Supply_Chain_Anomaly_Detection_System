#!/usr/bin/env python3
"""Run the repo's detectors on the Server Machine Dataset (SMD) and score them (Day 30).

SMD (Su et al., KDD 2019) has 28 machines, each with 38 server metrics sampled once a minute,
an unlabelled training split and a labelled test split of the same length (~28,000 rows).

The production feature pipeline is built around warehouse sensors (acceptable ranges, zones,
calibration age), so it cannot be used as is. What is reused unchanged are the detector classes:

* ``UnifiedStatisticalDetector.production()`` - one instance per machine, one entity per channel;
  the score of a minute is the largest channel score.
* ``IsolationForestDetector`` - on 114 features per minute (value, 1-step difference and
  deviation from a 15-minute mean, for each of the 38 channels).
* ``LSTMAutoencoder`` + ``LSTMAutoencoderTrainer`` + ``AnomalyThresholdCalibrator`` - 60-minute
  windows, trained on the machine's own training split, scored deterministically (no MC dropout).
* A weighted-average ensemble of the three, using the repo's fallback weights with the LSTM
  classifier left out (it needs labelled training data and SMD's training split has none).

Everything is label-free until the evaluation step, so no model sees a test label.

Two commands, so the expensive part runs once and the metrics can be recomputed freely::

    python scripts/benchmark_smd.py run  --data DIR --out reports/smd_benchmark [--machines a b]
    python scripts/benchmark_smd.py eval --out reports/smd_benchmark
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEQ_LEN = 60
STD_FLOOR = 0.01  # SMD is min-max scaled to [0, 1]; stops a flat training channel exploding
CLIP = 10.0
STAT_WARMUP = 3000  # training rows streamed through the statistical detector before the test
IF_ROLL = 15
WEIGHTS = {"stat": 0.2, "iforest": 0.3, "ae": 0.25}  # repo fallback weights, renormalised
BASE_TS = datetime(2000, 1, 1, tzinfo=UTC)


def machines_in(data: Path) -> list[str]:
    """Machine names found in ``data/train``."""
    return sorted(p.stem for p in (data / "train").glob("machine-*.txt"))


def load_machine(data: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return standardised train, standardised test and test labels."""
    train = np.loadtxt(data / "train" / f"{name}.txt", delimiter=",", dtype=np.float64)
    test = np.loadtxt(data / "test" / f"{name}.txt", delimiter=",", dtype=np.float64)
    y = np.loadtxt(data / "test_label" / f"{name}.txt", dtype=np.int8)
    mean, std = train.mean(axis=0), np.maximum(train.std(axis=0), STD_FLOOR)
    return (
        np.clip((train - mean) / std, -CLIP, CLIP),
        np.clip((test - mean) / std, -CLIP, CLIP),
        y,
    )


# --------------------------------------------------------------------------- #
# Members
# --------------------------------------------------------------------------- #
def statistical_scores(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Max over channels of the unified statistical detector's severity score."""
    from src.models.statistical_detector import UnifiedStatisticalDetector

    det = UnifiedStatisticalDetector.production()
    n_ch = train.shape[1]
    ids = [f"c{c}" for c in range(n_ch)]
    warm = train[-STAT_WARMUP:]
    start = BASE_TS
    for i in range(len(warm)):
        ts = start + timedelta(minutes=i)
        for c in range(n_ch):
            det.detect(ids[c], float(warm[i, c]), ts)
    start = start + timedelta(minutes=len(warm))
    out = np.zeros(len(test))
    for i in range(len(test)):
        ts = start + timedelta(minutes=i)
        best = 0.0
        for c in range(n_ch):
            s = det.detect(ids[c], float(test[i, c]), ts).severity_score
            if s > best:
                best = s
        out[i] = best
    return out


def if_features(x: np.ndarray, prev: np.ndarray | None = None) -> np.ndarray:
    """Value, 1-step difference and deviation from the trailing 15-row mean, per channel.

    ``prev`` holds the rows that precede ``x`` so the first rows have a real history.
    """
    full = x if prev is None else np.vstack([prev, x])
    diff = np.vstack([np.zeros((1, full.shape[1])), np.diff(full, axis=0)])
    csum = np.cumsum(np.vstack([np.zeros((1, full.shape[1])), full]), axis=0)
    idx = np.arange(1, len(full) + 1)
    lo = np.maximum(idx - IF_ROLL, 0)
    roll = (csum[idx] - csum[lo]) / (idx - lo)[:, None]
    feats = np.hstack([full, diff, full - roll])
    return feats if prev is None else feats[len(prev) :]


def iforest_scores(train: np.ndarray, test: np.ndarray, seed: int) -> np.ndarray:
    """Normalised Isolation Forest score (0.5 = the detector's own boundary)."""
    from src.models.isolation_forest_detector import IsolationForestDetector

    n_ch = train.shape[1]
    names = [f"c{c}__{kind}" for kind in ("last", "diff", "dev") for c in range(n_ch)]
    det = IsolationForestDetector(names, source_type="smd", random_state=seed)
    det.fit(if_features(train))
    return np.asarray(det.score_batch(if_features(test, prev=train[-IF_ROLL:])))


def _windows(x: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Windows ``x[e-SEQ_LEN+1 : e+1]`` for each end index, shape (n, SEQ_LEN, F)."""
    offsets = np.arange(-SEQ_LEN + 1, 1)
    return x[ends[:, None] + offsets[None, :]].astype(np.float32)


def autoencoder_scores(
    train: np.ndarray, test: np.ndarray, seed: int, epochs: int, stride: int, patience: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """LSTM autoencoder reconstruction-error score, ``err / (err + threshold)``."""
    import torch

    from src.models.lstm_autoencoder import (
        AnomalyThresholdCalibrator,
        LSTMAutoencoder,
        LSTMAutoencoderTrainer,
        reconstruction_errors,
    )

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    n = len(train)
    cut = int(n * 0.85)
    train_ends = np.arange(SEQ_LEN - 1, cut, stride)
    val_ends = np.arange(cut + SEQ_LEN - 1, n, stride)
    model = LSTMAutoencoder(train.shape[1], seq_len=SEQ_LEN)
    trainer = LSTMAutoencoderTrainer(
        model,
        max_epochs=epochs,
        patience=patience,
        device="cpu",
        log_dir=None,
        seed=seed,
    )
    t0 = time.perf_counter()
    history = trainer.fit(_windows(train, train_ends), _windows(train, val_ends))
    fit_s = time.perf_counter() - t0

    val_err = reconstruction_errors(model, _windows(train, val_ends)).error
    calibration = AnomalyThresholdCalibrator().fit(val_err)
    thr = calibration.calibrated_threshold

    joined = np.vstack([train[-(SEQ_LEN - 1) :], test])
    errors = np.empty(len(test))
    chunk = 2048
    for s in range(0, len(test), chunk):
        ends = np.arange(s, min(s + chunk, len(test))) + SEQ_LEN - 1
        errors[s : s + len(ends)] = reconstruction_errors(model, _windows(joined, ends)).error
    info = {
        "epochs_run": int(history.epochs_run),
        "fit_seconds": round(fit_s, 1),
        "threshold": float(thr),
        "n_train_windows": int(len(train_ends)),
    }
    return errors / (errors + thr), info


def ensemble_scores(stat: np.ndarray, iforest: np.ndarray, ae: np.ndarray) -> np.ndarray:
    """Weighted average with the repo's fallback weights (statistical 0.2, IF 0.3, AE 0.25)."""
    total = sum(WEIGHTS.values())
    return (WEIGHTS["stat"] * stat + WEIGHTS["iforest"] * iforest + WEIGHTS["ae"] * ae) / total


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def run_machine(data: Path, out: Path, name: str, args: argparse.Namespace) -> None:
    """Score one machine with every member and save the scores."""
    target = out / "scores" / f"{name}.npz"
    if target.exists() and not args.force:
        print(f"[skip] {name} already scored", flush=True)
        return
    train, test, y = load_machine(data, name)
    timings: dict[str, float] = {}
    t = time.perf_counter()
    stat = statistical_scores(train, test)
    timings["statistical_s"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    iforest = iforest_scores(train, test, args.seed)
    timings["iforest_s"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    ae, ae_info = autoencoder_scores(
        train, test, args.seed, args.epochs, args.stride, args.patience
    )
    timings["autoencoder_s"] = round(time.perf_counter() - t, 1)
    ens = ensemble_scores(stat, iforest, ae)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, y=y, stat=stat, iforest=iforest, ae=ae, ensemble=ens)
    meta = {"machine": name, "n_test": int(len(test)), "timings": timings, "autoencoder": ae_info}
    (out / "scores" / f"{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] {name} {json.dumps(meta)}", flush=True)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def segments(y: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index ranges of the contiguous anomalous runs."""
    padded = np.concatenate([[0], y.astype(np.int8), [0]])
    d = np.diff(padded)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    """Precision, recall and F1."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def pa_confusion(
    y: np.ndarray, pred: np.ndarray, segs: list[tuple[int, int]]
) -> tuple[float, float, float]:
    """TP, FP, FN after point adjustment (a detected segment counts as fully detected)."""
    adj = pred.astype(bool).copy()
    for a, b in segs:
        if adj[a:b].any():
            adj[a:b] = True
    tp = float(np.sum(adj & (y == 1)))
    return tp, float(np.sum(adj & (y == 0))), float(np.sum(~adj & (y == 1)))


def raw_confusion(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    """TP, FP, FN without adjustment."""
    p = pred.astype(bool)
    return float(np.sum(p & (y == 1))), float(np.sum(p & (y == 0))), float(np.sum(~p & (y == 1)))


def best_pa(
    y: np.ndarray, score: np.ndarray, segs: list[tuple[int, int]]
) -> tuple[float, float, float]:
    """Best point-adjusted P, R, F1 over all thresholds (oracle: the threshold sees the labels)."""
    seg_max = np.array([score[a:b].max() for a, b in segs])
    seg_len = np.array([b - a for a, b in segs], dtype=float)
    normal = np.sort(score[y == 0])
    grid = np.quantile(score, 1.0 - np.logspace(-5, -0.3, 300))
    best = (0.0, 0.0, 0.0)
    for thr in np.unique(np.concatenate([grid, seg_max])):
        hit = seg_max >= thr
        tp = float(seg_len[hit].sum())
        fn = float(seg_len[~hit].sum())
        fp = float(len(normal) - np.searchsorted(normal, thr, side="left"))
        cand = prf(tp, fp, fn)
        if cand[2] > best[2]:
            best = cand
    return best


def best_raw(y: np.ndarray, score: np.ndarray) -> tuple[float, float, float]:
    """Best F1 without point adjustment over all thresholds (oracle)."""
    from sklearn.metrics import precision_recall_curve

    p, r, _ = precision_recall_curve(y, score)
    f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    i = int(np.argmax(f))
    return float(p[i]), float(r[i]), float(f[i])


def evaluate(out: Path) -> dict[str, Any]:
    """Compute every protocol for every member and save ``results.json``."""
    files = sorted((out / "scores").glob("machine-*.npz"))
    if not files:
        raise SystemExit("no scores found; run the `run` command first")
    rng = np.random.default_rng(0)
    members = ["stat", "iforest", "ae", "ensemble", "random"]
    per: dict[str, dict[str, list[tuple[float, float, float]]]] = {
        m: {"oracle_pa": [], "oracle_raw": [], "native_pa": [], "native_raw": []} for m in members
    }
    names: list[str] = []
    for f in files:
        d = np.load(f)
        y = d["y"].astype(np.int8)
        segs = segments(y)
        if not segs:
            continue
        names.append(f.stem)
        scores = {m: d[m] for m in ("stat", "iforest", "ae", "ensemble")}
        scores["random"] = rng.random(len(y))
        for m in members:
            s = scores[m]
            per[m]["oracle_pa"].append(best_pa(y, s, segs))
            per[m]["oracle_raw"].append(best_raw(y, s))
            pred = s >= 0.5
            per[m]["native_pa"].append(prf(*pa_confusion(y, pred, segs)))
            per[m]["native_raw"].append(prf(*raw_confusion(y, pred)))

    def agg(rows: list[tuple[float, float, float]]) -> dict[str, float]:
        a = np.array(rows)
        p, r = float(a[:, 0].mean()), float(a[:, 1].mean())
        return {
            "precision": p,
            "recall": r,
            "f1_mean_of_machines": float(a[:, 2].mean()),
            "f1_of_mean_pr": (2 * p * r / (p + r)) if p + r else 0.0,
            "f1_min": float(a[:, 2].min()),
            "f1_max": float(a[:, 2].max()),
        }

    result: dict[str, Any] = {
        "machines": names,
        "n_machines": len(names),
        "results": {m: {k: agg(v) for k, v in per[m].items()} for m in members},
        "per_machine_oracle_pa_f1": {
            m: {n: round(per[m]["oracle_pa"][i][2], 4) for i, n in enumerate(names)}
            for m in members
        },
        "per_machine_oracle_raw_f1": {
            m: {n: round(per[m]["oracle_raw"][i][2], 4) for i, n in enumerate(names)}
            for m in members
        },
    }
    metas = [json.loads(p.read_text()) for p in sorted((out / "scores").glob("machine-*.json"))]
    result["timings_mean_seconds_per_machine"] = {
        k: round(float(np.mean([m["timings"][k] for m in metas])), 1)
        for k in ("statistical_s", "iforest_s", "autoencoder_s")
    }
    result["autoencoder_epochs_run_mean"] = float(
        np.mean([m["autoencoder"]["epochs_run"] for m in metas])
    )
    (out / "results.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="score machines with every member")
    run.add_argument("--data", type=Path, required=True, help="ServerMachineDataset directory")
    run.add_argument("--out", type=Path, default=Path("reports/smd_benchmark"))
    run.add_argument("--machines", nargs="*", help="machine names (default: all)")
    run.add_argument("--epochs", type=int, default=30)
    run.add_argument("--patience", type=int, default=5)
    run.add_argument("--stride", type=int, default=5, help="training-window stride")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--force", action="store_true")
    ev = sub.add_parser("eval", help="compute metrics from saved scores")
    ev.add_argument("--out", type=Path, default=Path("reports/smd_benchmark"))
    args = ap.parse_args()
    if args.cmd == "run":
        for name in args.machines or machines_in(args.data):
            run_machine(args.data, args.out, name, args)
    else:
        print(json.dumps(evaluate(args.out)["results"], indent=2))


if __name__ == "__main__":
    main()
