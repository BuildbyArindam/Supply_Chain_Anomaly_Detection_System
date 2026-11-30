"""TorchScript acceleration of the two LSTM ensemble members (Day 25).

The streaming engine spends most of its model time inside two PyTorch LSTMs. In eager mode each
call walks the Python module tree; a ``torch.jit.trace`` of the same network replays one compiled
graph. This module builds those traces, **proves they agree with the eager model** and plugs them
into the detectors through ``set_fast_forward``. Nothing here changes what the models compute.

Two things make a trace of these particular networks less trivial than ``torch.jit.trace(model)``:

* **A trace bakes in Dropout's mode.** The autoencoder scores with MC Dropout (dropout *on*, ten
  stochastic passes) while the classifier and the deterministic path run with dropout *off*. One
  trace cannot do both, so the autoencoder gets two: a deterministic one (``mc_passes == 1``) and
  an MC one (``mc_passes > 1``), traced from a copy with its ``Dropout`` layers in train mode. The
  detector picks the matching one, exactly as the eager path switches modes per call.
* **The detectors' MC bookkeeping must stay eager.** ``_inference_mode`` finds ``nn.Dropout``
  modules to switch on; the sub-modules of a ``ScriptModule`` are not ``nn.Dropout`` any more, so
  tracing the live model in place would silently turn MC Dropout off. The traces are therefore
  built from deep copies and handed to the detector as plain callables; the live eager model is
  never replaced.

A trace is a snapshot of the weights. Build it after loading or fine-tuning a model (the service
does so for every freshly loaded detector) and call ``set_fast_forward(None, None)`` if the
eager model is modified afterwards.

Use :func:`accelerate_detector` in production code and :func:`benchmark_forward` to decide whether
it is worth it (``scripts/benchmark_inference.py``).
"""

from __future__ import annotations

import copy
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import torch
from torch import nn

from src.models.lstm_autoencoder import LSTMAutoencoder, LSTMAutoencoderDetector
from src.models.lstm_classifier import LSTMClassifier, LSTMClassifierDetector
from src.utils.logger import get_logger

_log = get_logger(__name__)

#: Batch sizes the traces are warmed up with (the JIT specialises on the first runs).
DEFAULT_WARMUP_BATCHES: Final[tuple[int, ...]] = (1, 8, 32)
#: Largest tolerated |eager - traced| on the deterministic outputs.
DEFAULT_ATOL: Final[float] = 1e-4
#: MC traces are random, so they are checked on the mean error of many passes instead.
MC_CHECK_PASSES: Final[int] = 96
MC_REL_TOLERANCE: Final[float] = 0.25

Forward = Callable[[torch.Tensor], tuple[torch.Tensor, Any]]


class _ReconstructionOnly(nn.Module):
    """Autoencoder wrapper whose output is the reconstruction tensor alone.

    ``LSTMAutoencoder.forward`` also returns a ``LatentState``; the scorer never reads it, and a
    plain tensor is the simplest thing to trace.
    """

    def __init__(self, model: LSTMAutoencoder) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the reconstruction of ``x``."""
        reconstruction: torch.Tensor = self.model(x)[0]
        return reconstruction


class _TracedReconstruction:
    """Callable with the eager signature: ``x -> (reconstruction, None)``."""

    def __init__(self, module: torch.jit.ScriptModule) -> None:
        self._module = module

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Reconstruct ``x`` with the traced graph."""
        return self._module(x), None


@dataclass(frozen=True)
class AccelerationResult:
    """What :func:`accelerate_detector` did to one detector.

    Attributes:
        model: ``lstm_autoencoder`` or ``lstm_classifier``.
        accelerated: ``True`` if the detector now scores through TorchScript.
        max_abs_diff: Largest |eager - traced| on the deterministic check (``nan`` if not run).
        mc_checked: Whether the MC Dropout trace passed its statistical check.
        detail: Why the detector stayed eager, or a short note on what was traced.
    """

    model: str
    accelerated: bool
    max_abs_diff: float
    mc_checked: bool
    detail: str


@dataclass(frozen=True)
class BenchmarkResult:
    """Median wall time of an eager and a fast forward on the same input.

    Attributes:
        batch: Windows per call.
        eager_ms: Median eager time per call.
        fast_ms: Median traced time per call.
    """

    batch: int
    eager_ms: float
    fast_ms: float

    @property
    def speedup(self) -> float:
        """``eager / fast`` (above 1 means the trace is faster)."""
        return self.eager_ms / self.fast_ms if self.fast_ms > 0 else float("inf")

    @property
    def improvement_pct(self) -> float:
        """Time saved by the trace, in percent of the eager time."""
        return 100.0 * (1.0 - self.fast_ms / self.eager_ms) if self.eager_ms > 0 else 0.0


# --------------------------------------------------------------------------- #
# Tracing
# --------------------------------------------------------------------------- #
def _device_of(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _example(n_features: int, seq_len: int, batch: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1234)
    return torch.randn(batch, seq_len, n_features, generator=generator).to(device)


def _copy_for_inference(model: nn.Module, *, dropout_active: bool) -> nn.Module:
    """Deep-copy ``model`` in eval mode, with only its Dropout layers on if ``dropout_active``."""
    clone = copy.deepcopy(model)
    clone.eval()
    if dropout_active:
        for module in clone.modules():
            if isinstance(module, nn.Dropout):
                module.train()
    for parameter in clone.parameters():
        parameter.requires_grad_(False)
    return clone


def trace_autoencoder(
    model: LSTMAutoencoder, *, mc_dropout: bool = False, freeze: bool = True
) -> torch.jit.ScriptModule:
    """Trace the autoencoder's reconstruction path.

    Args:
        model: The live model; it is copied, never modified.
        mc_dropout: Trace with Dropout active (the MC Dropout path). Such a trace is stochastic
            and is never frozen.
        freeze: Fold the weights into the graph (deterministic traces only).

    Returns:
        A module mapping ``(batch, seq_len, n_features)`` to the reconstruction of the same shape.
    """
    clone = _copy_for_inference(model, dropout_active=mc_dropout)
    example = _example(model.n_features, model.seq_len, 4, _device_of(clone))
    with torch.no_grad():
        traced = torch.jit.trace(  # type: ignore[no-untyped-call]
            _ReconstructionOnly(clone),  # type: ignore[arg-type]
            example,
            check_trace=False,
        )
    return _freeze(traced) if freeze and not mc_dropout else traced


def trace_classifier(model: LSTMClassifier, *, freeze: bool = True) -> torch.jit.ScriptModule:
    """Trace the classifier (dropout off); the module returns ``(logits, attention)``."""
    clone = _copy_for_inference(model, dropout_active=False)
    example = _example(model.n_features, model.seq_len, 4, _device_of(clone))
    with torch.no_grad():
        traced = torch.jit.trace(clone, example, check_trace=False)  # type: ignore[no-untyped-call]
    return _freeze(traced) if freeze else traced


def _freeze(traced: torch.jit.ScriptModule) -> torch.jit.ScriptModule:
    """Fold constants into the graph; keep the plain trace if freezing is not possible."""
    try:
        frozen: torch.jit.ScriptModule = torch.jit.freeze(traced.eval())
    except Exception as error:  # noqa: BLE001 - freezing is an optimisation, not a requirement
        _log.warning("torchscript_freeze_failed", error=repr(error))
        return traced
    return frozen


def _warm_up(forward: Forward, n_features: int, seq_len: int, batches: Sequence[int]) -> None:
    """Run the trace a few times per batch size so the JIT's profiling runs happen up front."""
    device = torch.device("cpu")
    with torch.no_grad():
        for batch in batches:
            example = _example(n_features, seq_len, batch, device)
            for _ in range(3):
                forward(example)


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _eager_reconstruction(model: LSTMAutoencoder, x: torch.Tensor, *, mc: bool) -> torch.Tensor:
    clone = _copy_for_inference(model, dropout_active=mc)
    reconstruction: torch.Tensor = clone(x)[0]
    return reconstruction


@torch.no_grad()
def _mean_error(reconstruction: torch.Tensor, x: torch.Tensor) -> float:
    return float((reconstruction - x).pow(2).mean())


def _check_autoencoder(
    model: LSTMAutoencoder,
    deterministic: Forward,
    mc_forward: Forward | None,
    atol: float,
) -> tuple[float, bool, str]:
    """Compare the traces with the eager model; returns ``(max_abs_diff, mc_ok, problem)``."""
    x = _example(model.n_features, model.seq_len, 6, _device_of(model))
    eager = _eager_reconstruction(model, x, mc=False)
    with torch.no_grad():
        traced = deterministic(x)[0]
    diff = float((eager - traced).abs().max())
    if not diff <= atol:
        return diff, False, f"deterministic trace differs from eager by {diff:.2e} (> {atol:.0e})"
    if mc_forward is None:
        return diff, False, ""
    stacked = x[:2].repeat(MC_CHECK_PASSES, 1, 1)
    with torch.no_grad():
        first, second = mc_forward(stacked)[0], mc_forward(stacked)[0]
    if torch.equal(first, second):
        return diff, False, "MC trace is deterministic: Dropout was not kept active"
    mc_eager = _eager_reconstruction(model, stacked, mc=True)
    mean_eager, mean_traced = _mean_error(mc_eager, stacked), _mean_error(first, stacked)
    if abs(mean_traced - mean_eager) > MC_REL_TOLERANCE * max(mean_eager, 1e-9):
        return (
            diff,
            False,
            f"MC trace error {mean_traced:.4f} vs eager {mean_eager:.4f} "
            f"(> {MC_REL_TOLERANCE:.0%})",
        )
    return diff, True, ""


def _check_classifier(model: LSTMClassifier, fast: Forward, atol: float) -> tuple[float, str]:
    x = _example(model.n_features, model.seq_len, 6, _device_of(model))
    clone = _copy_for_inference(model, dropout_active=False)
    with torch.no_grad():
        eager_logits, eager_attention = clone(x)
        logits, attention = fast(x)
    diff = float(
        max((eager_logits - logits).abs().max(), (eager_attention - attention).abs().max())
    )
    if not diff <= atol:
        return diff, f"trace differs from eager by {diff:.2e} (> {atol:.0e})"
    return diff, ""


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def accelerate_detector(
    detector: LSTMAutoencoderDetector | LSTMClassifierDetector,
    *,
    freeze: bool = True,
    warmup_batches: Sequence[int] = DEFAULT_WARMUP_BATCHES,
    atol: float = DEFAULT_ATOL,
) -> AccelerationResult:
    """Route ``detector`` through verified TorchScript traces; stay eager if anything is off.

    Never raises: a trace that cannot be built, or that disagrees with the eager model, leaves the
    detector on the eager path and says why in the result (and in a WARNING log line).

    Args:
        detector: A loaded LSTM autoencoder or classifier detector.
        freeze: Fold the weights into the deterministic traces.
        warmup_batches: Batch sizes to run each trace with before it serves traffic.
        atol: Largest tolerated |eager - traced| on the deterministic outputs.

    Returns:
        The outcome (see :class:`AccelerationResult`).
    """
    if isinstance(detector, LSTMAutoencoderDetector):
        name = "lstm_autoencoder"
        try:
            model = detector.model
            deterministic: Forward = _TracedReconstruction(trace_autoencoder(model, freeze=freeze))
            mc_forward: Forward | None = (
                _TracedReconstruction(trace_autoencoder(model, mc_dropout=True))
                if detector.mc_passes > 1
                else None
            )
            diff, mc_ok, problem = _check_autoencoder(model, deterministic, mc_forward, atol)
            if problem:
                return _stay_eager(detector, name, diff, problem)
            _warm_up(deterministic, model.n_features, model.seq_len, warmup_batches)
            if mc_forward is not None:
                _warm_up(mc_forward, model.n_features, model.seq_len, warmup_batches)
            detector.set_fast_forward(deterministic, mc_forward)
        except Exception as error:  # noqa: BLE001 - never let an optimisation break serving
            return _stay_eager(detector, name, float("nan"), f"trace failed: {error!r}")
        detail = "deterministic + MC Dropout traces" if mc_forward else "deterministic trace"
        _log.info("torchscript_enabled", model=name, max_abs_diff=diff, detail=detail)
        return AccelerationResult(name, True, diff, mc_ok, detail)

    if isinstance(detector, LSTMClassifierDetector):
        name = "lstm_classifier"
        try:
            traced = trace_classifier(detector.model, freeze=freeze)
            diff, problem = _check_classifier(detector.model, traced, atol)
            if problem:
                return _stay_eager(detector, name, diff, problem)
            _warm_up(traced, detector.model.n_features, detector.model.seq_len, warmup_batches)
            detector.set_fast_forward(traced)
        except Exception as error:  # noqa: BLE001 - never let an optimisation break serving
            return _stay_eager(detector, name, float("nan"), f"trace failed: {error!r}")
        _log.info("torchscript_enabled", model=name, max_abs_diff=diff)
        return AccelerationResult(name, True, diff, False, "deterministic trace")

    raise TypeError(f"cannot accelerate {type(detector).__name__}")


def _stay_eager(
    detector: LSTMAutoencoderDetector | LSTMClassifierDetector,
    name: str,
    diff: float,
    problem: str,
) -> AccelerationResult:
    """Make sure ``detector`` is on the eager path and report why."""
    if isinstance(detector, LSTMAutoencoderDetector):
        detector.set_fast_forward(None, None)
    else:
        detector.set_fast_forward(None)
    _log.warning("torchscript_skipped", model=name, reason=problem)
    return AccelerationResult(name, False, diff, False, problem)


def benchmark_forward(
    eager: Forward,
    fast: Forward,
    n_features: int,
    seq_len: int,
    batch: int,
    *,
    repeats: int = 30,
    warmup: int = 5,
) -> BenchmarkResult:
    """Time ``eager`` and ``fast`` on the same random input and return the medians.

    Calls alternate between the two so that a slow moment of the machine hits both equally.

    Args:
        eager: Eager forward (``model`` itself, run in the mode being compared).
        fast: Traced forward.
        n_features: Features per step.
        seq_len: Window length.
        batch: Windows per call.
        repeats: Timed calls per variant.
        warmup: Untimed calls per variant.
    """
    x = _example(n_features, seq_len, batch, torch.device("cpu"))
    eager_times: list[float] = []
    fast_times: list[float] = []
    with torch.no_grad():
        for _ in range(warmup):
            eager(x)
            fast(x)
        for _ in range(repeats):
            started = time.perf_counter()
            eager(x)
            eager_times.append(time.perf_counter() - started)
            started = time.perf_counter()
            fast(x)
            fast_times.append(time.perf_counter() - started)
    return BenchmarkResult(
        batch=batch,
        eager_ms=1000.0 * statistics.median(eager_times),
        fast_ms=1000.0 * statistics.median(fast_times),
    )


__all__ = [
    "DEFAULT_ATOL",
    "AccelerationResult",
    "BenchmarkResult",
    "accelerate_detector",
    "benchmark_forward",
    "trace_autoencoder",
    "trace_classifier",
]
