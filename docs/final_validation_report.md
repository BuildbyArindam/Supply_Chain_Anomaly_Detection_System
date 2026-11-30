# Final validation report (Day 28)

Scope: error-handling audit, strict typing, code quality, edge-case hardening and a final test run.
Everything below was measured in a sandbox with **2 CPUs and no Docker daemon**, so some checks
could not run. Those are listed under [Not run](#not-run) and are not counted as passed.

## Summary

| Check | Result | Status |
|---|---|---|
| `mypy` (strict, `src/`) | no issues in 72 files (was 108 errors in 26 files) | PASS |
| `black --check src tests scripts` | clean | PASS |
| `ruff check src tests scripts` | clean (includes docstring rules on public API) | PASS |
| TODO / FIXME / XXX / HACK markers | none in code, configs, Docker or CI files | PASS |
| Unit + in-process tests | 1,343 passed, 0 failed | PASS |
| Coverage (`src/`) | 95.0% overall (gate: 85%) | PASS |
| Coverage, `models/` and `data_simulation/` | 95.4% and 99.7% (target: 90%) | PASS |
| Streaming load, in-process, 1,000 events/s for 30 s | p99 3.1 ms, 0 dropped | PASS |
| HTTP load (Locust), p99 / error rate | 372 ms / 0% | PASS |
| HTTP load (Locust), sustained throughput | 567 req/s against a target of 800 | **FAIL** |
| Docker soak test (30 min) | not run, no Docker daemon | NOT RUN |
| Testcontainers integration tests | not run, no Docker daemon | NOT RUN |
| Browser smoke test (Playwright) | not run, no browser installed | NOT RUN |

## What changed

**Typing (mypy strict).** `strict = true` is now set in `pyproject.toml`, so a bare `mypy` checks
`src/` strictly. A new `typecheck` job in `.github/workflows/ci.yml` runs it, because the CI
previously ran only black and ruff. Fixes were real annotations (`TypedDict` for the retraining
result fields, `TypeGuard` for `_is_number`, typed locals instead of `Any` returns). `src/` now
contains 26 `# type: ignore[...]` comments in total; 14 were added in Day 28, all for untyped
third-party calls (`torch.jit.trace`, `Tensor.backward`, Dash's `register_page` and
`dcc.send_string`, an untyped Flask decorator) or for Dash accepting `None` where its stubs do
not. The other 12 predate Day 28 (mostly `no-any-return` on JSON responses) and were left as
they were. Dash callbacks that return a mix of values and `no_update` are annotated `-> Any`.

**Error handling audit.**

- No bare `except:` exists. Every `except Exception` is a documented supervision boundary
  (worker restart, poller loop, one failing cleanup must not stop the next). The three
  `except BaseException` blocks are atomic-write cleanups that re-raise.
- Kafka operations already caught `KafkaException` / `BufferError`. One gap was fixed:
  `DeadLetterPublisher` gave up on the first full producer queue. It now serves delivery
  callbacks and retries once, logs `dead_letter_publish_failed` and re-raises on a second
  failure, so the consumer's existing `dead_letter_sink_failed_message_lost` critical log still
  fires. (The plan names `KafkaTimeoutError`; that class belongs to `kafka-python`. This project
  uses `confluent-kafka`, where a timeout is a `KafkaException` with a timeout error code.)
- Model-load failure already degraded to the statistical detector (`ActiveModels.degraded`) and
  was already tested end to end, including `/predict` returning 200 with a corrupt model.

**Edge-case hardening.**

- *Sensor dropout (real gap, fixed).* Idle-entity cleanup existed for the aggregator, the feature
  cache and the alert deduplicator, but nothing on the running inference path called it, so a
  silent sensor stayed in memory until the entity cap evicted it. `InferenceService.housekeeping()`
  now runs all three, and the engine's monitor loop calls it every
  `inference.housekeeping_interval_s` seconds (default 60, `0` disables). A sensor that comes
  back after being forgotten starts again from a cold start.
- *Cold start, clock skew (30 s late tolerance), model-load failure:* already implemented; now
  covered by tests at the service level (new) or the API level (existing).

**Tests added: 24 test runs.** `tests/unit/test_day28_hardening.py` has 14 tests;
`tests/unit/test_dashboard_empty_data.py` has 5 tests that each run twice (empty system and
source down), giving 10. Reverting the two source fixes makes the
housekeeping-scheduling and DLQ-retry tests fail, so they do detect the problems. The dashboard
tests call every callback of the vehicles, inventory and alerts pages with empty input and with
every data section failing; none crashed, so no code change was needed there. Coverage of those
three page modules rose from 33–44% to 81–93%.

## Not run

- **30-minute Docker soak test and `make e2e`.** There is no Docker daemon here. Nothing about
  the full stack (Kafka, Grafana, container health) was exercised after these changes.
- **Testcontainers integration tests** (`tests/integration/`), same reason.
- **Browser smoke test and dashboard load time.** Playwright's browser is not installed. The
  dashboard SLO (< 2 s) remains NOT MEASURED, as in `slo_report.md`.
- **Full-length Locust profile.** I ran a shortened profile (10 s ramp to 100 users, 40 s
  sustained) instead of 60 s and 120 s.
- **F1 and false-positive rate.** The model registry in this checkout is empty, so every run here
  uses the statistical detector only. Detection quality of the trained ensemble was not
  re-measured, and the LSTM/Isolation Forest latency in `slo_report.md` (Day 25) is unchanged.

## SLO status after Day 28

| SLO | Target | Measured now | Status | Notes |
|---|---|---|---|---|
| End-to-end latency p99, HTTP | < 500 ms | 372 ms | PASS | Locust, statistical detector only. The same test on the code before Day 28 gave 303 ms. One run each, so the 70 ms gap is not attributed. |
| Error rate | < 0.1% | 0% | PASS | 28,484 requests. |
| Streaming latency p99 | < 500 ms | 3.1 ms | PASS | 30,000 events, 1,000 events/s, statistical detector only. |
| HTTP throughput | > 800 req/s | 567 req/s | **FAIL** | Identical before the Day 28 changes (566 req/s), so not a regression. The load generator and the server share 2 CPUs here. |
| Detection latency p99 with ML models | < 500 ms | 954 ms batched (Day 25) | FAIL | Not re-run. See `slo_report.md` for the proposed fixes. |
| Inference throughput with ML models | > 500 events/s | 119 events/s (Day 25) | FAIL | Not re-run. |
| F1 / false-positive rate / dashboard load | see `slo_report.md` | not measured | NOT MEASURED | Needs trained models / Docker. |

The 800 req/s figure should be re-checked on hardware where Locust and the API do not compete
for the same two cores before deciding whether the target or the service needs to change.

## Reproduce

```bash
black --check src tests scripts && ruff check src tests scripts && mypy
pytest tests -n 2 -m "not integration and not performance and not browser" \
  --cov=src --cov-fail-under=85
pytest tests/test_streaming_performance.py -m performance
LOAD_RAMP_S=10 LOAD_SUSTAIN_S=40 python tests/load/run_load_test.py   # full profile: omit both
make e2e   # needs Docker: the soak and stack checks that were not run here
```
