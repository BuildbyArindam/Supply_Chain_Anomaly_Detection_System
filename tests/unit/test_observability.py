"""Tests of the Day 24 observability pieces (metrics, rules, Alertmanager, Grafana, webhook)."""

from __future__ import annotations

import importlib.util
import json
import re
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
import yaml
from prometheus_client import CollectorRegistry, generate_latest

from src.utils.config import PROJECT_ROOT
from src.utils.metrics import ObservabilityMetrics

CONFIGS = PROJECT_ROOT / "configs"
RUNBOOK = PROJECT_ROOT / "docs" / "runbooks" / "alert_runbooks.md"


def _text(registry: CollectorRegistry) -> str:
    return generate_latest(registry).decode()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_all_day24_series_are_exported_with_their_labels():
    reg = CollectorRegistry()
    m = ObservabilityMetrics(reg)
    m.anomalies_detected.labels("point", "CRITICAL", "vehicle").inc()
    m.model_inference_duration.labels("isolation_forest").observe(0.003)
    m.feedback_events.labels("false_positive").inc()
    m.retraining_runs.labels("drift_alert", "promoted").inc()
    m.bind_active_alerts(lambda: {"CRITICAL": 2})
    text = _text(reg)
    assert (
        'scad_anomalies_detected_total{anomaly_type="point",entity_type="vehicle",'
        'severity="CRITICAL"} 1.0' in text
    )
    assert 'scad_model_inference_duration_seconds_count{model_name="isolation_forest"} 1.0' in text
    assert 'scad_feedback_events_total{feedback_type="false_positive"} 1.0' in text
    assert 'scad_retraining_runs_total{outcome="promoted",trigger="drift_alert"} 1.0' in text
    assert 'scad_active_alerts_count{severity="CRITICAL"} 2.0' in text


def test_active_alerts_exports_every_severity_even_when_unbound_or_failing():
    reg = CollectorRegistry()
    m = ObservabilityMetrics(reg)
    text = _text(reg)
    for level in ("INFO", "WARNING", "CRITICAL", "EMERGENCY"):
        assert f'scad_active_alerts_count{{severity="{level}"}} 0.0' in text

    def boom() -> dict[str, int]:
        raise RuntimeError("store down")

    m.bind_active_alerts(boom)
    assert 'scad_active_alerts_count{severity="INFO"} 0.0' in _text(reg)  # scrape still works


def test_model_f1_is_taken_from_the_first_known_key_and_ignores_junk():
    reg = CollectorRegistry()
    m = ObservabilityMetrics(reg)
    assert m.record_model_f1("ensemble", {"f1_score": 0.91, "precision": 0.8}) == 0.91
    assert m.record_model_f1("lstm", {"f1": True}) is None
    assert m.record_model_f1("lstm", {"f1": float("nan")}) is None
    assert m.record_model_f1("lstm", None) is None
    text = _text(reg)
    assert 'scad_model_f1_score{model="ensemble"} 0.91' in text
    assert 'model="lstm"' not in text


# --------------------------------------------------------------------------- #
# Alert rules and Alertmanager
# --------------------------------------------------------------------------- #
def _rules() -> dict[str, dict]:
    doc = yaml.safe_load((CONFIGS / "alert_rules.yml").read_text(encoding="utf-8"))
    return {r["alert"]: r for g in doc["groups"] for r in g["rules"]}


def test_required_alerts_use_the_configured_thresholds():
    rules = _rules()
    assert {"HighDetectionLatency", "KafkaLagHigh", "ModelF1Degradation"} <= set(rules)
    latency = rules["HighDetectionLatency"]
    assert "> 0.5" in latency["expr"] and latency["for"] == "5m"
    assert "> 10000" in rules["KafkaLagHigh"]["expr"]
    assert "< 0.7" in rules["ModelF1Degradation"]["expr"]


def test_every_alert_has_a_runbook_section_and_annotations():
    runbook = RUNBOOK.read_text(encoding="utf-8")
    headings = {m.group(1).strip().lower() for m in re.finditer(r"^## (.+)$", runbook, re.M)}
    for name, rule in _rules().items():
        assert name.lower() in headings, f"no runbook section for {name}"
        for key in ("summary", "description", "runbook", "dashboard"):
            assert rule["annotations"].get(key), f"{name} lacks {key}"
        assert rule["labels"]["severity"] in {"warning", "critical"}


def test_prometheus_loads_the_rules_and_talks_to_alertmanager():
    config = yaml.safe_load((CONFIGS / "prometheus.yml").read_text(encoding="utf-8"))
    assert "/etc/prometheus/alert_rules.yml" in config["rule_files"]
    target = config["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"]
    assert target == ["alertmanager:9093"]


def test_alertmanager_routes_to_the_webhook_and_inhibitions_name_real_alerts():
    config = yaml.safe_load((CONFIGS / "alertmanager.yml").read_text(encoding="utf-8"))
    receivers = {r["name"]: r for r in config["receivers"]}
    assert config["route"]["receiver"] in receivers
    assert (
        receivers["webhook-log"]["webhook_configs"][0]["url"] == "http://alert-webhook:5001/alerts"
    )
    known = set(_rules())
    for rule in config["inhibit_rules"]:
        for matcher in rule["source_matchers"] + rule["target_matchers"]:
            names = re.search(r'alertname=~?"([^"]+)"', matcher)
            assert names and set(names.group(1).split("|")) <= known


# --------------------------------------------------------------------------- #
# Grafana
# --------------------------------------------------------------------------- #
def test_dashboard_has_the_six_required_panels_and_valid_queries():
    dash = json.loads((CONFIGS / "grafana" / "dashboard.json").read_text(encoding="utf-8"))
    panels = [p for p in dash["panels"] if p["type"] != "row"]
    titles = " | ".join(p["title"] for p in panels).lower()
    for needle in (
        "detection latency",
        "anomalies per minute",
        "consumer lag",
        "inference duration",
        "active alerts",
        "false positive rate",
    ):
        assert needle in titles
    ids = [p["id"] for p in dash["panels"]]
    assert len(ids) == len(set(ids))
    for panel in panels:
        assert panel["datasource"]["uid"] == "prometheus"
        for target in panel["targets"]:
            assert target["expr"].count("(") == target["expr"].count(")")
            assert "scad_" in target["expr"]


def test_grafana_provisioning_points_at_prometheus_and_the_mounted_dashboard():
    prov = CONFIGS / "grafana" / "provisioning"
    ds = yaml.safe_load((prov / "datasources" / "datasources.yml").read_text(encoding="utf-8"))
    assert ds["datasources"][0]["uid"] == "prometheus"
    assert ds["datasources"][0]["url"] == "http://prometheus:9090"
    dp = yaml.safe_load((prov / "dashboards" / "dashboards.yml").read_text(encoding="utf-8"))
    assert dp["providers"][0]["options"]["path"] == "/var/lib/grafana/dashboards"
    compose = yaml.safe_load(
        (PROJECT_ROOT / "docker" / "docker-compose.full.yml").read_text(encoding="utf-8")
    )
    grafana = compose["services"]["grafana"]
    assert grafana["image"].startswith("grafana/grafana")
    assert any(
        v.endswith(":/var/lib/grafana/dashboards/scad-overview.json:ro") for v in grafana["volumes"]
    )


# --------------------------------------------------------------------------- #
# Webhook logger
# --------------------------------------------------------------------------- #
def _load_webhook():
    path = PROJECT_ROOT / "scripts" / "alert_webhook_logger.py"
    spec = importlib.util.spec_from_file_location("alert_webhook_logger", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_webhook_logger_appends_notifications_and_rejects_bad_input(tmp_path):
    module = _load_webhook()
    log = tmp_path / "logs" / "alerts.jsonl"
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.make_handler(log))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        body = json.dumps(
            {"status": "firing", "alerts": [{"labels": {"alertname": "KafkaLagHigh"}}]}
        ).encode()
        request = urllib.request.Request(f"{base}/alerts", data=body, method="POST")
        assert urllib.request.urlopen(request, timeout=5).status == 200
        assert urllib.request.urlopen(f"{base}/health", timeout=5).status == 200
        bad = urllib.request.Request(f"{base}/alerts", data=b"not json", method="POST")
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(bad, timeout=5)
        assert err.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["status"] == "firing" and "received_at" in record
    assert module.summarize(record) == "[FIRING] KafkaLagHigh (1 alert(s))"
