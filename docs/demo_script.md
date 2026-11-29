# Five-minute demo script

A live walk-through: start the stack, show the dashboard, inject an anomaly, watch the alert appear, mark it
as a false positive, and see the feedback in the model-health page.

!!! warning "Rehearse once before presenting"
    The commands below come from the repository's Makefile, scripts and API reference, but the full Docker
    stack has not been run end to end by the author of this script (the environment used had no Docker
    daemon). "Expected" lines describe what the code is designed to do, not captured output. Run the whole
    script once, note what you actually see, and correct the expected lines.

**Before you start (not part of the five minutes)**

- The five minutes assume the stack is already up. A cold first start builds three images, including the
  PyTorch one, and has not been timed; `docker-start.sh` waits 300 s for health by default, so use
  `--timeout 900` the first time.

- Docker is running and ports 8000, 8050, 8080, 9090, 9093 and 3000 are free.
- Run `make docker-up` once beforehand so the images are built and cached.
- Keep two terminals open in the repository root and a browser window ready.
- The model registry starts empty, so the demo runs on the statistical detector and `/health` says
  `degraded`. Say so up front; it is honest and the demo still works.

## 0:00 to 1:00 - Start the stack

```bash
make docker-up
```

**Expected:** Compose builds or reuses three images, starts the services, and `docker-start.sh` prints
progress until every service reports healthy, then prints the access URLs. A first build takes several
minutes; a warm start is much faster.

**Say:** "Nine services: Kafka, a simulator, the API with the inference engine, the dashboard, and
Prometheus, Grafana and Alertmanager for monitoring. The simulator runs at ten times real speed so alerts
show up in minutes."

```bash
curl -s http://localhost:8000/health
```

**Expected:** a JSON status with `degraded`, because no trained models are loaded and the statistical
detector is serving. Mention that the fallback is by design.

## 1:00 to 2:00 - Tour the dashboard

Open http://localhost:8050.

1. **Overview.** Point at the four KPI cards, the severity donut, the 24-hour trend and the live alert feed.
   **Expected:** the feed starts filling as the simulator's anomalies arrive; the numbers refresh every
   two seconds.
2. **Warehouse.** Choose warehouse `wh1` and zone `A` (cold storage, which holds `wh1-A-temp-01`); the page
   has warehouse and zone dropdowns, not a sensor-id box. **Expected:** a live line with dashed
   acceptable-range limits; anomalous readings are marked in red.
3. Skim Vehicles and Inventory in a sentence each: map with route deviations, stock gauges and the drop table.

**Say:** "Every event in this stream is labelled by the simulator, which is how I measure the models, but
the detectors never see the label."

## 2:00 to 3:00 - Inject an anomaly

Cold storage for `wh1-A-temp-01` should sit near 3 degrees Celsius. Send a reading of 11.7. The simulator
runs ahead of the wall clock at 10x, so take the timestamp from the sensor's latest point instead of using
`date`:

```bash
TS=$(curl -s http://localhost:8000/api/v1/telemetry/wh1-A-temp-01 | python3 -c "
import sys, json
from datetime import datetime, timedelta
t = json.load(sys.stdin)['points'][-1]['t']
print((datetime.fromisoformat(t.replace('Z', '+00:00')) + timedelta(seconds=2)).strftime('%Y-%m-%dT%H:%M:%SZ'))
")

curl -s -X POST http://localhost:8000/api/v1/predict \
  -H 'Content-Type: application/json' \
  -d "{\"source_type\": \"warehouse\", \"payload\": {
        \"sensor_id\": \"wh1-A-temp-01\", \"warehouse_id\": \"wh1\", \"timestamp\": \"$TS\",
        \"reading_type\": \"temperature\", \"value\": 11.7, \"unit\": \"C\",
        \"metadata\": {\"storage_type\": \"cold_storage\", \"zone\": \"A\"}}}"
```

**Expected:** a JSON verdict with `is_anomaly: true`, a high `severity` (the API reference's example for this
reading shows `EMERGENCY`), `anomaly_type: point`, the contributing detector under `individual_scores`, and a
`recommended_action` about inspecting the cold-storage unit. Note the `event_id`; you need it in a minute.

**If it says `warming_up: true` or does not flag:** the sensor has not collected enough history yet (the
detector needs 30 observations per entity). Wait a minute and send it again.

**Say:** "That went through the same detection path as the Kafka stream, which is why I can show it live."

## 3:00 to 3:45 - Watch the alert appear

Switch to the dashboard Overview and Warehouse pages.

**Expected:** within a few seconds the alert appears in the live feed (pushed over Server-Sent Events) and
as a red marker on the sensor's chart. Open the **Alerts** page, find the alert by sensor id and click the
row to open the detail modal with the severity, value, expected range and recommended action.

Optional second terminal, to show the stream itself:

```bash
curl -N 'http://localhost:8000/api/v1/stream/alerts?min_severity=CRITICAL'
```

## 3:45 to 4:30 - Mark it as a false positive

Pretend the technician confirms the door was open during a stock-take. In the Alerts grid, select the row and
choose **Mark as false positive**. Or from the terminal, using the `event_id` from the earlier verdict:

```bash
curl -s -X POST http://localhost:8000/api/v1/feedback \
  -H 'Content-Type: application/json' \
  -d '{"anomaly_event_id": "<event_id>", "feedback_type": "false_positive",
       "analyst_id": "demo-analyst", "notes": "Door open during stock-take."}'
```

**Expected:** HTTP 201 with the stored verdict and a `threshold_adjustment` value. The alert shows as a false
positive in the grid.

**Say:** "That verdict adjusts this sensor's threshold right away. A burst of them raises it further, and the
pattern of verdicts feeds a drift detector that can start retraining."

## 4:30 to 5:00 - Show the feedback in Model Health

Open the **Model Health** page.

**Expected:** the feedback is counted in the feedback analytics, so the false-positive trend and the
feedback heatmap include today's verdict. Retraining history stays empty until a trigger fires, and the
gauges for models that are not loaded will be empty or limited.

**Close with:** "Held-out F1 is 0.644 for the stacked ensemble on simulated data. Latency and throughput
targets are not met yet, and contextual anomalies are the weakest result. Both are written up in the SLO
report and the model cards."

## Wrap up

```bash
make docker-down
```

Stops the stack and keeps the volumes, so the next start is quick.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `docker-start.sh` refuses to start | The dev Kafka stack from `make run-kafka` is running | `make stop-kafka`, then retry |
| `/predict` returns 422 | Malformed JSON or a missing field | The API rejects unknown fields; check spelling against `/docs` |
| `/predict` returns 429 | Rate limit (100 per minute per IP) | Wait a few seconds |
| Dashboard shows no data | Simulator still starting | Wait a minute and refresh; check `make docker-logs` |
| Nothing flagged on the injected reading | Warm-up, or the timestamp is older than the sensor's latest data | Re-run the timestamp command and send again |
