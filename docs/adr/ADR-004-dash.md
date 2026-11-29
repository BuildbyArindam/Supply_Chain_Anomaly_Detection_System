# ADR-004: Dash for the dashboard (instead of React or Grafana)

- **Status:** Accepted
- **Recorded:** 2026-11-29 (Day 26). The decision was taken on Day 18.
- **Related:** `src/dashboard/app.py`, `src/dashboard/data_service.py`, `src/dashboard/sse_server.py`

## Context

Analysts need a live view of alerts and system health, and they need to *act*: mark an alert as a
false positive, filter and export alerts, and promote or reject a challenger model. The team is
Python-only, and the project has a 30-day schedule. Operators also need infrastructure metrics
(latency, Kafka lag, error budget).

## Decision

Build the analyst dashboard in Dash (Dash 4.5 with dash-bootstrap-components, `DARKLY` theme, Plotly
charts and dash-ag-grid tables) with six pages: overview, warehouse, vehicles, inventory, alerts and
model health. Keep Grafana for infrastructure and SLO metrics only. The dashboard runs as its own
process and reads from the API over HTTP.

## Rationale

- **One language.** Pages, callbacks and charts are Python. A React front end would add a second
  toolchain, build step and a hand-written client for the API.
- **Plotly fits the content.** Time series with anomaly markers, zone heatmaps, gauges, a Gantt-style
  retraining timeline and maps are standard Plotly figures.
- **A clean data layer.** `DashboardDataService` polls the API on a background thread and keeps one
  immutable snapshot. Callbacks read that snapshot and never wait on I/O, so many browsers cost
  nothing extra. A single `dcc.Interval` (every 2 seconds) copies the snapshot into two
  browser-side stores that every page reads.
- **Push for urgent alerts.** A small JavaScript client (`assets/sse_client.js`) subscribes to
  `GET /api/v1/stream/alerts` and raises a toast for CRITICAL and EMERGENCY alerts without waiting
  for the next poll.
- **Small image.** The dashboard never imports torch or the model code, so its container is much
  smaller than the API's.
- **Grafana alone would not work.** Grafana is excellent for time-series metrics but cannot
  host the analyst workflow (selecting alerts, bulk feedback, a modal with a SHAP explanation,
  promote/reject buttons) without building a plugin.

## Consequences

**Positive**

- A full multi-page monitoring and feedback application was feasible in four days of the plan.
- The dashboard and API are decoupled; the dashboard can run in another container or host.
- Grafana and Dash each do the job they are good at: Grafana for SLOs and system health, Dash for
  analysts.

**Negative**

- Dash callbacks are verbose, and sharing state between pages needs deliberate `dcc.Store` design.
- Dash ships a development server. It is fine for a demo; a production deployment would put the Dash
  app behind a WSGI server such as gunicorn (this needs a small module exposing the app).
- The dashboard exposes no `/metrics` endpoint, so Prometheus does not scrape it
  (`configs/prometheus.yml` has that job commented out).
- The browser must reach the API directly for the SSE stream. In Docker that is the separate
  `PUBLIC_API_URL` setting, and CORS must allow the dashboard's origin.
- The dashboard SLO (page load under 2 seconds) has not been measured.
- Polling plus SSE means two paths to the same data; a client that cannot reach the SSE URL still
  gets alerts from polling, which is why the dashboard degrades quietly rather than failing.

## Alternatives considered

| Alternative | Why not |
|---|---|
| React (or another SPA) | A second language and toolchain, and a custom API client, for a schedule measured in days. The result would look better but would not change what the system does. |
| Grafana only | Cannot host the feedback workflow. Used for infrastructure metrics instead. |
| Streamlit | Reruns the script on interaction, which makes a continuously refreshing, multi-component monitoring page harder to keep stable. See the comparison in the [Architecture](../architecture.md#technology-justification). |
