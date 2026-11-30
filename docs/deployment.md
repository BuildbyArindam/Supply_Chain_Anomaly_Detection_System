# Deployment guide

Three ways to run the system, in order of how much of this repository's own testing backs them:

| Target | Status |
|---|---|
| [Local development](#local-development) | Exercised by the test suite and the Day 25 end-to-end run |
| [Docker Compose](#docker-compose) | Exercised by the Day 25 end-to-end run (`make e2e`) and the Docker file tests |
| [AWS (ECS + MSK + S3)](#aws-ecs-msk-and-s3), [GCP](#gcp-mapping), [on-premise](#on-premise) | **A design, not a tested deployment.** The repository has no infrastructure-as-code, and the gaps listed in each section have to be closed first |

## Before you deploy: what to know

- **The API runs as a single replica.** The alert store, feedback store and feature cache live in
  the API process's memory ([ADR-005](adr/ADR-005-in-memory-cache.md)). Two replicas would each show
  the dashboard a different part of the picture.
- **Kafka is a single node in the provided stack**, with replication factor 1 and no TLS.
- **The model registry starts empty.** Without trained models the API serves the statistical
  detector only and `/health` reports `degraded`. Trained models are not stored in git
  (`model_registry/` is git-ignored); you produce them yourself and copy them in. Notebooks `03`,
  `04` and `06` save the Isolation Forest, the LSTM autoencoder and the stacking meta-learner to
  `model_registry/`. The LSTM classifier has a `save(registry)` method, but no notebook calls it, so
  register it yourself (for example by adding that call to notebook `05`). Without the classifier the
  ensemble runs on the members that loaded.
- **The SLO targets are not all met.** On 2 CPUs, with trained models, the measured p99 latency and
  throughput are above the targets. See the [SLO report](slo_report.md) before sizing anything.
- **Secrets.** The committed env files hold no secrets. Set `API_ADMIN_KEY` and
  `GRAFANA_ADMIN_PASSWORD` in your environment.

## Local development

Requirements: Python 3.12 (the Makefile accepts 3.11, but the pinned `numpy==2.5.5` has no 3.11
build, as `DOCKER.md` notes), Docker (for Kafka), and `make`.

Five commands, in three terminals after the first two:

```bash
# 1. Install: creates .venv, installs pinned dependencies, copies .env.example to .env
make setup

# 2. Start Kafka (KRaft) and Kafka UI at http://localhost:8080
make run-kafka

# 3. Start the inference engine and the API together (terminal 1)
make run-streaming

# 4. Start the simulator, which streams labelled events into Kafka (terminal 2)
make run-simulator

# 5. Start the dashboard at http://localhost:8050 (terminal 3)
make run-dashboard
```

The API is then at `http://localhost:8000` (interactive docs at `/docs`). Without trained models it
runs on the statistical detector; see the note above.

Useful extras:

| Command | Purpose |
|---|---|
| `python -m src.main info` | Print the effective configuration summary |
| `make kafka-check` | Check Kafka connectivity and topics |
| `make test-unit` | Unit tests with the 85% coverage gate (what CI runs) |
| `make test-integration` | Kafka tests against a real broker (needs Docker) |
| `make load-test` | Locust load test that asserts the SLOs |
| `make docs-serve` | Serve this documentation at `http://127.0.0.1:8100` |
| `make stop-kafka` | Stop Kafka (data stays in its volume) |

`make run-api` starts the API alone, with no Kafka consumer, which is enough for `/predict` and the
dashboard.

## Docker Compose

`docker/docker-compose.full.yml` runs the whole stack. See `DOCKER.md` in the repository root for the
service-by-service reference; this section is the operating summary.

```bash
./scripts/docker-start.sh          # dev profile: DEBUG logs, simulator at 10x speed
./scripts/docker-start.sh prod     # prod profile: INFO json logs, simulator at 1x speed
```

The script checks Docker, pulls and builds the images, starts the stack and waits until every
service is healthy (default 300 s; `--timeout`, `--no-pull`, `--no-build` are available). Stop the
development Kafka (`make stop-kafka`) first, because both publish ports 9092 and 8080.

### Services

| Service | Image | Port | Role |
|---|---|---|---|
| `kafka` | `confluentinc/cp-kafka:7.6.0` | 9092 | Broker and controller (KRaft), one node |
| `kafka-init` | same | none | One-shot job that creates the six topics, then exits |
| `kafka-ui` | `provectuslabs/kafka-ui:v0.7.2` | 8080 | Browse topics and the dead-letter queue |
| `simulator` | `scad-simulator` (built) | none | Produces labelled events to Kafka |
| `api` | `scad-api` (built) | 8000 | Inference engine and FastAPI in one process |
| `dashboard` | `scad-dashboard` (built) | 8050 | Dash analyst dashboard |
| `prometheus` | `prom/prometheus` | 9090 | Scrapes `api:8000/metrics` |
| `alertmanager` | `prom/alertmanager` | 9093 | Routes Prometheus alerts |
| `alert-webhook` | `python:3.11-slim` | none | Dev receiver that logs Alertmanager notifications to a file |
| `grafana` | `grafana/grafana` | 3000 | Dashboards, provisioned from `configs/grafana/` |

The three images this repository builds use `python:3.12-slim`, multi-stage builds and a non-root
user. The API image installs the CPU-only PyTorch wheel. The dashboard image contains no PyTorch and
no Kafka client.

### Production-oriented settings

The compose file is a single-host stack. If you run it for more than a demo:

1. **Choose the profile**: `./scripts/docker-start.sh prod` sets `APP_ENV=prod`, `LOG_FORMAT=json`
   and real-time simulation.
2. **Protect the admin endpoints.** Export a key in your shell; the compose file passes it to the
   `api` and `dashboard` services:
   ```bash
   API_ADMIN_KEY=$(openssl rand -hex 24) GRAFANA_ADMIN_PASSWORD='<choose one>' \
     ./scripts/docker-start.sh prod
   ```
3. **Make the dashboard reachable from browsers.** Set `PUBLIC_API_URL` in `docker/.env.prod` to the
   API address *as the browser sees it* (it is used for the live alert stream), and add the
   dashboard's origin to `api.cors_origins` in `configs/config.yaml`, then rebuild the `api` image.
   There is no environment override for `cors_origins`.
4. **Put the models in the registry volume**, then reload:
   ```bash
   docker run --rm -v scad_model_registry:/dst -v "$PWD/model_registry":/src:ro \
     alpine cp -a /src/. /dst/
   curl -X POST http://localhost:8000/api/v1/models/reload -H "X-API-Key: $API_ADMIN_KEY"
   ```
   `GET /health` should now report `ok`, and `GET /api/v1/models/current` lists the loaded versions.
5. **Do not scale the `api` service.** The simulator can be scaled but each replica emits the same
   seeded entities, so you get duplicates.
6. **Pin the `latest` tags** of Prometheus, Alertmanager and Grafana if you need reproducible
   builds. The compose file uses `latest` for those three.
7. **Replace the alert webhook** receiver in `configs/alertmanager.yml` (Slack, e-mail or a pager)
   before relying on notifications. The default writes to a file inside a container.

### Volumes

| Volume | Holds | Back it up? |
|---|---|---|
| `model_registry` | Versioned models | Yes: it is the only copy of what you trained, unless you keep the source directory |
| `feedback_data` | `feedback_store.json`, the analyst verdicts | Yes |
| `anomaly_snapshots` | Alert snapshots written every 5 minutes | Optional |
| `kafka_data` | Kafka logs (7-day retention) | Depends on your replay needs |
| `grafana_data`, `alertmanager_data`, `alert_logs` | Grafana state, Alertmanager silences, webhook log | Optional |

### Health and operations

- `GET /health` returns HTTP 200 whenever the process is up. Read the `status` field: `degraded`
  means only the statistical fallback is serving. The container health check probes liveness only.
- `docker compose -f docker/docker-compose.full.yml logs -f api` follows the API logs
  (`make docker-logs`).
- Alert runbooks for the three Prometheus alerts are in [`runbooks/alert_runbooks.md`](runbooks/alert_runbooks.md).
- On shutdown the API is given 45 seconds to persist alerts and feedback and flush Kafka.

## Live demo (Render)

A public demo cannot use the Kafka stack: free tiers do not include a broker, and Upstash, the free option
this project first planned for, deprecated its Kafka product in September 2024 and no longer accepts new
users. Instead the API has a **demo mode**: `DEMO_MODE=true` starts the simulator in a background thread
inside the API process. It scores `DEMO_PREPOPULATE_SECONDS` (default 3600, one hour) of simulated history
at start-up, then keeps going in real time. Events take the same `InferenceService.evaluate` path as the
streaming engine, so alerts, telemetry, feedback and model health behave as in the full stack. `/health`
gains a `demo` check (`seeding`, `running`, `stopped` or `failed`). On a 2-CPU machine seeding takes about
20 seconds.

[`render.yaml`](https://github.com/BuildbyArindam/Supply_Chain_Anomaly_Detection_System/blob/main/render.yaml)
defines both services. To deploy:

1. In Render choose **New +, Blueprint** and select the repository. Render builds both Docker images.
2. When asked for the values marked `sync: false`, enter a placeholder (they need the other service's
   URL, which does not exist yet), then wait for the first deploy.
3. Set the real values on each service and redeploy:

   | Service | Variable | Value |
   |---|---|---|
   | `scad-api` | `API_CORS_ORIGINS` | the dashboard's public URL (comma-separate more than one) |
   | `scad-api` and `scad-dashboard` | `API_ADMIN_KEY` | the same random secret, for example `openssl rand -hex 24` |
   | `scad-dashboard` | `API_URL` and `PUBLIC_API_URL` | the API's public URL |

   `API_CORS_ORIGINS` is required: the browser opens the live-alert stream (SSE) straight to the API, so
   without it the dashboard shows "Live alerts: reconnecting". `API_ADMIN_KEY` protects the model-reload and
   retraining-review endpoints, which are open when it is unset.
4. Open the dashboard URL and check that the sidebar reads "Live alerts: connected" and the Alerts page lists
   alerts. Submitting a false-positive verdict there exercises the feedback path.

Things to know before relying on it:

- **Memory.** The API process measured about 770 MB resident when run locally, because PyTorch is imported
  even when only the statistical detector scores. Render's documentation does not state the free plan's
  memory, so the blueprint declares the `starter` plan; try `free` only if you accept that the instance may
  be restarted for running out of memory.
- **Spin-down.** Free services sleep after 15 minutes without traffic. The API then starts cold and
  re-seeds its hour of history, so the first visit after a sleep takes about a minute.
- **No trained models.** The demo serves the statistical fallback (see the note in the README quick start),
  so `/health` reports `degraded` and the Model Health charts are empty. Both are expected.
- **State is not persistent.** Alerts and feedback live in memory or on the instance's disk and are lost
  on each restart.

## AWS: ECS, MSK and S3

!!! warning "A design, not a tested deployment"
    Nothing below has been run on AWS. It maps the Docker Compose stack onto managed services and
    lists the code and configuration gaps you will hit. Treat it as a checklist.

### Architecture

```mermaid
flowchart LR
    subgraph VPC
        subgraph Private subnets
            SIM["ECS task: simulator<br/>(or real producers)"]
            API["ECS service: api<br/>desired count 1"]
            DASH["ECS service: dashboard"]
            MSK[["Amazon MSK"]]
            EFS[("EFS: feedback + snapshots")]
        end
        ALB["Application Load Balancer"]
    end
    S3[("S3: model registry")]
    ECR[("ECR: scad-api, scad-dashboard, scad-simulator")]
    SM["Secrets Manager: API_ADMIN_KEY"]
    CW["CloudWatch Logs"]

    SIM --> MSK --> API
    ALB --> DASH
    ALB --> API
    DASH -->|API_URL, internal| API
    API --> EFS
    S3 -->|sync, then /models/reload| API
    ECR -. images .-> API & DASH & SIM
    SM -. secret .-> API & DASH
    API & DASH & SIM --> CW
```

### Mapping

| Compose service | AWS service | Notes |
|---|---|---|
| `kafka`, `kafka-init` | **Amazon MSK** (provisioned) | Create the six topics with the partition counts in [Architecture](architecture.md#kafka-topics). Use replication factor 3 on a 3-broker cluster. MSK does not auto-run `kafka-init`; run its `kafka-topics` commands once from a bastion or a one-off ECS task. |
| `api` | **ECS on Fargate**, one service, desired count **1** | Task size: start at 2 vCPU / 4 GB, based on the 2-CPU benchmark; measure before shrinking. Port 8000, health check `GET /health`, stop timeout 45 s. |
| `dashboard` | ECS on Fargate | Port 8050, `API_URL` set to the internal API address (service discovery or an internal ALB). |
| `simulator` | ECS task, or your real producers | In production the real devices replace it. |
| `model_registry` volume | **S3** plus a local copy (see below) | The registry is file-based. |
| `feedback_data`, `anomaly_snapshots` | **EFS** mounted into the API task | These paths hold the only durable state of the API; Fargate task storage is ephemeral. |
| `prometheus`, `grafana`, `alertmanager` | Amazon Managed Service for Prometheus and Amazon Managed Grafana, or the same containers on ECS | Reuse `configs/prometheus.yml`, `configs/alert_rules.yml` and `configs/grafana/dashboard.json`. |
| Env files | ECS task definition environment, with `API_ADMIN_KEY` from **Secrets Manager** | Variable list: [below](#environment-variables). |
| Images | **ECR** | Build with `docker build -f docker/Dockerfile.api -t scad-api .` from the repository root and push. |
| Logs | CloudWatch Logs | Use `LOG_FORMAT=json` so entries parse as structured logs. |

### Gaps to close first

1. **Kafka security.** MSK listens on TLS (port 9094), SASL/SCRAM, or IAM. The repository's Kafka
   clients are configured for plaintext only: `KafkaProducerManager` and `KafkaConsumerGroup` accept
   an `extra_config` argument that is passed to librdkafka (for example `security.protocol`,
   `sasl.mechanism`, `sasl.username`), but nothing in `config.yaml`, the environment overrides or the
   entry points sets it. Wire those settings from configuration into the places that construct the
   clients (`scripts/run_streaming_pipeline.py`, `src/main.py`, `scripts/start_simulation.py`).
   For IAM authentication use `sasl.mechanism=OAUTHBEARER` with an MSK IAM token callback. A
   plaintext-listener MSK cluster inside a private VPC works without changes but is not
   recommended.
2. **S3 as a model registry.** `ModelRegistry` reads and writes a directory
   (`{model_type}/{timestamp}/` with `metadata.json` and a SHA-256 checksum); there is no S3 backend.
   The simplest working pattern keeps S3 as the source of truth and the directory as a cache:
   ```bash
   # in the task entrypoint, or in a sidecar / init container
   aws s3 sync s3://<bucket>/model_registry /app/models --delete
   # after publishing a new model version to S3
   aws s3 sync s3://<bucket>/model_registry /app/models --delete
   curl -X POST http://localhost:8000/api/v1/models/reload -H "X-API-Key: $API_ADMIN_KEY"
   ```
   The task role needs `s3:GetObject` and `s3:ListBucket` on the bucket. Reload is atomic, so the
   old models serve until the new ones are built. A proper S3 backend would be a new class behind the
   `ModelRegistry` interface.
3. **CORS and browser access.** Put the public dashboard URL in `api.cors_origins` in
   `configs/config.yaml` and bake it into the image, and set `PUBLIC_API_URL` to the public API URL
   so the browser can open the alert stream. Terminate TLS on the ALB. For the stream, raise the
   ALB idle timeout above the 15-second keep-alive interval (the default 60 s is fine) and disable
   response buffering on any proxy in front of the API.
4. **One API task.** Keep `desiredCount: 1` and a deployment configuration of minimum healthy percent
   0 / maximum 100, or accept brief overlap during deploys. Rolling deployments briefly run two tasks
   with separate in-memory state; the old one's alerts are restored from the last snapshot.
5. **No dashboard authentication.** Neither the dashboard nor most API endpoints require a login.
   Restrict access with the ALB (an OIDC listener rule through Cognito, or a private ALB behind a
   VPN) before exposing them.
6. **State after a restart.** The feature cache and statistical baselines start empty, so detection
   quality is reduced until the warm-up completes (a few minutes; the autoencoder needs 60 vectors per
   entity).

### Rollout order

1. Create the VPC, MSK cluster and topics; create the S3 bucket and upload the registry.
2. Push the three images to ECR.
3. Create the EFS file system and access point (uid 1000, the image's non-root user).
4. Register the task definitions and services: `api` first, then `dashboard`, then producers.
5. Check `GET /health` and `GET /api/v1/models/current`, then open the dashboard.

## GCP mapping

Same shape, with the same code gaps (Kafka security and the model registry):

| Need | AWS | GCP |
|---|---|---|
| Containers | ECS on Fargate | Cloud Run (set minimum and maximum instances to 1 for the API) or GKE Autopilot |
| Kafka | MSK | Managed Service for Apache Kafka, or Confluent Cloud |
| Model registry | S3 | Cloud Storage, synced with `gcloud storage rsync` |
| Shared files | EFS | Filestore, or a Cloud Storage FUSE mount |
| Secrets | Secrets Manager | Secret Manager |
| Metrics | Managed Prometheus / Grafana | Managed Service for Prometheus |

Cloud Run's request model does not suit the long-lived SSE stream and the in-process Kafka consumer
well (instances may be CPU-throttled between requests unless you set CPU always allocated). Prefer
GKE or a VM for the API.

## On-premise

The Docker Compose stack is the on-premise deployment: one Linux host with Docker Engine and the
Compose v2 plugin. Sizing from the 2-CPU benchmark: 4 CPUs and 8 GB of memory is a reasonable
starting point for the full stack; measure under your load. For anything beyond one host, the
repository provides no Kubernetes manifests or Helm chart; that is on the roadmap rather than done.
If you already run Kafka, point `KAFKA_BOOTSTRAP_SERVERS` at it, drop the `kafka`, `kafka-init` and
`kafka-ui` services, and create the six topics yourself. The same security gap applies if your
cluster requires TLS or SASL.

## Environment variables

Every variable is optional and overrides the matching key in `configs/config.yaml`; an empty value
counts as unset. The override list is an explicit allow-list (`ENV_OVERRIDES` in
`src/utils/config.py`). Other settings are changed by editing `configs/config.yaml`, or by pointing
`CONFIG_PATH` at another file.

| Variable | Config key | Default | Purpose |
|---|---|---|---|
| `APP_ENV` | `project.environment` | `dev` | `dev`, `test` or `prod` |
| `LOG_LEVEL` | `logging.level` | from config | `DEBUG` to `CRITICAL` |
| `LOG_FORMAT` | `logging.format` | from config | `json` (log shippers) or `console` |
| `SERVICE_NAME` | `logging.service_name` | `scad` | Name stamped on every log line |
| `CONFIG_PATH` | none | `configs/config.yaml` | Alternative config file, relative to the project root |
| `KAFKA_BOOTSTRAP_SERVERS` | `kafka.bootstrap_servers` | `localhost:9092` | Broker list. In Compose: `kafka:29092` |
| `KAFKA_CONSUMER_GROUP_ID` | `kafka.consumer.group_id` | `anomaly-detector` | Consumer group |
| `KAFKA_PRODUCER_BATCH_SIZE` | `kafka.producer.batch_size` | `65536` | Bytes per producer batch |
| `KAFKA_PRODUCER_LINGER_MS` | `kafka.producer.linger_ms` | `5` | Producer batching delay |
| `KAFKA_PRODUCER_COMPRESSION` | `kafka.producer.compression_type` | `snappy` | `none`, `gzip`, `snappy`, `lz4` or `zstd` |
| `KAFKA_CONSUMER_MAX_POLL_RECORDS` | `kafka.consumer.max_poll_records` | `500` | Records per poll |
| `KAFKA_CONSUMER_FETCH_MIN_BYTES` | `kafka.consumer.fetch_min_bytes` | `1024` | Minimum bytes per fetch |
| `KAFKA_CONSUMER_FETCH_WAIT_MAX_MS` | `kafka.consumer.fetch_wait_max_ms` | `50` | Caps the wait that `fetch_min_bytes` adds |
| `INFERENCE_TORCHSCRIPT` | `inference.torchscript` | `false` | Run the LSTMs as TorchScript traces. Read the [SLO report](slo_report.md) first |
| `INFERENCE_BATCH_SCORING_MIN_EVENTS` | `inference.batch_scoring_min_events` | `8` | Score queued events in one batched model call at or above this depth |
| `SIMULATION_SPEED` | `simulation.speed_multiplier` | `1.0` | 1 = real time, 10 = ten times faster |
| `SIMULATION_SEED` | `simulation.seed` | `42` | Seed for reproducible streams |
| `API_HOST` | `api.host` | `127.0.0.1` | Bind address. Use `0.0.0.0` in containers |
| `API_PORT` | `api.port` | `8000` | API port |
| `API_CORS_ORIGINS` | `api.cors_origins` | `http://localhost:8050` | Comma-separated browser origins allowed to call the API (the dashboard's public URL when it is hosted separately) |
| `DEMO_MODE` | none | off | `true` runs the simulator inside the API process instead of Kafka ([live demo](#live-demo-render)); an unrecognised value stops start-up |
| `DEMO_PREPOPULATE_SECONDS` | none | `3600` | Simulated history scored at demo start-up; `0` skips it |
| `DASHBOARD_HOST` | `dashboard.host` | `127.0.0.1` | Dashboard bind address |
| `DASHBOARD_PORT` | `dashboard.port` | `8050` | Dashboard port |
| `API_URL` | `dashboard.api_url` | `http://localhost:8000` | How the dashboard *server* reaches the API |
| `PROMETHEUS_PORT` | `observability.prometheus_port` | `9090` | Prometheus port in config |
| `MODEL_REGISTRY_DIR` | `paths.model_registry` | `model_registry` | Directory of versioned models. In Docker: `/app/models` |
| `FEEDBACK_STORE_PATH` | `paths.feedback_store` | `feedback_store.json` | Analyst feedback file. In Docker: `/app/data/feedback/feedback_store.json` |
| `ANOMALY_SNAPSHOT_DIR` | `paths.anomaly_snapshots` | `anomaly_snapshots` | Alert snapshot directory. In Docker: `/app/data/snapshots` |

Variables read outside the config loader:

| Variable | Read by | Default | Purpose |
|---|---|---|---|
| `PUBLIC_API_URL` | Dashboard | `API_URL` | API address as the *browser* sees it, for the alert stream |
| `API_ADMIN_KEY` | API and dashboard | unset | When set, the model reload, promote, reject and recalibrate endpoints require a matching `X-API-Key` header. Unset means open |
| `SCAD_ENV_FILE` | Compose | `.env.dev` | Env file for the three Python services (`docker-start.sh` sets it) |
| `GRAFANA_ADMIN_PASSWORD` | Compose | `admin` | Grafana admin password. Change it |
| `ALERT_LOG` | `alert-webhook` | `/var/log/scad-alerts/alerts.jsonl` | Where the dev webhook receiver writes notifications |

Settings that matter in production but are **not** overridable by environment variable (edit
`configs/config.yaml`): the rate limits (`api.predict_rate_limit_per_min`,
`api.batch_predict_rate_limit_per_min`), `api.batch_max_size`, the severity thresholds and business
impact weights under `alerts`, the feedback and retraining parameters, and the SLO targets under
`observability.slo`.
