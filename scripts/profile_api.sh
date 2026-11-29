#!/usr/bin/env bash
# Profile the API service with py-spy while the load test runs (Day 25).
#   scripts/profile_api.sh [seconds]     -> reports/pyspy_api.collapsed + top-10 table
set -euo pipefail
cd "$(dirname "$0")/.."
SECONDS_TO_RECORD="${1:-60}"
COMPOSE=(docker compose -f docker/docker-compose.full.yml -f docker/docker-compose.profile.yml)
mkdir -p reports
"${COMPOSE[@]}" up -d api
"${COMPOSE[@]}" exec -T -u root api pip install --quiet py-spy
PID="$("${COMPOSE[@]}" exec -T api pgrep -f "uvicorn|src.main" | head -1 | tr -d '\r')"
# Drive load in the background: the simulator through Kafka plus Locust against the HTTP API.
"${COMPOSE[@]}" up -d simulator
(locust -f tests/load/locustfile.py --headless -u 50 -r 10 -t "${SECONDS_TO_RECORD}s" \
  --host http://localhost:8000 >reports/locust_profile.log 2>&1 || true) &
"${COMPOSE[@]}" exec -T -u root api py-spy record -d "$SECONDS_TO_RECORD" -r 100 \
  -f raw -o /tmp/pyspy.collapsed --pid "$PID" --nonblocking
"${COMPOSE[@]}" cp api:/tmp/pyspy.collapsed reports/pyspy_api.collapsed
wait
python scripts/pyspy_top.py reports/pyspy_api.collapsed --top 10
