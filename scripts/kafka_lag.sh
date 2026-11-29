#!/usr/bin/env bash
# Consumer-group lag of the inference consumer (Day 25). Run it while a burst is flowing:
#   scripts/kafka_lag.sh            # one snapshot
#   scripts/kafka_lag.sh 2 30       # every 2 s for 30 s (peak lag during a burst)
set -euo pipefail
cd "$(dirname "$0")/.."
GROUP="${GROUP:-anomaly-detector-inference}"
COMPOSE=(docker compose -f docker/docker-compose.full.yml)
interval="${1:-0}"; duration="${2:-0}"
snapshot() {
  "${COMPOSE[@]}" exec -T kafka kafka-consumer-groups --bootstrap-server kafka:29092 \
    --describe --group "$GROUP"
}
if [[ "$interval" == 0 ]]; then snapshot; exit 0; fi
end=$((SECONDS + duration))
while (( SECONDS < end )); do
  echo "--- $(date -u +%H:%M:%S)"; snapshot | awk 'NR==1 || $1==g {print}' g="$GROUP"
  sleep "$interval"
done
