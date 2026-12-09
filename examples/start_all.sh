#!/usr/bin/env bash

set -Eeuo pipefail

EXAMPLES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$EXAMPLES_DIR/.." && pwd)"

if [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  PYTHON="$PROJECT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
else
  echo "Error: Python 3 was not found." >&2
  exit 1
fi

LOG_DIR="$EXAMPLES_DIR/logs"
mkdir -p "$LOG_DIR"

PIDS=()

cleanup() {
  trap - EXIT INT TERM
  echo
  echo "Stopping servers..."

  if [[ ${#PIDS[@]} -gt 0 ]]; then
    kill "${PIDS[@]}" 2>/dev/null || true
    wait "${PIDS[@]}" 2>/dev/null || true
  fi

  echo "All servers stopped."
}

trap cleanup EXIT INT TERM

start_server() {
  local name="$1"
  shift
  echo "Starting $name (log: examples/logs/$name.log)"

  (
    cd "$PROJECT_DIR"
    exec "$@"
  ) >"$LOG_DIR/$name.log" 2>&1 &

  PIDS+=("$!")
}

start_server "auth-simple" "$PYTHON" "$EXAMPLES_DIR/auth_server_simple.py"
start_server "auth-keycloak" "$PYTHON" "$EXAMPLES_DIR/auth_server_keycloak.py"
start_server "webhook-simple" "$PYTHON" "$EXAMPLES_DIR/wh.py"
start_server "webhook-keycloak" "$PYTHON" "$EXAMPLES_DIR/whk.py"
start_server "rag-server" "$PYTHON" "$PROJECT_DIR/rag_server.py"

(
  cd "$EXAMPLES_DIR"
  exec "$PYTHON" -m http.server 8000
) >"$LOG_DIR/http-server.log" 2>&1 &
PIDS+=("$!")
echo "Starting HTTP server (log: examples/logs/http-server.log)"

echo
printf '%-20s %s\n' "Auth simple:" "http://localhost:8085"
printf '%-20s %s\n' "Auth Keycloak:" "http://localhost:8081"
printf '%-20s %s\n' "Simple webhook:" "http://localhost:9000"
printf '%-20s %s\n' "Keycloak webhook:" "http://localhost:9001"
printf '%-20s %s\n' "RAG server:" "http://localhost:8082"
printf '%-20s %s\n' "Static examples:" "http://localhost:8000"
echo

echo "Servers are running. Press Ctrl+C to stop all of them."

while true; do
  for pid in "${PIDS[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "A server exited unexpectedly. Check examples/logs/*.log" >&2
      exit 1
    fi
  done
  sleep 1
done
