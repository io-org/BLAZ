#!/usr/bin/env bash

set -Eeuo pipefail

EXAMPLES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$EXAMPLES_DIR/.." && pwd)"

VENV_PYTHON="$HOME/.virtualenvs/.venv/bin/python"
ENV_FILE="$HOME/.env"
KEYCLOAK_DIR="${KEYCLOAK_DIR:-$HOME/APP/keycloak-26.8.2}"
CONTAINER_NAME="my-rag-server"

# Pre-flight checks
if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "Error: Virtual environment Python not found at $VENV_PYTHON" >&2
  exit 1
fi

if [[ ! -x "$KEYCLOAK_DIR/bin/kc.sh" ]]; then
  echo "Error: Keycloak executable not found at $KEYCLOAK_DIR/bin/kc.sh" >&2
  exit 1
fi

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Error: Environment file not found at $ENV_FILE" >&2
  exit 1
fi

# if ! docker info >/dev/null 2>&1; then
  # echo "Error: Cannot connect to Docker daemon. Ensure Docker is running and your user is in the 'docker' group." >&2
  # exit 1
# fi

PYTHON="$VENV_PYTHON"
LOG_DIR="$EXAMPLES_DIR/logs"
mkdir -p "$LOG_DIR"

PIDS=()

cleanup() {
  trap - EXIT INT TERM
  echo
  echo "Stopping servers..."

  # Explicitly stop the Docker container so it doesn't linger in the background
  #docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true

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
start_server "rag" "$PYTHON" "main.py"

# Remove any leftover container with the same name before starting
#docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
#start_server "$CONTAINER_NAME" docker run --rm --name "$CONTAINER_NAME" --network host --env-file "$ENV_FILE" my-python-app

echo "Starting HTTP server (log: examples/logs/http-server.log)"
(
  cd "$EXAMPLES_DIR"
  exec "$PYTHON" -m http.server 8000
) >"$LOG_DIR/http-server.log" 2>&1 &
PIDS+=("$!")

echo "Starting Keycloak development server (log: examples/logs/keycloak.log)"
(
  cd "$KEYCLOAK_DIR"
  exec "$KEYCLOAK_DIR/bin/kc.sh" start-dev
) >"$LOG_DIR/keycloak.log" 2>&1 &
PIDS+=("$!")

echo
printf '%-20s %s\n' "Auth simple:" "http://localhost:8085"
printf '%-20s %s\n' "Auth Keycloak:" "http://localhost:8081"
printf '%-20s %s\n' "Simple webhook:" "http://localhost:9000"
printf '%-20s %s\n' "Keycloak webhook:" "http://localhost:9001"
printf '%-20s %s\n' "RAG server:" "http://localhost:8082"
printf '%-20s %s\n' "Static examples:" "http://localhost:8000"
printf '%-20s %s\n' "Keycloak dev server:" "http://localhost:8080"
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
