#!/usr/bin/env bash
#
# run_flask_server.sh - Start AutoScanAI Flask server
# Runs with nohup to survive shell disconnects
# Idempotent: won't start twice if already running
#

set -euo pipefail

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PIDFILE="$REPO_ROOT/deploy/autoscanai-flask.pid"
LOGFILE="$REPO_ROOT/logs/flask_server.log"
ENV_FILE="$SCRIPT_DIR/autoscanai.env"

# Ensure logs directory exists
mkdir -p "$REPO_ROOT/logs"

# Source environment
if [[ -f "$ENV_FILE" ]]; then
    source "$ENV_FILE"
else
    echo "[WARN] Environment file not found: $ENV_FILE"
    echo "[INFO] Using defaults: FLASK_HOST=0.0.0.0, FLASK_PORT=5001"
    export FLASK_HOST=0.0.0.0
    export FLASK_PORT=5001
    export PYTHONUNBUFFERED=1
fi

# Check if already running
if [[ -f "$PIDFILE" ]]; then
    OLD_PID=$(cat "$PIDFILE" 2>/dev/null || echo "")
    if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
        echo "[INFO] AutoScanAI Flask server is already running (PID: $OLD_PID)"
        echo "[INFO] Use 'deploy/stop_flask_server.sh' to stop it first"
        exit 0
    else
        echo "[INFO] Stale PID file found, cleaning up..."
        rm -f "$PIDFILE"
    fi
fi

# Check if port is in use by another process
if ss -ltnp 2>/dev/null | grep -q ":${FLASK_PORT:-5001}"; then
    echo "[WARN] Port ${FLASK_PORT:-5001} is already in use by another process!"
    ss -ltnp | grep ":${FLASK_PORT:-5001}" || true
    echo ""
    echo "[INFO] Checking if it's our Flask app..."

    EXISTING_PID=$(ss -ltnp | grep ":${FLASK_PORT:-5001}" | grep -oP 'pid=\K\d+' | head -1 || echo "")
    if [[ -n "$EXISTING_PID" ]]; then
        EXISTING_CMD=$(ps -p "$EXISTING_PID" -o args= 2>/dev/null || echo "")
        if [[ "$EXISTING_CMD" == *"app_flask.py"* ]]; then
            echo "[INFO] Found existing AutoScanAI Flask server (PID: $EXISTING_PID)"
            echo "[INFO] Updating PID file and using existing process..."
            echo "$EXISTING_PID" > "$PIDFILE"
            echo ""
            echo "[OK] Server is running at:"
            echo "     http://127.0.0.1:${FLASK_PORT:-5001}"
            echo "     http://100.127.20.62:${FLASK_PORT:-5001}"
            exit 0
        fi
    fi

    echo "[ERROR] Port ${FLASK_PORT:-5001} is in use by a different process"
    echo "[ERROR] Please stop it first or use a different port"
    exit 1
fi

# Find Python
PYTHON="${PYTHON:-$(which python3 2>/dev/null || which python 2>/dev/null)}"
if [[ -z "$PYTHON" ]] || [[ ! -x "$PYTHON" ]]; then
    echo "[ERROR] Python not found. Please set PYTHON environment variable."
    exit 1
fi

echo "================================================================"
echo "Starting AutoScanAI Flask Server"
echo "================================================================"
echo "Repo:    $REPO_ROOT"
echo "Python:  $PYTHON"
echo "Host:    ${FLASK_HOST:-0.0.0.0}"
echo "Port:    ${FLASK_PORT:-5001}"
echo "Log:     $LOGFILE"
echo "PID:     $PIDFILE"
echo "================================================================"

# Change to repo root
cd "$REPO_ROOT"

# Start server with nohup
nohup "$PYTHON" app_flask.py >> "$LOGFILE" 2>&1 &
SERVER_PID=$!

# Save PID
echo "$SERVER_PID" > "$PIDFILE"

# Wait a bit for startup
echo "[INFO] Waiting for server to start..."
sleep 3

# Verify it's running
if kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[OK] Server started successfully (PID: $SERVER_PID)"
    echo ""

    # Test health endpoint
    echo "[INFO] Testing health endpoint..."
    if curl -sS --max-time 5 "http://127.0.0.1:${FLASK_PORT:-5001}/health" 2>/dev/null; then
        echo ""
        echo ""
        echo "[OK] Health check passed!"
        echo ""
        echo "================================================================"
        echo "Server is running at:"
        echo "  Local:     http://127.0.0.1:${FLASK_PORT:-5001}"
        echo "  Tailscale: http://100.127.20.62:${FLASK_PORT:-5001}"
        echo ""
        echo "Commands:"
        echo "  Status:    $SCRIPT_DIR/status_flask_server.sh"
        echo "  Stop:      $SCRIPT_DIR/stop_flask_server.sh"
        echo "  Logs:      tail -f $LOGFILE"
        echo "================================================================"
    else
        echo "[WARN] Health check failed (server may still be starting)"
        echo "[INFO] Check logs: tail -f $LOGFILE"
    fi
else
    echo "[ERROR] Server failed to start!"
    echo "[ERROR] Last 30 lines of log:"
    tail -30 "$LOGFILE" 2>/dev/null || echo "(no log available)"
    rm -f "$PIDFILE"
    exit 1
fi
