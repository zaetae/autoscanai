#!/usr/bin/env bash
#
# stop_flask_server.sh - Stop AutoScanAI Flask server
# Gracefully stops the server and cleans up PID file
#

set -euo pipefail

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PIDFILE="$REPO_ROOT/deploy/autoscanai-flask.pid"
FLASK_PORT="${FLASK_PORT:-5001}"

echo "================================================================"
echo "Stopping AutoScanAI Flask Server"
echo "================================================================"

# Check PID file first
if [[ -f "$PIDFILE" ]]; then
    PID=$(cat "$PIDFILE" 2>/dev/null || echo "")
    if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
        echo "[INFO] Found server from PID file (PID: $PID)"
        echo "[INFO] Sending SIGTERM..."
        kill "$PID"

        # Wait for graceful shutdown (up to 10 seconds)
        for i in {1..10}; do
            if ! kill -0 "$PID" 2>/dev/null; then
                echo "[OK] Server stopped gracefully"
                rm -f "$PIDFILE"
                exit 0
            fi
            sleep 1
        done

        # Force kill if still running
        echo "[WARN] Server didn't stop gracefully, sending SIGKILL..."
        kill -9 "$PID" 2>/dev/null || true
        rm -f "$PIDFILE"
        echo "[OK] Server force-stopped"
        exit 0
    else
        echo "[INFO] PID file exists but process is not running"
        rm -f "$PIDFILE"
    fi
fi

# Fallback: find by port
echo "[INFO] Checking for processes on port $FLASK_PORT..."
PIDS=$(ss -ltnp 2>/dev/null | grep ":$FLASK_PORT" | grep -oP 'pid=\K\d+' | sort -u || echo "")

if [[ -z "$PIDS" ]]; then
    echo "[INFO] No server running on port $FLASK_PORT"
    rm -f "$PIDFILE"
    exit 0
fi

for PID in $PIDS; do
    CMD=$(ps -p "$PID" -o args= 2>/dev/null || echo "")
    if [[ "$CMD" == *"app_flask.py"* ]]; then
        echo "[INFO] Found AutoScanAI Flask server (PID: $PID)"
        echo "[INFO] Sending SIGTERM..."
        kill "$PID" 2>/dev/null || true

        # Wait for graceful shutdown
        for i in {1..10}; do
            if ! kill -0 "$PID" 2>/dev/null; then
                echo "[OK] Server stopped gracefully"
                rm -f "$PIDFILE"
                exit 0
            fi
            sleep 1
        done

        # Force kill if still running
        echo "[WARN] Server didn't stop gracefully, sending SIGKILL..."
        kill -9 "$PID" 2>/dev/null || true
        echo "[OK] Server force-stopped"
    fi
done

rm -f "$PIDFILE"
echo "[OK] Server stopped"
