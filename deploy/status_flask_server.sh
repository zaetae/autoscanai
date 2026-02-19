#!/usr/bin/env bash
#
# status_flask_server.sh - Check AutoScanAI Flask server status
#

set -euo pipefail

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PIDFILE="$REPO_ROOT/deploy/autoscanai-flask.pid"
LOGFILE="$REPO_ROOT/logs/flask_server.log"
FLASK_PORT="${FLASK_PORT:-5001}"
TAILSCALE_IP="100.127.20.62"

echo "================================================================"
echo "AutoScanAI Flask Server Status"
echo "================================================================"

# Check PID file
SERVER_PID=""
PID_STATUS="not found"

if [[ -f "$PIDFILE" ]]; then
    SERVER_PID=$(cat "$PIDFILE" 2>/dev/null || echo "")
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        PID_STATUS="running (PID: $SERVER_PID)"
    else
        PID_STATUS="stale PID file (process not running)"
    fi
fi

# Check port
PORT_STATUS="not listening"
PORT_PID=""
if ss -ltnp 2>/dev/null | grep -q ":$FLASK_PORT"; then
    PORT_PID=$(ss -ltnp 2>/dev/null | grep ":$FLASK_PORT" | grep -oP 'pid=\K\d+' | head -1 || echo "")
    if [[ -n "$PORT_PID" ]]; then
        PORT_STATUS="listening (PID: $PORT_PID)"
    else
        PORT_STATUS="listening"
    fi
fi

# Health checks
LOCALHOST_HEALTH="failed"
TAILSCALE_HEALTH="failed"

HEALTH_RESPONSE=$(curl -sS --max-time 3 "http://127.0.0.1:$FLASK_PORT/health" 2>/dev/null || echo "")
if [[ "$HEALTH_RESPONSE" == *"ok"* ]]; then
    LOCALHOST_HEALTH="ok"
fi

HEALTH_RESPONSE=$(curl -sS --max-time 3 "http://$TAILSCALE_IP:$FLASK_PORT/health" 2>/dev/null || echo "")
if [[ "$HEALTH_RESPONSE" == *"ok"* ]]; then
    TAILSCALE_HEALTH="ok"
fi

# Print status
echo "PID File:        $PIDFILE"
echo "PID Status:      $PID_STATUS"
echo "Port $FLASK_PORT:         $PORT_STATUS"
echo ""
echo "Health Checks:"
echo "  localhost:     $LOCALHOST_HEALTH (http://127.0.0.1:$FLASK_PORT/health)"
echo "  Tailscale:     $TAILSCALE_HEALTH (http://$TAILSCALE_IP:$FLASK_PORT/health)"
echo ""

# Overall status
if [[ "$LOCALHOST_HEALTH" == "ok" ]] && [[ "$TAILSCALE_HEALTH" == "ok" ]]; then
    echo "Status:          RUNNING AND HEALTHY"
    echo ""
    echo "URLs:"
    echo "  Local:         http://127.0.0.1:$FLASK_PORT"
    echo "  Tailscale:     http://$TAILSCALE_IP:$FLASK_PORT"
elif [[ "$PORT_STATUS" == *"listening"* ]]; then
    echo "Status:          RUNNING BUT HEALTH CHECK FAILING"
    echo ""
    echo "[WARN] Server is listening but health check failed"
    echo "[INFO] Check logs: tail -50 $LOGFILE"
else
    echo "Status:          NOT RUNNING"
    echo ""
    echo "[INFO] Start with: $SCRIPT_DIR/run_flask_server.sh"
fi

echo ""
echo "================================================================"

# Show recent log entries if available
if [[ -f "$LOGFILE" ]]; then
    echo ""
    echo "Recent log entries (last 10 lines):"
    echo "----------------------------------------------------------------"
    tail -10 "$LOGFILE" 2>/dev/null || echo "(unable to read log)"
    echo "----------------------------------------------------------------"
fi
