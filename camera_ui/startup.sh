#!/bin/bash
# Rover Camera UI — Viser backend + React frontend.
#
# Adapted from Vista4D's cam_ui. Loads source frames from TAR and geometry from NPZ,
# then exports target cameras (cam_c2w + intrinsics) for inference's --target-camera.
#
# Usage:
#   bash camera_ui/startup.sh
#   # then forward ports 9997/9998/9999 over SSH and open the React app in a browser.
# Optional: USE_PI3=1 bash camera_ui/startup.sh   (npz uses Pi3 camera_poses)

set -e

echo "======================================"
echo "Rover Camera UI startup"
echo "======================================"

# Clear CDPATH: when it is set, `cd <relative>` echoes the resolved dir to stdout,
# which would get captured into the command substitution below and corrupt SCRIPT_DIR
# (turning the path into two lines -> "main.py not found"). Belt-and-suspenders: also
# silence cd's output.
CDPATH=
SCRIPT_DIR="$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" > /dev/null 2>&1 && pwd )"
SERVER_DIR="$SCRIPT_DIR/server"

# Ports (override via env)
VISER_PORT=${VISER_PORT:-9997}
FASTAPI_PORT=${FASTAPI_PORT:-9998}
REACT_PORT=${REACT_PORT:-9999}
REACT_DIST_DIR=${CAMERA_UI_REACT_DIST_DIR:-dist}

if ! command -v npm >/dev/null 2>&1; then
    for NODE_DIR in /opt/conda/bin "$(dirname "${CONDA_EXE:-/nonexistent}")"; do
        if [ -x "$NODE_DIR/npm" ]; then
            export PATH="$NODE_DIR:$PATH"
            break
        fi
    done
fi

echo "Python: $(command -v python)"
echo "Node:   $(command -v node || true)"
echo "npm:    $(command -v npm || true)"

USE_PI3_FLAG=""
if [ "${USE_PI3:-0}" = "1" ]; then
    USE_PI3_FLAG="--use-pi3"
fi

cleanup() {
    local exit_code=$?
    trap - EXIT
    echo ""
    echo "Shutting down servers..."
    [ -n "$PYTHON_PID" ] && kill "$PYTHON_PID" 2>/dev/null || true
    [ -n "$REACT_PID" ] && kill "$REACT_PID" 2>/dev/null || true
    echo "[OK] Cleanup complete"
    exit "$exit_code"
}
trap 'exit 130' SIGINT
trap 'exit 143' SIGTERM
trap cleanup EXIT

# ---- Python / Viser server ---------------------------------------------------
# Run from server/ so sys.path[0] resolves the sibling modules (loader).
echo ""
echo "Starting Python/Viser server (server/main.py)..."
if [ ! -f "$SERVER_DIR/main.py" ]; then
    echo "[ERROR] $SERVER_DIR/main.py not found"
    exit 1
fi
cd "$SERVER_DIR"
PYTHONPATH="$SERVER_DIR" PYTHONUNBUFFERED=1 python -u main.py \
    --viser-port "$VISER_PORT" --fastapi-port "$FASTAPI_PORT" $USE_PI3_FLAG &
PYTHON_PID=$!
echo "[OK] Python server starting (PID: $PYTHON_PID)"
echo "   Viser UI:   http://localhost:$VISER_PORT"
echo "   FastAPI:    http://localhost:$FASTAPI_PORT"

echo ""
echo "Waiting for Python server to start..."
MAX_WAIT=${CAMERA_UI_STARTUP_TIMEOUT:-180}
WAITED=0
until curl -s "http://127.0.0.1:$FASTAPI_PORT/api/health" > /dev/null 2>&1; do
    if ! kill -0 "$PYTHON_PID" 2>/dev/null; then
        echo "[ERROR] Python server exited during startup"
        exit 1
    fi
    if [ "$WAITED" -ge "$MAX_WAIT" ]; then
        echo "[ERROR] Python server did not start after ${MAX_WAIT}s"
        exit 1
    fi
    sleep 1
    WAITED=$((WAITED + 1))
done
echo "[OK] Python server is ready (after ${WAITED}s)"

# ---- React frontend ----------------------------------------------------------
echo ""
echo "Starting React server (react_app)..."
cd "$SCRIPT_DIR/react_app"
if [ ! -f "package.json" ]; then
    echo "[ERROR] package.json not found in $SCRIPT_DIR/react_app/"
    exit 1
fi

if [ "${CAMERA_UI_SERVE_PREBUILT:-0}" != "1" ] && command -v npm >/dev/null 2>&1; then
    if [ ! -d "node_modules" ]; then
        echo "[WARN] node_modules not found. Running npm ci..."
        npm ci
    fi

    echo "Building React app..."
    VISER_PORT=$VISER_PORT FASTAPI_PORT=$FASTAPI_PORT REACT_PORT=$REACT_PORT npm run build -- --outDir "$REACT_DIST_DIR"
    echo "[OK] Build complete"
    VISER_PORT=$VISER_PORT FASTAPI_PORT=$FASTAPI_PORT REACT_PORT=$REACT_PORT node node_modules/vite/bin/vite.js preview --outDir "$REACT_DIST_DIR" &
    REACT_PID=$!
else
    if [ ! -f "$REACT_DIST_DIR/index.html" ]; then
        echo "[ERROR] npm is not available and $SCRIPT_DIR/react_app/dist/index.html does not exist"
        echo "        Add npm to PATH or build react_app/dist once on a node with npm."
        exit 1
    fi
    echo "Serving prebuilt frontend with python http.server"
    cd "$REACT_DIST_DIR"
    python -m http.server "$REACT_PORT" --bind 0.0.0.0 &
    REACT_PID=$!
fi

echo ""
echo "======================================"
echo "All servers running!"
echo "   Viser UI:   http://localhost:$VISER_PORT"
echo "   FastAPI:    http://localhost:$FASTAPI_PORT"
echo "   React App:  http://localhost:$REACT_PORT"
echo "======================================"
echo "In 'Load scene', paste a matching .tar/.npz path or a folder with one of each."
echo "Design keyframes, then Export cameras -> ${CAMERA_UI_EXPORT_DIR:-$SCRIPT_DIR/exported_cameras}"
echo "Press Ctrl+C to stop."

# A dead backend/frontend must fail the job, not leave a seemingly running UI.
wait -n "$PYTHON_PID" "$REACT_PID"
echo "[ERROR] A Camera UI server stopped unexpectedly"
exit 1
