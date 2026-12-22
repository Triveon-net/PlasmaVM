#!/usr/bin/env bash
# Starts GPUVM Panel + Node-Agent (GPU backend by default) in the foreground.
# Press Ctrl+C to stop both services (including any VMs owned by the node agent).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="${GPUVM_RUN_DIR:-/tmp/gpuvm-run}"
mkdir -p "$RUN_DIR"

if ! command -v go >/dev/null 2>&1; then
  for cand in "$HOME/go-sdk/bin" "$HOME/go/bin" /usr/local/go/bin; do
    if [ -x "$cand/go" ]; then
      export PATH="$cand:$PATH"
      break
    fi
  done
fi
if ! command -v go >/dev/null 2>&1; then
  echo "[gpuvm] go not found in PATH" >&2
  exit 1
fi
export GOTOOLCHAIN="${GOTOOLCHAIN:-auto}"

log()  { printf '\033[1;36m[gpuvm]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[gpuvm]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[gpuvm]\033[0m %s\n' "$*" >&2; exit 1; }

read_env() {
  local key="$1" file="$2"
  [ -f "$file" ] || return 0
  sed -n "s/^${key}=//p" "$file" | tail -n 1 | tr -d '\r' | sed "s/^['\"]//;s/['\"]$//"
}

pick_file() {
  local f
  for f in "$@"; do
    [ -n "$f" ] && [ -f "$f" ] && { printf '%s' "$f"; return 0; }
  done
  return 1
}

for name in panel nodeagent; do
  pidfile="$RUN_DIR/$name.pid"
  if [ -f "$pidfile" ]; then
    if kill -0 "$(cat "$pidfile")" 2>/dev/null; then
      die "$name läuft bereits (PID $(cat "$pidfile")). Erst ./scripts/stop.sh ausführen."
    fi
    rm -f "$pidfile"
  fi
done

PANEL_ENV="$ROOT/panel/.env"
if [ ! -f "$PANEL_ENV" ] && [ -f "$ROOT/panel/.env.example" ]; then
  cp "$ROOT/panel/.env.example" "$PANEL_ENV"
  warn "panel/.env aus .env.example erstellt (APP_KEY ggf. mit 'cd panel && go run . artisan key:generate' setzen)"
fi

APP_HOST="${APP_HOST:-$(read_env APP_HOST "$PANEL_ENV")}"
APP_HOST="${APP_HOST:-127.0.0.1}"
APP_PORT="${APP_PORT:-$(read_env APP_PORT "$PANEL_ENV")}"
APP_PORT="${APP_PORT:-3000}"
CLUSTER_TOKEN="${CLUSTER_TOKEN:-$(read_env CLUSTER_TOKEN "$PANEL_ENV")}"
CLUSTER_TOKEN="${CLUSTER_TOKEN:-gpuvm-dev-token}"
export APP_HOST APP_PORT CLUSTER_TOKEN

BACKEND="${GPUVM_BACKEND:-gpu}"
if [ "$BACKEND" = "gpu" ]; then
  HV_BIN="${GPUVM_BIN:-$ROOT/gpu/gpuvm-sys}"
else
  HV_BIN="${GPUVM_BIN:-$ROOT/hv/hv}"
fi

KERNEL="${GPUVM_KERNEL:-}"
if [ -z "$KERNEL" ]; then
  KERNEL="$(pick_file "$ROOT/guest/Image" /tmp/vmlinuz.raw /var/lib/gpuvm/Image || true)"
fi
[ -n "$KERNEL" ] && [ -f "$KERNEL" ] || die "Kein Kernel gefunden. Setze GPUVM_KERNEL=/pfad/zu/Image."

INITRD="${GPUVM_INITRD:-}"
if [ -z "$INITRD" ]; then
  INITRD="$(pick_file "$ROOT/guest/initrd.cpio.gz" /tmp/gv-initrd3.cpio.gz /tmp/gv-initrd.cpio.gz || true)"
fi

IMAGES_DIR="${GPUVM_IMAGES_DIR:-}"
if [ -z "$IMAGES_DIR" ]; then
  if [ -f /tmp/gpuvm-root.ext4 ]; then
    IMAGES_DIR=/tmp
  else
    IMAGES_DIR=/var/lib/gpuvm/images
  fi
fi

BOOTARGS="${GPUVM_BOOTARGS:-console=ttyAMA0,115200 earlycon=pl011,0x09000000 loglevel=7 root=/dev/vda rw rootwait panic=-1}"
NODE_HTTP_ADDR="${NODE_HTTP_ADDR:-127.0.0.1:7444}"
NODE_ID="${NODE_ID:-$(hostname)}"
NODE_NAME="${NODE_NAME:-$NODE_ID}"
COORDINATOR_URL="${COORDINATOR_URL:-http://127.0.0.1:$APP_PORT}"
HEARTBEAT_INTERVAL="${HEARTBEAT_INTERVAL:-1s}"
export GPUVM_BACKEND="$BACKEND" GPUVM_BIN="$HV_BIN" GPUVM_KERNEL="$KERNEL"
export GPUVM_IMAGES_DIR="$IMAGES_DIR" GPUVM_BOOTARGS="$BOOTARGS"
export GPUVM_NET="${GPUVM_NET:-1}" GPUVM_RNG="${GPUVM_RNG:-1}"
if [ -n "$INITRD" ]; then
  export GPUVM_INITRD="$INITRD"
else
  unset GPUVM_INITRD || true
fi
export COORDINATOR_URL NODE_ID NODE_NAME NODE_HTTP_ADDR HEARTBEAT_INTERVAL

PANEL_BIN="$RUN_DIR/panel"
NODEAGENT_BIN="$RUN_DIR/nodeagent"
log "Baue Panel und Node-Agent..."
( cd "$ROOT/panel" && go build -o "$PANEL_BIN" . )
( cd "$ROOT/panel" && go build -o "$NODEAGENT_BIN" ./cmd/nodeagent )

if [ ! -x "$HV_BIN" ]; then
  log "Hypervisor-Binary fehlt ($HV_BIN) — baue $BACKEND-Backend..."
  if [ "$BACKEND" = "gpu" ]; then
    ( cd "$ROOT" && make gpu-sys )
  else
    ( cd "$ROOT" && make hv )
  fi
fi
[ -x "$HV_BIN" ] || die "Hypervisor-Binary nicht ausführbar: $HV_BIN"

PANEL_LOG="$RUN_DIR/panel.log"
NODE_LOG="$RUN_DIR/nodeagent.log"
: > "$PANEL_LOG"
: > "$NODE_LOG"

PIDS=()
cleanup() {
  local code=$?
  trap - EXIT INT TERM
  echo
  log "Stoppe GPUVM..."
  # Stop the node agent first (reverse start order) so it shuts down its VMs
  # cleanly before the panel disappears.
  local i pid
  for ((i=${#PIDS[@]}-1; i>=0; i--)); do
    pid="${PIDS[$i]}"
    kill -TERM "$pid" 2>/dev/null || true
  done
  for _ in $(seq 1 50); do
    local alive=0
    for pid in "${PIDS[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then alive=1; fi
    done
    [ "$alive" -eq 0 ] && break
    sleep 0.1
  done
  for pid in "${PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  rm -f "$RUN_DIR/panel.pid" "$RUN_DIR/nodeagent.pid"
  log "Gestoppt."
  exit "$code"
}
trap cleanup EXIT INT TERM

# Panel logs get a [panel] prefix; node agent logs get [node].
( cd "$ROOT/panel" && exec "$PANEL_BIN" ) \
  > >(sed -u 's/^/[panel] /' | tee -a "$PANEL_LOG") 2>&1 &
PANEL_PID=$!
PIDS+=("$PANEL_PID")
echo "$PANEL_PID" > "$RUN_DIR/panel.pid"

# Wait briefly for the panel to listen before starting the node agent.
if command -v curl >/dev/null 2>&1; then
  for _ in $(seq 1 50); do
    curl -fsS "http://$APP_HOST:$APP_PORT/api/health" >/dev/null 2>&1 && break
    kill -0 "$PANEL_PID" 2>/dev/null || break
    sleep 0.1
  done
fi

( cd "$ROOT" && exec "$NODEAGENT_BIN" ) \
  > >(sed -u 's/^/[node]  /' | tee -a "$NODE_LOG") 2>&1 &
NODE_PID=$!
PIDS+=("$NODE_PID")
echo "$NODE_PID" > "$RUN_DIR/nodeagent.pid"

echo
log "Panel:      http://$APP_HOST:$APP_PORT  (Login: admin / ${PANEL_ADMIN_PASSWORD:-admin})"
log "Node-Agent: $NODE_ID  backend=$BACKEND  ->  $COORDINATOR_URL"
log "Kernel:     $KERNEL"
log "Initrd:     ${INITRD:-–}"
log "Images:     $IMAGES_DIR"
log "Logs:       $RUN_DIR/panel.log , $RUN_DIR/nodeagent.log"
log "Strg+C stoppt Panel, Node-Agent und deren VMs."
echo

set +e
wait -n "${PIDS[@]}"
STATUS=$?
set -e
warn "Ein Dienst wurde beendet (Status $STATUS) — stoppe den anderen..."
exit "$STATUS"
