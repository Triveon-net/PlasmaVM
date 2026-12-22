#!/usr/bin/env bash
# Stops a GPUVM stack started in the background (or from another terminal).
set -euo pipefail

RUN_DIR="${GPUVM_RUN_DIR:-/tmp/gpuvm-run}"
pids=()
names=()

for name in nodeagent panel; do
  pidfile="$RUN_DIR/$name.pid"
  [ -f "$pidfile" ] || continue
  pid="$(cat "$pidfile" 2>/dev/null || true)"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    pids+=("$pid")
    names+=("$name")
  else
    echo "[gpuvm] $name lief nicht mehr (verwaiste PID-Datei entfernt)"
  fi
done

if [ "${#pids[@]}" -eq 0 ]; then
  rm -f "$RUN_DIR/nodeagent.pid" "$RUN_DIR/panel.pid"
  echo "[gpuvm] nichts zu stoppen (keine laufenden Dienste in $RUN_DIR)."
  exit 0
fi

# Signal all processes first (nodeagent is first in the list) to avoid a race
# where the foreground start script tears down the other service in between.
for pid in "${pids[@]}"; do
  kill -TERM "$pid" 2>/dev/null || true
done

for _ in $(seq 1 50); do
  alive=0
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then alive=1; fi
  done
  [ "$alive" -eq 0 ] && break
  sleep 0.1
done

for pid in "${pids[@]}"; do
  if kill -0 "$pid" 2>/dev/null; then
    kill -KILL "$pid" 2>/dev/null || true
  fi
done

for i in "${!pids[@]}"; do
  echo "[gpuvm] gestoppt: ${names[$i]} (PID ${pids[$i]})"
done
rm -f "$RUN_DIR/nodeagent.pid" "$RUN_DIR/panel.pid"
