#!/usr/bin/env bash
# API smoke test for a running GPUVM panel.
# Usage: BASE_URL=http://127.0.0.1:3000 ./scripts/smoke.sh
# Works in real mode; VM lifecycle checks run only when PANEL_DEMO_MODE is active.
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:3000}"
ADMIN_USER="${ADMIN_USER:-admin}"
ADMIN_PASSWORD="${ADMIN_PASSWORD:-admin}"
CLUSTER_TOKEN="${CLUSTER_TOKEN:-gpuvm-dev-token}"

COOKIE_JAR="$(mktemp)"
BODY_FILE="$(mktemp)"
cleanup() { rm -f "$COOKIE_JAR" "$BODY_FILE"; }
trap cleanup EXIT

pass=0
fail=0

check() {
  local name="$1" expected="$2" got
  shift 2
  got="$(curl -s -o "$BODY_FILE" -w '%{http_code}' "$@")"
  if [ "$got" = "$expected" ]; then
    echo "ok   $name ($got)"
    pass=$((pass + 1))
  else
    echo "FAIL $name: got HTTP $got, expected $expected"
    echo "     body: $(head -c 300 "$BODY_FILE")"
    fail=$((fail + 1))
  fi
}

json_get() {
  # json_get <python expression on 'd'>
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))" "$BODY_FILE" "$1"
}

echo "== GPUVM smoke test against $BASE_URL =="

check "health" 200 "$BASE_URL/api/health"
check "state requires auth" 401 "$BASE_URL/api/state"
check "login" 200 -c "$COOKIE_JAR" -X POST "$BASE_URL/api/login" \
  -H 'Content-Type: application/json' \
  -d "{\"username\":\"$ADMIN_USER\",\"password\":\"$ADMIN_PASSWORD\"}"
check "me" 200 -b "$COOKIE_JAR" "$BASE_URL/api/me"
check "state" 200 -b "$COOKIE_JAR" "$BASE_URL/api/state"

DEMO_MODE="$(json_get 'str(d["data"]["cluster"]["demo_mode"]).lower()')"
echo "     demo_mode=$DEMO_MODE"

NODE_ID="smoke-node-$$"
REGISTER_PAYLOAD="{\"id\":\"$NODE_ID\",\"name\":\"$NODE_ID\",\"address\":\"127.0.0.1\",\"version\":\"smoke\",\"mem_total_mb\":8192,\"gpus\":[{\"index\":0,\"name\":\"NVIDIA GeForce RTX 2060\",\"pci_bus\":\"0000:01:00.0\",\"compute_capability\":\"7.5\",\"sm_count\":30,\"cores\":1920,\"vram_total_mb\":6144}]}"

check "register node without token" 401 -X POST "$BASE_URL/api/nodes/register" \
  -H 'Content-Type: application/json' -d "$REGISTER_PAYLOAD"
check "register node" 200 -X POST "$BASE_URL/api/nodes/register" \
  -H 'Content-Type: application/json' -H "X-Cluster-Token: $CLUSTER_TOKEN" -d "$REGISTER_PAYLOAD"
check "heartbeat node" 200 -X POST "$BASE_URL/api/nodes/$NODE_ID/heartbeat" \
  -H 'Content-Type: application/json' -H "X-Cluster-Token: $CLUSTER_TOKEN" \
  -d '{"cpu_percent":12.5,"mem_used_mb":2048,"gpus":[{"index":0,"utilization_percent":17,"temp_c":41,"power_w":30}]}'
check "node detail" 200 -b "$COOKIE_JAR" "$BASE_URL/api/nodes/$NODE_ID"
check "delete node" 200 -b "$COOKIE_JAR" -X DELETE "$BASE_URL/api/nodes/$NODE_ID"

if [ "$DEMO_MODE" = "true" ]; then
  check "reject vcpus above GPU cores" 422 -b "$COOKIE_JAR" -X POST "$BASE_URL/api/vms" \
    -H 'Content-Type: application/json' \
    -d '{"name":"too-big","node_id":"node-1","gpu_id":"node-1-gpu0","vcpus":20000,"memory_mb":1024,"vram_mb":512,"disk_gb":10}'
  check "reject GPU from other node" 409 -b "$COOKIE_JAR" -X POST "$BASE_URL/api/vms" \
    -H 'Content-Type: application/json' \
    -d '{"name":"cross-gpu","node_id":"node-1","gpu_id":"node-2-gpu0","vcpus":2,"memory_mb":1024,"vram_mb":512,"disk_gb":10}'
  check "create VM" 201 -b "$COOKIE_JAR" -X POST "$BASE_URL/api/vms" \
    -H 'Content-Type: application/json' \
    -d '{"name":"smoke-vm","node_id":"node-1","gpu_id":"node-1-gpu0","vcpus":4,"memory_mb":1024,"vram_mb":512,"disk_gb":10,"image":"ubuntu-24.04-arm64.ext4"}'
  VM_ID="$(json_get 'd["data"]["id"]')"
  echo "     created $VM_ID"
  check "start VM" 200 -b "$COOKIE_JAR" -X POST "$BASE_URL/api/vms/$VM_ID/action" \
    -H 'Content-Type: application/json' -d '{"action":"start"}'
  check "reject placement change while running" 409 -b "$COOKIE_JAR" -X PUT "$BASE_URL/api/vms/$VM_ID" \
    -H 'Content-Type: application/json' \
    -d '{"name":"smoke-vm","node_id":"node-1","gpu_id":"node-1-gpu0","vcpus":8,"memory_mb":1024,"vram_mb":512,"disk_gb":10}'
  check "stop VM" 200 -b "$COOKIE_JAR" -X POST "$BASE_URL/api/vms/$VM_ID/action" \
    -H 'Content-Type: application/json' -d '{"action":"stop"}'
  check "delete VM" 200 -b "$COOKIE_JAR" -X DELETE "$BASE_URL/api/vms/$VM_ID"
  check "simulate 2-GPU node" 201 -b "$COOKIE_JAR" -X POST "$BASE_URL/api/nodes/simulate" \
    -H 'Content-Type: application/json' -d '{"name":"smoke-sim-node","gpu_model":"rtx3060","gpu_count":2}'
  SIM_ID="$(json_get 'd["data"]["id"]')"
  check "delete simulated node" 200 -b "$COOKIE_JAR" -X DELETE "$BASE_URL/api/nodes/$SIM_ID"
else
  echo "skip VM lifecycle checks (real mode: no hypervisor runtime connected)"
fi

echo "== smoke result: $pass passed, $fail failed =="
[ "$fail" -eq 0 ]
