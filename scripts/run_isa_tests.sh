#!/usr/bin/env bash
# Builds the CPU reference + (if nvcc is available) the GPU runner, assembles
# every tests/isa/*.S program, runs it under QEMU user-mode (oracle), the CPU
# reference and the GPU, and compares stdout/exit codes.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TOOLS_ROOT="${GPUVM_TOOLS_ROOT:-$ROOT/.tools/root}"
if [ ! -x "$TOOLS_ROOT/usr/bin/aarch64-linux-gnu-as" ]; then
  echo "error: aarch64 binutils not found under $TOOLS_ROOT" >&2
  echo "run scripts/fetch_tools.sh first or set GPUVM_TOOLS_ROOT" >&2
  exit 1
fi

export LD_LIBRARY_PATH="$TOOLS_ROOT/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AS="$TOOLS_ROOT/usr/bin/aarch64-linux-gnu-as"
LD="$TOOLS_ROOT/usr/bin/aarch64-linux-gnu-ld"
OBJCOPY="$TOOLS_ROOT/usr/bin/aarch64-linux-gnu-objcopy"
QEMU="$TOOLS_ROOT/usr/bin/qemu-aarch64-static"

CXX="${CXX:-g++}"
NVCC="${NVCC:-nvcc}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "== building CPU reference =="
"$CXX" -std=c++17 -O2 -Wall -Wextra -Ishared ref/cpu_main.cpp -o ref/a64ref

HAVE_GPU=0
if command -v "$NVCC" >/dev/null 2>&1; then
  echo "== building GPU runner =="
  if "$NVCC" -O2 -std=c++17 -arch=sm_75 -Ishared gpu/vcpu_runner.cu -o gpu/gpuvm-gpu; then
    HAVE_GPU=1
  else
    echo "warning: nvcc build failed, skipping GPU checks" >&2
  fi
else
  echo "warning: nvcc not found, skipping GPU checks" >&2
fi

pass=0
fail=0

run_case() {
  local name="$1"
  local src="$ROOT/tests/isa/$name.S"
  local obj="$TMP/$name.o"
  local elf="$TMP/$name.elf"
  local raw="$TMP/$name.bin"

  "$AS" -o "$obj" "$src"
  "$LD" -Ttext=0x400000 -e _start -o "$elf" "$obj"
  "$OBJCOPY" -O binary "$elf" "$raw"

  "$QEMU" "$elf" > "$TMP/$name.qemu.out" 2>/dev/null
  local qrc=$?
  ./ref/a64ref --raw "$raw" --base 0x400000 --max-steps 10000000 \
    > "$TMP/$name.cpu.out" 2> "$TMP/$name.cpu.err"
  local crc=$?

  local ok=1
  if [ "$qrc" -ne "$crc" ] || ! cmp -s "$TMP/$name.qemu.out" "$TMP/$name.cpu.out"; then
    echo "FAIL $name (CPU ref vs QEMU)"
    echo "  qemu rc=$qrc cpu rc=$crc"
    cat "$TMP/$name.cpu.err"
    ok=0
  fi

  if [ "$HAVE_GPU" -eq 1 ]; then
    for mode in vram zero-copy; do
      ./gpu/gpuvm-gpu --raw "$raw" --base 0x400000 --max-steps 10000000 --cache "$mode" \
        > "$TMP/$name.gpu.$mode.out" 2> "$TMP/$name.gpu.$mode.err"
      local grc=$?
      if [ "$grc" -ne "$qrc" ] || ! cmp -s "$TMP/$name.qemu.out" "$TMP/$name.gpu.$mode.out"; then
        echo "FAIL $name (GPU $mode vs QEMU)"
        echo "  qemu rc=$qrc gpu rc=$grc"
        tail -3 "$TMP/$name.gpu.$mode.err"
        ok=0
      fi
    done
  fi

  if [ "$ok" -eq 1 ]; then
    echo "PASS $name"
    pass=$((pass + 1))
  else
    fail=$((fail + 1))
  fi
}

echo "== ISA differential tests =="
run_case smoke
run_case alu
run_case mem
run_case branch
run_case exclusives
run_case fp
run_case fpconv
run_case neon
run_case neon2
run_case neon3
run_case misc7
run_case sysreg
if [ "${SKIP_BENCH:-0}" != "1" ]; then
  run_case bench
fi

echo "== CPU reference stats (bench) =="
grep -h "a64ref: steps" "$TMP"/*.cpu.err 2>/dev/null | tail -5 || true
if [ "$HAVE_GPU" -eq 1 ]; then
  echo "== GPU stats (bench) =="
  grep -h "gpuvm-gpu: mode" "$TMP"/bench.gpu.*.err 2>/dev/null || true
fi

echo "== result: $pass passed, $fail failed =="
[ "$fail" -eq 0 ]
