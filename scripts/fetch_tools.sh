#!/usr/bin/env bash
# Downloads the AArch64 binutils + qemu-aarch64-static (user mode) into .tools/root
# for assembling test programs and running the QEMU oracle. No root required.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS_ROOT="$ROOT/.tools/root"

if [ -x "$TOOLS_ROOT/usr/bin/aarch64-linux-gnu-as" ] && [ -x "$TOOLS_ROOT/usr/bin/qemu-aarch64-static" ]; then
  echo "tools already present in $TOOLS_ROOT"
  exit 0
fi

mkdir -p "$ROOT/.tools/dl" "$TOOLS_ROOT"
cd "$ROOT/.tools/dl"
apt-get download binutils-aarch64-linux-gnu qemu-user-static
for deb in ./*.deb; do
  dpkg-deb -x "$deb" "$TOOLS_ROOT"
done
echo "tools extracted to $TOOLS_ROOT"
echo "use: GPUVM_TOOLS_ROOT=$TOOLS_ROOT ./scripts/run_isa_tests.sh"
