#!/bin/sh
# Build the GPUVM guest kernel (aarch64) from the pinned config.
#
# Usage: scripts/build_kernel.sh [workdir]
# Env:
#   KVER         kernel version to download/use (default 5.15.225)
#   CROSS_COMPILE cross prefix (default aarch64-linux-gnu-)
#   KERNEL_SRC   path to an already-extracted kernel tree (skips download)
#
# Output: guest/Image
set -e

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
KVER=${KVER:-5.15.225}
WORK=${1:-/tmp/gv-kernel}
SRC=${KERNEL_SRC:-$WORK/linux-$KVER}
CROSS_COMPILE=${CROSS_COMPILE:-aarch64-linux-gnu-}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 4)}

if [ ! -d "$SRC" ]; then
  mkdir -p "$WORK"
  TAR=$WORK/linux-$KVER.tar.xz
  URL=https://cdn.kernel.org/pub/linux/kernel/v5.x/linux-$KVER.tar.xz
  [ -f "$TAR" ] || curl -fL "$URL" -o "$TAR"
  tar -C "$WORK" -xJf "$TAR"
fi

cp "$ROOT/guest/kernel.config" "$SRC/.config"
make -C "$SRC" ARCH=arm64 CROSS_COMPILE="$CROSS_COMPILE" olddefconfig >/dev/null
make -C "$SRC" ARCH=arm64 CROSS_COMPILE="$CROSS_COMPILE" -j"$JOBS" Image
cp "$SRC/arch/arm64/boot/Image" "$ROOT/guest/Image"
echo "built $ROOT/guest/Image"
