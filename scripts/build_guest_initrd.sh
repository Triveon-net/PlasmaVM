#!/usr/bin/env bash
# Builds the minimal BusyBox initramfs that mounts the ext4 rootfs and loads
# the virtio modules needed for root disk + network.
#
# Inputs (override via env):
#   ROOTFS_DIR    extracted Ubuntu rootfs (to pick up kernel modules)
#   BUSYBOX_BIN   static AArch64 busybox binary (from busybox-static:arm64)
#   OUT           output gzip cpio file
#
# Example:
#   ROOTFS_DIR=/tmp/rootfs \
#   BUSYBOX_BIN=/tmp/busybox-arm64/bin/busybox \
#   OUT=/tmp/gv-initrd.cpio.gz ./scripts/build_guest_initrd.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ROOTFS_DIR="${ROOTFS_DIR:?set ROOTFS_DIR to an extracted Ubuntu arm64 rootfs}"
BUSYBOX_BIN="${BUSYBOX_BIN:?set BUSYBOX_BIN to a static aarch64 busybox}"
OUT="${OUT:-$ROOT/guest/initrd.cpio.gz}"

MODDIR="$(find "$ROOTFS_DIR/lib/modules" -mindepth 1 -maxdepth 1 -type d | head -n1)"
if [ -z "${MODDIR:-}" ]; then
  echo "error: no kernel modules under $ROOTFS_DIR/lib/modules" >&2
  exit 1
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP"/{bin,dev,proc,sys,newroot,lib/modules}
cp "$BUSYBOX_BIN" "$TMP/bin/busybox"
chmod +x "$TMP/bin/busybox"
# BusyBox applet symlinks (sh, insmod, mount, switch_root, date, chroot, ...).
QEMU="${QEMU:-$ROOT/.tools/root/usr/bin/qemu-aarch64-static}"
if [ -x "$QEMU" ]; then
  "$QEMU" "$TMP/bin/busybox" --list 2>/dev/null | while read -r applet; do
    [ "$applet" = "busybox" ] && continue
    ln -sf busybox "$TMP/bin/$applet"
  done
else
  for applet in sh ash mount umount insmod mknod switch_root chroot date sleep ls cat echo poweroff reboot; do
    ln -sf busybox "$TMP/bin/$applet"
  done
fi

find "$MODDIR" \( \
  -path '*/drivers/block/virtio_blk.ko' -o \
  -path '*/drivers/net/virtio_net.ko' -o \
  -path '*/drivers/net/net_failover.ko' -o \
  -path '*/net/core/failover.ko' -o \
  -path '*/drivers/char/hw_random/virtio-rng.ko' \
  \) -exec cp {} "$TMP/lib/modules/" \;

cp "$ROOT/guest/initrd-init.sh" "$TMP/init"
chmod +x "$TMP/init"

python3 "$ROOT/scripts/mkcpio.py" "$TMP" "$TMP/initrd.cpio"
gzip -c "$TMP/initrd.cpio" > "$OUT"
echo "wrote $OUT"
