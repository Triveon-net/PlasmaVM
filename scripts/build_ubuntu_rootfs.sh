#!/usr/bin/env bash
# Builds the Ubuntu 22.04 arm64 guest ext4 image from the Ubuntu cloud rootfs
# tarball + matching linux-modules deb, applying guest/rootfs-postinstall.sh.
#
# Example:
#   UBUNTU_ROOT_TAR=/tmp/ubuntu-root.tar.xz \
#   LINUX_MODULES_DEB=/tmp/linux-modules.deb \
#   SSH_PUBKEY_FILE=/tmp/gpuvm_sshkey.pub \
#   ROOT_PASSWORD_HASH='$(openssl passwd -6 gpuvm)' \
#   OUT=/tmp/gpuvm-root.ext4 ./scripts/build_ubuntu_rootfs.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

UBUNTU_ROOT_TAR="${UBUNTU_ROOT_TAR:?set UBUNTU_ROOT_TAR to the Ubuntu arm64 cloud rootfs .tar.xz}"
LINUX_MODULES_DEB="${LINUX_MODULES_DEB:?set LINUX_MODULES_DEB to linux-modules-<ver>-generic arm64 .deb}"
OUT="${OUT:-/tmp/gpuvm-root.ext4}"
SIZE="${SIZE:-4G}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/rootfs"
tar -xpf "$UBUNTU_ROOT_TAR" -C "$WORK/rootfs" --same-owner
dpkg-deb -x "$LINUX_MODULES_DEB" "$WORK/rootfs"
KVER="$(ls "$WORK/rootfs/lib/modules" | head -n1)"
depmod -b "$WORK/rootfs" "$KVER"

ROOTFS_DIR="$WORK/rootfs" \
ROOT_PASSWORD_HASH="${ROOT_PASSWORD_HASH:-}" \
SSH_PUBKEY_FILE="${SSH_PUBKEY_FILE:-}" \
  "$ROOT/guest/rootfs-postinstall.sh"

rm -f "$OUT"
truncate -s "$SIZE" "$OUT"
mke2fs -q -t ext4 -L gpuvm-rootfs -d "$WORK/rootfs" -F "$OUT"
echo "wrote $OUT (rootfs modules: $KVER)"
