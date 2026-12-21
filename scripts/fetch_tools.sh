#!/usr/bin/env bash
# Downloads AArch64 binutils + qemu-aarch64-static (user-mode oracle) and
# libslirp-dev (static user-mode networking backend) into .tools/root.
# No root required.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS_ROOT="$ROOT/.tools/root"

have_tools=0
if [ -x "$TOOLS_ROOT/usr/bin/aarch64-linux-gnu-as" ] && [ -x "$TOOLS_ROOT/usr/bin/qemu-aarch64-static" ]; then
  have_tools=1
fi
have_slirp=0
if [ -f "$TOOLS_ROOT/usr/include/slirp/libslirp.h" ] && [ -f "$TOOLS_ROOT/usr/lib/x86_64-linux-gnu/libslirp.a" ]; then
  have_slirp=1
fi

if [ "$have_tools" -eq 1 ] && [ "$have_slirp" -eq 1 ]; then
  echo "tools already present in $TOOLS_ROOT"
  exit 0
fi

mkdir -p "$ROOT/.tools/dl" "$TOOLS_ROOT"
cd "$ROOT/.tools/dl"
pkgs=()
[ "$have_tools" -eq 0 ] && pkgs+=(binutils-aarch64-linux-gnu qemu-user-static)
[ "$have_slirp" -eq 0 ] && pkgs+=(libslirp-dev)
apt-get download "${pkgs[@]}"
for deb in ./*.deb; do
  dpkg-deb -x "$deb" "$TOOLS_ROOT"
done
# libslirp.a needs GLib; fetch the runtime (headers are not needed).
if [ ! -e /lib/x86_64-linux-gnu/libglib-2.0.so.0 ] && [ ! -e /usr/lib/x86_64-linux-gnu/libglib-2.0.so.0 ] && \
   [ ! -e "$TOOLS_ROOT/usr/lib/x86_64-linux-gnu/libglib-2.0.so.0" ]; then
  apt-get download libglib2.0-0
  for deb in ./*glib*.deb; do dpkg-deb -x "$deb" "$TOOLS_ROOT"; done
fi
echo "tools extracted to $TOOLS_ROOT"
echo "use: GPUVM_TOOLS_ROOT=$TOOLS_ROOT ./scripts/run_isa_tests.sh"
echo "and: make hv        # system-mode CPU runner (with --net if libslirp-dev was fetched)"
