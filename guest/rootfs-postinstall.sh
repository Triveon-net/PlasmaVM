#!/bin/sh
# Applies GPUVM's guest rootfs configuration to an extracted Ubuntu 22.04
# arm64 cloud rootfs directory (run as root or with fakeroot-style ownership
# already set; all paths are relative to ROOTFS_DIR).
#
# Usage: ROOTFS_DIR=/tmp/rootfs [ROOT_PASSWORD_HASH='$6$...'] \
#          [SSH_PUBKEY_FILE=...] ./guest/rootfs-postinstall.sh
set -eu

ROOTFS_DIR="${ROOTFS_DIR:?set ROOTFS_DIR to the extracted rootfs}"
R="$ROOTFS_DIR"

# No cloud-init: the hypervisor boots the kernel directly with our initramfs.
mkdir -p "$R/etc/cloud"
touch "$R/etc/cloud/cloud-init.disabled"

# DHCP on the virtio-net interface.
mkdir -p "$R/etc/systemd/network"
cat > "$R/etc/systemd/network/20-wired.network" <<'NET'
[Match]
Name=en* eth*
[Network]
DHCP=yes
NET

# Root login (password hash optional, SSH key recommended).
sed -i 's/^#PermitRootLogin prohibit-password/PermitRootLogin yes/' "$R/etc/ssh/sshd_config" || true
mkdir -p "$R/etc/ssh/sshd_config.d"
cat > "$R/etc/ssh/sshd_config.d/10-gpuvm.conf" <<'SSH'
PermitRootLogin yes
PasswordAuthentication yes
SSH
if [ -n "${ROOT_PASSWORD_HASH:-}" ]; then
  ROOT_PASSWORD_HASH="$ROOT_PASSWORD_HASH" python3 - "$R/etc/shadow" <<'PY'
import os, sys
h = os.environ['ROOT_PASSWORD_HASH']
p = sys.argv[1]
out = []
for line in open(p):
    if line.startswith('root:'):
        parts = line.rstrip('\n').split(':')
        parts[1] = h
        line = ':'.join(parts) + '\n'
    out.append(line)
open(p, 'w').writelines(out)
PY
fi
if [ -n "${SSH_PUBKEY_FILE:-}" ]; then
  mkdir -p "$R/root/.ssh"
  cp "$SSH_PUBKEY_FILE" "$R/root/.ssh/authorized_keys"
  chmod 700 "$R/root/.ssh"
  chmod 600 "$R/root/.ssh/authorized_keys"
fi
echo gpuvm > "$R/etc/hostname"
rm -f "$R/etc/resolv.conf"
ln -s ../run/systemd/resolve/stub-resolv.conf "$R/etc/resolv.conf"

# Emulated boots are slow: give units generous timeouts and do not wait on
# the virtual serial device (network/SSH is the primary access path).
mkdir -p "$R/etc/systemd/system.conf.d"
cat > "$R/etc/systemd/system.conf.d/10-gpuvm-timeouts.conf" <<'CONF'
[Manager]
DefaultTimeoutStartSec=600s
DefaultTimeoutStopSec=120s
CONF

# The kernels ship virtio-blk/net/rng, ext4 and devtmpfs built-in; old distro
# modules in the cloud image never match the GPUVM kernel and only make
# modprobe/udev burn minutes on version-magic errors.
rm -rf "$R/lib/modules"

# systemd-networkd waits for udev to initialize net devices. On very slow boots
# coldplug is a multi-minute bottleneck (and can miss virtio-net), so skip the
# generic coldplug and just poke the devices we have via their sysfs uevent
# files (a non-blocking root oneshot) right before networkd starts. The tty
# poke is required for serial-getty@ttyAMA0's dev-ttyAMA0.device dependency.
cat > "$R/etc/systemd/system/gpuvm-net-udev.service" <<'UNIT'
[Unit]
Description=GPUVM net udev init
After=systemd-udevd.service
[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for u in /sys/class/net/*/uevent /sys/class/tty/ttyAMA0/uevent /sys/block/vda/uevent; do [ -w "$u" ] && echo add > "$u"; done'
UNIT
mkdir -p "$R/etc/systemd/system/systemd-networkd.service.d"
cat > "$R/etc/systemd/system/systemd-networkd.service.d/10-gpuvm-udev.conf" <<'CONF'
[Unit]
Wants=gpuvm-net-udev.service
After=gpuvm-net-udev.service
CONF
ln -sf /dev/null "$R/etc/systemd/system/systemd-udev-trigger.service"

# Keep the base Ubuntu userspace lean and deterministic inside the VM.
mkdir -p "$R/etc/systemd/system"
for unit in \
  apparmor.service \
  snapd.service snapd.seeded.service snapd.apparmor.service snapd.socket \
  snapd.autoimport.service snapd.core-fixup.service \
  snapd.recovery-chooser-trigger.service \
  lxd-agent.service open-vm-tools.service pollinate.service \
  update-notifier-download.service update-notifier-download.timer \
  esm-cache.service apt-daily.service apt-daily.timer \
  apt-daily-upgrade.service apt-daily-upgrade.timer unattended-upgrades.service \
  multipath-tools.service multipathd.service multipathd.socket \
  lvm2-monitor.service dm-event.socket; do
  ln -sf /dev/null "$R/etc/systemd/system/$unit"
done
# Snap squashfs mounts and snapd leftovers are dead weight without snapd and
# make local-fs.target wait for devices that do not exist.
rm -f "$R"/etc/systemd/system/snap*.mount "$R"/etc/systemd/system/snap*.service \
  "$R"/etc/systemd/system/snap*.socket "$R"/etc/systemd/system/*.wants/snap*.mount \
  "$R"/etc/systemd/system/*.wants/snap*.service "$R"/etc/systemd/system/*.wants/snap*.socket
rm -rf "$R/etc/systemd/system/snapd.mounts.target.wants"
ln -sf /dev/null "$R/etc/systemd/system/snapd.mounts.target"

# Interactive serial console on the PL011 UART (ttyAMA0). This is the guest
# console exposed by the web panel (WebSocket terminal).
rm -f "$R/etc/systemd/system/serial-getty@ttyAMA0.service"
mkdir -p "$R/etc/systemd/system/getty.target.wants"
ln -sf /lib/systemd/system/serial-getty@.service \
  "$R/etc/systemd/system/getty.target.wants/serial-getty@ttyAMA0.service"

echo "rootfs postinstall applied to $R"
