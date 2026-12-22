#!/bin/sh
# GPUVM guest initramfs init script (runs as PID 1 inside the guest before
# switch_root). BusyBox shell syntax only.
export PATH=/bin:/sbin
echo "GPUVM initramfs start"
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev 2>/dev/null
[ -c /dev/console ] || mknod /dev/console c 5 1
exec >/dev/console 2>&1 </dev/console

# Wall clock: the hypervisor appends gpuvm.wallclock=<unix epoch> to bootargs.
for arg in $(cat /proc/cmdline); do
  case "$arg" in
    gpuvm.wallclock=*) date -s "@${arg#gpuvm.wallclock=}" >/dev/null 2>&1 ;;
  esac
done

echo "GPUVM initramfs: loading virtio_blk"
insmod /lib/modules/virtio_blk.ko
i=0
while [ ! -b /dev/vda ] && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done
ls -l /dev/vda

mkdir -p /newroot
mount -t ext4 -o rw /dev/vda /newroot
if [ $? -ne 0 ]; then echo "MOUNT FAILED"; poweroff -f; sleep 5; fi

# virtio-net needs failover + net_failover; loading it here means eth0 exists
# before udev/networkd start, so DHCP works even on very slow emulated boots.
insmod /lib/modules/failover.ko 2>/dev/null || true
insmod /lib/modules/net_failover.ko 2>/dev/null || true
insmod /lib/modules/virtio_net.ko && echo "GPUVM initramfs: virtio_net loaded"
insmod /lib/modules/virtio-rng.ko 2>/dev/null || true

# Keep systemd-resolved's expected /etc/resolv.conf layout.
ln -sf ../run/systemd/resolve/stub-resolv.conf /newroot/etc/resolv.conf

mount --move /proc /newroot/proc
mount --move /sys /newroot/sys
mount --move /dev /newroot/dev

# The cloud rootfs ships without SSH host keys (cloud-init normally makes
# them). Generate a fast ed25519 key on first boot so sshd can start.
if [ ! -f /newroot/etc/ssh/ssh_host_ed25519_key ]; then
  chroot /newroot /usr/bin/ssh-keygen -t ed25519 -N '' -f /etc/ssh/ssh_host_ed25519_key >/dev/null 2>&1 &&
    echo "GPUVM initramfs: ssh ed25519 host key generated"
fi

echo "GPUVM initramfs: switch_root"
exec switch_root /newroot /sbin/init
