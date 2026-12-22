# Findings — Phase 0 / Phase 1 (AArch64 interpreter on GPU)

Measured on the development host: AMD A8-6600K, 31 GB RAM, NVIDIA GeForce RTX 2060
(6 GB, Turing SM 7.5, PCIe), CUDA 11.5, QEMU user-mode 6.2 as oracle.

## Implemented (this milestone)

- Shared AArch64 interpreter core (`shared/a64_isa.hpp`) compiled identically for
  the CPU reference (`ref/cpu_main.cpp`) and the CUDA kernel (`gpu/vcpu_runner.cu`).
- Instruction subset: integer ALU, flags, shifts/bitfields/EXTR, ADR/ADRP, MOV wide,
  multiply/divide, CLZ/CLS/RBIT/REV*/REV, CSEL/CSINC/CSINV/CSNEG, CCMP/CCMN, ADC/SBC,
  branches (B/BL/B.cond/CBZ/CBNZ/TBZ/TBNZ/BR/BLR/RET), all common load/store
  addressing modes (unsigned offset, unscaled/pre/post-index, register offset,
  literal, LDP/STP, sign/zero extension), SVC/BRK/HLT traps, hints/barriers.
- CPU reference emulates Linux write(2)/exit(2) syscalls, so the same assembly test
  programs run unmodified under QEMU user-mode as differential oracle.
- CUDA runner executes guest code in a kernel on the RTX 2060:
  - `--cache=vram`: guest RAM mirrored in VRAM, flushed back to canonical host RAM
    on syscall/trap boundaries.
  - `--cache=zero-copy`: guest RAM accessed directly through mapped pinned host RAM.
- Differential tests (`tests/isa/*.S`): smoke, ALU, memory, branches, exclusives, FP,
  FP conversion/rounding, NEON basics, benchmark. All nine match QEMU stdout byte-for-byte
  on CPU reference and on GPU in both cache modes.
- Phase 2 additions (partial): exclusive monitors/atomics (LDXR/STXR/LDAXR/STLXR for
  byte/half/word/double, CLREX, LDAR/STLR) and a scalar FP subset (LDR/STR S/D incl.
  offsets/writeback, FMOV GPR<->FP, FADD/FSUB/FMUL/FDIV, FMADD/FMSUB/FNMADD/FNMSUB,
  FNEG/FABS/FSQRT, FCMP/FCSEL, FCVT S<->D, FMAX/FMIN/FMAXNM/FMINNM, FP literals,
  FP<->integer conversions SCVTF/UCVTF/FCVTZS/ZU/AS/AU/NS, FRINTN/P/M/Z/A/X/I).

## Performance (bench.S: 5,000,015 guest instructions, register-heavy loop)

| Backend | Time | Guest-MIPS | Notes |
|---|---:|---:|---|
| CPU reference interpreter (g++ -O2, 1 thread) | ~151–164 ms | ~30–33 MIPS | startup not counted in kernel time |
| QEMU user-mode 6.2 (TCG, 1 thread) | ~8 ms | ~627 MIPS | includes process startup; very fast |
| GPU RTX 2060 — VRAM mirror | ~3.39 s | ~1.48 MIPS | 1 CUDA thread = 1 vCPU, state in shared memory, I-line cache |
| GPU RTX 2060 — zero-copy mapped host RAM | ~3.39 s | ~1.48 MIPS | same; instruction lines cached in shared memory |

Tiny programs show ~6 ms wall-clock overhead per kernel launch roundtrip (includes
CUDA setup/teardown); the syscall loop relaunches the kernel per trapped SVC.

## Interpretation

- The 1-vCPU = 1-CUDA-thread interpreter delivers roughly **1.5 guest MIPS** on the
  RTX 2060 (register-heavy loop) and **~0.9–1.2 MIPS** in Linux system-mode boot —
  consistent with the plan's 1–5 MIPS estimate. (An earlier ~2.0 MIPS user-mode number
  was measured before the state grew; the 1.5 MIPS figure is with the full system-mode
  state layout and optimizations below.)
- **Performance work (decode + caches):** the original broken dispatch reorder was
  detected (loose masks matched `SUBS`/`SBCS` as load/store-pair/single and hints/SYS as
  MRS/MSR; it also made a 3.5 MIPS "benchmark" by trapping to the exception vector in a
  tiny loop — `exc=4,999,983`; never trust that number). The decode was rebuilt safely:
  tightened masks (`0x3E000000` for pair/single, `0xFFD00000` for MRS/MSR bit 20),
  top-level switch on `inst[28:25]` (hierarchical dispatch, 1–3 checks instead of ~15),
  SIMD/FP group outlined into a `noinline` device function, aligned load/store fast paths,
  TLB fast path, dedicated VA→PA fetch page cache, and a direct-mapped 64×128-byte
  instruction line cache in shared memory with O(1) invalidation on writes to a cached
  line. I-cache tags are cleared at every slice boundary because host-side device DMA may
  have modified guest RAM between slices; SIMD/FP helpers are compiled out-of-line to keep
  the hot GPR decode compact. All 12 ISA differential suites (plus bench = 13) pass on
  CPU, GPU VRAM and GPU zero-copy after every step.
  QEMU TCG on the host CPU is ~300x faster for this serial single-core workload.
- The SIMT hardware is essentially unused (one active lane of a 32-lane warp).
  The earlier analysis in `PLAN.md` §2 holds: single-core serial emulation is a poor
  fit for a GPU; meaningful GPU advantages would require SIMT batching (e.g. many
  vCPUs/VMs per warp) or JIT/decoded-block translation.
- Zero-copy vs VRAM mirror on this benchmark: both are dominated by interpreter work
  (instruction fetch from mapped host memory did not degrade throughput measurably on
  Turing in this test). A memory-heavy workload is needed to quantify PCIe effects;
  page-granular VRAM caching remains the planned design for real workloads.

## System mode (Phases 2–5): full Ubuntu boot

After the user-mode ISA tests, the same `shared/a64_isa.hpp` interpreter was extended
with system features and wrapped in a shared `HvVm` platform (`hv/hv_platform.*`),
`hv/machine.hpp` (GICv2, arch timer, PL011, PSCI, virtio-mmio blk/rng/net),
`hv/dtb.hpp` (generated DTB) and `hv/net_slirp.hpp` (libslirp user-mode networking).
Two host runners use it:

- `hv/hv`: CPU reference runner with full system mode, serial console, slirp
  networking, hostfwd ports, virtio-rng and an interactive PL011 RX path (stdin).
- `gpuvm-sys` (`gpu/gpuvm_sys.cu`): CUDA system-mode runner where the AArch64 vCPU
  runs inside a CUDA kernel on the GPU; guest RAM is host RAM mapped zero-copy
  (pinned mapped memory), and MMIO/WFI/PSCI/timer/slirp traps are serviced by the
  host between GPU instruction slices (`--gpu-slice`).

### Verified guest path (CPU reference runner)

- Ubuntu 22.04.5 arm64 cloud rootfs on virtio-blk (ext4), Linux 5.15.0-208 kernel.
- systemd boots to `multi-user.target`; `systemd-resolved`, `systemd-networkd`,
  `systemd-timesyncd`, `sshd`, D-Bus and logind start successfully.
- virtio-net via libslirp: DHCP lease `10.0.2.15/24`, gateway `10.0.2.2`,
  DNS `10.0.2.3`; DNS resolution, TCP, HTTP and SSH host forwarding work.
- Wall clock is injected by the hypervisor through `gpuvm.wallclock=<epoch>` in
  bootargs and applied by the initramfs (no RTC device needed); `date` in the guest
  matches host UTC.
- Power management goes through PSCI SYSTEM_OFF/SYSTEM_RESET. Verified: a guest
  `reboot` (systemd shutdown -> PSCI SYSTEM_RESET) makes the runner re-exec itself;
  the VM boots back to multi-user, gets DHCP/DNS and accepts SSH again. Post-reboot
  checks (`systemctl is-system-running`, `systemctl --failed`, DNS) passed.

### Bugs found by booting a real distro (all fixed and regression-tested)

- Scalars/NEON: 3-same pairwise ops clobbering inputs when `rd == rn` (glibc
  `strlen`), GIC distributor config register array overflow (killed PL011 output),
  scalar FMOV immediates, `FCCMP/FCCMPE`, narrowing `XTN/SQXTN/UQXTN/SQXTUN`,
  scalar DUP element, `FMOV v.d[1], x`, scalar `FABD/FMULX/FRECPS/FRSQRTS`,
  scalar shift-by-immediate (`USHR/SSHR/SHL/SLI/SRI`), scalar copy/shift aliases,
  narrowing shifts (`SHRN/RSHRN/SQSHRN/UQSHRN/SQSHRUN`) and widening/three-different
  ops (`SADDW/SADDL/SMULL/ADDHN` etc., hit when apt/gpgv runs).
- Host robustness: libslirp's `send()` raised SIGPIPE when an SSH/forwarded client
  disconnected, killing the hypervisor; SIGPIPE is now ignored in `HvVm::init`.
  Guest PSCI SYSTEM_RESET re-executes the runner (real reboot) instead of exiting.
- systemd timing: udev coldplug is a multi-minute bottleneck under emulation and
  delayed `networkd`/SSH; the guest rootfs skips coldplug and pokes net uevents,
  raises start/device timeouts, masks snapd/apparmor/esm/apt-daily/update-notifier
  and generates an ed25519 SSH host key on first boot.
- virtio-net: the RX ring was being walked on guest notify (consuming buffers
  before `net_receive`), host poll events used slirp bit values directly instead of
  translating to `POLLIN/POLLOUT`, and the 12-byte mergeable RX header lacked
  `num_buffers=1`.
- DT/PL011: serial worked only at the right alias/probe order; device node and
  interactive RX/IRQ path were fixed. GIC IRQ 33 (SPI 1) is used for PL011.
- initramfs: virtio-net needs `failover.ko` + `net_failover.ko` before
  `virtio_net.ko`; SSH host keys must be generated because the cloud rootfs relies
  on cloud-init for them.

### Performance in system mode

- CPU reference runner: **~11–14 guest MIPS** while booting Ubuntu (interpreter
  dominates; PSCI/MMIO/timer/slirp exits are serviced on the host).
- Measured Ubuntu boot (512 MB RAM, loglevel=4): systemd reports
  `Startup finished in 36.182s (kernel) + 6min 57.774s (userspace) = 7min 33.957s`
  (~8–11 minutes depending on background load), ~7–8 billion guest instructions.
  `systemctl is-system-running` = `running`; `systemctl --failed` empty.
  Verified from inside the guest: `date`/wallclock, DHCP `10.0.2.15/24`, default route
  via `10.0.2.2`, DNS via `127.0.0.53`/slirp, `getent hosts example.com`, HTTP to
  host `10.0.2.2:8080` and to the internet, `python3`, SSH login via hostfwd 2222.
  `gcc` is not preinstalled in the cloud rootfs; `apt-get update` downloads the
  Ubuntu ports lists over slirp, but GPG/lz4 verification of tens of MB is very
  slow under emulation (tens of minutes), so it is a bandwidth/emulation limit,
  not a missing network feature.
- GPU system runner (`gpuvm-sys`) measures **~0.5–1.2 guest MIPS** depending on the
  boot phase (`5,000,000` steps ~4.5–5.5 s; a later 60M-step phase steady ~1.15 MIPS,
  slice `32768`), up from ~0.6–0.8 MIPS before the decode/cache optimizations
  (~1.5–2×). An opt-in `-DGPUVM_PROFILE` build reports a Clock64 cycle breakdown:
  `compute` (decode + handler bodies) ~50–80 %, `mem` (the memory-access path incl.
  function-call/MMU/TLB logic) ~25–40 %, `fetch` ~13–19 %, `translate` <1 %. The
  `mem` figure is not PCIe bandwidth: it stays ~34–40 % even when the whole guest RAM
  is mirrored in VRAM, and a full VRAM mirror only moves total MIPS by ~4 % (noise).
  The bottleneck is **single-warp latency** — one active interpreter thread exposes
  the full GPU branch/shared-memory pipeline latency with no other warps to hide it,
  costing ~1.2–2k cycles per guest instruction. `nvidia-smi` ~100 % utilization is
  kernel-active time, not core occupancy. Meaningful further speedup needs architectural
  work (persistent kernel + decoded-block/JIT translation or SIMT batching across many
  vCPUs/VMs), not small tweaks.

- **VRAM page cache (implemented, default on):** guest RAM stays canonical in host RAM;
  the GPU executes against a VRAM mirror and only dirty pages are batched (contiguous
  runs) back to host RAM / refreshed into VRAM at every slice boundary. Guest stores
  mark pages via a device-side `dirty_map`; host device-model writes mark a host-side
  dirty map. Measured effect is neutral (~0.62–0.65 MIPS either way) — it is a correct,
  future-proof cache layer, but profiling confirms it is not the current bottleneck.
  Disable with `GPUVM_VRAM_CACHE=0`.

## Not yet implemented / limitations

- Not every AArch64 instruction is covered (no SVE/ARMv9, no AArch32, partial
  FP16, some scalar integer 3-same/vector FP edge cases). Unimplemented opcodes
  raise a guest UNDEF instead of silently misbehaving; `hv/hv` prints the first
  UNDEFs and keeps the guest alive.
- The GPU runner uses host-side servicing between instruction slices; a persistent
  CUDA kernel with a mapped control block/doorbell is future work.
- No hardware acceleration of address translation; the guest MMU walk/TLB is
  software-emulated in the interpreter (guest RAM itself stays in host RAM).
- `hv/hv` emits real telemetry (`steps`, `mips`, `pc`, `el`, `exc`, `undef`, UART
  bytes) used by the panel node agent; no synthetic values are reported in real
  mode.
- Panel real mode spawns `hv/hv`/`gpuvm-sys` via the node agent (`GPUVM_BACKEND`,
  `GPUVM_KERNEL`, `GPUVM_INITRD`, `GPUVM_IMAGES_DIR`, ...); `GPUVM_BACKEND` defaults to
  `gpu` (`gpu/gpuvm-sys`), with `cpu` kept as an explicit debug/reference fallback. VM
  lifecycle commands are queued through heartbeats and reports come from the hypervisor
  process.
- The GPU system runner waits for each slice with `cudaStreamSynchronize` under
  `cudaDeviceScheduleBlockingSync`; `cudaEventSynchronize` busy-spun a full host core
  on this driver, whereas the stream sync leaves host CPU usage low while the CUDA thread
  executes the guest. Guest RAM stays pinned host RAM (zero-copy) and disk I/O counters
  come from the virtio-blk path.
- The live panel WebSocket streams the raw PL011 console (bidirectional, `stdin` →
  `uart_inject`) and per-VM metrics (GPU kernel-busy %, GPU memory used, RAM RSS, disk
  read/write B/s, MIPS, steps, PC; host CPU is shown only as a secondary value). Assigned
  resources (GPU core quota = vCPUs/GPU cores, RAM, VRAM) are shown as used/assigned meters.
- `nvidia-smi utilization.gpu` reports the fraction of time any CUDA kernel is active, not
  the fraction of CUDA cores in use. With one active interpreter thread the card can show
  ~97–100 % while only one CUDA thread (one warp lane) is actually executing guest code.
  The panel therefore labels this as VM GPU kernel activity and shows the core quota separately.
- Boot args include `earlycon=pl011,0x09000000`; the guest kernel starts printing after
  ~60–90M guest steps (about 4–5 s on the CPU reference, ~1.5–2.5 min on the RTX 2060 GPU runner).
- The DTB memory `reg` property is now written as a true 64-bit size. Truncating the low
  word to 32 bits made 4096 MiB RAM report size 0 in the DTB and panicked the guest in
  `early_pgtable_alloc` (`Failed to allocate page table page`); 4096 MiB guests now pass
  `paging_init` and print kernel messages on both CPU reference and GPU runner.
