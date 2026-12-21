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
| GPU RTX 2060 — VRAM mirror | ~2.56 s | ~1.96 MIPS | 1 CUDA thread = 1 vCPU, 1/32 warp lanes active |
| GPU RTX 2060 — zero-copy mapped host RAM | ~2.44 s | ~2.05 MIPS | loop is instruction-fetch dominated; no visible penalty vs VRAM on this test |

Tiny programs show ~6 ms wall-clock overhead per kernel launch roundtrip (includes
CUDA setup/teardown); the syscall loop relaunches the kernel per trapped SVC.

## Interpretation

- The 1-vCPU = 1-CUDA-thread interpreter delivers roughly **2 guest MIPS** on the
  RTX 2060 in this unoptimized form — consistent with the plan's 1–5 MIPS estimate.
  QEMU TCG on the host CPU is ~300x faster for this serial single-core workload.
- The SIMT hardware is essentially unused (one active lane of a 32-lane warp).
  The earlier analysis in `PLAN.md` §2 holds: single-core serial emulation is a poor
  fit for a GPU; meaningful GPU advantages would require SIMT batching (e.g. many
  vCPUs/VMs per warp) or JIT/decoded-block translation.
- Zero-copy vs VRAM mirror on this benchmark: both are dominated by interpreter work
  (instruction fetch from mapped host memory did not degrade throughput measurably on
  Turing in this test). A memory-heavy workload is needed to quantify PCIe effects;
  page-granular VRAM caching remains the planned design for real workloads.

## Not yet implemented (next phases)

- Phase 2 (remaining): full A64 coverage (NEON/vector, FP int conversions, rounding modes,
  FPCR/FPSR, LSE atomics, system registers), decoded-block cache, page-granular VRAM
  cache, RISU/fuzz coverage. Current scalar FP subset assumes default rounding mode;
  NaN/denormal edge cases are not fully validated yet.
- Phase 3: exceptions (EL0/EL1), MMU/software TLB, GIC, generic timer, PL011, PSCI.
- Phase 4/5: virtio-blk/net/rng, DTB, Linux/Ubuntu rootfs boot, networking, hardening.
- Persistent CUDA kernel + host-mapped control block / doorbell (current runner
  launches a kernel per trap/syscall round).
- Wiring the node agent/control plane to the real hypervisor runtime (VM lifecycle
  endpoints currently return `501 runtime_not_connected` outside demo mode by design).
