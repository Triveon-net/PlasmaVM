// GPUVM shared AArch64 interpreter core (host CPU reference + CUDA device).
//
// The same decode/execute code is compiled once by g++ for the CPU reference
// interpreter and once by nvcc for the GPU vCPU kernel, so both backends have
// identical instruction semantics by construction.
//
// Memory model: flat guest RAM described by (ram_base, ram_size, ram pointer).
// On the host the pointer is normal memory; on the GPU it is either the mapped
// pinned host RAM (zero-copy) or a VRAM mirror holding the same guest RAM.
#pragma once

#include <cstdint>
#include <cmath>

#if defined(__CUDA_ARCH__)
#define GPUVM_HD __host__ __device__ inline
#else
#define GPUVM_HD inline
#endif

// Device-only noinline for large helpers: keeps their code out of every
// inlined call site in a64_step so the hot interpreter stays compact in the
// GPU instruction cache. Host builds keep them inline.
#if defined(__CUDA_ARCH__)
#define GPUVM_NOINLINE __device__ __noinline__
#elif defined(__CUDACC__)
#define GPUVM_NOINLINE __host__ inline
#else
#define GPUVM_NOINLINE inline
#endif

// Cross-vCPU memory ordering. Guest vCPUs run as independent CUDA threads that
// share guest RAM; guest DMB/DSB and acquire/release semantics must fence
// those accesses or SMP spinlocks can deadlock on stale/reordered loads.
// All vCPUs live on the same GPU (the host only touches guest RAM between
// synchronous kernel launches), so device-scope fences are sufficient and
// much cheaper than system-scope fences over PCIe.
#if defined(__CUDA_ARCH__)
#define GPUVM_SYS_FENCE() __threadfence()
#else
#define GPUVM_SYS_FENCE() do {} while (0)
#endif

#define GPUVM_COMPILER_BARRIER() asm volatile("" ::: "memory")

// Fast cross-vCPU exclusive-access serialization: striped locks in VRAM
// (device atomics) instead of PCIe/system-scope atomics on guest RAM.
#if defined(__CUDACC__)
__device__ unsigned g_gpuvm_stripe_lock[64] = {};
#endif
GPUVM_HD void gpuvm_lock_stripe(uint64_t pa) {
#if defined(__CUDA_ARCH__)
  unsigned* lk = &g_gpuvm_stripe_lock[(pa >> 12) & 63u];
  while (atomicCAS(lk, 0u, 1u) != 0u) {}
  __threadfence();
#else
  (void)pa;
#endif
}
GPUVM_HD void gpuvm_unlock_stripe(uint64_t pa) {
#if defined(__CUDA_ARCH__)
  __threadfence();
  atomicExch(&g_gpuvm_stripe_lock[(pa >> 12) & 63u], 0u);
#else
  (void)pa;
#endif
}

// Cycle profiler (opt-in with -DGPUVM_PROFILE). clock64 counts per-SM cycles;
// with a single active warp it is a faithful wall-clock proxy for that warp.
#if defined(GPUVM_PROFILE) && defined(__CUDA_ARCH__)
#define GPUVM_PROF_T0 uint64_t _prof_t0 = clock64()
#define GPUVM_PROF_TICK(s, f) (s).f += (clock64() - _prof_t0)
#else
#define GPUVM_PROF_T0
#define GPUVM_PROF_TICK(s, f) (void)0
#endif

namespace gpuvm {

enum TrapReason : uint32_t {
  TRAP_NONE = 0,
  TRAP_SVC = 1,
  TRAP_BRK = 2,
  TRAP_HLT = 3,
  TRAP_UNDEFINED = 4,
  TRAP_MEMFAULT = 5,
  TRAP_MMIO = 6,
  TRAP_WFI = 7,
  TRAP_HVC = 8,
  TRAP_SMC = 9,
  // Internal sentinel: a guest exception was delivered; caller must not trap.
  TRAP_EXC_HANDLED = 10,
  TRAP_VGIC = 11, // GICv3 CPU-interface system register access
};

// GICv3 CPU interface (ICC_*_EL1) register IDs exchanged with the host.
enum VgicReg : uint32_t {
  VGIC_NONE = 0,
  VGIC_PMR = 1,
  VGIC_IAR1,
  VGIC_EOIR1,
  VGIC_HPPIR1,
  VGIC_BPR1,
  VGIC_CTLR,
  VGIC_SRE,
  VGIC_IGRPEN1,
  VGIC_IGRPEN0,
  VGIC_DIR,
  VGIC_RPR,
  VGIC_SGI1R,
  VGIC_ASGI1R,
  VGIC_SGI0R,
  VGIC_AP0R0,
  VGIC_AP1R0,
  VGIC_BPR0,
  VGIC_IAR0,
  VGIC_EOIR0,
  VGIC_HPPIR0,
};

// MPIDR affinity encoding for up to 4096 CPUs: Aff0 (4 bits, SGI target
// list), Aff1 (8 bits), Aff2 (8 bits).
GPUVM_HD uint32_t gpuvm_mpidr_aff(uint32_t cpu) {
  return (cpu & 0xFu) | (((cpu >> 4) & 0xFFu) << 8) | (((cpu >> 12) & 0xFFu) << 16);
}
GPUVM_HD uint32_t gpuvm_mpidr_to_cpu(uint32_t aff) {
  return (aff & 0xFu) | (((aff >> 8) & 0xFFu) << 4) | (((aff >> 16) & 0xFFu) << 12);
}

struct A64State {
  uint64_t x[32];  // x[31] is a permanent zero slot for branchless fast-path access
  uint64_t sp;
  uint64_t pc;
  uint32_t nzcv; // N=8, Z=4, C=2, V=1
  uint32_t trap;
  uint32_t trap_imm;
  uint64_t fault_addr;
  uint32_t cpu_id;   // MPIDR Aff0 for this vCPU (0 = boot CPU)
  uint32_t running;  // 1 = powered on and should execute (PSCI CPU_ON/CPU_OFF)
  uint8_t* ram;
  uint64_t ram_base;
  uint64_t ram_size;
  uint8_t* dirty_map;
  // Exclusive monitor; LDXR/STXR and CLREX use this. Shared memory is checked
  // against the value observed by the load (works across emulated vCPUs).
  uint64_t excl_addr;
  uint32_t excl_valid;
  uint32_t excl_size;
  uint64_t excl_val;
  uint64_t excl_val2;
  // 1 = vCPU is halted on WFI and must not be scheduled until an IRQ arrives.
  uint32_t wfi_wait;
  // 1 = more than one vCPU is executing concurrently (host-set per slice).
  // When 0, exclusive ops do not need cross-vCPU atomics and stay fast.
  uint32_t smp_active;
  // GICv3 CPU-interface system register trap handshake with the host.
  uint32_t vgic_done;
  uint32_t vgic_write;
  uint32_t vgic_reg;
  uint64_t vgic_val;
  uint64_t vgic_rdata;
  uint64_t vgic_pc;
  // Device-side GICv3 CPU-interface shadow. When local_vgic is set (GPU
  // runner), the common ICC_*_EL1 accesses are emulated inside the vCPU
  // without a host round-trip; the host syncs pending IRQs and ack/EOI/DIR
  // state at slice boundaries.
  uint32_t local_vgic;
  uint32_t vgic_pending;
  // Ordered queue of GIC CPU-interface side effects (ack/EOI/DIR) executed
  // device-side during a slice. A single slot per event type loses events when
  // several interrupts are handled before the host syncs (e.g. a spurious EOI
  // overwriting the real one keeps the IRQ active in the host GIC forever).
  static constexpr uint32_t VGIC_EVQ_SIZE = 32;
  uint32_t vgic_evq[VGIC_EVQ_SIZE];
  uint32_t vgic_evq_head;
  uint32_t vgic_evq_tail;
  uint32_t vgic_pmr;
  uint32_t vgic_bpr1;
  uint32_t vgic_bpr0;
  uint32_t vgic_ctlr;
  uint32_t vgic_sre;
  uint32_t vgic_igrpen0;
  uint32_t vgic_igrpen1;
  uint32_t vgic_ap0r0;
  uint32_t vgic_ap1r0;
  // 32 x 128-bit FP/SIMD registers (scalar subset uses vlo; Q uses vhi too).
  uint64_t vlo[32];
  uint64_t vhi[32];
  // Minimal system register state.
  uint64_t fpcr;
  uint32_t fpsr;
  uint64_t tpidr_el0;
  uint64_t tpidrro_el0;

  // ---------- system emulation state (used when sys_mode != 0) ----------
  // EL0/EL1, exceptions, MMU, arch timer, GIC-trap plumbing.
  uint32_t sys_mode;
  uint32_t el;       // current exception level (0 or 1)
  uint32_t sp_sel;   // 0 = SP_EL0, 1 = SP_EL1 when el == 1
  uint32_t daif;     // mask bits: D=8, A=4, I=2, F=1 (PSTATE bits 9:6)
  uint64_t sp_el0;
  uint64_t sp_el1;
  uint64_t elr_el1;
  uint64_t spsr_el1;
  uint64_t esr_el1;
  uint64_t far_el1;
  uint64_t par_el1;
  uint64_t vbar_el1;
  uint64_t sctlr_el1;
  uint64_t ttbr0_el1;
  uint64_t ttbr1_el1;
  uint64_t tcr_el1;
  uint64_t mair_el1;
  uint64_t tpidr_el1;
  uint64_t cpacr_el1;
  uint64_t cntfrq_el0;
  uint64_t cntp_cval_el0;
  uint64_t cntv_cval_el0;
  uint64_t cntkctl_el1;
  uint64_t cntpct;   // host-updated physical/virtual counter value
  uint32_t cntp_ctl_el0;
  uint32_t cntv_ctl_el0;
  // Interrupt line and MMIO trap handshake with the host/device model.
  uint32_t irq_line;
  uint32_t mmio_done;
  uint32_t mmio_write;
  uint32_t mmio_size;
  uint64_t mmio_va;
  uint64_t mmio_pa;
  uint64_t mmio_val;
  uint64_t mmio_rdata;
  // Debug/trace breadcrumbs.
  uint64_t insn_pc;
  uint64_t undef_pc;
  uint32_t undef_inst;
  uint64_t undef_count;
  uint64_t sysreg_unknown_count;
  uint32_t sysreg_unknown_last;
  uint64_t sysreg_unknown_pc;
  uint64_t exc_count;
  uint32_t exc_last_esr;
  uint64_t exc_last_elr;
  uint64_t exc_last_far;
  uint64_t exc_last_vec;
  // Cycle profiler (device, clock64). Accumulated only when GPUVM_PROFILE is
  // defined; the fields stay in the struct so the panel can also report them.
  uint64_t prof_total_cycles;
  uint64_t prof_fetch_cycles;
  uint64_t prof_mem_cycles;
  uint64_t prof_translate_cycles;
  uint64_t prof_c_mem;
  uint64_t prof_c_slow;
  uint64_t prof_c_simd;
  uint64_t prof_c_step;
  // Direct-mapped software TLB (keyed by 4 KiB VA page; flushed on TLBI and
  // on TTBR/TCR/SCTLR updates). Flags: bit0 valid, bit1 AP[1] (EL0 access),
  // bit2 AP[2] (read-only), bit3 UXN, bit4 PXN, bit5 DBM, bits6-7 level.
  static constexpr unsigned TLB_SIZE = 256;
  uint64_t tlb_va[TLB_SIZE];
  uint64_t tlb_pa[TLB_SIZE];
  uint32_t tlb_flags[TLB_SIZE];
  // Dedicated last-page cache for instruction fetch (sequential fetch hits
  // the same 4 KiB page almost always). Invalidated with the TLB, on writes
  // to the cached page and when the execution level differs.
  uint64_t ifetch_va_page;
  uint64_t ifetch_pa_page;
  uint32_t ifetch_valid;
  uint32_t ifetch_el;
  // Direct-mapped instruction line cache (64 lines x 128 bytes = 32
  // instructions/line) in shared memory. With zero-copy guest RAM every
  // instruction fetch would otherwise be a PCIe read; each line fill is 8
  // 16-byte loads instead of a whole 4 KiB page, and invalidation of a stored
  // line is O(1). Cleared on writes to the cached physical line and at slice
  // start (host device DMA may have modified RAM between slices).
  static constexpr unsigned ICACHE_LINES = 64;
  static constexpr unsigned ICACHE_LINE_WORDS = 32;
  static constexpr unsigned ICACHE_LINE_BYTES = ICACHE_LINE_WORDS * 4;
  static constexpr uint32_t ICACHE_INVALID_TAG = 0xFFFFFFFFu;
  alignas(16) uint32_t icache_words[ICACHE_LINES][ICACHE_LINE_WORDS];
  uint32_t icache_tags[ICACHE_LINES];
  // Fast-path current instruction line (128 bytes). Kept separate from the
  // shared icache so the slow interpreter's invalidation never touches it.
  alignas(16) uint32_t fast_line[32];
  // Optional fast-path debug counters (GPUVM_PROFILE builds).
  uint64_t fast_dbg[72];
};

GPUVM_HD void a64_init(A64State& s) {
  for (int i = 0; i < 32; ++i) s.x[i] = 0;
  s.sp = 0;
  s.pc = 0;
  s.nzcv = 0;
  s.trap = TRAP_NONE;
  s.trap_imm = 0;
  s.fault_addr = 0;
  s.cpu_id = 0;
  s.running = 0;
  s.ram = nullptr;
  s.ram_base = 0;
  s.ram_size = 0;
  s.dirty_map = nullptr;
  s.excl_addr = 0;
  s.excl_valid = 0;
  s.excl_size = 0;
  s.excl_val = 0;
  s.excl_val2 = 0;
  s.wfi_wait = 0;
  s.smp_active = 0;
  s.vgic_done = 0;
  s.vgic_write = 0;
  s.vgic_reg = 0;
  s.vgic_val = 0;
  s.vgic_rdata = 0;
  s.vgic_pc = 0;
  s.local_vgic = 0;
  s.vgic_pending = 1023u;
  for (unsigned i = 0; i < A64State::VGIC_EVQ_SIZE; ++i) s.vgic_evq[i] = 0;
  s.vgic_evq_head = 0;
  s.vgic_evq_tail = 0;
  s.vgic_pmr = 0xFFu;
  s.vgic_bpr1 = 0u;
  s.vgic_bpr0 = 0u;
  s.vgic_ctlr = (4u << 8) | (1u << 11);
  s.vgic_sre = 1u;
  s.vgic_igrpen0 = 0u;
  s.vgic_igrpen1 = 0u;
  s.vgic_ap0r0 = 0u;
  s.vgic_ap1r0 = 0u;
  for (int i = 0; i < 32; ++i) {
    s.vlo[i] = 0;
    s.vhi[i] = 0;
  }
  s.fpcr = 0;
  s.fpsr = 0;
  s.tpidr_el0 = 0;
  s.tpidrro_el0 = 0;
  s.sys_mode = 0;
  s.el = 0;
  s.sp_sel = 0;
  s.daif = 0;
  s.sp_el0 = 0;
  s.sp_el1 = 0;
  s.elr_el1 = 0;
  s.spsr_el1 = 0;
  s.esr_el1 = 0;
  s.far_el1 = 0;
  s.par_el1 = 0;
  s.vbar_el1 = 0;
  s.sctlr_el1 = 0;
  s.ttbr0_el1 = 0;
  s.ttbr1_el1 = 0;
  s.tcr_el1 = 0;
  s.mair_el1 = 0;
  s.tpidr_el1 = 0;
  s.cpacr_el1 = 0;
  s.cntfrq_el0 = 62500000ULL;
  s.cntp_cval_el0 = 0;
  s.cntv_cval_el0 = 0;
  s.cntkctl_el1 = 0;
  s.cntpct = 0;
  s.cntp_ctl_el0 = 0;
  s.cntv_ctl_el0 = 0;
  s.irq_line = 0;
  s.mmio_done = 0;
  s.mmio_write = 0;
  s.mmio_size = 0;
  s.mmio_va = 0;
  s.mmio_pa = 0;
  s.mmio_val = 0;
  s.mmio_rdata = 0;
  s.insn_pc = 0;
  s.undef_pc = 0;
  s.undef_inst = 0;
  s.undef_count = 0;
  s.sysreg_unknown_count = 0;
  s.sysreg_unknown_last = 0;
  s.sysreg_unknown_pc = 0;
  s.ifetch_va_page = 0;
  s.ifetch_pa_page = 0;
  s.ifetch_valid = 0;
  s.ifetch_el = 0;
  for (unsigned i = 0; i < A64State::ICACHE_LINES; ++i)
    s.icache_tags[i] = A64State::ICACHE_INVALID_TAG;
  s.exc_count = 0;
  s.exc_last_esr = 0;
  s.exc_last_elr = 0;
  s.exc_last_far = 0;
  s.exc_last_vec = 0;
  s.prof_total_cycles = 0;
  s.prof_fetch_cycles = 0;
  s.prof_mem_cycles = 0;
  s.prof_translate_cycles = 0;
  s.prof_c_mem = 0;
  s.prof_c_slow = 0;
  s.prof_c_simd = 0;
  s.prof_c_step = 0;
  for (int i = 0; i < 72; ++i) s.fast_dbg[i] = 0;
  for (unsigned i = 0; i < A64State::TLB_SIZE; ++i) {
    s.tlb_va[i] = 0;
    s.tlb_pa[i] = 0;
    s.tlb_flags[i] = 0;
  }
}

// ---------- scalar FP helpers ----------

union F32Bits {
  uint32_t u;
  float f;
};

union F64Bits {
  uint64_t u;
  double d;
};

GPUVM_HD float f32_from_bits(uint32_t u) {
  F32Bits c;
  c.u = u;
  return c.f;
}

GPUVM_HD uint32_t f32_to_bits(float f) {
  F32Bits c;
  c.f = f;
  return c.u;
}

GPUVM_HD double f64_from_bits(uint64_t u) {
  F64Bits c;
  c.u = u;
  return c.d;
}

GPUVM_HD uint64_t f64_to_bits(double d) {
  F64Bits c;
  c.d = d;
  return c.u;
}

GPUVM_HD float read_fp_s(const A64State& s, uint32_t r) {
  return f32_from_bits((uint32_t)s.vlo[r]);
}

GPUVM_HD double read_fp_d(const A64State& s, uint32_t r) {
  return f64_from_bits(s.vlo[r]);
}

GPUVM_HD void write_fp_s(A64State& s, uint32_t r, float v) {
  s.vlo[r] = (uint64_t)f32_to_bits(v);
  s.vhi[r] = 0;
}

GPUVM_HD void write_fp_d(A64State& s, uint32_t r, double v) {
  s.vlo[r] = f64_to_bits(v);
  s.vhi[r] = 0;
}

GPUVM_HD uint64_t vec_get_lane(const A64State& s, uint32_t reg, unsigned lane, unsigned bits) {
  unsigned offset = lane * bits;
  uint64_t mask = (bits >= 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
  if (offset < 64) return (s.vlo[reg] >> offset) & mask;
  return (s.vhi[reg] >> (offset - 64)) & mask;
}

GPUVM_HD void vec_set_lane(A64State& s, uint32_t reg, unsigned lane, unsigned bits, uint64_t v) {
  unsigned offset = lane * bits;
  uint64_t mask = (bits >= 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
  v &= mask;
  if (offset < 64) {
    s.vlo[reg] = (s.vlo[reg] & ~(mask << offset)) | (v << offset);
  } else {
    unsigned sh = offset - 64;
    s.vhi[reg] = (s.vhi[reg] & ~(mask << sh)) | (v << sh);
  }
}

#if defined(__CUDACC__)
#define GPUVM_FP_SQRT(x) sqrt(x)
#define GPUVM_FP_SQRTF(x) sqrtf(x)
#define GPUVM_FP_FABS(x) fabs(x)
#define GPUVM_FP_FABSF(x) fabsf(x)
#define GPUVM_FP_FLOOR(x) floor(x)
#define GPUVM_FP_CEIL(x) ceil(x)
#define GPUVM_FP_TRUNC(x) trunc(x)
#else
#define GPUVM_FP_SQRT(x) std::sqrt(x)
#define GPUVM_FP_SQRTF(x) std::sqrt(x)
#define GPUVM_FP_FABS(x) std::fabs(x)
#define GPUVM_FP_FABSF(x) std::fabs(x)
#define GPUVM_FP_FLOOR(x) std::floor(x)
#define GPUVM_FP_CEIL(x) std::ceil(x)
#define GPUVM_FP_TRUNC(x) std::trunc(x)
#endif

// Round a double according to FP rmode: 0=nearest-even, 1=+inf, 2=-inf, 3=zero.
GPUVM_HD double round_fp_rmode(double v, uint32_t rmode) {
  if (v != v) return v;
  if (rmode == 1) return GPUVM_FP_CEIL(v);
  if (rmode == 2) return GPUVM_FP_FLOOR(v);
  if (rmode == 3) return GPUVM_FP_TRUNC(v);
  // nearest, ties to even
  double f = GPUVM_FP_FLOOR(v);
  double diff = v - f;
  if (diff > 0.5) return f + 1.0;
  if (diff < 0.5) return f;
  int64_t fi = (int64_t)f;
  if (fi & 1LL) return f + 1.0;
  return f;
}

GPUVM_HD double round_fp_away(double v) {
  double a = v < 0 ? -v : v;
  double r = GPUVM_FP_FLOOR(a + 0.5);
  return v < 0 ? -r : r;
}

// ---------- bit helpers ----------

GPUVM_HD uint64_t ones(unsigned bits) {
  if (bits >= 64) return ~0ULL;
  return (1ULL << bits) - 1ULL;
}

GPUVM_HD uint64_t width_mask(bool is64) { return is64 ? ~0ULL : 0xFFFFFFFFULL; }

GPUVM_HD uint64_t sext(uint64_t v, unsigned bits) {
  if (bits >= 64) return v;
  uint64_t m = 1ULL << (bits - 1);
  return (v ^ m) - m;
}

GPUVM_HD uint32_t clz64(uint64_t v) {
#if defined(__CUDA_ARCH__)
  return v == 0 ? 64u : (uint32_t)__clzll((long long)v);
#else
  return v == 0 ? 64u : (uint32_t)__builtin_clzll((unsigned long long)v);
#endif
}

GPUVM_HD uint32_t clz32(uint32_t v) {
#if defined(__CUDA_ARCH__)
  return v == 0 ? 32u : (uint32_t)__clz((int)v);
#else
  return v == 0 ? 32u : (uint32_t)__builtin_clz((unsigned int)v);
#endif
}

GPUVM_HD uint32_t ctz32_g(uint32_t v) {
  if (v == 0) return 32u;
#if defined(__CUDA_ARCH__)
  return (uint32_t)(__ffs((int)v) - 1);
#else
  return (uint32_t)__builtin_ctz(v);
#endif
}

GPUVM_HD uint32_t clz_width(uint64_t v, bool is64) {
  if (is64) return clz64(v);
  return clz32((uint32_t)v);
}

GPUVM_HD uint64_t reverse_bits(uint64_t v, unsigned width) {
  uint64_t r = 0;
  for (unsigned i = 0; i < width; ++i) {
    r = (r << 1) | ((v >> i) & 1ULL);
  }
  return r;
}

GPUVM_HD uint64_t reverse_bytes(uint64_t v, unsigned nbytes) {
  uint64_t r = 0;
  for (unsigned i = 0; i < nbytes; ++i) {
    r |= ((v >> (8 * i)) & 0xFFULL) << (8 * (nbytes - 1 - i));
  }
  return r;
}

GPUVM_HD uint64_t ror_width(uint64_t v, uint32_t r, unsigned width) {
  uint64_t mask = ones(width);
  v &= mask;
  if (width == 0) return 0;
  r %= width;
  if (r == 0) return v;
  return ((v >> r) | (v << (width - r))) & mask;
}

GPUVM_HD uint64_t mul64_hi(uint64_t a, uint64_t b) {
  uint64_t alo = (uint32_t)a, ahi = a >> 32;
  uint64_t blo = (uint32_t)b, bhi = b >> 32;
  uint64_t p0 = alo * blo;
  uint64_t p1 = alo * bhi;
  uint64_t p2 = ahi * blo;
  uint64_t p3 = ahi * bhi;
  uint64_t mid = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
  return p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
}

GPUVM_HD uint64_t replicate_bits(uint64_t elem, unsigned esize, unsigned width) {
  uint64_t res = 0;
  uint64_t m = ones(esize);
  for (unsigned shift = 0; shift < width; shift += esize) {
    res |= (elem & m) << shift;
  }
  return res & ones(width);
}

// ---------- physical memory access ----------

GPUVM_HD bool pa_in_ram(const A64State& s, uint64_t pa, unsigned size) {
  if (!s.ram || pa < s.ram_base) return false;
  uint64_t off = pa - s.ram_base;
  return off <= s.ram_size && s.ram_size - off >= size;
}

// Guest RAM load/store helpers. On the GPU every vCPU is an independent CUDA
// block on its own SM; plain global loads are cached in the per-SM L1, which
// is not coherent across SMs. With several vCPUs active, guest RAM accesses
// must bypass L1 (volatile -> ld/st.volatile.global, coherent at L2) or sibling
// vCPUs read stale locks/page tables/stack data. Single-vCPU kernels keep the
// cached fast path.
GPUVM_HD void gpuvm_ram_read(const uint8_t* p, unsigned size, uint64_t off, bool vol,
                             uint64_t& out) {
#if defined(__CUDA_ARCH__)
  if (vol) {
    // L1-bypass loads cached at L2 (ld.global.cg): coherent across SMs, much
    // faster than full volatile accesses over PCIe for zero-copy guest RAM.
    if (size == 8 && (off & 7ULL) == 0) {
      out = (uint64_t)__ldcg((const unsigned long long*)p);
      return;
    }
    if (size == 4 && (off & 3ULL) == 0) {
      out = (uint64_t)__ldcg((const unsigned int*)p);
      return;
    }
    if (size == 2 && (off & 1ULL) == 0) {
      out = (uint64_t)(unsigned short)__ldcg((const short*)p);
      return;
    }
    if (size == 1) {
      out = (uint64_t)(unsigned char)__ldcg((const char*)p);
      return;
    }
    uint64_t v = 0;
    for (unsigned i = 0; i < size; ++i)
      v |= (uint64_t)(unsigned char)__ldcg((const char*)(p + i)) << (8 * i);
    out = v;
    return;
  }
#else
  (void)vol;
#endif
  if (size == 1) {
    out = p[0];
  } else if (size == 2 && (off & 1ULL) == 0) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    out = v;
  } else if (size == 4 && (off & 3ULL) == 0) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    out = v;
  } else if (size == 8 && (off & 7ULL) == 0) {
    uint64_t v;
    __builtin_memcpy(&v, p, 8);
    out = v;
  } else {
    uint64_t v = 0;
    for (unsigned i = 0; i < size; ++i) v |= (uint64_t)p[i] << (8 * i);
    out = v;
  }
}

GPUVM_HD void gpuvm_ram_write(uint8_t* p, unsigned size, uint64_t off, bool vol, uint64_t v) {
#if defined(__CUDA_ARCH__)
  if (vol) {
    // Store at global (L2) scope so sibling SMs observe it coherently.
    if (size == 8 && (off & 7ULL) == 0) {
      __stcg((unsigned long long*)p, (unsigned long long)v);
      return;
    }
    if (size == 4 && (off & 3ULL) == 0) {
      __stcg((unsigned int*)p, (unsigned int)v);
      return;
    }
    if (size == 2 && (off & 1ULL) == 0) {
      __stcg((short*)p, (short)(unsigned short)v);
      return;
    }
    if (size == 1) {
      __stcg((char*)p, (char)(unsigned char)v);
      return;
    }
    for (unsigned i = 0; i < size; ++i)
      __stcg((char*)(p + i), (char)(unsigned char)((v >> (8 * i)) & 0xFF));
    return;
  }
#else
  (void)vol;
#endif
  if (size == 1) {
    p[0] = (uint8_t)v;
  } else if (size == 2 && (off & 1ULL) == 0) {
    uint16_t x = (uint16_t)v;
    __builtin_memcpy(p, &x, 2);
  } else if (size == 4 && (off & 3ULL) == 0) {
    uint32_t x = (uint32_t)v;
    __builtin_memcpy(p, &x, 4);
  } else if (size == 8 && (off & 7ULL) == 0) {
    __builtin_memcpy(p, &v, 8);
  } else {
    for (unsigned i = 0; i < size; ++i) p[i] = (uint8_t)((v >> (8 * i)) & 0xFF);
  }
}

GPUVM_HD bool pa_read(const A64State& s, uint64_t pa, unsigned size, uint64_t& out) {
  if (!pa_in_ram(s, pa, size)) return false;
  uint64_t off = pa - s.ram_base;
  gpuvm_ram_read(s.ram + off, size, off, s.smp_active != 0, out);
  return true;
}

GPUVM_HD bool pa_write(A64State& s, uint64_t pa, unsigned size, uint64_t v);

// Atomic compare-and-swap helpers for emulated exclusive accesses. On the GPU
// these compile to real device atomics, which are atomic with respect to
// ordinary loads/stores from other vCPUs sharing the same guest RAM.
GPUVM_HD uint32_t gpuvm_atomic_cas32(void* p, uint32_t expected, uint32_t desired) {
#if defined(__CUDA_ARCH__)
  return atomicCAS(reinterpret_cast<unsigned int*>(p), expected, desired);
#else
  uint32_t cur = 0;
  __builtin_memcpy(&cur, p, 4);
  if (cur == expected) {
    uint32_t d = desired;
    __builtin_memcpy(p, &d, 4);
  }
  return cur;
#endif
}

GPUVM_HD uint64_t gpuvm_atomic_cas64(void* p, uint64_t expected, uint64_t desired) {
#if defined(__CUDA_ARCH__)
  return (uint64_t)atomicCAS(reinterpret_cast<unsigned long long*>(p),
                             (unsigned long long)expected, (unsigned long long)desired);
#else
  uint64_t cur = 0;
  __builtin_memcpy(&cur, p, 8);
  if (cur == expected) {
    uint64_t d = desired;
    __builtin_memcpy(p, &d, 8);
  }
  return cur;
#endif
}

// Compare-and-swap `size` bytes at guest physical address `pa` atomically.
// Returns true on success (expected matched and new value was stored).
GPUVM_HD bool gpuvm_ram_cas(A64State& s, uint64_t pa, unsigned size, uint64_t expected,
                            uint64_t newv) {
  if (!pa_in_ram(s, pa, size)) return false;
  uint64_t mask = (size == 8) ? ~0ULL : ones(size * 8u);
  expected &= mask;
  newv &= mask;
  bool ok = false;
  if (!s.smp_active) {
    // Single active vCPU: no cross-CPU race possible; plain compare+write is
    // much faster than any atomic/lock.
    uint64_t cur = 0;
    if (!pa_read(s, pa, size, cur)) return false;
    if ((cur & mask) != expected) return false;
    return pa_write(s, pa, size, newv);
  }
  // Serialize read-compare-write with fast device-scope striped locks.
  // pa_write also updates dirty_map / icache invalidation side effects.
  gpuvm_lock_stripe(pa);
  uint64_t cur = 0;
  if (pa_read(s, pa, size, cur) && ((cur & mask) == expected)) {
    ok = pa_write(s, pa, size, newv);
  }
  gpuvm_unlock_stripe(pa);
  return ok;
}

GPUVM_HD bool pa_write(A64State& s, uint64_t pa, unsigned size, uint64_t v) {
  if (!pa_in_ram(s, pa, size)) return false;
  uint64_t off = pa - s.ram_base;
  if (s.dirty_map) s.dirty_map[(uint32_t)(off >> 12)] = 1;
  // Guest stores may patch code: drop the cached fetch page so later
  // instruction fetches see the new bytes (I-cache maintenance is a no-op).
  if (s.ifetch_valid && ((pa ^ s.ifetch_pa_page) >> 12) == 0) s.ifetch_valid = 0;
  {
    uint32_t ln = (uint32_t)(pa >> 7);
    unsigned li = ln & (A64State::ICACHE_LINES - 1u);
    if (s.icache_tags[li] == ln) s.icache_tags[li] = A64State::ICACHE_INVALID_TAG;
    if ((pa & (A64State::ICACHE_LINE_BYTES - 1u)) + size > A64State::ICACHE_LINE_BYTES) {
      uint32_t ln2 = (uint32_t)((pa + size - 1) >> 7);
      unsigned li2 = ln2 & (A64State::ICACHE_LINES - 1u);
      if (s.icache_tags[li2] == ln2) s.icache_tags[li2] = A64State::ICACHE_INVALID_TAG;
    }
  }
  uint8_t* p = s.ram + off;
  gpuvm_ram_write(p, size, off, s.smp_active != 0, v);
  return true;
}

// ---------- exception model (EL0/EL1) ----------

GPUVM_HD uint64_t read_sp(const A64State& s) {
  if (!s.sys_mode) return s.sp;
  if (s.el != 0 && s.sp_sel) return s.sp_el1;
  return s.sp_el0;
}

GPUVM_HD void write_sp(A64State& s, uint64_t v) {
  if (!s.sys_mode) {
    s.sp = v;
    return;
  }
  if (s.el != 0 && s.sp_sel) s.sp_el1 = v;
  else s.sp_el0 = v;
}

GPUVM_HD uint32_t pstate_bits(const A64State& s) {
  uint32_t m = (s.el == 0) ? 0u : (s.sp_sel ? 5u : 4u);
  return ((s.nzcv & 0xFu) << 28) | ((s.daif & 0xFu) << 6) | m;
}

GPUVM_HD void restore_daif_spsr(A64State& s, uint32_t spsr) {
  s.nzcv = (spsr >> 28) & 0xFu;
  s.daif = (spsr >> 6) & 0xFu;
}

// Deliver a synchronous/IRQ exception to EL1. vec_type: 0 sync, 0x80 IRQ,
// 0x100 FIQ, 0x180 SError. Uses current EL/SP selection for the vector offset.
GPUVM_NOINLINE void a64_deliver(A64State& s, uint32_t vec_type, uint32_t esr, uint64_t far,
                          uint64_t elr) {
  s.exc_count++;
  s.exc_last_esr = esr;
  s.exc_last_elr = elr;
  s.exc_last_far = far;
  s.exc_last_vec = (s.vbar_el1 & ~0x7FFULL) + vec_type;
  bool from_el0 = (s.el == 0);
  uint32_t off = from_el0 ? 0x400u : (s.sp_sel ? 0x200u : 0x000u);
  s.spsr_el1 = pstate_bits(s);
  s.elr_el1 = elr;
  s.esr_el1 = esr;
  s.far_el1 = far;
  s.el = 1;
  s.sp_sel = 1;
  s.daif = 0xFu;
  s.pc = (s.vbar_el1 & ~0x7FFULL) + off + vec_type;
}

GPUVM_HD void a64_tlb_flush(A64State& s) {
  for (unsigned i = 0; i < A64State::TLB_SIZE; ++i) s.tlb_flags[i] = 0;
  s.ifetch_valid = 0;
}

GPUVM_HD uint32_t sas_code(unsigned size) {
  if (size >= 8) return 3u;
  if (size >= 4) return 2u;
  if (size >= 2) return 1u;
  return 0u;
}

GPUVM_NOINLINE void a64_data_abort(A64State& s, uint64_t va, unsigned size, bool write,
                             uint32_t dfsc) {
  uint32_t ec = (s.el == 0) ? 0x24u : 0x25u;
  uint32_t esr = (ec << 26) | (1u << 25) | (sas_code(size) << 22) |
                 (write ? 0x40u : 0u) | (dfsc & 0x3Fu);
  a64_deliver(s, 0, esr, va, s.insn_pc);
}

// Stage-1 translation, AArch64 4 KiB granule, 4-level walk, 48-bit PA.
// Returns false and sets dfsc on translation/access/permission faults.
GPUVM_NOINLINE bool a64_translate(A64State& s, uint64_t va, bool write, bool fetch,
                            uint64_t& pa, uint32_t& dfsc) {
  GPUVM_PROF_T0;
  if ((s.sctlr_el1 & 1ULL) == 0) {
    pa = va;
    GPUVM_PROF_TICK(s, prof_translate_cycles);
    return true;
  }
  // Fast path before the TCR/TTBR decode: the TLB is flushed on every
  // TTBR/TCR/SCTLR update. Skip it when TBI could mask a non-zero top byte.
  uint32_t tbi_bits = (uint32_t)((s.tcr_el1 >> 37) & 3u);
  if (tbi_bits == 0 || (va >> 56) == 0) {
    uint64_t raw_va_page = va & ~0xFFFULL;
    unsigned raw_idx = (unsigned)((va >> 12) & (A64State::TLB_SIZE - 1));
    uint32_t rtf = s.tlb_flags[raw_idx];
    if ((rtf & 1u) && s.tlb_va[raw_idx] == raw_va_page) {
      bool ap1 = ((rtf >> 1) & 1u) != 0;
      bool ap2 = ((rtf >> 2) & 1u) != 0;
      bool uxn = ((rtf >> 3) & 1u) != 0;
      bool pxn = ((rtf >> 4) & 1u) != 0;
      bool dbm = ((rtf >> 5) & 1u) != 0;
      uint32_t level = (rtf >> 6) & 3u;
      if (fetch) {
        if (s.el == 0) {
          if (uxn || !ap1) { dfsc = 0x0Cu | level; return false; }
        } else if (pxn) {
          dfsc = 0x0Cu | level;
          return false;
        }
        if (((s.sctlr_el1 >> 19) & 1ULL) && !ap2) {
          dfsc = 0x0Cu | level;
          return false;
        }
      } else if (s.el == 0) {
        if (!ap1) { dfsc = 0x0Cu | level; return false; }
        if (write && ap2) { dfsc = 0x0Cu | level; return false; }
      } else if (write && ap2) {
        if (!(dbm && ((s.sctlr_el1 >> 21) & 1ULL))) {
          dfsc = 0x0Cu | level;
          return false;
        }
      }
      pa = s.tlb_pa[raw_idx] | (va & 0xFFFULL);
      GPUVM_PROF_TICK(s, prof_translate_cycles);
      return true;
    }
  }
  uint64_t tcr = s.tcr_el1;
  uint32_t t0sz = (uint32_t)(tcr & 0x3Fu);
  uint32_t t1sz = (uint32_t)((tcr >> 16) & 0x3Fu);
  bool upper;
  if (t0sz >= 64) {
    upper = true;
  } else if (t0sz == 0) {
    upper = false;
  } else {
    upper = (va >> (64 - t0sz)) != 0;
  }
  uint32_t sz = upper ? t1sz : t0sz;
  if (upper && ((tcr >> 23) & 1u)) { dfsc = 0x04u; return false; } // EPD1
  if (!upper && ((tcr >> 7) & 1u)) { dfsc = 0x04u; return false; }  // EPD0
  // TBI0 / TBI1: ignore the top byte for translation.
  if (!upper && ((tcr >> 37) & 1u)) va &= 0x00FFFFFFFFFFFFFFULL;
  if (upper && ((tcr >> 38) & 1u)) va &= 0x00FFFFFFFFFFFFFFULL;
  if (((tcr >> 14) & 3u) != 0 && !upper) {
    // TG0 must be 4 KiB (0). Other granules are not supported.
    dfsc = 0x04u;
    return false;
  }
  // TG1 encodes 4 KiB as 2 (unlike TG0, where 4 KiB is 0).
  if (((tcr >> 30) & 3u) != 2 && upper) {
    dfsc = 0x04u;
    return false;
  }
  // Software-TLB fast path.
  uint64_t va_page = va & ~0xFFFULL;
  unsigned tlb_idx = (unsigned)((va >> 12) & (A64State::TLB_SIZE - 1));
  uint32_t tf = s.tlb_flags[tlb_idx];
  if ((tf & 1u) && s.tlb_va[tlb_idx] == va_page) {
    bool ap1 = ((tf >> 1) & 1u) != 0;
    bool ap2 = ((tf >> 2) & 1u) != 0;
    bool uxn = ((tf >> 3) & 1u) != 0;
    bool pxn = ((tf >> 4) & 1u) != 0;
    bool dbm = ((tf >> 5) & 1u) != 0;
    uint32_t level = (tf >> 6) & 3u;
    if (fetch) {
      if (s.el == 0) {
        if (uxn || !ap1) { dfsc = 0x0Cu | level; return false; }
      } else if (pxn) {
        dfsc = 0x0Cu | level;
        return false;
      }
      if (((s.sctlr_el1 >> 19) & 1ULL) && !ap2) {
        dfsc = 0x0Cu | level;
        return false;
      }
    } else if (s.el == 0) {
      if (!ap1) { dfsc = 0x0Cu | level; return false; }
      if (write && ap2) { dfsc = 0x0Cu | level; return false; }
    } else if (write && ap2) {
      if (!(dbm && ((s.sctlr_el1 >> 21) & 1ULL))) {
        dfsc = 0x0Cu | level;
        return false;
      }
    }
    pa = s.tlb_pa[tlb_idx] | (va & 0xFFFULL);
    return true;
  }

  uint64_t ttbr = upper ? s.ttbr1_el1 : s.ttbr0_el1;
  uint64_t table = ttbr & 0x0000FFFFFFFFF000ULL;
  unsigned start_level = 0;
  if (sz > 16) {
    unsigned extra = (sz - 17u) / 9u + 1u;
    start_level = extra > 3u ? 3u : extra;
  }
  for (unsigned level = start_level; level <= 3; ++level) {
    unsigned shift = 12u + 9u * (3u - level);
    uint64_t idx = (va >> shift) & 0x1FFULL;
    uint64_t desc_pa = table + idx * 8ULL;
    uint64_t desc = 0;
    if (!pa_read(s, desc_pa, 8, desc)) {
      dfsc = 0x04u | level;
      return false;
    }
    if ((desc & 1ULL) == 0) {
      dfsc = 0x04u | level;
      return false;
    }
    bool is_table = (level < 3) && ((desc & 3ULL) == 3ULL);
    if (is_table) {
      table = desc & 0x0000FFFFFFFFF000ULL;
      continue;
    }
    bool is_block = (level >= 1 && level < 3) && ((desc & 3ULL) == 1ULL);
    bool is_page = (level == 3) && ((desc & 3ULL) == 3ULL);
    if (!is_block && !is_page) {
      dfsc = 0x04u | level;
      return false;
    }
    bool af = ((desc >> 10) & 1u) != 0;
    bool ap1 = ((desc >> 6) & 1u) != 0; // EL0 access
    bool ap2 = ((desc >> 7) & 1u) != 0; // read-only
    bool uxn = ((desc >> 54) & 1u) != 0;
    bool pxn = ((desc >> 53) & 1u) != 0;
    bool dbm = ((desc >> 51) & 1u) != 0;
    if (!af) {
      if ((s.sctlr_el1 >> 21) & 1ULL) { // HA: hardware access flag update
        pa_write(s, desc_pa, 8, desc | (1ULL << 10));
      } else {
        dfsc = 0x08u | level;
        return false;
      }
    }
    if (fetch) {
      if (s.el == 0) {
        if (uxn || !ap1) { dfsc = 0x0Cu | level; return false; }
      } else {
        if (pxn) { dfsc = 0x0Cu | level; return false; }
      }
      if (((s.sctlr_el1 >> 19) & 1ULL) && !ap2) { // WXN
        dfsc = 0x0Cu | level;
        return false;
      }
    } else {
      if (s.el == 0) {
        if (!ap1) { dfsc = 0x0Cu | level; return false; }
        if (write && ap2) { dfsc = 0x0Cu | level; return false; }
      } else if (write && ap2) {
        if (dbm && ((s.sctlr_el1 >> 21) & 1ULL)) {
          pa_write(s, desc_pa, 8, desc & ~(1ULL << 7));
        } else {
          dfsc = 0x0Cu | level;
          return false;
        }
      }
    }
    uint64_t block_mask = ~((1ULL << shift) - 1ULL) & 0x0000FFFFFFFFFFFFULL;
    pa = (desc & block_mask) | (va & ((1ULL << shift) - 1ULL));
    s.tlb_va[tlb_idx] = va_page;
    s.tlb_pa[tlb_idx] = pa & ~0xFFFULL;
    s.tlb_flags[tlb_idx] = 1u | (ap1 ? 2u : 0u) | (ap2 ? 4u : 0u) |
                           (uxn ? 8u : 0u) | (pxn ? 16u : 0u) |
                           (dbm ? 32u : 0u) | (level << 6);
    GPUVM_PROF_TICK(s, prof_translate_cycles);
    return true;
  }
  dfsc = 0x04u;
  GPUVM_PROF_TICK(s, prof_translate_cycles);
  return false;
}

GPUVM_NOINLINE bool a64_fetch_slow(A64State& s, uint64_t va, uint32_t& inst);

GPUVM_HD bool a64_fetch(A64State& s, uint64_t va, uint32_t& inst) {
  // Inline hot path: instruction line cache hit (MMU off, or MMU on with the
  // VA->PA fetch cache already warm). No noinline call here, so the compiler
  // can keep s.pc and other hot scalars in registers across instructions.
  GPUVM_PROF_T0;
  uint64_t pa;
  if (s.sctlr_el1 & 1ULL) {
    uint64_t va_page = va & ~0xFFFULL;
    if (s.ifetch_valid && s.ifetch_va_page == va_page && s.ifetch_el == s.el) {
      pa = s.ifetch_pa_page | (va & 0xFFFULL);
    } else {
      return a64_fetch_slow(s, va, inst);
    }
  } else {
    pa = va;
  }
  uint32_t ln = (uint32_t)(pa >> 7);
  unsigned li = ln & (A64State::ICACHE_LINES - 1u);
  if (s.icache_tags[li] == ln) {
    inst = s.icache_words[li][(unsigned)((pa >> 2) & (A64State::ICACHE_LINE_WORDS - 1u))];
    GPUVM_PROF_TICK(s, prof_fetch_cycles);
    return true;
  }
  return a64_fetch_slow(s, va, inst);
}

GPUVM_NOINLINE bool a64_fetch_slow(A64State& s, uint64_t va, uint32_t& inst) {
  GPUVM_PROF_T0;
  s.prof_c_slow++;
  uint64_t pa = va;
  if (s.sctlr_el1 & 1ULL) {
    uint32_t dfsc = 0;
    if (!a64_translate(s, va, false, true, pa, dfsc)) {
      uint32_t ec = (s.el == 0) ? 0x20u : 0x21u;
      uint32_t esr = (ec << 26) | (1u << 25) | (dfsc & 0x3Fu);
      a64_deliver(s, 0, esr, va, s.pc);
      GPUVM_PROF_TICK(s, prof_fetch_cycles);
      return false;
    }
    uint64_t va_page = va & ~0xFFFULL;
    s.ifetch_va_page = va_page;
    s.ifetch_pa_page = pa & ~0xFFFULL;
    s.ifetch_el = s.el;
    s.ifetch_valid = 1u;
  }
  uint32_t ln = (uint32_t)(pa >> 7);
  unsigned li = ln & (A64State::ICACHE_LINES - 1u);
  if (s.icache_tags[li] == ln) {
    inst = s.icache_words[li][(unsigned)((pa >> 2) & (A64State::ICACHE_LINE_WORDS - 1u))];
    GPUVM_PROF_TICK(s, prof_fetch_cycles);
    return true;
  }
  uint64_t line_pa = pa & ~(uint64_t)(A64State::ICACHE_LINE_BYTES - 1u);
  if (pa_in_ram(s, line_pa, A64State::ICACHE_LINE_BYTES)) {
#if defined(__CUDA_ARCH__)
    const uint8_t* srcp = s.ram + (line_pa - s.ram_base);
    if (!s.smp_active && ((((uintptr_t)srcp) & 15u) == 0 && (((uintptr_t)s.icache_words[li]) & 15u) == 0)) {
      const uint4* src = reinterpret_cast<const uint4*>(srcp);
      uint4* dst = reinterpret_cast<uint4*>(s.icache_words[li]);
      for (unsigned i = 0; i < A64State::ICACHE_LINE_BYTES / 16; ++i) dst[i] = src[i];
    } else
#endif
    {
      for (unsigned i = 0; i < A64State::ICACHE_LINE_WORDS; ++i) {
        uint64_t w = 0;
        pa_read(s, line_pa + (uint64_t)i * 4, 4, w);
        s.icache_words[li][i] = (uint32_t)w;
      }
    }
    s.icache_tags[li] = ln;
    inst = s.icache_words[li][(unsigned)((pa >> 2) & (A64State::ICACHE_LINE_WORDS - 1u))];
    GPUVM_PROF_TICK(s, prof_fetch_cycles);
    return true;
  }
  uint64_t raw = 0;
  if (!pa_read(s, pa, 4, raw)) {
    uint32_t ec = (s.el == 0) ? 0x20u : 0x21u;
    uint32_t esr = (ec << 26) | (1u << 25) | 0x07u;
    a64_deliver(s, 0, esr, va, s.pc);
    GPUVM_PROF_TICK(s, prof_fetch_cycles);
    return false;
  }
  inst = (uint32_t)raw;
  GPUVM_PROF_TICK(s, prof_fetch_cycles);
  return true;
}

// ---------- guest memory access (flat user-mode or system-mode via MMU) ----------

GPUVM_NOINLINE bool mem_read1(A64State& s, uint64_t va, unsigned size, uint64_t& out) {
  if (s.sys_mode && s.mmio_done && !s.mmio_write && s.mmio_va == va &&
      s.mmio_size == size) {
    out = s.mmio_rdata;
    s.mmio_done = 0;
    return true;
  }
  if (s.sys_mode) {
    // Accesses crossing a 4 KiB page boundary must translate both pages; the
    // physical pages backing consecutive virtual pages are not contiguous.
    if (size > 1u && ((unsigned)(va & 0xFFFULL) + size) > 0x1000u) {
      unsigned first = (unsigned)(0x1000ULL - (va & 0xFFFULL));
      uint64_t pa1 = va;
      uint64_t pa2 = va + first;
      if (s.sctlr_el1 & 1ULL) {
        uint32_t dfsc = 0;
        if (!a64_translate(s, va, false, false, pa1, dfsc)) {
          a64_data_abort(s, va, size, false, dfsc);
          s.trap = TRAP_EXC_HANDLED;
          return false;
        }
        if (!a64_translate(s, pa2, false, false, pa2, dfsc)) {
          a64_data_abort(s, va + first, size, false, dfsc);
          s.trap = TRAP_EXC_HANDLED;
          return false;
        }
      }
      if (pa_in_ram(s, pa1, first) && pa_in_ram(s, pa2, size - first)) {
        uint64_t lo = 0, hi = 0;
        if (!pa_read(s, pa1, first, lo)) return false;
        if (!pa_read(s, pa2, size - first, hi)) return false;
        out = lo | (hi << (8u * first));
        return true;
      }
      s.trap = TRAP_MMIO;
      s.mmio_va = va;
      s.mmio_pa = pa1;
      s.mmio_size = size;
      s.mmio_write = 0;
      s.mmio_val = 0;
      s.mmio_done = 0;
      return false;
    }
    uint64_t pa = va;
    if (s.sctlr_el1 & 1ULL) {
      uint32_t dfsc = 0;
      if (!a64_translate(s, va, false, false, pa, dfsc)) {
        a64_data_abort(s, va, size, false, dfsc);
        s.trap = TRAP_EXC_HANDLED;
        return false;
      }
    }
    if (pa_in_ram(s, pa, size)) return pa_read(s, pa, size, out);
    s.trap = TRAP_MMIO;
    s.mmio_va = va;
    s.mmio_pa = pa;
    s.mmio_size = size;
    s.mmio_write = 0;
    s.mmio_val = 0;
    s.mmio_done = 0;
    return false;
  }
  return pa_read(s, va, size, out);
}

GPUVM_HD bool mem_read(A64State& s, uint64_t va, unsigned size, uint64_t& out) {
  GPUVM_PROF_T0;
  s.prof_c_mem++;
  if (s.sys_mode && s.mmio_done && !s.mmio_write && s.mmio_va == va &&
      s.mmio_size == size) {
    out = s.mmio_rdata;
    s.mmio_done = 0;
    GPUVM_PROF_TICK(s, prof_mem_cycles);
    return true;
  }
  if (s.sys_mode) {
    if (size > 1u && ((unsigned)(va & 0xFFFULL) + size) > 0x1000u)
      return mem_read1(s, va, size, out);  // crosses 4 KiB page
    uint64_t pa = va;
    if (s.sctlr_el1 & 1ULL) {
      uint32_t dfsc = 0;
      if (!a64_translate(s, va, false, false, pa, dfsc)) {
        a64_data_abort(s, va, size, false, dfsc);
        s.trap = TRAP_EXC_HANDLED;
        GPUVM_PROF_TICK(s, prof_mem_cycles);
        return false;
      }
    }
    if (pa_in_ram(s, pa, size)) {
      bool ok = pa_read(s, pa, size, out);
      GPUVM_PROF_TICK(s, prof_mem_cycles);
      return ok;
    }
    s.trap = TRAP_MMIO;
    s.mmio_va = va;
    s.mmio_pa = pa;
    s.mmio_size = size;
    s.mmio_write = 0;
    s.mmio_val = 0;
    s.mmio_done = 0;
    GPUVM_PROF_TICK(s, prof_mem_cycles);
    return false;
  }
  bool ok = pa_read(s, va, size, out);
  GPUVM_PROF_TICK(s, prof_mem_cycles);
  return ok;
}

GPUVM_NOINLINE bool mem_write1(A64State& s, uint64_t va, unsigned size, uint64_t v) {
  if (s.sys_mode && s.mmio_done && s.mmio_write && s.mmio_va == va &&
      s.mmio_size == size) {
    s.mmio_done = 0;
    return true;
  }
  if (s.sys_mode) {
    if (size > 1u && ((unsigned)(va & 0xFFFULL) + size) > 0x1000u) {
      unsigned first = (unsigned)(0x1000ULL - (va & 0xFFFULL));
      uint64_t pa1 = va;
      uint64_t pa2 = va + first;
      if (s.sctlr_el1 & 1ULL) {
        uint32_t dfsc = 0;
        if (!a64_translate(s, va, true, false, pa1, dfsc)) {
          a64_data_abort(s, va, size, true, dfsc);
          s.trap = TRAP_EXC_HANDLED;
          return false;
        }
        if (!a64_translate(s, pa2, true, false, pa2, dfsc)) {
          a64_data_abort(s, va + first, size, true, dfsc);
          s.trap = TRAP_EXC_HANDLED;
          return false;
        }
      }
      if (pa_in_ram(s, pa1, first) && pa_in_ram(s, pa2, size - first)) {
        uint64_t lo = v & ones(first * 8u);
        uint64_t hi = v >> (8u * first);
        if (!pa_write(s, pa1, first, lo)) return false;
        return pa_write(s, pa2, size - first, hi);
      }
      s.trap = TRAP_MMIO;
      s.mmio_va = va;
      s.mmio_pa = pa1;
      s.mmio_size = size;
      s.mmio_write = 1;
      s.mmio_val = v;
      s.mmio_done = 0;
      return false;
    }
    uint64_t pa = va;
    if (s.sctlr_el1 & 1ULL) {
      uint32_t dfsc = 0;
      if (!a64_translate(s, va, true, false, pa, dfsc)) {
        a64_data_abort(s, va, size, true, dfsc);
        s.trap = TRAP_EXC_HANDLED;
        return false;
      }
    }
    if (pa_in_ram(s, pa, size)) return pa_write(s, pa, size, v);
    s.trap = TRAP_MMIO;
    s.mmio_va = va;
    s.mmio_pa = pa;
    s.mmio_size = size;
    s.mmio_write = 1;
    s.mmio_val = v;
    s.mmio_done = 0;
    return false;
  }
  return pa_write(s, va, size, v);
}

GPUVM_HD bool mem_write(A64State& s, uint64_t va, unsigned size, uint64_t v);

// Atomically compare `expected` with the guest memory at `va` and, if equal,
// store `newv`. Sets `ok` to the compare/exchange result. Returns false only if
// an exception/trap was raised (caller must handle it like a memory fault).
GPUVM_HD bool mem_excl_cas(A64State& s, uint64_t va, unsigned size, uint64_t expected,
                           uint64_t newv, bool& ok) {
  ok = false;
  uint64_t mask = (size == 8) ? ~0ULL : ones(size * 8u);
  expected &= mask;
  newv &= mask;
  if (s.sys_mode) {
    if (size > 1u && ((unsigned)(va & 0xFFFULL) + size) > 0x1000u) {
      uint64_t cur = 0;
      if (!mem_read(s, va, size, cur)) return false;
      if ((cur & mask) == expected) {
        if (!mem_write(s, va, size, newv)) return false;
        ok = true;
      }
      return true;
    }
    uint64_t pa = va;
    if (s.sctlr_el1 & 1ULL) {
      uint32_t dfsc = 0;
      if (!a64_translate(s, va, true, false, pa, dfsc)) {
        a64_data_abort(s, va, size, true, dfsc);
        s.trap = TRAP_EXC_HANDLED;
        return false;
      }
    }
    if (!pa_in_ram(s, pa, size)) {
      uint64_t cur = 0;
      if (!mem_read(s, va, size, cur)) return false;
      if ((cur & mask) == expected) {
        if (!mem_write(s, va, size, newv)) return false;
        ok = true;
      }
      return true;
    }
    ok = gpuvm_ram_cas(s, pa, size, expected, newv);
    return true;
  }
  ok = gpuvm_ram_cas(s, va, size, expected, newv);
  return true;
}

// Store-release (STLR) must be serialized with the striped exclusive lock so
// a concurrent LL/SC compare-and-swap cannot overwrite it mid-update.
GPUVM_HD bool mem_excl_store(A64State& s, uint64_t va, unsigned size, uint64_t newv) {
  if (s.sys_mode) {
    if (size > 1u && ((unsigned)(va & 0xFFFULL) + size) > 0x1000u)
      return mem_write(s, va, size, newv);
    uint64_t pa = va;
    if (s.sctlr_el1 & 1ULL) {
      uint32_t dfsc = 0;
      if (!a64_translate(s, va, true, false, pa, dfsc)) {
        a64_data_abort(s, va, size, true, dfsc);
        s.trap = TRAP_EXC_HANDLED;
        return false;
      }
    }
    if (!pa_in_ram(s, pa, size)) return mem_write(s, va, size, newv);
    if (!s.smp_active) return pa_write(s, pa, size, newv);
    gpuvm_lock_stripe(pa);
    GPUVM_SYS_FENCE();
    bool ok = pa_write(s, pa, size, newv);
    gpuvm_unlock_stripe(pa);
    return ok;
  }
  if (!s.smp_active) return pa_write(s, va, size, newv);
  gpuvm_lock_stripe(va);
  GPUVM_SYS_FENCE();
  bool ok = pa_write(s, va, size, newv);
  gpuvm_unlock_stripe(va);
  return ok;
}

GPUVM_HD bool mem_write(A64State& s, uint64_t va, unsigned size, uint64_t v) {
  GPUVM_PROF_T0;
  s.prof_c_mem++;
  if (s.sys_mode && s.mmio_done && s.mmio_write && s.mmio_va == va &&
      s.mmio_size == size) {
    s.mmio_done = 0;
    GPUVM_PROF_TICK(s, prof_mem_cycles);
    return true;
  }
  if (s.sys_mode) {
    if (size > 1u && ((unsigned)(va & 0xFFFULL) + size) > 0x1000u)
      return mem_write1(s, va, size, v);  // crosses 4 KiB page
    uint64_t pa = va;
    if (s.sctlr_el1 & 1ULL) {
      uint32_t dfsc = 0;
      if (!a64_translate(s, va, true, false, pa, dfsc)) {
        a64_data_abort(s, va, size, true, dfsc);
        s.trap = TRAP_EXC_HANDLED;
        GPUVM_PROF_TICK(s, prof_mem_cycles);
        return false;
      }
    }
    if (pa_in_ram(s, pa, size)) {
      bool ok = pa_write(s, pa, size, v);
      GPUVM_PROF_TICK(s, prof_mem_cycles);
      return ok;
    }
    s.trap = TRAP_MMIO;
    s.mmio_va = va;
    s.mmio_pa = pa;
    s.mmio_size = size;
    s.mmio_write = 1;
    s.mmio_val = v;
    s.mmio_done = 0;
    GPUVM_PROF_TICK(s, prof_mem_cycles);
    return false;
  }
  bool ok = pa_write(s, va, size, v);
  GPUVM_PROF_TICK(s, prof_mem_cycles);
  return ok;
}

// ---------- registers / flags ----------

GPUVM_HD uint64_t read_gpr(const A64State& s, uint32_t r, bool use_sp, bool is64) {
  uint64_t v;
  if (r == 31) {
    v = use_sp ? read_sp(s) : 0ULL;
  } else {
    v = s.x[r];
  }
  return is64 ? v : (v & 0xFFFFFFFFULL);
}

GPUVM_HD void write_gpr(A64State& s, uint32_t r, uint64_t v, bool use_sp, bool is64) {
  if (!is64) v &= 0xFFFFFFFFULL;
  if (r == 31) {
    if (use_sp) write_sp(s, v); // WSP writes zero-extend to SP.
  } else {
    s.x[r] = v;
  }
}

GPUVM_HD void set_nzcv(A64State& s, uint32_t nzcv) { s.nzcv = nzcv & 0xFu; }

GPUVM_HD bool flag_n(const A64State& s) { return ((s.nzcv >> 3) & 1u) != 0; }
GPUVM_HD bool flag_z(const A64State& s) { return ((s.nzcv >> 2) & 1u) != 0; }
GPUVM_HD bool flag_c(const A64State& s) { return ((s.nzcv >> 1) & 1u) != 0; }
GPUVM_HD bool flag_v(const A64State& s) { return (s.nzcv & 1u) != 0; }

GPUVM_HD void set_logic_flags(A64State& s, uint64_t res, bool is64) {
  uint32_t sign = is64 ? (uint32_t)((res >> 63) & 1ULL) : (uint32_t)((res >> 31) & 1ULL);
  uint32_t zero = res == 0 ? 1u : 0u;
  s.nzcv = (sign << 3) | (zero << 2); // C=0, V=0
}

GPUVM_HD uint64_t add_with_carry(A64State& s, uint64_t a, uint64_t b, uint32_t carry_in, bool is64, bool setflags) {
  uint64_t res;
  bool carry;
  bool overflow;
  if (is64) {
    uint64_t sum = a + b;
    bool c1 = sum < a;
    res = sum + (uint64_t)carry_in;
    bool c2 = res < sum;
    carry = c1 || c2;
    overflow = ((((a ^ res) & (b ^ res)) >> 63) & 1ULL) != 0;
  } else {
    uint32_t a32 = (uint32_t)a;
    uint32_t b32 = (uint32_t)b;
    uint32_t sum = a32 + b32;
    bool c1 = sum < a32;
    uint32_t r32 = sum + (uint32_t)carry_in;
    bool c2 = r32 < sum;
    carry = c1 || c2;
    overflow = ((((a32 ^ r32) & (b32 ^ r32)) >> 31) & 1u) != 0;
    res = r32;
  }
  if (setflags) {
    uint32_t sign = is64 ? (uint32_t)((res >> 63) & 1ULL) : (uint32_t)((res >> 31) & 1ULL);
    uint32_t zero = res == 0 ? 1u : 0u;
    s.nzcv = (sign << 3) | (zero << 2) | ((carry ? 1u : 0u) << 1) | (overflow ? 1u : 0u);
  }
  return res;
}

GPUVM_HD uint64_t sub_with_carry(A64State& s, uint64_t a, uint64_t b, uint32_t carry_in, bool is64, bool setflags) {
  uint64_t mask = width_mask(is64);
  uint64_t nb = (~b) & mask;
  return add_with_carry(s, a & mask, nb, carry_in, is64, setflags);
}

GPUVM_HD uint64_t shift_value(uint64_t v, uint32_t type, uint32_t amount, bool is64) {
  unsigned width = is64 ? 64u : 32u;
  uint64_t mask = width_mask(is64);
  v &= mask;
  amount &= (is64 ? 63u : 31u);
  if (amount == 0) return v;
  switch (type & 3u) {
    case 0: // LSL
      return is64 ? (v << amount) : ((v << amount) & 0xFFFFFFFFULL);
    case 1: // LSR
      return v >> amount;
    case 2: // ASR
      if (is64) return (uint64_t)((int64_t)v >> amount);
      return (uint64_t)(uint32_t)((int32_t)(uint32_t)v >> amount);
    default: { // ROR
      unsigned r = amount % width;
      if (r == 0) return v;
      return ((v >> r) | (v << (width - r))) & mask;
    }
  }
}

GPUVM_HD uint64_t extend_value(uint64_t v, uint32_t option, bool is64) {
  uint64_t r;
  switch (option & 7u) {
    case 0: r = (uint64_t)(uint8_t)v; break;              // UXTB
    case 1: r = (uint64_t)(uint16_t)v; break;             // UXTH
    case 2: r = (uint64_t)(uint32_t)v; break;             // UXTW
    case 3: r = v; break;                                  // UXTX
    case 4: r = (uint64_t)(int64_t)(int8_t)v; break;      // SXTB
    case 5: r = (uint64_t)(int64_t)(int16_t)v; break;     // SXTH
    case 6: r = (uint64_t)(int64_t)(int32_t)v; break;     // SXTW
    default: r = v; break;                                 // SXTX
  }
  return is64 ? r : (r & 0xFFFFFFFFULL);
}

GPUVM_HD bool condition_holds(const A64State& s, uint32_t cond) {
  bool N = flag_n(s), Z = flag_z(s), C = flag_c(s), V = flag_v(s);
  bool res = false;
  switch ((cond >> 1) & 7u) {
    case 0: res = Z; break;                 // EQ / NE
    case 1: res = C; break;                 // CS / CC
    case 2: res = N; break;                 // MI / PL
    case 3: res = V; break;                 // VS / VC
    case 4: res = C && !Z; break;           // HI / LS
    case 5: res = (N == V); break;          // GE / LT
    case 6: res = (!Z) && (N == V); break;  // GT / LE
    default: res = true; break;             // AL / NV
  }
  if (cond & 1u) res = !res;
  return res;
}

// DecodeLogicalImmediate. Returns false if the encoding is reserved.
GPUVM_HD bool decode_logical_imm(uint32_t N, uint32_t immr, uint32_t imms, bool is64, uint64_t& imm) {
  uint64_t combined = ((uint64_t)N << 6) | (uint64_t)((~imms) & 0x3Fu);
  if (combined == 0) return false;
  int len = 63 - (int)clz64(combined);
  if (len < 1) return false;
  uint32_t levels = (1u << len) - 1u;
  uint32_t s_val = imms & levels;
  uint32_t r_val = immr & levels;
  if (s_val == levels) return false;
  uint32_t esize = 1u << len;
  if (!is64 && esize > 32) return false;
  uint64_t welem = ones(s_val + 1);
  uint64_t elem = ror_width(welem, r_val, esize);
  imm = replicate_bits(elem, esize, is64 ? 64u : 32u);
  return true;
}

// ---------- instruction execution ----------

// Encodes (op0, op1, CRn, CRm, op2) for compact MRS/MSR comparisons.
GPUVM_HD uint32_t sysreg_key(uint32_t op0, uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2) {
  return (op0 << 15) | (op1 << 12) | (crn << 8) | (crm << 4) | op2;
}

GPUVM_NOINLINE bool a64_step_simd_fp(A64State& s, uint32_t inst, uint64_t cur_pc) {
  s.prof_c_simd++;
#define GV_UNDEF() do {                                                                   \
    if (s.sys_mode) {                                                                     \
      s.undef_pc = cur_pc;                                                                \
      s.undef_inst = inst;                                                                \
      s.undef_count++;                                                                    \
      a64_deliver(s, 0, (1u << 25), 0, cur_pc);                                           \
      return true;                                                                        \
    }                                                                                     \
    s.pc = cur_pc;                                                                        \
    s.trap = TRAP_UNDEFINED;                                                              \
    s.trap_imm = inst;                                                                    \
    return false;                                                                         \
  } while (0)
#define GV_FAULT(addr) do {                                                               \
    if (s.trap == TRAP_EXC_HANDLED) {                                                     \
      s.trap = TRAP_NONE;                                                                 \
      return false;                                                                       \
    }                                                                                     \
    if (s.trap == TRAP_MMIO) {                                                            \
      s.pc = cur_pc;                                                                      \
      return false;                                                                       \
    }                                                                                     \
    s.pc = cur_pc;                                                                        \
    s.trap = TRAP_MEMFAULT;                                                               \
    s.fault_addr = (addr);                                                                \
    return false;                                                                         \
  } while (0)
  // SIMD&FP load register (literal): bits 29-27 = 011, bit 26 = 1.
  if ((inst & 0x3F000000u) == 0x1C000000u && (((inst >> 30) & 3u) <= 1u)) {
    uint32_t opc = (inst >> 30) & 3u;
    uint64_t off = sext((uint64_t)((inst >> 5) & 0x7FFFFu) << 2, 21);
    uint32_t rt = inst & 0x1Fu;
    uint64_t addr = cur_pc + off;
    uint64_t raw = 0;
    if (opc == 1) { // LDR Dt
      if (!mem_read(s, addr, 8, raw)) GV_FAULT(addr);
      s.vlo[rt] = raw;
      s.vhi[rt] = 0;
    } else if (opc == 0) { // LDR St
      if (!mem_read(s, addr, 4, raw)) GV_FAULT(addr);
      s.vlo[rt] = raw & 0xFFFFFFFFULL;
      s.vhi[rt] = 0;
    } else {
      GV_UNDEF();
    }
    return true;
  }

  // SIMD&FP load/store register pair (S/D/Q): bits 29-25 = 10110.
  if ((inst & 0x3E000000u) == 0x2C000000u) {
    uint32_t opc = (inst >> 30) & 3u;
    if (opc == 3u) GV_UNDEF();
    unsigned elemsize = 4u << opc; // 0=S(4), 1=D(8), 2=Q(16)
    bool L = ((inst >> 22) & 1u) != 0;
    uint32_t mode = (inst >> 23) & 3u;
    uint32_t rt2 = (inst >> 10) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rt = inst & 0x1Fu;
    int64_t imm7 = (int64_t)sext((inst >> 15) & 0x7F, 7);
    int64_t offset = imm7 * (int64_t)elemsize;
    uint64_t base = read_gpr(s, rn, true, true);
    uint64_t addr = base + (uint64_t)offset;
    uint64_t access_addr = (mode == 1) ? base : addr;
    if (L) {
      if (opc == 2u) { // two Q registers
        uint64_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
        if (!mem_read(s, access_addr, 8, a_lo) ||
            !mem_read(s, access_addr + 8, 8, a_hi) ||
            !mem_read(s, access_addr + 16, 8, b_lo) ||
            !mem_read(s, access_addr + 24, 8, b_hi)) {
          GV_FAULT(access_addr);
        }
        s.vlo[rt] = a_lo;
        s.vhi[rt] = a_hi;
        s.vlo[rt2] = b_lo;
        s.vhi[rt2] = b_hi;
      } else if (opc == 1u) { // two D registers
        uint64_t a = 0, b = 0;
        if (!mem_read(s, access_addr, 8, a) || !mem_read(s, access_addr + 8, 8, b))
          GV_FAULT(access_addr);
        s.vlo[rt] = a;
        s.vhi[rt] = 0;
        s.vlo[rt2] = b;
        s.vhi[rt2] = 0;
      } else { // two S registers
        uint64_t a = 0, b = 0;
        if (!mem_read(s, access_addr, 4, a) || !mem_read(s, access_addr + 4, 4, b))
          GV_FAULT(access_addr);
        s.vlo[rt] = a & 0xFFFFFFFFULL;
        s.vhi[rt] = 0;
        s.vlo[rt2] = b & 0xFFFFFFFFULL;
        s.vhi[rt2] = 0;
      }
    } else {
      if (opc == 2u) {
        if (!mem_write(s, access_addr, 8, s.vlo[rt]) ||
            !mem_write(s, access_addr + 8, 8, s.vhi[rt]) ||
            !mem_write(s, access_addr + 16, 8, s.vlo[rt2]) ||
            !mem_write(s, access_addr + 24, 8, s.vhi[rt2])) {
          GV_FAULT(access_addr);
        }
      } else if (opc == 1u) {
        if (!mem_write(s, access_addr, 8, s.vlo[rt]) ||
            !mem_write(s, access_addr + 8, 8, s.vlo[rt2])) {
          GV_FAULT(access_addr);
        }
      } else {
        if (!mem_write(s, access_addr, 4, s.vlo[rt] & 0xFFFFFFFFULL) ||
            !mem_write(s, access_addr + 4, 4, s.vlo[rt2] & 0xFFFFFFFFULL)) {
          GV_FAULT(access_addr);
        }
      }
    }
    if (mode == 1) {
      write_gpr(s, rn, base + (uint64_t)offset, true, true);
    } else if (mode == 3) {
      write_gpr(s, rn, addr, true, true);
    }
    return true;
  }

  // SIMD&FP load/store register (B/H/S/D/Q): bits 29-27 = 111, bit 26 = 1.
  if ((inst & 0x3E000000u) == 0x3C000000u) {
    uint32_t size = (inst >> 30) & 3u;
    uint32_t opc = (inst >> 22) & 3u;
    uint32_t rt = inst & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    unsigned eff = size | ((opc & 2u) << 1); // 0=B 1=H 2=S 3=D 4=Q
    if (eff > 4u) GV_UNDEF();
    bool is_store = ((opc & 1u) == 0u);
    unsigned nbytes = (eff == 4u) ? 16u : (1u << eff);
    unsigned scale = eff;
    uint64_t base = read_gpr(s, rn, true, true);
    uint64_t addr = base;
    uint64_t access_addr = base;
    bool writeback = false;
    uint64_t wb_val = base;
    if (((inst >> 24) & 3u) == 1u) {
      uint64_t imm12 = (inst >> 10) & 0xFFFu;
      addr = base + (imm12 << scale);
      access_addr = addr;
    } else if (((inst >> 24) & 3u) == 0u && (((inst >> 21) & 1u) == 0u)) {
      uint32_t idx_mode = (inst >> 10) & 3u;
      uint64_t off = sext((inst >> 12) & 0x1FF, 9);
      addr = base + off;
      access_addr = (idx_mode == 1u) ? base : addr;
      if (idx_mode == 1u) { writeback = true; wb_val = base + off; }
      else if (idx_mode == 3u) { writeback = true; wb_val = addr; }
    } else if (((inst >> 24) & 3u) == 0u && (((inst >> 21) & 1u) != 0u)) {
      uint32_t rm = (inst >> 16) & 0x1Fu;
      uint32_t option = (inst >> 13) & 7u;
      bool scaled = ((inst >> 12) & 1u) != 0;
      uint64_t idx = extend_value(read_gpr(s, rm, false, true), option, true);
      if (scaled) idx <<= scale;
      addr = base + idx;
      access_addr = addr;
    } else {
      GV_UNDEF();
    }
    if (!is_store) {
      if (eff == 4u) {
        uint64_t lo = 0, hi = 0;
        if (!mem_read(s, access_addr, 8, lo) || !mem_read(s, access_addr + 8, 8, hi)) {
          GV_FAULT(access_addr);
        }
        s.vlo[rt] = lo;
        s.vhi[rt] = hi;
      } else {
        uint64_t raw = 0;
        if (!mem_read(s, access_addr, nbytes, raw)) GV_FAULT(access_addr);
        s.vlo[rt] = raw & ones(nbytes * 8u);
        s.vhi[rt] = 0;
      }
    } else {
      if (eff == 4u) {
        if (!mem_write(s, access_addr, 8, s.vlo[rt]) ||
            !mem_write(s, access_addr + 8, 8, s.vhi[rt])) {
          GV_FAULT(access_addr);
        }
      } else {
        uint64_t raw = s.vlo[rt] & ones(nbytes * 8u);
        if (!mem_write(s, access_addr, nbytes, raw)) GV_FAULT(access_addr);
      }
    }
    if (writeback) write_gpr(s, rn, wb_val, true, true);
    return true;
  }

  // FMOV between GPR and the top half of a Q register (d[1]).
  if ((inst & 0xFFE0FC00u) == 0x9EA00000u) {
    bool to_fp = ((inst >> 16) & 1u) != 0;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (to_fp) s.vhi[rd] = read_gpr(s, rn, false, true);
    else write_gpr(s, rd, s.vhi[rn], false, true);
    return true;
  }

  // FMOV between GPR and FP scalar registers.
  if ((inst & 0x7F3E0000u) == 0x1E260000u &&
      (((inst >> 31) & 1u) == (((inst >> 22) & 1u)))) {
    bool is_d = (inst >> 22) & 1u;
    bool to_fp = ((inst >> 16) & 1u) != 0;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (to_fp) {
      if (is_d) {
        s.vlo[rd] = read_gpr(s, rn, false, true);
      } else {
        s.vlo[rd] = (uint64_t)(uint32_t)read_gpr(s, rn, false, false);
      }
      s.vhi[rd] = 0;
    } else {
      if (is_d) write_gpr(s, rd, s.vlo[rn], false, true);
      else write_gpr(s, rd, (uint64_t)(uint32_t)s.vlo[rn], false, false);
    }
    return true;
  }

  // Scalar FP arithmetic (2 source): FADD/FSUB/FMUL/FDIV/FMAX/FMIN/FMAXNM/FMINNM.
  if ((inst & 0xFF200C00u) == 0x1E200800u) {
    bool is_d = (inst >> 22) & 1u;
    uint32_t opcode = (inst >> 12) & 0xFu;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (is_d) {
      double a = read_fp_d(s, rn), b = read_fp_d(s, rm), res = 0.0;
      if (opcode == 0) res = a * b;
      else if (opcode == 1) res = a / b;
      else if (opcode == 2) res = a + b;
      else if (opcode == 3) res = a - b;
      else if (opcode == 4) res = (a > b) ? a : b;
      else if (opcode == 5) res = (a < b) ? a : b;
      else if (opcode == 6) res = (a > b) ? a : b;
      else if (opcode == 7) res = (a < b) ? a : b;
      else GV_UNDEF();
      write_fp_d(s, rd, res);
    } else {
      float a = read_fp_s(s, rn), b = read_fp_s(s, rm), res = 0.0f;
      if (opcode == 0) res = a * b;
      else if (opcode == 1) res = a / b;
      else if (opcode == 2) res = a + b;
      else if (opcode == 3) res = a - b;
      else if (opcode == 4) res = (a > b) ? a : b;
      else if (opcode == 5) res = (a < b) ? a : b;
      else if (opcode == 6) res = (a > b) ? a : b;
      else if (opcode == 7) res = (a < b) ? a : b;
      else GV_UNDEF();
      write_fp_s(s, rd, res);
    }
    return true;
  }

  // Scalar FP fused multiply-add: FMADD/FMSUB/FNMADD/FNMSUB.
  if ((inst & 0xFF800000u) == 0x1F000000u) {
    bool is_d = (inst >> 22) & 1u;
    bool o1 = ((inst >> 21) & 1u) != 0;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    bool o0 = ((inst >> 15) & 1u) != 0;
    uint32_t ra = (inst >> 10) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (is_d) {
      double a = read_fp_d(s, rn), b = read_fp_d(s, rm), c = read_fp_d(s, ra);
      double p = a * b;
      double res = o0 ? (c - p) : (c + p);
      if (o1) res = -res;
      write_fp_d(s, rd, res);
    } else {
      float a = read_fp_s(s, rn), b = read_fp_s(s, rm), c = read_fp_s(s, ra);
      float p = a * b;
      float res = o0 ? (c - p) : (c + p);
      if (o1) res = -res;
      write_fp_s(s, rd, res);
    }
    return true;
  }

  // FCMP/FCMpe (register or #0.0).
  if ((inst & 0xFF20FC07u) == 0x1E202000u) {
    bool is_d = (inst >> 22) & 1u;
    bool cmp_zero = ((inst >> 3) & 1u) != 0;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    bool unordered, equal, less;
    if (is_d) {
      double a = read_fp_d(s, rn);
      double b = cmp_zero ? 0.0 : read_fp_d(s, rm);
      unordered = (a != a) || (b != b);
      equal = !unordered && (a == b);
      less = !unordered && (a < b);
    } else {
      float a = read_fp_s(s, rn);
      float b = cmp_zero ? 0.0f : read_fp_s(s, rm);
      unordered = (a != a) || (b != b);
      equal = !unordered && (a == b);
      less = !unordered && (a < b);
    }
    uint32_t nzcv;
    if (unordered) nzcv = 0x3u;      // C=1,V=1
    else if (equal) nzcv = 0x6u;     // Z=1,C=1
    else if (less) nzcv = 0x8u;      // N=1
    else nzcv = 0x2u;                // greater: C=1
    set_nzcv(s, nzcv);
    return true;
  }

  // FCCMP / FCCMPE (scalar FP conditional compare).
  if ((inst & 0xFF200C00u) == 0x1E200400u) {
    bool is_d = (inst >> 22) & 1u;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t cond = (inst >> 12) & 0xFu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t imm = inst & 0xFu;
    if (!condition_holds(s, cond)) {
      set_nzcv(s, imm);
      return true;
    }
    bool unordered, equal, less;
    if (is_d) {
      double a = read_fp_d(s, rn), b = read_fp_d(s, rm);
      unordered = (a != a) || (b != b);
      equal = !unordered && (a == b);
      less = !unordered && (a < b);
    } else {
      float a = read_fp_s(s, rn), b = read_fp_s(s, rm);
      unordered = (a != a) || (b != b);
      equal = !unordered && (a == b);
      less = !unordered && (a < b);
    }
    uint32_t nzcv;
    if (unordered) nzcv = 0x3u;
    else if (equal) nzcv = 0x6u;
    else if (less) nzcv = 0x8u;
    else nzcv = 0x2u;
    set_nzcv(s, nzcv);
    return true;
  }

  // FCSEL.
  if ((inst & 0xFF200C00u) == 0x1E200C00u) {
    bool is_d = (inst >> 22) & 1u;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t cond = (inst >> 12) & 0xFu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    uint64_t raw = condition_holds(s, cond) ? s.vlo[rn] : s.vlo[rm];
    s.vlo[rd] = is_d ? raw : (raw & 0xFFFFFFFFULL);
    s.vhi[rd] = 0;
    return true;
  }

  // Scalar FP 1-source: FABS/FNEG/FSQRT/FCVT(S<->D).
  if ((inst & 0xFF207C00u) == 0x1E204000u) {
    bool is_d = (inst >> 22) & 1u;
    uint32_t opcode = (inst >> 15) & 0x3Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (opcode == 0) { // FMOV register
      if (is_d) { s.vlo[rd] = s.vlo[rn]; s.vhi[rd] = 0; }
      else { s.vlo[rd] = s.vlo[rn] & 0xFFFFFFFFULL; s.vhi[rd] = 0; }
    } else if (opcode == 1) { // FABS
      if (is_d) { s.vlo[rd] = s.vlo[rn] & 0x7FFFFFFFFFFFFFFFULL; s.vhi[rd] = 0; }
      else { s.vlo[rd] = (uint64_t)((uint32_t)s.vlo[rn] & 0x7FFFFFFFu); s.vhi[rd] = 0; }
    } else if (opcode == 2) { // FNEG
      if (is_d) { s.vlo[rd] = s.vlo[rn] ^ 0x8000000000000000ULL; s.vhi[rd] = 0; }
      else { s.vlo[rd] = (uint64_t)((uint32_t)s.vlo[rn] ^ 0x80000000u); s.vhi[rd] = 0; }
    } else if (opcode == 3) { // FSQRT
      if (is_d) write_fp_d(s, rd, GPUVM_FP_SQRT(read_fp_d(s, rn)));
      else write_fp_s(s, rd, GPUVM_FP_SQRTF(read_fp_s(s, rn)));
    } else if (opcode == 4) { // FCVT Sd, Dn
      if (!is_d) GV_UNDEF();
      write_fp_s(s, rd, (float)read_fp_d(s, rn));
    } else if (opcode == 5) { // FCVT Dd, Sn
      if (is_d) GV_UNDEF();
      write_fp_d(s, rd, (double)read_fp_s(s, rn));
    } else if (opcode >= 8 && opcode <= 15) {
      // FRINTN (=8), FRINTP (9), FRINTM (10), FRINTZ (11), FRINTA (12),
      // FRINTX (14), FRINTI (15).
      if (is_d) {
        double v = read_fp_d(s, rn), r;
        if (opcode == 12) r = round_fp_away(v);
        else if (opcode == 14 || opcode == 15) r = round_fp_rmode(v, 0);
        else r = round_fp_rmode(v, opcode - 8);
        write_fp_d(s, rd, r);
      } else {
        float v = read_fp_s(s, rn);
        double r;
        if (opcode == 12) r = round_fp_away((double)v);
        else if (opcode == 14 || opcode == 15) r = round_fp_rmode((double)v, 0);
        else r = round_fp_rmode((double)v, opcode - 8);
        write_fp_s(s, rd, (float)r);
      }
    } else {
      GV_UNDEF();
    }
    return true;
  }

  // FMOV (scalar, immediate): 0 0 0 11110 ft 1 imm8 100 00000 Rd.
  if ((inst & 0xFF201FE0u) == 0x1E201000u) {
    uint32_t ft = (inst >> 22) & 3u;
    uint32_t imm8 = (inst >> 13) & 0xFFu;
    uint32_t rd = inst & 0x1Fu;
    uint64_t sign = (uint64_t)((imm8 >> 7) & 1u);
    uint64_t b6 = (uint64_t)((imm8 >> 6) & 1u);
    uint64_t frac = (uint64_t)(imm8 & 0x3Fu);
    if (ft == 0) { // single
      uint32_t bits = (uint32_t)((sign << 31) | ((~b6 & 1u) << 30) |
                                 ((b6 ? 0x1Fu : 0u) << 25) | (frac << 19));
      float f;
      __builtin_memcpy(&f, &bits, 4);
      write_fp_s(s, rd, f);
    } else if (ft == 1) { // double
      uint64_t bits = (sign << 63) | ((~b6 & 1ULL) << 62) |
                      ((b6 ? 0xFFULL : 0ULL) << 54) | (frac << 48);
      double d;
      __builtin_memcpy(&d, &bits, 8);
      write_fp_d(s, rd, d);
    } else if (ft == 3) { // half
      uint16_t bits = (uint16_t)((sign << 15) | ((~b6 & 1u) << 14) |
                                 ((b6 ? 0x7u : 0u) << 11) |
                                 ((uint16_t)(imm8 & 0x3Fu) << 5));
      s.vlo[rd] = bits;
      s.vhi[rd] = 0;
    } else {
      GV_UNDEF();
    }
    return true;
  }

  // FP<->integer conversions (SCVTF/UCVTF/FCVTZS/FCVTZU/FCVTAS/FCVTAU...).
  if ((inst & 0x7FA0FC00u) == 0x1E200000u) {
    bool sf = (inst >> 31) & 1u;
    bool is_d = (inst >> 22) & 1u;
    uint32_t rmode = (inst >> 19) & 3u;
    uint32_t opcode = (inst >> 16) & 7u;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (opcode == 2 || opcode == 3) { // SCVTF / UCVTF
      if (opcode == 2) {
        int64_t iv = sf ? (int64_t)read_gpr(s, rn, false, true)
                        : (int64_t)(int32_t)(uint32_t)read_gpr(s, rn, false, false);
        double dv = (double)iv;
        if (sf) dv = (double)iv; // exact for tests
        if (is_d) write_fp_d(s, rd, dv);
        else write_fp_s(s, rd, (float)dv);
      } else {
        uint64_t uv = read_gpr(s, rn, false, sf);
        double dv = (double)uv;
        if (is_d) write_fp_d(s, rd, dv);
        else write_fp_s(s, rd, (float)dv);
      }
      return true;
    }
    bool is_signed = (opcode == 0 || opcode == 4);
    bool is_unsigned = (opcode == 1 || opcode == 5);
    if (!is_signed && !is_unsigned) GV_UNDEF();
    double v = is_d ? read_fp_d(s, rn) : (double)read_fp_s(s, rn);
    double rounded;
    if (opcode == 4 || opcode == 5) rounded = round_fp_away(v);
    else rounded = round_fp_rmode(v, rmode);
    if (is_signed) {
      int64_t iv = (int64_t)rounded;
      if (sf) write_gpr(s, rd, (uint64_t)iv, false, true);
      else write_gpr(s, rd, (uint64_t)(uint32_t)(int32_t)iv, false, false);
    } else {
      uint64_t uv = (rounded <= 0.0) ? 0ULL : (uint64_t)rounded;
      if (sf) write_gpr(s, rd, uv, false, true);
      else write_gpr(s, rd, (uint64_t)(uint32_t)uv, false, false);
    }
    return true;
  }

  // AdvSIMD three different (widening / narrowing long):
  // 0 Q U 0 1110 size 1 Rm opcode 00 Rn Rd.
  if ((inst & 0x9F200C00u) == 0x0E200000u) {
    bool Q = ((inst >> 30) & 1u) != 0;
    bool U = ((inst >> 29) & 1u) != 0;
    uint32_t size = (inst >> 22) & 3u;
    uint32_t opcode = (inst >> 12) & 0xFu;
    uint32_t rm = (inst >> 16) & 31u;
    uint32_t rn = (inst >> 5) & 31u;
    uint32_t rd = inst & 31u;
    if (size == 3u) GV_UNDEF();
    unsigned bits = 8u << size;
    unsigned dbits = bits * 2u;
    unsigned elems = 64u / bits;
    uint64_t out_lo = 0, out_hi = 0;
    if (opcode == 0x0u || opcode == 0x2u || opcode == 0x5u || opcode == 0x7u ||
        opcode == 0x8u || opcode == 0xau || opcode == 0xcu) {
      // long operations: narrow source half (selected by Q) -> 128-bit wide.
      unsigned base = Q ? elems : 0u;
      uint64_t av[8], bv[8];
      for (unsigned i = 0; i < elems; ++i) {
        av[i] = vec_get_lane(s, rn, base + i, bits);
        bv[i] = vec_get_lane(s, rm, base + i, bits);
      }
      for (unsigned i = 0; i < elems; ++i) {
        uint64_t a = av[i], b = bv[i], r = 0;
        if (opcode == 0x0u || opcode == 0x2u) { // SADDL/UADDL, SSUBL/USUBL
          if (U) r = (opcode == 0x0u) ? (a + b) : (a - b);
          else {
            int64_t sa = (int64_t)sext(a, bits), sb = (int64_t)sext(b, bits);
            r = (opcode == 0x0u) ? (uint64_t)(sa + sb) : (uint64_t)(sa - sb);
          }
        } else if (opcode == 0x5u || opcode == 0x7u) { // SABAL/UABAL, SABDL/UABDL
          uint64_t diff;
          if (U) diff = (a > b) ? (a - b) : (b - a);
          else {
            int64_t sa = (int64_t)sext(a, bits), sb = (int64_t)sext(b, bits);
            int64_t d = sa - sb;
            diff = (d < 0) ? (uint64_t)(-d) : (uint64_t)d;
          }
          if (opcode == 0x5u) diff += vec_get_lane(s, rd, i, dbits);
          r = diff;
        } else if (opcode == 0x8u || opcode == 0xau || opcode == 0xcu) {
          // SMLAL/UMLAL, SMLSL/UMLSL, SMULL/UMULL
          uint64_t prod;
          if (U) prod = a * b;
          else prod = (uint64_t)((int64_t)sext(a, bits) * (int64_t)sext(b, bits));
          if (opcode == 0x8u) prod += vec_get_lane(s, rd, i, dbits);
          else if (opcode == 0xau) prod = vec_get_lane(s, rd, i, dbits) - prod;
          r = prod;
        }
        unsigned off = i * dbits;
        if (off < 64u) out_lo |= (r & ones(dbits)) << off;
        else out_hi |= (r & ones(dbits)) << (off - 64u);
      }
      s.vlo[rd] = out_lo;
      s.vhi[rd] = out_hi;
      return true;
    }
    if (opcode == 0x1u || opcode == 0x3u) {
      // SADDW/UADDW, SSUBW/USUBW: wide destination lanes +/- widened narrow Vm half.
      unsigned base = Q ? elems : 0u;
      uint64_t bv[8];
      for (unsigned i = 0; i < elems; ++i) bv[i] = vec_get_lane(s, rm, base + i, bits);
      for (unsigned i = 0; i < elems; ++i) {
        uint64_t a = vec_get_lane(s, rn, i, dbits);
        uint64_t b = bv[i];
        uint64_t wb = U ? b : (uint64_t)sext(b, bits);
        uint64_t r = (opcode == 0x1u) ? (a + wb) : (a - wb);
        unsigned off = i * dbits;
        if (off < 64u) out_lo |= (r & ones(dbits)) << off;
        else out_hi |= (r & ones(dbits)) << (off - 64u);
      }
      s.vlo[rd] = out_lo;
      s.vhi[rd] = out_hi;
      return true;
    }
    if (opcode == 0x4u || opcode == 0x6u) {
      // ADDHN/RADDHN, SUBHN/RSUBHN: 128-bit source -> narrow half (Q).
      unsigned lanes = 128u / dbits;
      bool round = U;
      out_lo = Q ? s.vlo[rd] : 0ULL;
      out_hi = 0ULL;
      for (unsigned i = 0; i < lanes; ++i) {
        uint64_t a = vec_get_lane(s, rn, i, dbits);
        uint64_t b = vec_get_lane(s, rm, i, dbits);
        __int128 val;
        if (opcode == 0x4u) {
          val = (__int128)a + (__int128)b;
        } else {
          val = (__int128)(int64_t)sext(a, dbits) - (__int128)(int64_t)sext(b, dbits);
        }
        if (round) val += ((__int128)1) << (bits - 1u);
        uint64_t r = ((uint64_t)(val >> bits)) & ones(bits);
        unsigned off = (Q ? 64u : 0u) + i * bits;
        if (off < 64u) out_lo |= r << off;
        else out_hi |= r << (off - 64u);
      }
      s.vlo[rd] = out_lo;
      s.vhi[rd] = out_hi;
      return true;
    }
    GV_UNDEF();
  }

  // Advanced SIMD three same (integer): 0 Q U 01110 size 1 Rm opcode 1 Rn Rd.
  if ((inst & 0x9F200400u) == 0x0E200400u) {
    bool Q = ((inst >> 30) & 1u) != 0;
    bool U = ((inst >> 29) & 1u) != 0;
    uint32_t size = (inst >> 22) & 3u;
    uint32_t opcode = (inst >> 11) & 0x1Fu;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;

    if (opcode == 0x03u) { // AND/BIC/ORR/ORN/EOR/BSL/BIT/BIF
      unsigned sel = size + (U ? 4u : 0u);
      uint64_t a = s.vlo[rn], b = s.vlo[rm], d = s.vlo[rd];
      uint64_t ah = s.vhi[rn], bh = s.vhi[rm], dh = s.vhi[rd];
      uint64_t rlo = 0, rhi = 0;
      switch (sel) {
        case 0: rlo = a & b; rhi = ah & bh; break;
        case 1: rlo = a & ~b; rhi = ah & ~bh; break;
        case 2: rlo = a | b; rhi = ah | bh; break;
        case 3: rlo = a | ~b; rhi = ah | ~bh; break;
        case 4: rlo = a ^ b; rhi = ah ^ bh; break;
        case 5: // BSL: (Vd & Vn) | (~Vd & Vm)
          rlo = (d & a) | (~d & b); rhi = (dh & ah) | (~dh & bh); break;
        case 6: // BIT: (Vm & Vn) | (~Vm & Vd)
          rlo = (b & a) | (~b & d); rhi = (bh & ah) | (~bh & dh); break;
        default: // BIF: (Vm & Vd) | (~Vm & Vn)
          rlo = (b & d) | (~b & a); rhi = (bh & dh) | (~bh & ah); break;
      }
      s.vlo[rd] = rlo;
      s.vhi[rd] = Q ? rhi : 0;
      return true;
    }

    if (opcode == 0x14u || opcode == 0x15u || opcode == 0x17u) {
      // Pairwise SMAXP/UMAXP, SMINP/UMINP, ADDP.
      if (opcode == 0x17u) {
        if (U || (size == 3u && !Q)) GV_UNDEF();
      } else {
        if (size == 3u) GV_UNDEF();
      }
      unsigned bits = 8u << size;
      unsigned full_lanes = 128u / bits;
      unsigned count = Q ? full_lanes : (full_lanes / 2u);
      unsigned half = count / 2u;
      uint64_t mask = ones(bits);
      // Compute into temporaries first: rd may alias rn/rm, and the upper
      // half is written while later pairs still need the original input.
      uint64_t out_lo = 0, out_hi = 0;
      for (unsigned i = 0; i < half; ++i) {
        uint64_t a0 = vec_get_lane(s, rn, 2 * i, bits);
        uint64_t a1 = vec_get_lane(s, rn, 2 * i + 1, bits);
        uint64_t b0 = vec_get_lane(s, rm, 2 * i, bits);
        uint64_t b1 = vec_get_lane(s, rm, 2 * i + 1, bits);
        uint64_t ra, rb;
        if (opcode == 0x17u) {
          ra = (a0 + a1) & mask;
          rb = (b0 + b1) & mask;
        } else if (opcode == 0x14u) {
          if (U) {
            ra = a0 > a1 ? a0 : a1;
            rb = b0 > b1 ? b0 : b1;
          } else {
            int64_t x = (int64_t)sext(a0, bits), y = (int64_t)sext(a1, bits);
            int64_t u = (int64_t)sext(b0, bits), v = (int64_t)sext(b1, bits);
            ra = (uint64_t)(x > y ? x : y) & mask;
            rb = (uint64_t)(u > v ? u : v) & mask;
          }
        } else {
          if (U) {
            ra = a0 < a1 ? a0 : a1;
            rb = b0 < b1 ? b0 : b1;
          } else {
            int64_t x = (int64_t)sext(a0, bits), y = (int64_t)sext(a1, bits);
            int64_t u = (int64_t)sext(b0, bits), v = (int64_t)sext(b1, bits);
            ra = (uint64_t)(x < y ? x : y) & mask;
            rb = (uint64_t)(u < v ? u : v) & mask;
          }
        }
        unsigned off_a = i * bits;
        if (off_a < 64u) out_lo |= (ra & mask) << off_a;
        else out_hi |= (ra & mask) << (off_a - 64u);
        unsigned off_b = (half + i) * bits;
        if (off_b < 64u) out_lo |= (rb & mask) << off_b;
        else out_hi |= (rb & mask) << (off_b - 64u);
      }
      s.vlo[rd] = out_lo;
      s.vhi[rd] = Q ? out_hi : 0;
      return true;
    }

    // Validation rules mirroring the ARM ARM.
    if (opcode == 0x13u && U && size != 0u) GV_UNDEF();
    bool listed = (opcode == 0x00u || opcode == 0x02u || opcode == 0x04u ||
                   opcode == 0x0cu || opcode == 0x0du || opcode == 0x0eu ||
                   opcode == 0x0fu || opcode == 0x12u || opcode == 0x13u);
    if (listed && size == 3u) GV_UNDEF();
    if (opcode == 0x16u && (size == 0u || size == 3u)) GV_UNDEF();
    if (opcode >= 0x18u) GV_UNDEF(); // FP three-same not implemented here
    if (!listed && size == 3u && !Q) GV_UNDEF();

    unsigned bits = 8u << size;
    unsigned full_lanes = 128u / bits;
    unsigned lanes = Q ? full_lanes : (full_lanes / 2u);
    uint64_t mask = ones(bits);
    for (unsigned i = 0; i < lanes; ++i) {
      uint64_t a = vec_get_lane(s, rn, i, bits);
      uint64_t b = vec_get_lane(s, rm, i, bits);
      uint64_t r = 0;
      switch (opcode) {
        case 0x00u: { // SHADD / UHADD
          if (U) {
            uint64_t sum = a + b;
            uint64_t lost = (sum < a) ? (1ULL << (bits - 1)) : 0ULL;
            r = ((sum >> 1) | lost) & mask;
          } else {
            int64_t s = (int64_t)sext(a, bits) + (int64_t)sext(b, bits);
            r = (uint64_t)(s >> 1) & mask;
          }
          break;
        }
        case 0x01u: { // SQADD / UQADD
          if (U) {
            uint64_t sum = a + b;
            r = (sum > mask || sum < a) ? mask : sum;
          } else {
            int64_t s = (int64_t)sext(a, bits) + (int64_t)sext(b, bits);
            int64_t lo = -(int64_t)(1ULL << (bits - 1));
            int64_t hi = (int64_t)((1ULL << (bits - 1)) - 1ULL);
            if (s < lo) s = lo;
            if (s > hi) s = hi;
            r = (uint64_t)s & mask;
          }
          break;
        }
        case 0x02u: { // SRHADD / URHADD
          if (U) {
            uint64_t sum = a + b + 1ULL;
            uint64_t lost = (sum < a || (sum == 0 && a == mask && b == mask)) ? (1ULL << (bits - 1)) : 0ULL;
            if (sum < a) lost = 1ULL << (bits - 1);
            else if (a + b > mask && sum <= a) lost = 1ULL << (bits - 1);
            r = ((sum >> 1) | lost) & mask;
          } else {
            int64_t s = (int64_t)sext(a, bits) + (int64_t)sext(b, bits) + 1;
            r = (uint64_t)(s >> 1) & mask;
          }
          break;
        }
        case 0x04u: { // SHSUB / UHSUB
          if (U) {
            int64_t s = (int64_t)a - (int64_t)b;
            r = (uint64_t)(s >> 1) & mask;
          } else {
            int64_t s = (int64_t)sext(a, bits) - (int64_t)sext(b, bits);
            r = (uint64_t)(s >> 1) & mask;
          }
          break;
        }
        case 0x05u: { // SQSUB / UQSUB
          if (U) {
            r = (a < b) ? 0ULL : (a - b);
          } else {
            int64_t s = (int64_t)sext(a, bits) - (int64_t)sext(b, bits);
            int64_t lo = -(int64_t)(1ULL << (bits - 1));
            int64_t hi = (int64_t)((1ULL << (bits - 1)) - 1ULL);
            if (s < lo) s = lo;
            if (s > hi) s = hi;
            r = (uint64_t)s & mask;
          }
          break;
        }
        case 0x06u: { // CMGT / CMHI
          bool cmp = U ? (a > b) : ((int64_t)sext(a, bits) > (int64_t)sext(b, bits));
          r = cmp ? mask : 0ULL;
          break;
        }
        case 0x07u: { // CMGE / CMHS
          bool cmp = U ? (a >= b) : ((int64_t)sext(a, bits) >= (int64_t)sext(b, bits));
          r = cmp ? mask : 0ULL;
          break;
        }
        case 0x08u: { // SSHL / USHL
          int32_t sh = (int32_t)(int8_t)(b & 0xFFu);
          if (sh >= 0) {
            if ((uint32_t)sh >= bits) r = 0;
            else r = (a << sh) & mask;
          } else {
            uint32_t rs = (uint32_t)(-sh);
            if (rs >= bits) {
              if (!U && (sext(a, bits) >> (bits - 1))) r = mask;
              else r = 0;
            } else if (U) {
              r = (a >> rs) & mask;
            } else {
              r = (uint64_t)((int64_t)sext(a, bits) >> rs) & mask;
            }
          }
          break;
        }
        case 0x0cu: { // SMAX / UMAX
          if (U) r = a > b ? a : b;
          else {
            int64_t x = (int64_t)sext(a, bits), y = (int64_t)sext(b, bits);
            r = (uint64_t)(x > y ? x : y) & mask;
          }
          break;
        }
        case 0x0du: { // SMIN / UMIN
          if (U) r = a < b ? a : b;
          else {
            int64_t x = (int64_t)sext(a, bits), y = (int64_t)sext(b, bits);
            r = (uint64_t)(x < y ? x : y) & mask;
          }
          break;
        }
        case 0x0eu: { // SABD / UABD
          if (U) r = a > b ? (a - b) : (b - a);
          else {
            int64_t x = (int64_t)sext(a, bits), y = (int64_t)sext(b, bits);
            r = (uint64_t)(x > y ? x - y : y - x) & mask;
          }
          break;
        }
        case 0x0fu: { // SABA / UABA
          uint64_t acc = vec_get_lane(s, rd, i, bits);
          uint64_t d;
          if (U) d = a > b ? (a - b) : (b - a);
          else {
            int64_t x = (int64_t)sext(a, bits), y = (int64_t)sext(b, bits);
            d = (uint64_t)(x > y ? x - y : y - x) & mask;
          }
          r = (acc + d) & mask;
          break;
        }
        case 0x10u: { // ADD / SUB
          r = U ? ((a - b) & mask) : ((a + b) & mask);
          break;
        }
        case 0x11u: { // CMTST (U=0) / CMEQ (U=1)
          if (U) r = (a == b) ? mask : 0ULL;
          else r = ((a & b) != 0) ? mask : 0ULL;
          break;
        }
        case 0x12u: { // MLA / MLS
          uint64_t acc = vec_get_lane(s, rd, i, bits);
          uint64_t prod = (a * b) & mask;
          r = U ? ((acc - prod) & mask) : ((acc + prod) & mask);
          break;
        }
        case 0x13u: { // MUL / PMUL
          if (U) {
            uint64_t prod = 0;
            for (unsigned k = 0; k < 8; ++k) {
              if ((b >> k) & 1ULL) prod ^= (a << k);
            }
            r = prod & 0xFFULL;
          } else {
            r = (a * b) & mask;
          }
          break;
        }
        default:
          GV_UNDEF();
      }
      vec_set_lane(s, rd, i, bits, r);
    }
    if (!Q) s.vhi[rd] = 0;
    return true;
  }

  // AdvSIMD scalar three same (floating point subset).
  if ((inst & 0xDF200400u) == 0x5E200400u) {
    uint32_t rd = inst & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t opcode = (inst >> 11) & 0x1Fu;
    uint32_t size = (inst >> 22) & 3u;
    bool u = ((inst >> 29) & 1u) != 0;
    if (opcode < 0x18u) {
      GV_UNDEF(); // scalar integer 3-same ops are not needed yet
    }
    uint32_t fpop = opcode | (((size >> 1) & 1u) << 5) | (u ? 0x40u : 0u);
    bool is_d = (size & 1u) != 0;
    bool is_cmp = (fpop == 0x1cu || fpop == 0x5cu || fpop == 0x7cu ||
                   fpop == 0x5du || fpop == 0x7du);
    if (is_cmp) {
      double a = is_d ? read_fp_d(s, rn) : (double)read_fp_s(s, rn);
      double b = is_d ? read_fp_d(s, rm) : (double)read_fp_s(s, rm);
      bool r;
      if (fpop == 0x1cu) r = (a == b);
      else if (fpop == 0x5cu) r = (a >= b);
      else if (fpop == 0x7cu) r = (a > b);
      else if (fpop == 0x5du) r = (GPUVM_FP_FABS(a) >= GPUVM_FP_FABS(b));
      else r = (GPUVM_FP_FABS(a) > GPUVM_FP_FABS(b));
      uint64_t mask = r ? (is_d ? ~0ULL : 0xFFFFFFFFULL) : 0ULL;
      s.vlo[rd] = mask;
      s.vhi[rd] = 0;
      return true;
    }
    double a = is_d ? read_fp_d(s, rn) : (double)read_fp_s(s, rn);
    double b = is_d ? read_fp_d(s, rm) : (double)read_fp_s(s, rm);
    double res;
    if (fpop == 0x1bu) { // FMULX
      bool az = (a == 0.0), bz = (b == 0.0);
      bool ai = (a > 1e308 || a < -1e308);
      bool bi = (b > 1e308 || b < -1e308);
      if ((az && bi) || (ai && bz)) {
        uint64_t sb = (is_d ? (s.vlo[rn] >> 63) : (s.vlo[rn] >> 31)) ^
                      (is_d ? (s.vlo[rm] >> 63) : (s.vlo[rm] >> 31));
        res = sb ? -2.0 : 2.0;
      } else {
        res = a * b;
      }
    } else if (fpop == 0x1fu) { // FRECPS
      res = 2.0 - a * b;
    } else if (fpop == 0x3fu) { // FRSQRTS
      res = (3.0 - a * b) / 2.0;
    } else if (fpop == 0x7au) { // FABD
      res = GPUVM_FP_FABS(a - b);
    } else {
      GV_UNDEF();
    }
    if (is_d) write_fp_d(s, rd, res);
    else write_fp_s(s, rd, (float)res);
    return true;
  }

  // AdvSIMD scalar shift by immediate (64-bit element forms).
  if ((inst & 0xDF800400u) == 0x5F000400u) {
    uint32_t rd = inst & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t opcode = (inst >> 11) & 0x1Fu;
    uint32_t immb = (inst >> 16) & 7u;
    uint32_t immh = (inst >> 19) & 0xFu;
    bool is_u = ((inst >> 29) & 1u) != 0;
    if (immh == 0 || !(immh & 8u)) GV_UNDEF();
    unsigned immhb = (immh << 3) | immb;
    uint64_t a = s.vlo[rn];
    if (opcode == 0x00u || opcode == 0x02u || opcode == 0x04u ||
        opcode == 0x06u || opcode == 0x08u) {
      unsigned shift = 128u - immhb; // 1..64
      uint64_t d = s.vlo[rd];
      bool acc = (opcode == 0x02u || opcode == 0x06u);
      bool round = (opcode == 0x04u || opcode == 0x06u);
      bool insert = (opcode == 0x08u);
      if (insert) {
        if (shift < 64u) {
          uint64_t lowmask = (shift == 0u) ? ~0ULL : (ones(shift));
          s.vlo[rd] = (d & lowmask) | ((a >> shift) & ~lowmask);
        }
      } else {
        uint64_t r;
        if (is_u) {
          unsigned __int128 sum = (unsigned __int128)a;
          if (round) sum += ((unsigned __int128)1) << (shift - 1u);
          unsigned __int128 q = sum >> shift;
          r = (uint64_t)q;
        } else {
          __int128 sa = (__int128)(int64_t)a;
          if (round) sa += ((__int128)1) << (shift - 1u);
          r = (uint64_t)(sa >> shift);
        }
        if (acc) r += d;
        s.vlo[rd] = r;
      }
    } else if (opcode == 0x0au) { // SHL / SLI
      unsigned shift = immhb - 64u;
      uint64_t d = s.vlo[rd];
      if (is_u) { // SLI
        if (shift == 0u) {
          s.vlo[rd] = a;
        } else if (shift < 64u) {
          uint64_t keep = ones(shift);
          s.vlo[rd] = (d & keep) | (a << shift);
        }
      } else {
        s.vlo[rd] = (shift >= 64u) ? 0ULL : (a << shift);
      }
    } else {
      GV_UNDEF();
    }
    s.vhi[rd] = 0;
    return true;
  }

  // AdvSIMD scalar two-register miscellaneous (64-bit integer + FP subset).
  if ((inst & 0xDF3E0C00u) == 0x5E200800u) {
    uint32_t size = (inst >> 22) & 3u;
    uint32_t opcode = (inst >> 12) & 0x1Fu;
    bool U = ((inst >> 29) & 1u) != 0;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;

    if (opcode == 0x3u) { // SUQADD / USQADD (scalar)
      unsigned bits = 8u << size;
      uint64_t a = vec_get_lane(s, rn, 0, bits);
      uint64_t d = vec_get_lane(s, rd, 0, bits);
      uint64_t r;
      if (U) { // USQADD: UInt(d) + SInt(a), saturate unsigned
        if (sext(a, bits) >> (bits - 1)) {
          uint64_t neg = (uint64_t)(-(int64_t)sext(a, bits));
          r = (d >= neg) ? (d - neg) : 0ULL;
        } else {
          uint64_t add = sext(a, bits);
          if (bits < 64u && d > ones(bits) - add) r = ones(bits);
          else {
            uint64_t sum = d + add;
            r = (sum < d) ? ~0ULL : sum;
          }
        }
      } else { // SUQADD: SInt(d) + UInt(a), saturate signed
        int64_t sd = (int64_t)sext(d, bits);
        int64_t exact;
        if (bits < 64u) {
          exact = sd + (int64_t)a;
          int64_t lo = -(int64_t)(1ULL << (bits - 1));
          int64_t hi = (int64_t)((1ULL << (bits - 1)) - 1ULL);
          if (exact < lo) exact = lo;
          if (exact > hi) exact = hi;
        } else if (a <= 0x7FFFFFFFFFFFFFFFULL) {
          // a is a non-negative signed 64-bit value; only positive overflow.
          if (sd >= 0 && a > (uint64_t)(0x7FFFFFFFFFFFFFFFLL - sd))
            exact = 0x7FFFFFFFFFFFFFFFLL;
          else
            exact = sd + (int64_t)a;
        } else {
          // a >= 2^63: sum = 2^63 + t + sd <= 0 always, saturates to INT64_MAX.
          uint64_t t = a - 0x8000000000000000ULL;
          if (sd < 0) {
            uint64_t mag = (uint64_t)(-sd);
            if (mag > t) exact = (int64_t)(0x8000000000000000ULL - (mag - t));
            else exact = 0x7FFFFFFFFFFFFFFFLL;
          } else {
            exact = 0x7FFFFFFFFFFFFFFFLL;
          }
        }
        r = (uint64_t)exact & ones(bits);
      }
      vec_set_lane(s, rd, 0, bits, r);
      if (bits < 64u) s.vlo[rd] = r & ones(bits);
      s.vhi[rd] = 0;
      return true;
    }
    if (opcode == 0x7u) { // SQABS / SQNEG (scalar, any element size)
      unsigned bits = 8u << size;
      uint64_t a = vec_get_lane(s, rn, 0, bits);
      int64_t x = (int64_t)sext(a, bits);
      int64_t lo = -(int64_t)(1ULL << (bits - 1));
      int64_t hi = (int64_t)((1ULL << (bits - 1)) - 1ULL);
      int64_t v;
      if (x == lo) v = hi;
      else if (U) v = -x;
      else v = (x < 0) ? -x : x;
      uint64_t r = (uint64_t)v & ones(bits);
      vec_set_lane(s, rd, 0, bits, r);
      if (bits < 64u) s.vlo[rd] = r & ones(bits);
      s.vhi[rd] = 0;
      return true;
    }
    if (opcode == 0x8u || opcode == 0x9u || opcode == 0xau || opcode == 0xbu) {
      // 64-bit integer compare against zero / ABS / NEG.
      if (size != 3u) GV_UNDEF();
      if (opcode == 0xau && U) GV_UNDEF();
      uint64_t a = s.vlo[rn];
      int64_t x = (int64_t)a;
      uint64_t r;
      if (opcode == 0xbu) {
        if (U) r = (uint64_t)(-x);
        else r = (x < 0) ? (uint64_t)(-x) : a;
      } else if (opcode == 0x8u) {
        r = (U ? (x >= 0) : (x > 0)) ? ~0ULL : 0ULL;
      } else if (opcode == 0x9u) {
        r = (U ? (x <= 0) : (x == 0)) ? ~0ULL : 0ULL;
      } else {
        r = (x < 0) ? ~0ULL : 0ULL;
      }
      s.vlo[rd] = r;
      s.vhi[rd] = 0;
      return true;
    }
    if (opcode >= 0xcu) {
      // Floating point scalar two-register misc.
      bool is_d = (size & 1u) != 0;
      uint32_t fop = opcode | ((size >> 1) << 5) | (U ? 0x40u : 0u);
      if (fop == 0x2cu || fop == 0x2du || fop == 0x2eu ||
          fop == 0x6cu || fop == 0x6du) {
        double v = is_d ? read_fp_d(s, rn) : (double)read_fp_s(s, rn);
        bool cmp = false;
        if (fop == 0x2cu) cmp = v > 0.0;
        else if (fop == 0x2du) cmp = v == 0.0;
        else if (fop == 0x2eu) cmp = v < 0.0;
        else if (fop == 0x6cu) cmp = v >= 0.0;
        else cmp = v <= 0.0;
        uint64_t r = cmp ? (is_d ? ~0ULL : 0xFFFFFFFFULL) : 0ULL;
        s.vlo[rd] = r;
        s.vhi[rd] = 0;
        return true;
      }
      if (fop == 0x2fu) { // FABS
        if (is_d) { s.vlo[rd] = s.vlo[rn] & 0x7FFFFFFFFFFFFFFFULL; s.vhi[rd] = 0; }
        else { s.vlo[rd] = (uint64_t)((uint32_t)s.vlo[rn] & 0x7FFFFFFFu); s.vhi[rd] = 0; }
        return true;
      }
      if (fop == 0x6fu) { // FNEG
        if (is_d) { s.vlo[rd] = s.vlo[rn] ^ 0x8000000000000000ULL; s.vhi[rd] = 0; }
        else { s.vlo[rd] = (uint64_t)((uint32_t)s.vlo[rn] ^ 0x80000000u); s.vhi[rd] = 0; }
        return true;
      }
      if (fop == 0x7fu) { // FSQRT
        if (is_d) write_fp_d(s, rd, GPUVM_FP_SQRT(read_fp_d(s, rn)));
        else write_fp_s(s, rd, GPUVM_FP_SQRTF(read_fp_s(s, rn)));
        return true;
      }
      if (fop == 0x1du || fop == 0x5du) { // SCVTF / UCVTF
        bool is_signed = (fop == 0x1du);
        double dv;
        if (is_d) {
          uint64_t raw = s.vlo[rn];
          dv = is_signed ? (double)(int64_t)raw : (double)raw;
        } else {
          uint32_t raw = (uint32_t)s.vlo[rn];
          dv = is_signed ? (double)(int32_t)raw : (double)raw;
        }
        if (is_d) write_fp_d(s, rd, dv);
        else write_fp_s(s, rd, (float)dv);
        return true;
      }
      if (fop == 0x1au || fop == 0x1bu || fop == 0x3au || fop == 0x3bu ||
          fop == 0x5au || fop == 0x5bu || fop == 0x7au || fop == 0x7bu ||
          fop == 0x1cu || fop == 0x5cu) {
        // FCVT[NMPZ][SU]/FCVTA[SU]: FP to integer in vector reg.
        bool is_signed = (fop == 0x1au || fop == 0x1bu || fop == 0x3au ||
                          fop == 0x3bu || fop == 0x1cu);
        bool away = (fop == 0x1cu || fop == 0x5cu);
        uint32_t rmode = ((fop >> 5) & 1u) | ((fop & 1u) << 1);
        double v = is_d ? read_fp_d(s, rn) : (double)read_fp_s(s, rn);
        double r = away ? round_fp_away(v) : round_fp_rmode(v, rmode);
        uint64_t out;
        if (r != r) out = 0;
        else if (is_signed) {
          if (is_d) {
            if (r >= 9223372036854775808.0) out = 0x7FFFFFFFFFFFFFFFULL;
            else if (r < -9223372036854775808.0) out = 0x8000000000000000ULL;
            else out = (uint64_t)(int64_t)r;
          } else {
            if (r >= 2147483648.0) out = 0x7FFFFFFFULL;
            else if (r < -2147483648.0) out = 0x80000000ULL;
            else out = (uint64_t)(uint32_t)(int32_t)r;
          }
        } else {
          if (r < 0.0) out = 0;
          else if (is_d) {
            if (r >= 18446744073709551616.0) out = ~0ULL;
            else out = (uint64_t)r;
          } else {
            if (r >= 4294967296.0) out = 0xFFFFFFFFULL;
            else out = (uint64_t)(uint32_t)r;
          }
        }
        s.vlo[rd] = out;
        s.vhi[rd] = 0;
        return true;
      }
      if (fop == 0x18u || fop == 0x19u || fop == 0x38u || fop == 0x39u ||
          fop == 0x58u || fop == 0x59u || fop == 0x79u) {
        // FRINTN/M/P/Z/A/X/I
        uint32_t rm;
        if (fop == 0x18u) rm = 0;       // nearest even
        else if (fop == 0x19u) rm = 2;  // floor
        else if (fop == 0x38u) rm = 1;  // ceil
        else if (fop == 0x39u) rm = 3;  // trunc
        else if (fop == 0x58u) rm = 4;  // ties away
        else rm = 0;                    // FRINTX/I use FPCR (default nearest)
        if (is_d) {
          double v = read_fp_d(s, rn);
          double e = (rm == 4) ? round_fp_away(v) : round_fp_rmode(v, rm);
          write_fp_d(s, rd, e);
        } else {
          double v = (double)read_fp_s(s, rn);
          double e = (rm == 4) ? round_fp_away(v) : round_fp_rmode(v, rm);
          write_fp_s(s, rd, (float)e);
        }
        return true;
      }
      GV_UNDEF();
    }
    GV_UNDEF();
  }

  // AdvSIMD two-register miscellaneous (integer subset).
  if ((inst & 0x9F3E0C00u) == 0x0E200800u) {
    uint32_t size = (inst >> 22) & 3u;
    uint32_t opcode = (inst >> 12) & 0x1Fu;
    bool U = ((inst >> 29) & 1u) != 0;
    bool Q = ((inst >> 30) & 1u) != 0;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (opcode == 0x12u || opcode == 0x14u) {
      // Narrowing extracts: XTN/SQXTUN (0x12), SQXTN/UQXTN (0x14).
      if (size == 3u) GV_UNDEF();
      unsigned dbits = 8u << size;
      unsigned sbits = dbits * 2u;
      unsigned lanes = 128u / sbits;
      uint64_t vals[8];
      for (unsigned i = 0; i < lanes; ++i)
        vals[i] = vec_get_lane(s, rn, i, sbits);
      uint64_t out_lo = Q ? s.vlo[rd] : 0ULL;
      uint64_t out_hi = 0ULL;
      uint64_t dmax = ones(dbits);
      for (unsigned i = 0; i < lanes; ++i) {
        uint64_t v = vals[i], r = 0;
        if (opcode == 0x12u && !U) { // XTN
          r = v & dmax;
        } else if (opcode == 0x12u && U) { // SQXTUN: signed -> unsigned
          int64_t x = (int64_t)sext(v, sbits);
          if (x < 0) r = 0;
          else r = ((uint64_t)x > dmax) ? dmax : (uint64_t)x;
        } else if (opcode == 0x14u && !U) { // SQXTN: signed -> signed
          int64_t x = (int64_t)sext(v, sbits);
          int64_t lo = -(int64_t)(1ULL << (dbits - 1u));
          int64_t hi = (int64_t)((1ULL << (dbits - 1u)) - 1ULL);
          if (x < lo) x = lo;
          if (x > hi) x = hi;
          r = (uint64_t)x & dmax;
        } else { // UQXTN: unsigned -> unsigned
          r = (v > dmax) ? dmax : v;
        }
        unsigned off = (Q ? 64u : 0u) + i * dbits;
        if (off < 64u) out_lo |= r << off;
        else out_hi |= r << (off - 64u);
      }
      s.vlo[rd] = out_lo;
      s.vhi[rd] = out_hi;
      return true;
    }
    if (opcode == 0x0u || opcode == 0x1u) { // REV64 / REV32 / REV16
      int op = (int)(opcode << 1) | (U ? 1 : 0);
      int opsz = op + (int)size;
      if (opsz >= 3) GV_UNDEF();
      int grp_size = 3 - opsz;
      unsigned dsize = Q ? 128u : 64u;
      if (size == 0) {
        unsigned grp_bits = 8u << grp_size;
        unsigned groups = dsize / grp_bits;
        for (unsigned i = 0; i < groups; ++i) {
          uint64_t v = vec_get_lane(s, rn, i, grp_bits);
          uint64_t r = reverse_bytes(v, grp_bits / 8u);
          vec_set_lane(s, rd, i, grp_bits, r);
        }
      } else {
        unsigned esize = 8u << size;
        unsigned elements = dsize / esize;
        unsigned revmask = (1u << grp_size) - 1u;
        uint64_t out_lo = 0, out_hi = 0;
        for (unsigned i = 0; i < elements; ++i) {
          unsigned e_rev = (i & 0xFu) ^ revmask;
          unsigned off = e_rev * esize;
          uint64_t v = vec_get_lane(s, rn, i, esize);
          if (off < 64) out_lo |= v << off;
          else out_hi |= v << (off - 64);
        }
        s.vlo[rd] = out_lo;
        s.vhi[rd] = Q ? out_hi : 0;
      }
      if (!Q) s.vhi[rd] = 0;
      return true;
    }
    if (opcode == 0x5u) { // CNT / NOT / RBIT
      unsigned bits = 8u << size;
      if (!((U && size <= 1u) || (!U && size == 0u))) GV_UNDEF();
      unsigned lanes = (Q ? 128u : 64u) / bits;
      for (unsigned i = 0; i < lanes; ++i) {
        uint64_t v = vec_get_lane(s, rn, i, bits);
        uint64_t r = 0;
        if (!U) { // CNT
          for (unsigned k = 0; k < bits; ++k) r += (v >> k) & 1ULL;
        } else if (size == 0u) { // NOT
          r = (~v) & ones(bits);
        } else { // RBIT
          r = reverse_bits(v, bits);
        }
        vec_set_lane(s, rd, i, bits, r);
      }
      if (!Q) s.vhi[rd] = 0;
      return true;
    }
    if (opcode == 0x4u && size != 3u) { // CLS / CLZ
      unsigned bits = 8u << size;
      unsigned lanes = (Q ? 128u : 64u) / bits;
      for (unsigned i = 0; i < lanes; ++i) {
        uint64_t a = vec_get_lane(s, rn, i, bits);
        uint64_t r;
        if (U) { // CLZ
          r = clz_width(a, bits == 64u);
          if (bits < 64u) r -= (64u - bits);
        } else { // CLS
          uint64_t shifted = (uint64_t)((int64_t)sext(a, bits) >> 1);
          uint64_t x = a ^ shifted;
          uint32_t lz = clz64(x << (64u - bits));
          r = (uint64_t)(lz - 1u);
        }
        vec_set_lane(s, rd, i, bits, r);
      }
      if (!Q) s.vhi[rd] = 0;
      return true;
    }
    if (opcode == 0x8u || opcode == 0x9u || opcode == 0xau || opcode == 0xbu) {
      // CMGT/CMGE/CMEQ/CMLE/CMLT/ABS/NEG (zero compare / two source).
      if (size == 3u && !Q) GV_UNDEF();
      if (opcode == 0xau && U) GV_UNDEF();
      unsigned bits = 8u << size;
      unsigned lanes = (Q ? 128u : 64u) / bits;
      uint64_t mask = ones(bits);
      for (unsigned i = 0; i < lanes; ++i) {
        uint64_t a = vec_get_lane(s, rn, i, bits);
        uint64_t r = 0;
        if (opcode == 0xbu) { // ABS / NEG
          if (U) r = (uint64_t)(-(int64_t)sext(a, bits)) & mask;
          else {
            int64_t x = (int64_t)sext(a, bits);
            r = (uint64_t)(x < 0 ? -x : x) & mask;
          }
        } else if (opcode == 0x8u) { // CMGT / CMGE
          int64_t x = (int64_t)sext(a, bits);
          r = (U ? (x >= 0) : (x > 0)) ? mask : 0ULL;
        } else if (opcode == 0x9u) { // CMEQ / CMLE
          int64_t x = (int64_t)sext(a, bits);
          r = (U ? (x <= 0) : (x == 0)) ? mask : 0ULL;
        } else { // CMLT
          int64_t x = (int64_t)sext(a, bits);
          r = (x < 0) ? mask : 0ULL;
        }
        vec_set_lane(s, rd, i, bits, r);
      }
      if (!Q) s.vhi[rd] = 0;
      return true;
    }
    GV_UNDEF();
  }

  // AdvSIMD across lanes: ADDV, SMAXV/UMAXV, SMINV/UMINV, SADDLV/UADDLV.
  if ((inst & 0x9F3E0C00u) == 0x0E300800u) {
    uint32_t rd = inst & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t size = (inst >> 22) & 3u;
    uint32_t opcode = (inst >> 12) & 0x1Fu;
    bool Q = ((inst >> 30) & 1u) != 0;
    bool U = ((inst >> 29) & 1u) != 0;
    if (opcode == 0x1bu) {
      if (U) GV_UNDEF();
    } else if (!(opcode == 0x03u || opcode == 0x0au || opcode == 0x1au)) {
      GV_UNDEF();
    }
    if (size == 3u || (size == 2u && !Q)) GV_UNDEF();
    unsigned bits = 8u << size;
    unsigned elements = (Q ? 128u : 64u) / bits;
    uint64_t res = 0;
    uint64_t first = vec_get_lane(s, rn, 0, bits);
    if (opcode == 0x03u) res = (uint64_t)sext(first, bits);
    else if (!U) res = (uint64_t)sext(first, bits);
    else res = first;
    for (unsigned i = 1; i < elements; ++i) {
      uint64_t a = vec_get_lane(s, rn, i, bits);
      if (opcode == 0x03u || opcode == 0x1bu) {
        int64_t v = U ? (int64_t)a : (int64_t)sext(a, bits);
        if (opcode == 0x1bu) v = (int64_t)sext(a, bits);
        res += (uint64_t)v;
      } else if (opcode == 0x0au) {
        if (U) res = res > a ? res : a;
        else res = (int64_t)res > (int64_t)sext(a, bits) ? res : sext(a, bits);
      } else {
        if (U) res = res < a ? res : a;
        else res = (int64_t)res < (int64_t)sext(a, bits) ? res : sext(a, bits);
      }
    }
    unsigned out_bits = (opcode == 0x03u) ? (bits * 2u) : bits;
    if (out_bits < 64u) res &= ones(out_bits);
    s.vlo[rd] = res;
    s.vhi[rd] = 0;
    return true;
  }

  // AdvSIMD scalar copy: DUP (element) into a scalar FP register.
  if ((inst & 0xFF80FC00u) == 0x5E000400u) {
    uint32_t rd = inst & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t imm5 = (inst >> 16) & 0x1Fu;
    if (imm5 == 0) GV_UNDEF();
    unsigned size = ctz32_g(imm5);
    if (size > 3u) GV_UNDEF();
    unsigned bits = 8u << size;
    unsigned index = imm5 >> (1u + size);
    if (index >= 128u / bits) GV_UNDEF();
    uint64_t v = vec_get_lane(s, rn, index, bits);
    s.vlo[rd] = v & ones(bits);
    s.vhi[rd] = 0;
    return true;
  }

  // AdvSIMD copy: DUP (element/general), INS (element/general), UMOV/SMOV.
  if ((inst & 0x9FE08400u) == 0x0E000400u) {
    uint32_t rd = inst & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t imm4 = (inst >> 11) & 0xFu;
    bool op = ((inst >> 29) & 1u) != 0;
    bool Q = ((inst >> 30) & 1u) != 0;
    uint32_t imm5 = (inst >> 16) & 0x1Fu;
    if (imm5 == 0) GV_UNDEF();
    if (op) { // INS (element)
      if (!Q) GV_UNDEF();
      unsigned size = ctz32_g(imm5);
      if (size > 3u) GV_UNDEF();
      unsigned bits = 8u << size;
      unsigned src_idx = imm4 >> size;
      unsigned dst_idx = imm5 >> (1u + size);
      if (src_idx >= 128u / bits || dst_idx >= 128u / bits) GV_UNDEF();
      uint64_t v = vec_get_lane(s, rn, src_idx, bits);
      vec_set_lane(s, rd, dst_idx, bits, v);
      return true;
    }
    if (imm4 == 0u) { // DUP (element, vector)
      unsigned size = ctz32_g(imm5);
      if (size > 3u || (size == 3u && !Q)) GV_UNDEF();
      unsigned bits = 8u << size;
      unsigned index = imm5 >> (1u + size);
      if (index >= (128u / bits)) GV_UNDEF();
      uint64_t v = vec_get_lane(s, rn, index, bits);
      unsigned lanes = (Q ? 128u : 64u) / bits;
      for (unsigned i = 0; i < lanes; ++i) vec_set_lane(s, rd, i, bits, v);
      if (!Q) s.vhi[rd] = 0;
      return true;
    }
    if (imm4 == 1u) { // DUP (general)
      unsigned size = ctz32_g(imm5);
      if (size > 3u || (size == 3u && !Q)) GV_UNDEF();
      unsigned bits = 8u << size;
      uint64_t v = read_gpr(s, rn, false, size == 3u) & ones(bits);
      unsigned lanes = (Q ? 128u : 64u) / bits;
      for (unsigned i = 0; i < lanes; ++i) vec_set_lane(s, rd, i, bits, v);
      if (!Q) s.vhi[rd] = 0;
      return true;
    }
    if (imm4 == 3u) { // INS (general)
      if (!Q) GV_UNDEF();
      unsigned size = ctz32_g(imm5);
      if (size > 3u) GV_UNDEF();
      unsigned bits = 8u << size;
      unsigned idx = imm5 >> (1u + size);
      if (idx >= 128u / bits) GV_UNDEF();
      uint64_t v = read_gpr(s, rn, false, size == 3u);
      vec_set_lane(s, rd, idx, bits, v);
      return true;
    }
    if (imm4 == 5u || imm4 == 7u) { // SMOV / UMOV
      unsigned size = ctz32_g(imm5);
      bool is_signed = (imm4 == 5u);
      if (is_signed) {
        if (size > 2u || (size == 2u && !Q)) GV_UNDEF();
      } else {
        if (size > 3u || (size < 3u && Q) || (size == 3u && !Q)) GV_UNDEF();
      }
      unsigned bits = 8u << size;
      unsigned element = imm5 >> (1u + size);
      if (element >= 128u / bits) GV_UNDEF();
      uint64_t v = vec_get_lane(s, rn, element, bits);
      if (is_signed) {
        int64_t sv = (int64_t)sext(v, bits);
        if (Q) write_gpr(s, rd, (uint64_t)sv, false, true);
        else write_gpr(s, rd, (uint64_t)(uint32_t)(int32_t)sv, false, false);
      } else {
        write_gpr(s, rd, v, false, size == 3u);
      }
      return true;
    }
    GV_UNDEF();
  }

  // AdvSIMD modified immediate (MOVI/MVNI/ORR/BIC immediate).
  if ((inst & 0x9FF80400u) == 0x0F000400u) {
    uint32_t rd = inst & 0x1Fu;
    uint32_t cmode = (inst >> 12) & 0xFu;
    bool o2 = ((inst >> 11) & 1u) != 0;
    uint64_t abcdefgh = (((inst >> 16) & 7u) << 5) | ((inst >> 5) & 0x1Fu);
    bool is_neg = ((inst >> 29) & 1u) != 0;
    bool Q = ((inst >> 30) & 1u) != 0;
    if (o2 || (cmode == 0xfu && is_neg && !Q)) GV_UNDEF();
    uint64_t imm = abcdefgh;
    uint64_t val = 0;
    bool early = false;
    switch (cmode) {
      case 0: case 1: break;
      case 2: case 3: imm <<= 8; break;
      case 4: case 5: imm <<= 16; break;
      case 6: case 7: imm <<= 24; break;
      case 8: case 9: imm |= imm << 16; break;
      case 10: case 11: imm = (imm << 8) | (imm << 24); break;
      case 12: imm = (imm << 8) | 0xffULL; break;
      case 13: imm = (imm << 16) | 0xffffULL; break;
      case 14:
        if (is_neg) {
          val = 0;
          for (int n = 0; n < 8; ++n)
            if (imm & (1ULL << n)) val |= 0xffULL << (n * 8);
          early = true;
        } else {
          imm |= (imm << 8) | (imm << 16) | (imm << 24);
        }
        break;
      case 15:
        if (is_neg) {
          uint64_t imm64 = (imm & 0x3fULL) << 48;
          if (imm & 0x80ULL) imm64 |= 0x8000000000000000ULL;
          if (imm & 0x40ULL) imm64 |= 0x3fc0000000000000ULL;
          else imm64 |= 0x4000000000000000ULL;
          val = imm64;
          early = true;
        } else {
          imm = ((imm & 0x80ULL) << 24) | ((imm & 0x3fULL) << 19) |
                ((imm & 0x40ULL) ? (0x1fULL << 25) : (1ULL << 30));
        }
        break;
      default: break;
    }
    if (!early) {
      uint32_t w = (uint32_t)imm;
      uint64_t dup = (uint64_t)w | ((uint64_t)w << 32);
      val = is_neg ? ~dup : dup;
    }
    bool orr_bic = ((cmode & 0x9u) == 0x1u) || ((cmode & 0xdu) == 0x9u);
    if (!orr_bic) {
      s.vlo[rd] = val;
      s.vhi[rd] = Q ? val : 0;
    } else {
      if (is_neg) {
        s.vlo[rd] &= val;
        if (Q) s.vhi[rd] &= val; else s.vhi[rd] = 0;
      } else {
        s.vlo[rd] |= val;
        if (Q) s.vhi[rd] |= val; else s.vhi[rd] = 0;
      }
    }
    return true;
  }

  // AdvSIMD shift by immediate (subset: right/left shifts and widening shifts).
  if ((inst & 0x9F800400u) == 0x0F000400u) {
    uint32_t rd = inst & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t opcode = (inst >> 11) & 0x1Fu;
    uint32_t immb = (inst >> 16) & 7u;
    uint32_t immh = (inst >> 19) & 0xFu;
    bool U = ((inst >> 29) & 1u) != 0;
    bool Q = ((inst >> 30) & 1u) != 0;
    if (immh == 0) GV_UNDEF();
    unsigned size = 31u - clz32(immh);
    if (size > 3u) GV_UNDEF();
    if ((immh & 8u) && !Q) GV_UNDEF();
    uint32_t immhb = (immh << 3) | immb;
    unsigned bits = 8u << size;
    uint64_t mask = ones(bits);
    if (opcode == 0x00u || opcode == 0x02u || opcode == 0x04u ||
        opcode == 0x06u || opcode == 0x08u) {
      if (opcode == 0x08u && !U) GV_UNDEF();
      int shift = (int)(2u * bits) - (int)immhb;
      if (shift <= 0) GV_UNDEF();
      unsigned lanes = (Q ? 128u : 64u) / bits;
      for (unsigned i = 0; i < lanes; ++i) {
        uint64_t a = vec_get_lane(s, rn, i, bits);
        uint64_t r = 0;
        if (opcode == 0x08u) { // SRI: shift right and insert into high bits
          uint64_t keepmask =
              ((unsigned)shift >= bits) ? mask : (mask & ~((1ULL << (bits - shift)) - 1ULL));
          uint64_t rdv = vec_get_lane(s, rd, i, bits);
          r = (((unsigned)shift >= bits) ? 0ULL : (a >> shift)) | (rdv & keepmask);
        } else if (opcode == 0x00u || opcode == 0x02u) { // SSHR/USHR (+accum)
          if ((unsigned)shift >= bits) {
            r = (!U && (sext(a, bits) >> (bits - 1))) ? mask : 0ULL;
          } else if (U) {
            r = (a >> shift) & mask;
          } else {
            r = (uint64_t)((int64_t)sext(a, bits) >> shift) & mask;
          }
          if (opcode == 0x02u) r = (r + vec_get_lane(s, rd, i, bits)) & mask;
        } else { // SRSHR/URSHR, SRSRA/URSRA
          uint64_t add = 1ULL << (shift - 1);
          if (U) {
            uint64_t sum = a + add;
            r = (sum >> shift) & mask;
          } else {
            int64_t sv = (int64_t)sext(a, bits) + (int64_t)add;
            r = (uint64_t)(sv >> shift) & mask;
          }
          if (opcode == 0x06u) r = (r + vec_get_lane(s, rd, i, bits)) & mask;
        }
        vec_set_lane(s, rd, i, bits, r);
      }
      if (!Q) s.vhi[rd] = 0;
      return true;
    }
    if (opcode == 0x0au) { // SHL / SLI
      int shift = (int)immhb - (int)bits;
      if (shift < 0 || (unsigned)shift >= bits) GV_UNDEF();
      unsigned lanes = (Q ? 128u : 64u) / bits;
      for (unsigned i = 0; i < lanes; ++i) {
        uint64_t a = vec_get_lane(s, rn, i, bits);
        uint64_t r = (a << shift) & mask;
        if (U) {
          uint64_t lowmask = shift == 0 ? 0ULL : ((1ULL << shift) - 1ULL);
          r |= vec_get_lane(s, rd, i, bits) & lowmask;
        }
        vec_set_lane(s, rd, i, bits, r);
      }
      if (!Q) s.vhi[rd] = 0;
      return true;
    }
    if (opcode >= 0x10u && opcode <= 0x13u) {
      // SHRN/RSHRN/SQSHRUN/SQRSHRUN/SQSHRN/SQRSHRN/UQSHRN/UQRSHRN.
      if (size >= 3u) GV_UNDEF();
      unsigned esize = 8u << size;
      unsigned sbits = esize * 2u;
      unsigned lanes = 128u / sbits;
      int shift = (int)(2u * esize) - (int)immhb;
      if (shift <= 0 || (unsigned)shift > esize) GV_UNDEF();
      bool round = (opcode & 1u) != 0;
      bool sat = U || opcode >= 0x12u;
      bool signed_in = (!U) || (opcode < 0x12u);
      uint64_t vals[8];
      for (unsigned i = 0; i < lanes; ++i)
        vals[i] = vec_get_lane(s, rn, i, sbits);
      uint64_t out_lo = Q ? s.vlo[rd] : 0ULL;
      uint64_t out_hi = 0ULL;
      uint64_t dmax = ones(esize);
      for (unsigned i = 0; i < lanes; ++i) {
        uint64_t a = vals[i], r = 0;
        if (!sat) {
          unsigned __int128 v = a;
          if (round) v += ((unsigned __int128)1) << (shift - 1);
          r = (uint64_t)(v >> shift) & dmax;
        } else if (signed_in) {
          __int128 sv = (__int128)(int64_t)sext(a, sbits);
          if (round) sv += ((__int128)1) << (shift - 1);
          __int128 sh = sv >> shift;
          if (U) { // SQSHRUN: signed -> unsigned saturate
            if (sh < 0) r = 0;
            else if ((unsigned __int128)sh > dmax) r = dmax;
            else r = (uint64_t)sh;
          } else { // SQSHRN: signed -> signed saturate
            int64_t lo = -(int64_t)(1ULL << (esize - 1u));
            int64_t hi = (int64_t)((1ULL << (esize - 1u)) - 1ULL);
            if (sh < lo) sh = lo;
            if (sh > hi) sh = hi;
            r = (uint64_t)sh & dmax;
          }
        } else { // UQSHRN: unsigned -> unsigned saturate
          unsigned __int128 uv = a;
          if (round) uv += ((unsigned __int128)1) << (shift - 1);
          uint64_t sh = (uint64_t)(uv >> shift);
          r = (sh > dmax) ? dmax : sh;
        }
        unsigned off = (Q ? 64u : 0u) + i * esize;
        if (off < 64u) out_lo |= r << off;
        else out_hi |= r << (off - 64u);
      }
      s.vlo[rd] = out_lo;
      s.vhi[rd] = out_hi;
      return true;
    }
    if (opcode == 0x14u) { // SSHLL / USHLL
      if (size >= 3u) GV_UNDEF();
      int shift = (int)immhb - (int)bits;
      if (shift < 0 || (unsigned)shift >= bits) GV_UNDEF();
      unsigned elements = 64u / bits;
      unsigned base_lane = Q ? elements : 0u;
      unsigned dbits = bits * 2u;
      for (unsigned i = 0; i < elements; ++i) {
        uint64_t a = vec_get_lane(s, rn, base_lane + i, bits);
        uint64_t wide = U ? a : (uint64_t)sext(a, bits);
        uint64_t r = (wide << shift) & ones(dbits);
        vec_set_lane(s, rd, i, dbits, r);
      }
      return true;
    }
    GV_UNDEF();
  }

  // AdvSIMD TBL / TBX.
  if ((inst & 0xBF208C00u) == 0x0E000000u) {
    uint32_t op2 = (inst >> 22) & 3u;
    bool Q = ((inst >> 30) & 1u) != 0;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    bool is_tbx = ((inst >> 12) & 1u) != 0;
    unsigned len = (((inst >> 13) & 3u) + 1u) * 16u;
    if (op2 != 0) GV_UNDEF();
    unsigned out_bytes = Q ? 16u : 8u;
    uint8_t out[16];
    for (unsigned i = 0; i < out_bytes; ++i) {
      uint64_t idx = vec_get_lane(s, rm, i, 8u);
      if (idx < len) {
        uint32_t treg = (rn + (uint32_t)(idx / 16u)) & 31u;
        uint64_t tv = vec_get_lane(s, treg, (unsigned)(idx % 16u), 8u);
        out[i] = (uint8_t)tv;
      } else {
        out[i] = is_tbx ? (uint8_t)vec_get_lane(s, rd, i, 8u) : 0;
      }
    }
    for (unsigned i = 0; i < out_bytes; ++i) vec_set_lane(s, rd, i, 8u, out[i]);
    if (!Q) s.vhi[rd] = 0;
    return true;
  }

  // AdvSIMD ZIP/UZP/TRN.
  if ((inst & 0xBF208C00u) == 0x0E000800u) {
    uint32_t rd = inst & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t size = (inst >> 22) & 3u;
    uint32_t opcode = (inst >> 12) & 3u;
    bool part = ((inst >> 14) & 1u) != 0;
    bool Q = ((inst >> 30) & 1u) != 0;
    if (opcode == 0 || (size == 3u && !Q)) GV_UNDEF();
    unsigned esize = 8u << size;
    unsigned datasize = Q ? 128u : 64u;
    unsigned elements = datasize / esize;
    for (unsigned i = 0; i < elements; ++i) {
      uint64_t v = 0;
      if (opcode == 1u) { // UZP
        unsigned midpoint = elements / 2u;
        if (i < midpoint) v = vec_get_lane(s, rn, 2u * i + (part ? 1u : 0u), esize);
        else v = vec_get_lane(s, rm, 2u * (i - midpoint) + (part ? 1u : 0u), esize);
      } else if (opcode == 2u) { // TRN
        if (i & 1u) v = vec_get_lane(s, rm, (i & ~1u) + (part ? 1u : 0u), esize);
        else v = vec_get_lane(s, rn, (i & ~1u) + (part ? 1u : 0u), esize);
      } else { // ZIP
        unsigned base = (part ? 1u : 0u) * elements / 2u;
        if (i & 1u) v = vec_get_lane(s, rm, base + (i >> 1), esize);
        else v = vec_get_lane(s, rn, base + (i >> 1), esize);
      }
      vec_set_lane(s, rd, i, esize, v);
    }
    if (!Q) s.vhi[rd] = 0;
    return true;
  }

  // AdvSIMD EXT.
  if ((inst & 0xBF208400u) == 0x2E000000u) {
    bool Q = ((inst >> 30) & 1u) != 0;
    uint32_t op2 = (inst >> 22) & 3u;
    uint32_t imm4 = (inst >> 11) & 0xFu;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (op2 != 0) GV_UNDEF();
    int pos = (int)imm4 * 8;
    if (!Q && (imm4 & 8u)) GV_UNDEF();
    if (!Q) {
      uint64_t lo = s.vlo[rn];
      uint64_t hi = s.vlo[rm];
      uint64_t res;
      if (pos == 0) res = lo;
      else if (pos >= 64) res = hi >> (pos - 64);
      else res = (lo >> pos) | (hi << (64 - pos));
      s.vlo[rd] = res;
      s.vhi[rd] = 0;
    } else {
      uint64_t w[4] = {s.vlo[rn], s.vhi[rn], s.vlo[rm], s.vhi[rm]};
      unsigned ws = (unsigned)pos / 64u;
      unsigned bs = (unsigned)pos % 64u;
      uint64_t lo = 0, hi = 0;
      if (bs == 0) {
        lo = w[ws];
        hi = (ws + 1 < 4) ? w[ws + 1] : 0;
      } else {
        lo = (w[ws] >> bs) | ((ws + 1 < 4) ? (w[ws + 1] << (64 - bs)) : 0);
        hi = (ws + 1 < 4 ? (w[ws + 1] >> bs) : 0) |
             ((ws + 2 < 4) ? (w[ws + 2] << (64 - bs)) : 0);
      }
      s.vlo[rd] = lo;
      s.vhi[rd] = hi;
    }
    return true;
  }

  // AdvSIMD load/store multiple structures (LD1/ST1/LD2/ST2/LD3/ST3/LD4/ST4):
  // bits 29:24 = 0b001100.
  if ((inst & 0xBF000000u) == 0x0C000000u) {
    bool Q = ((inst >> 30) & 1u) != 0;
    bool L = ((inst >> 22) & 1u) != 0;
    bool postidx = ((inst >> 23) & 1u) != 0;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t opcode = (inst >> 12) & 0xFu;
    uint32_t size = (inst >> 10) & 3u;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rt = inst & 0x1Fu;
    if (((inst >> 21) & 1u) != 0) GV_UNDEF();
    if (!postidx && rm != 0) GV_UNDEF();
    uint32_t rpt = 0, selem = 0;
    switch (opcode) {
      case 0x0: rpt = 1; selem = 4; break;
      case 0x2: rpt = 4; selem = 1; break;
      case 0x4: rpt = 1; selem = 3; break;
      case 0x6: rpt = 3; selem = 1; break;
      case 0x7: rpt = 1; selem = 1; break;
      case 0x8: rpt = 1; selem = 2; break;
      case 0xa: rpt = 2; selem = 1; break;
      default: GV_UNDEF();
    }
    if (size == 3u && !Q && selem != 1) GV_UNDEF();
    unsigned reg_bytes = Q ? 16u : 8u;
    unsigned elem_bits = 8u << size;
    unsigned elements = reg_bytes / (elem_bits / 8u);
    unsigned total = rpt * selem * reg_bytes;
    uint64_t addr = read_gpr(s, rn, true, true);
    uint64_t cur = addr;
    for (uint32_t r = 0; r < rpt; ++r) {
      for (unsigned e = 0; e < elements; ++e) {
        for (uint32_t xs = 0; xs < selem; ++xs) {
          uint32_t tt = (rt + r + xs) & 31u;
          if (L) {
            uint64_t v = 0;
            if (!mem_read(s, cur, 1u << size, v)) GV_FAULT(cur);
            vec_set_lane(s, tt, e, elem_bits, v & ones(elem_bits));
          } else {
            uint64_t v = vec_get_lane(s, tt, e, elem_bits);
            if (!mem_write(s, cur, 1u << size, v)) GV_FAULT(cur);
          }
          cur += (1u << size);
        }
      }
    }
    if (L && !Q) {
      for (uint32_t r = 0; r < rpt * selem; ++r) {
        s.vhi[(rt + r) & 31u] = 0;
      }
    }
    if (postidx) {
      uint64_t delta = (rm == 31) ? (uint64_t)total : read_gpr(s, rm, false, true);
      write_gpr(s, rn, addr + delta, true, true);
    }
    return true;
  }

  // AdvSIMD load/store single structure (lane / replicate): bits 29:24 = 0b001101.
  if ((inst & 0xBF000000u) == 0x0D000000u) {
    bool Q = ((inst >> 30) & 1u) != 0;
    bool L = ((inst >> 22) & 1u) != 0;
    bool R = ((inst >> 21) & 1u) != 0;
    bool postidx = ((inst >> 23) & 1u) != 0;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t opc = (inst >> 13) & 7u;
    bool S = ((inst >> 12) & 1u) != 0;
    uint32_t size = (inst >> 10) & 3u;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rt = inst & 0x1Fu;
    if (!postidx && rm != 0) GV_UNDEF();
    uint32_t scale = (opc >> 1) & 3u;
    uint32_t selem = (((opc & 1u) << 1) | (R ? 1u : 0u)) + 1u;
    uint32_t index = ((Q ? 1u : 0u) << 3) | ((S ? 1u : 0u) << 2) | size;
    bool replicate = false;
    if (scale == 3u) {
      if (!L || S) GV_UNDEF();
      scale = size;
      replicate = true;
    } else if (scale == 1u) {
      if (size & 1u) GV_UNDEF();
      index >>= 1;
    } else if (scale == 2u) {
      if (size & 1u) {
        if (S) GV_UNDEF();
        index >>= 3;
        scale = 3u;
      } else {
        index >>= 2;
      }
    }
    unsigned elem_bytes = 1u << scale;
    unsigned elem_bits = elem_bytes * 8u;
    unsigned lanes = (Q ? 16u : 8u) / elem_bytes;
    if (!replicate && index >= lanes) GV_UNDEF();
    uint64_t addr = read_gpr(s, rn, true, true);
    uint64_t cur = addr;
    for (uint32_t xs = 0; xs < selem; ++xs) {
      uint32_t tt = (rt + xs) & 31u;
      if (replicate) {
        uint64_t v = 0;
        if (!mem_read(s, cur, elem_bytes, v)) GV_FAULT(cur);
        v &= ones(elem_bits);
        for (unsigned ln = 0; ln < lanes; ++ln) vec_set_lane(s, tt, ln, elem_bits, v);
        if (!Q) s.vhi[tt] = 0;
      } else if (L) {
        uint64_t v = 0;
        if (!mem_read(s, cur, elem_bytes, v)) GV_FAULT(cur);
        vec_set_lane(s, tt, index, elem_bits, v & ones(elem_bits));
        // Note: single-lane loads leave the other lanes (including the high
        // 64 bits for the D-register form) unmodified.
      } else {
        uint64_t v = vec_get_lane(s, tt, index, elem_bits);
        if (!mem_write(s, cur, elem_bytes, v)) GV_FAULT(cur);
      }
      cur += elem_bytes;
    }
    if (postidx) {
      uint64_t total = (uint64_t)selem * elem_bytes;
      uint64_t delta = (rm == 31) ? total : read_gpr(s, rm, false, true);
      write_gpr(s, rn, addr + delta, true, true);
    }
    return true;
  }

  GV_UNDEF();
#undef GV_UNDEF
#undef GV_FAULT
}

#if defined(GPUVM_HIST) && !defined(__CUDA_ARCH__)
inline uint64_t g_a64_hist[64] = {};
inline const char* g_a64_hist_names[64] = {
  "ERR", "b_bl", "b_cond", "cbz", "tbz", "br_blr_ret", "ldr_lit", "ldr_str_uimm",
  "ldr_str_imm9", "ldr_str_reg", "ldp_stp", "ldx_stx", "adr_adrp",
  "addsub_imm", "addsub_reg", "addsub_ext", "addsub_carry", "mov_wide",
  "logic_imm", "logic_reg", "bitfield", "extract", "csel", "ccmp",
  "dp_2src", "dp_3src", "dp_1src", "mrs_msr", "hint_nop", "barrier",
  "daif", "wfi", "spsel", "sys_msr", "svc_brk", "other",
  "simd_fp", "atomic", "ldst_other", "load_uimm", "store_uimm", "ldp", "stp"
};
inline void a64_hist_count(uint32_t inst, uint32_t el) {
  auto& h = g_a64_hist;
  int c = 35;
  uint32_t op0 = (inst >> 25) & 0xFu;
  if ((inst & 0x7C000000u) == 0x14000000u) c = 1;
  else if (op0 == 0xA || op0 == 0xB) {
    if ((inst & 0xFF000010u) == 0x54000000u) c = 2;
    else if ((inst & 0x7E000000u) == 0x34000000u) c = 3;
    else if ((inst & 0x7E000000u) == 0x36000000u) c = 4;
    else if ((inst & 0xFE000000u) == 0xD6000000u) c = 5;
    else if ((inst & 0xFFD00000u) == 0xD5100000u) c = 27;
    else if (inst == 0xD503207Fu || inst == 0xD503205Fu) c = 31;
    else if ((inst & 0xFFFFF01Fu) == 0xD503201Fu) c = 28;
    else if ((inst & 0xFFFFF000u) == 0xD5033000u) c = 29;
    else if ((inst & 0xFFFFF0FFu) == 0xD50340DFu || (inst & 0xFFFFF0FFu) == 0xD50340FFu) c = 30;
    else if ((inst & 0xFFFFFEFFu) == 0xD50040BFu) c = 32;
    else if ((inst & 0xFFC00000u) == 0xD5000000u) c = 33;
    else if ((inst & 0xFFE0001Fu) == 0xD4000001u || (inst & 0xFFE0001Fu) == 0xD4200000u) c = 34;
    else c = 35;
  } else if (op0 == 0x8 || op0 == 0x9) {
    if ((inst & 0x1F000000u) == 0x10000000u) c = 12;
    else if ((inst & 0x1F000000u) == 0x11000000u) c = 13;
    else if ((inst & 0x1F800000u) == 0x12800000u) c = 17;
    else if ((inst & 0x1F800000u) == 0x12000000u) c = 18;
    else if ((inst & 0x1F800000u) == 0x13000000u) c = 20;
    else if ((inst & 0x1F800000u) == 0x13800000u) c = 21;
  } else if (op0 == 0x5) {
    if ((inst & 0x1F000000u) == 0x0A000000u) c = 19;
    else if ((inst & 0x1F000000u) == 0x0B000000u) c = ((inst>>21)&1u) ? 15 : 14;
  } else if (op0 == 0xD) {
    if ((inst & 0x1FE0FC00u) == 0x1A000000u) c = 16;
    else if ((inst & 0x1FE00000u) == 0x1A800000u) c = 22;
    else if ((inst & 0x1FE00000u) == 0x1A400000u) c = 23;
    else if ((inst & 0x5FE00000u) == 0x1AC00000u) c = 24;
    else if ((inst & 0x1F000000u) == 0x1B000000u) c = 25;
    else if ((inst & 0x5FE00000u) == 0x1B200000u) c = 26;
    else if ((inst & 0x5FE00000u) == 0x1BC00000u) c = 26;
  } else if (op0 == 0xC) {
    if ((inst & 0x3F000000u) == 0x18000000u) c = 6;
    else if ((inst & 0x3F200C00u) == 0x38200000u) c = 37;
    else if ((inst & 0x3E000000u) == 0x38000000u) {
      if (((inst >> 24) & 3u) == 1u) c = (((inst >> 22) & 1u) ? 39 : 40);
      else if (((inst >> 24) & 3u) == 0u && (((inst >> 21) & 1u) == 0u)) c = 8;
      else if (((inst >> 24) & 3u) == 0u && (((inst >> 21) & 1u) != 0u)) c = 9;
      else c = 38;
    } else c = 38;
  } else if (op0 == 0x4) {
    if ((inst & 0x3E000000u) == 0x28000000u) c = (((inst >> 22) & 1u) ? 41 : 42);
    else if (((inst >> 24) & 0x3Fu) == 0x08u) c = 11;
  } else if (op0 == 0x6 || op0 == 0x7 || op0 == 0xE || op0 == 0xF) {
    c = 36;
  }
  h[c]++;
  (void)el;
}
#endif

// Executes one instruction. Returns true if execution continues; on a trap
// returns false and leaves s.pc pointing at the trapping instruction.
GPUVM_HD bool a64_step(A64State& s) {
  if (s.trap != TRAP_NONE) return false;

  uint32_t inst = 0;
  if (s.sys_mode) {
    // Do not take a new IRQ while a trapped instruction is still waiting for
    // the host to complete it (MMIO / GICv3 ICC access), or we would re-enter
    // the handler before the IAR/EOI access finishes.
    if (s.irq_line && !s.mmio_done && !s.vgic_done) {
      s.irq_line = 0;
      if ((s.daif & 2u) == 0) {
        a64_deliver(s, 0x80u, 0, 0, s.pc);
      } else {
        s.irq_line = 1; // masked; keep pending
      }
    }
    if (!a64_fetch(s, s.pc, inst)) return false; // exception delivered (trap==NONE)
  } else {
    uint64_t inst64 = 0;
    if (!mem_read(s, s.pc, 4, inst64)) {
      s.trap = TRAP_MEMFAULT;
      s.fault_addr = s.pc;
      return false;
    }
    inst = (uint32_t)inst64;
  }
  uint64_t cur_pc = s.pc;
  s.insn_pc = cur_pc;
  s.pc = cur_pc + 4;
#if defined(GPUVM_HIST) && !defined(__CUDA_ARCH__)
  a64_hist_count(inst, s.el);
#endif

#define GV_UNDEF() do {                                                                   \
    if (s.sys_mode) {                                                                     \
      s.undef_pc = cur_pc;                                                                \
      s.undef_inst = inst;                                                                \
      s.undef_count++;                                                                    \
      a64_deliver(s, 0, (1u << 25), 0, cur_pc);                                           \
      return true;                                                                        \
    }                                                                                     \
    s.pc = cur_pc;                                                                        \
    s.trap = TRAP_UNDEFINED;                                                              \
    s.trap_imm = inst;                                                                    \
    return false;                                                                         \
  } while (0)
#define GV_FAULT(addr) do {                                                               \
    if (s.trap == TRAP_EXC_HANDLED) {                                                     \
      s.trap = TRAP_NONE;                                                                 \
      return false;                                                                       \
    }                                                                                     \
    if (s.trap == TRAP_MMIO) {                                                            \
      s.pc = cur_pc;                                                                      \
      return false;                                                                       \
    }                                                                                     \
    s.pc = cur_pc;                                                                        \
    s.trap = TRAP_MEMFAULT;                                                               \
    s.fault_addr = (addr);                                                                \
    return false;                                                                         \
  } while (0)

  // Unconditional branch / BL: bits 30-26 = 00101.
  if ((inst & 0x7C000000u) == 0x14000000u) {
    uint64_t imm = sext((uint64_t)(inst & 0x03FFFFFFu) << 2, 28);
    if (inst & 0x80000000u) s.x[30] = cur_pc + 4;
    s.pc = cur_pc + imm;
    return true;
  }
  switch ((inst >> 25) & 0xFu) {
  case 0x6:
  case 0x7:
  case 0xE:
  case 0xF:
    return a64_step_simd_fp(s, inst, cur_pc);
  case 0xA: {
  // B.cond: bits 31-24 = 01010100, bit 4 = 0.
  if ((inst & 0xFF000010u) == 0x54000000u) {
    uint32_t cond = inst & 0xFu;
    uint64_t off = sext((uint64_t)((inst >> 5) & 0x7FFFFu) << 2, 21);
    if (condition_holds(s, cond)) s.pc = cur_pc + off;
    return true;
  }
  // CBZ / CBNZ.
  if ((inst & 0x7E000000u) == 0x34000000u) {
    bool is64 = (inst >> 31) & 1u;
    bool is_nz = ((inst >> 24) & 1u) != 0;
    uint32_t rt = inst & 0x1Fu;
    uint64_t off = sext((uint64_t)((inst >> 5) & 0x7FFFFu) << 2, 21);
    uint64_t val = read_gpr(s, rt, false, is64);
    if (is_nz ? (val != 0) : (val == 0)) s.pc = cur_pc + off;
    return true;
  }
  // MRS / MSR (register form: bit 20 separates it from hints/SYS/MSR imm).
  if ((inst & 0xFFD00000u) == 0xD5100000u) {
    bool L = ((inst >> 21) & 1u) != 0;
    uint32_t op0 = (inst >> 19) & 3u;
    uint32_t op1 = (inst >> 16) & 7u;
    uint32_t crn = (inst >> 12) & 0xFu;
    uint32_t crm = (inst >> 8) & 0xFu;
    uint32_t op2 = (inst >> 5) & 7u;
    uint32_t rt = inst & 0x1Fu;
    const uint32_t syskey = sysreg_key(op0, op1, crn, crm, op2);
    if (syskey == sysreg_key(3, 3, 13, 0, 2)) { // TPIDR_EL0
      if (L) write_gpr(s, rt, s.tpidr_el0, false, true);
      else s.tpidr_el0 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 3, 13, 0, 3)) { // TPIDRRO_EL0
      if (L) write_gpr(s, rt, s.tpidrro_el0, false, true);
      else s.tpidrro_el0 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 3, 4, 2, 0)) { // NZCV
      if (L) {
        uint64_t v = ((uint64_t)flag_n(s) << 31) | ((uint64_t)flag_z(s) << 30) |
                     ((uint64_t)flag_c(s) << 29) | ((uint64_t)flag_v(s) << 28);
        write_gpr(s, rt, v, false, true);
      } else {
        uint64_t v = read_gpr(s, rt, false, true);
        s.nzcv = ((uint32_t)(v >> 31) & 1u) << 3 | ((uint32_t)(v >> 30) & 1u) << 2 |
                 ((uint32_t)(v >> 29) & 1u) << 1 | ((uint32_t)(v >> 28) & 1u);
      }
      return true;
    }
    if (syskey == sysreg_key(3, 3, 4, 4, 0)) { // FPCR
      if (L) write_gpr(s, rt, s.fpcr, false, true);
      else s.fpcr = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 3, 4, 4, 1)) { // FPSR
      if (L) write_gpr(s, rt, (uint64_t)s.fpsr, false, true);
      else s.fpsr = (uint32_t)read_gpr(s, rt, false, false);
      return true;
    }
    // EL1/EL0 exception and MMU registers.
    if (syskey == sysreg_key(3, 0, 4, 1, 0)) { // SP_EL0
      if (L) write_gpr(s, rt, s.sp_el0, false, true);
      else s.sp_el0 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 4, 4, 1, 0)) { // SP_EL1
      if (L) write_gpr(s, rt, s.sp_el1, false, true);
      else s.sp_el1 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 4, 0, 0)) { // SPSR_EL1
      if (L) write_gpr(s, rt, s.spsr_el1, false, true);
      else s.spsr_el1 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 4, 0, 1)) { // ELR_EL1
      if (L) write_gpr(s, rt, s.elr_el1, false, true);
      else s.elr_el1 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 4, 2, 2)) { // CurrentEL
      if (!L) GV_UNDEF();
      write_gpr(s, rt, (uint64_t)(s.el << 2), false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 3, 4, 2, 1)) { // DAIF
      if (L) write_gpr(s, rt, (uint64_t)(s.daif & 0xFu) << 6, false, true);
      else s.daif = (uint32_t)((read_gpr(s, rt, false, true) >> 6) & 0xFu);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 5, 2, 0)) { // ESR_EL1
      if (L) write_gpr(s, rt, s.esr_el1, false, true);
      else s.esr_el1 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 6, 0, 0)) { // FAR_EL1
      if (L) write_gpr(s, rt, s.far_el1, false, true);
      else s.far_el1 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 7, 4, 0)) { // PAR_EL1
      if (L) write_gpr(s, rt, s.par_el1, false, true);
      else s.par_el1 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 10, 2, 0)) { // MAIR_EL1
      if (L) write_gpr(s, rt, s.mair_el1, false, true);
      else s.mair_el1 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 12, 0, 0)) { // VBAR_EL1
      if (L) write_gpr(s, rt, s.vbar_el1, false, true);
      else s.vbar_el1 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 1, 0, 0)) { // SCTLR_EL1
      if (L) write_gpr(s, rt, s.sctlr_el1, false, true);
      else { s.sctlr_el1 = read_gpr(s, rt, false, true); a64_tlb_flush(s); }
      return true;
    }
    if (syskey == sysreg_key(3, 0, 1, 0, 2)) { // CPACR_EL1
      if (L) write_gpr(s, rt, s.cpacr_el1, false, true);
      else s.cpacr_el1 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 2, 0, 0)) { // TTBR0_EL1
      if (L) write_gpr(s, rt, s.ttbr0_el1, false, true);
      else { s.ttbr0_el1 = read_gpr(s, rt, false, true); a64_tlb_flush(s); }
      return true;
    }
    if (syskey == sysreg_key(3, 0, 2, 0, 1)) { // TTBR1_EL1
      if (L) write_gpr(s, rt, s.ttbr1_el1, false, true);
      else { s.ttbr1_el1 = read_gpr(s, rt, false, true); a64_tlb_flush(s); }
      return true;
    }
    if (syskey == sysreg_key(3, 0, 2, 0, 2)) { // TCR_EL1
      if (L) write_gpr(s, rt, s.tcr_el1, false, true);
      else { s.tcr_el1 = read_gpr(s, rt, false, true); a64_tlb_flush(s); }
      return true;
    }
    if (syskey == sysreg_key(3, 0, 13, 0, 4)) { // TPIDR_EL1
      if (L) write_gpr(s, rt, s.tpidr_el1, false, true);
      else s.tpidr_el1 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 14, 1, 0)) { // CNTKCTL_EL1
      if (L) write_gpr(s, rt, s.cntkctl_el1, false, true);
      else s.cntkctl_el1 = read_gpr(s, rt, false, true);
      return true;
    }

    // Architected timer.
    if (syskey == sysreg_key(3, 3, 14, 0, 0)) { // CNTFRQ_EL0
      if (L) write_gpr(s, rt, s.cntfrq_el0, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 3, 14, 0, 1)) { // CNTPCT_EL0
      if (L) write_gpr(s, rt, s.cntpct, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 3, 14, 0, 2)) { // CNTVCT_EL0
      if (L) write_gpr(s, rt, s.cntpct, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 3, 14, 2, 0)) { // CNTP_TVAL_EL0
      if (L) {
        int64_t diff = (int64_t)(s.cntp_cval_el0 - s.cntpct);
        write_gpr(s, rt, (uint64_t)(uint32_t)(int32_t)diff, false, false);
      } else {
        int32_t tv = (int32_t)(uint32_t)read_gpr(s, rt, false, false);
        s.cntp_cval_el0 = s.cntpct + (uint64_t)(int64_t)tv;
      }
      return true;
    }
    if (syskey == sysreg_key(3, 3, 14, 2, 1)) { // CNTP_CTL_EL0
      if (L) {
        uint32_t ctl = s.cntp_ctl_el0 & 3u;
        if ((ctl & 1u) && s.cntp_cval_el0 <= s.cntpct) ctl |= 4u;
        write_gpr(s, rt, (uint64_t)ctl, false, false);
      } else {
        s.cntp_ctl_el0 = (uint32_t)read_gpr(s, rt, false, false) & 3u;
      }
      return true;
    }
    if (syskey == sysreg_key(3, 3, 14, 2, 2)) { // CNTP_CVAL_EL0
      if (L) write_gpr(s, rt, s.cntp_cval_el0, false, true);
      else s.cntp_cval_el0 = read_gpr(s, rt, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 3, 14, 3, 0)) { // CNTV_TVAL_EL0
      if (L) {
        int64_t diff = (int64_t)(s.cntv_cval_el0 - s.cntpct);
        write_gpr(s, rt, (uint64_t)(uint32_t)(int32_t)diff, false, false);
      } else {
        int32_t tv = (int32_t)(uint32_t)read_gpr(s, rt, false, false);
        s.cntv_cval_el0 = s.cntpct + (uint64_t)(int64_t)tv;
      }
      return true;
    }
    if (syskey == sysreg_key(3, 3, 14, 3, 1)) { // CNTV_CTL_EL0
      if (L) {
        uint32_t ctl = s.cntv_ctl_el0 & 3u;
        if ((ctl & 1u) && s.cntv_cval_el0 <= s.cntpct) ctl |= 4u;
        write_gpr(s, rt, (uint64_t)ctl, false, false);
      } else {
        s.cntv_ctl_el0 = (uint32_t)read_gpr(s, rt, false, false) & 3u;
      }
      return true;
    }
    if (syskey == sysreg_key(3, 3, 14, 3, 2)) { // CNTV_CVAL_EL0
      if (L) write_gpr(s, rt, s.cntv_cval_el0, false, true);
      else s.cntv_cval_el0 = read_gpr(s, rt, false, true);
      return true;
    }

    // Identification / cache feature registers.
    if (syskey == sysreg_key(3, 0, 0, 0, 0)) { // MIDR_EL1 (Cortex-A72 profile)
      if (L) write_gpr(s, rt, 0x410FD083ULL, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 0, 0, 5)) { // MPIDR_EL1
      if (L) write_gpr(s, rt, 0x80000000ULL | (uint64_t)gpuvm_mpidr_aff(s.cpu_id), false, true);
      return true;
    }
    // GICv3 CPU-interface system registers: trap to the host GIC model.
    {
      uint32_t vreg = VGIC_NONE;
      if (syskey == sysreg_key(3, 0, 4, 6, 0)) vreg = VGIC_PMR;
      else if (syskey == sysreg_key(3, 0, 12, 12, 0)) vreg = VGIC_IAR1;
      else if (syskey == sysreg_key(3, 0, 12, 12, 1)) vreg = VGIC_EOIR1;
      else if (syskey == sysreg_key(3, 0, 12, 12, 2)) vreg = VGIC_HPPIR1;
      else if (syskey == sysreg_key(3, 0, 12, 12, 3)) vreg = VGIC_BPR1;
      else if (syskey == sysreg_key(3, 0, 12, 12, 4)) vreg = VGIC_CTLR;
      else if (syskey == sysreg_key(3, 0, 12, 12, 5)) vreg = VGIC_SRE;
      else if (syskey == sysreg_key(3, 0, 12, 12, 6)) vreg = VGIC_IGRPEN0;
      else if (syskey == sysreg_key(3, 0, 12, 12, 7)) vreg = VGIC_IGRPEN1;
      else if (syskey == sysreg_key(3, 0, 12, 11, 1)) vreg = VGIC_DIR;
      else if (syskey == sysreg_key(3, 0, 12, 11, 3)) vreg = VGIC_RPR;
      else if (syskey == sysreg_key(3, 0, 12, 11, 5)) vreg = VGIC_SGI1R;
      else if (syskey == sysreg_key(3, 0, 12, 11, 6)) vreg = VGIC_ASGI1R;
      else if (syskey == sysreg_key(3, 0, 12, 11, 7)) vreg = VGIC_SGI0R;
      else if (syskey == sysreg_key(3, 0, 12, 8, 0)) vreg = VGIC_IAR0;
      else if (syskey == sysreg_key(3, 0, 12, 8, 1)) vreg = VGIC_EOIR0;
      else if (syskey == sysreg_key(3, 0, 12, 8, 2)) vreg = VGIC_HPPIR0;
      else if (syskey == sysreg_key(3, 0, 12, 8, 3)) vreg = VGIC_BPR0;
      else if (syskey == sysreg_key(3, 0, 12, 8, 4)) vreg = VGIC_AP0R0;
      else if (syskey == sysreg_key(3, 0, 12, 9, 0)) vreg = VGIC_AP1R0;
      if (vreg != VGIC_NONE && s.sys_mode && s.local_vgic &&
          vreg != VGIC_SGI1R && vreg != VGIC_ASGI1R && vreg != VGIC_SGI0R) {
        uint64_t val = L ? 0ULL : read_gpr(s, rt, false, true);
        uint64_t out = 0;
        switch (vreg) {
          case VGIC_PMR: if (L) out = s.vgic_pmr; else s.vgic_pmr = (uint32_t)val & 0xFFu; break;
          case VGIC_BPR1: if (L) out = s.vgic_bpr1; else s.vgic_bpr1 = (uint32_t)val & 7u; break;
          case VGIC_BPR0: if (L) out = s.vgic_bpr0; else s.vgic_bpr0 = (uint32_t)val & 7u; break;
          case VGIC_CTLR:
            if (L) out = s.vgic_ctlr;
            else s.vgic_ctlr = ((uint32_t)val & 0xFFFFu) | (4u << 8) | (1u << 11);
            break;
          case VGIC_SRE: if (L) out = s.vgic_sre; else s.vgic_sre = (uint32_t)val & 7u; break;
          case VGIC_IGRPEN0: if (L) out = s.vgic_igrpen0; else s.vgic_igrpen0 = (uint32_t)val & 1u; break;
          case VGIC_IGRPEN1: if (L) out = s.vgic_igrpen1; else s.vgic_igrpen1 = (uint32_t)val & 1u; break;
          case VGIC_AP0R0: if (L) out = s.vgic_ap0r0; else s.vgic_ap0r0 = (uint32_t)val; break;
          case VGIC_AP1R0: if (L) out = s.vgic_ap1r0; else s.vgic_ap1r0 = (uint32_t)val; break;
          case VGIC_IAR1: case VGIC_IAR0:
            if (L) {
              uint32_t q = s.vgic_pending;
              if (q != 1023u) {
                if (((s.vgic_evq_tail - s.vgic_evq_head) & (A64State::VGIC_EVQ_SIZE - 1u)) ==
                    (A64State::VGIC_EVQ_SIZE - 1u)) {
                  s.vgic_evq_head++; // full: drop oldest event
                }
                s.vgic_evq[s.vgic_evq_tail & (A64State::VGIC_EVQ_SIZE - 1u)] =
                    (1u << 24) | q;
                s.vgic_evq_tail++;
                s.vgic_pending = 1023u;
              }
              out = q;
            }
            break;
          case VGIC_EOIR1: case VGIC_EOIR0:
            if (!L) {
              uint32_t q = (uint32_t)(val & 0xFFFFFFu);
              if (((s.vgic_evq_tail - s.vgic_evq_head) & (A64State::VGIC_EVQ_SIZE - 1u)) ==
                  (A64State::VGIC_EVQ_SIZE - 1u)) {
                s.vgic_evq_head++;
              }
              s.vgic_evq[s.vgic_evq_tail & (A64State::VGIC_EVQ_SIZE - 1u)] =
                  (2u << 24) | q;
              s.vgic_evq_tail++;
            }
            break;
          case VGIC_DIR:
            if (!L) {
              uint32_t q = (uint32_t)(val & 0xFFFFFFu);
              if (((s.vgic_evq_tail - s.vgic_evq_head) & (A64State::VGIC_EVQ_SIZE - 1u)) ==
                  (A64State::VGIC_EVQ_SIZE - 1u)) {
                s.vgic_evq_head++;
              }
              s.vgic_evq[s.vgic_evq_tail & (A64State::VGIC_EVQ_SIZE - 1u)] =
                  (3u << 24) | q;
              s.vgic_evq_tail++;
            }
            break;
          case VGIC_HPPIR1: case VGIC_HPPIR0:
            if (L) out = s.vgic_pending;
            break;
          case VGIC_RPR:
            if (L) out = 0xFFu;
            break;
          default: break;
        }
        if (L) write_gpr(s, rt, out, false, true);
        return true;
      }
      if (vreg != VGIC_NONE && s.sys_mode) {
        if (s.vgic_done && s.vgic_pc == cur_pc) {
          bool done_write = s.vgic_write != 0;
          s.vgic_done = 0;
          if (!done_write) write_gpr(s, rt, s.vgic_rdata, false, true);
          return true;
        }
        s.pc = cur_pc;
        s.vgic_write = L ? 0u : 1u;
        s.vgic_reg = vreg;
        s.vgic_val = L ? 0ULL : read_gpr(s, rt, false, true);
        s.vgic_pc = cur_pc;
        s.vgic_done = 0;
        s.trap = TRAP_VGIC;
        return false;
      }
    }
    if (syskey == sysreg_key(3, 3, 0, 0, 1)) { // CTR_EL0
      if (L) write_gpr(s, rt, 0x84448004ULL, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 3, 0, 0, 7)) { // DCZID_EL0
      if (L) write_gpr(s, rt, 0x10ULL, false, true); // DZP=1: no DC ZVA
      return true;
    }
    if (syskey == sysreg_key(3, 0, 0, 4, 0)) { // ID_AA64PFR0_EL1
      if (L) write_gpr(s, rt, 0x0000000000110011ULL, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 0, 4, 1)) { // ID_AA64PFR1_EL1
      if (L) write_gpr(s, rt, 0ULL, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 0, 5, 0)) { // ID_AA64DFR0_EL1
      if (L) write_gpr(s, rt, 0x0000000000000006ULL, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 0, 5, 1)) { // ID_AA64DFR1_EL1
      if (L) write_gpr(s, rt, 0ULL, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 0, 6, 0)) { // ID_AA64ISAR0_EL1
      if (L) write_gpr(s, rt, 0ULL, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 0, 6, 1)) { // ID_AA64ISAR1_EL1
      if (L) write_gpr(s, rt, 0ULL, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 0, 7, 0)) { // ID_AA64MMFR0_EL1
      if (L) write_gpr(s, rt, 0x0000000001100025ULL, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 0, 7, 1)) { // ID_AA64MMFR1_EL1
      if (L) write_gpr(s, rt, 0ULL, false, true);
      return true;
    }
    if (syskey == sysreg_key(3, 0, 0, 7, 2)) { // ID_AA64MMFR2_EL1
      if (L) write_gpr(s, rt, 0ULL, false, true);
      return true;
    }
    if (s.sys_mode) {
      // Unknown/unsupported (mostly debug/PMU) system registers are ignored:
      // writes are dropped and reads return zero. Track them for diagnostics.
      s.sysreg_unknown_count++;
      s.sysreg_unknown_last = inst;
      s.sysreg_unknown_pc = cur_pc;
      if (L) write_gpr(s, rt, 0ULL, false, true);
      return true;
    }
    GV_UNDEF();
  }
  // SVC / BRK / HLT / HVC / SMC.
  if ((inst & 0xFFE0001Fu) == 0xD4000001u) { // SVC
    if (s.sys_mode) {
      if (s.el == 1) {
        // SVC from EL1 is undefined without EL2.
        s.undef_pc = cur_pc;
        s.undef_inst = inst;
        s.undef_count++;
        a64_deliver(s, 0, (1u << 25), 0, cur_pc + 4);
        return true;
      }
      uint32_t imm = (inst >> 5) & 0xFFFFu;
      uint32_t esr = (0x15u << 26) | (1u << 25) | imm;
      a64_deliver(s, 0, esr, 0, cur_pc + 4);
      return true;
    }
    s.pc = cur_pc;
    s.trap = TRAP_SVC;
    s.trap_imm = (inst >> 5) & 0xFFFFu;
    return false;
  }
  if ((inst & 0xFFE0001Fu) == 0xD4000002u ||
      (inst & 0xFFE0001Fu) == 0xD4000003u) { // HVC / SMC (PSCI conduit)
    if (!s.sys_mode) GV_UNDEF();
    s.pc = cur_pc;
    s.trap = ((inst & 0xFFE0001Fu) == 0xD4000002u) ? TRAP_HVC : TRAP_SMC;
    s.trap_imm = (inst >> 5) & 0xFFFFu;
    return false;
  }
  if ((inst & 0xFFE0001Fu) == 0xD4200000u) { // BRK
    if (s.sys_mode) {
      uint32_t imm = (inst >> 5) & 0xFFFFu;
      uint32_t esr = (0x3Cu << 26) | (1u << 25) | imm;
      a64_deliver(s, 0, esr, 0, cur_pc);
      return true;
    }
    s.pc = cur_pc;
    s.trap = TRAP_BRK;
    s.trap_imm = (inst >> 5) & 0xFFFFu;
    return false;
  }
  if ((inst & 0xFFE0001Fu) == 0xD4400000u) { // HLT (semihosting)
    if (s.sys_mode) GV_UNDEF();
    s.pc = cur_pc;
    s.trap = TRAP_HLT;
    s.trap_imm = (inst >> 5) & 0xFFFFu;
    return false;
  }
  // CLREX: clear the local exclusive monitor.
  if (inst == 0xD5033F5Fu) {
    s.excl_valid = 0;
    return true;
  }
  // MSR immediate (PSTATE): DAIFSet, DAIFClr, SPSel.
  if ((inst & 0xFFFFF0FFu) == 0xD50340DFu) { // DAIFSet
    s.daif |= (uint32_t)((inst >> 8) & 0xFu);
    return true;
  }
  if ((inst & 0xFFFFF0FFu) == 0xD50340FFu) { // DAIFClr
    s.daif &= ~((uint32_t)((inst >> 8) & 0xFu));
    return true;
  }
  if ((inst & 0xFFFFFEFFu) == 0xD50040BFu) { // SPSel
    if (!s.sys_mode) return true;
    s.sp_sel = (uint32_t)((inst >> 8) & 1u);
    return true;
  }
  // WFI traps to the host so it can inject timer/device interrupts and park
  // the vCPU. WFE is a spin-wait hint: Linux uses it (with IRQs masked) in
  // compare-wait/spinlock loops, so it must retire as a no-op instead of
  // parking the vCPU (parking there deadlocks SMP).
  if (s.sys_mode && inst == 0xD503207Fu) {
    s.pc = cur_pc;
    s.trap = TRAP_WFI;
    return false;
  }
  // Hints (NOP/YIELD/WFE/WFI/SEV) and barriers (DMB/DSB/ISB). Barriers must
  // order shared guest-memory accesses across emulated vCPUs.
  if ((inst & 0xFFFFF01Fu) == 0xD503201Fu) return true;
  if ((inst & 0xFFFFF000u) == 0xD5033000u) {
    // ISB needs no data-memory fence; DMB/DSB only matter across vCPUs.
    if (s.smp_active && inst != 0xD5033FDFu) GPUVM_SYS_FENCE();
    return true;
  }
  // SYS (cache/TLB maintenance): cache maintenance is a no-op; TLBI flushes
  // the software TLB.
  if ((inst & 0xFFF80000u) == 0xD5080000u) {
    if (s.sys_mode) {
      uint32_t crn = (inst >> 12) & 0xFu;
      if (crn == 8u) {
        // Flush for the common TLBI forms (all-except-vmalle1is optimization
        // is not needed for correctness of a single vCPU).
        a64_tlb_flush(s);
      }
      return true;
    }
    GV_UNDEF();
  }
    GV_UNDEF();
  }
  case 0xB: {
  // TBZ / TBNZ.
  if ((inst & 0x7E000000u) == 0x36000000u) {
    bool is_nz = ((inst >> 24) & 1u) != 0;
    uint32_t b5 = (inst >> 31) & 1u;
    uint32_t bitpos = (b5 << 5) | ((inst >> 19) & 0x1Fu);
    uint64_t off = sext((uint64_t)((inst >> 5) & 0x3FFFu) << 2, 16);
    uint32_t rt = inst & 0x1Fu;
    uint64_t val = read_gpr(s, rt, false, true);
    bool bit = ((val >> bitpos) & 1ULL) != 0;
    if (is_nz ? bit : !bit) s.pc = cur_pc + off;
    return true;
  }
  // BR / BLR / RET.
  if ((inst & 0xFFFFFC1Fu) == 0xD61F0000u ||
      (inst & 0xFFFFFC1Fu) == 0xD63F0000u ||
      (inst & 0xFFFFFC1Fu) == 0xD65F0000u) {
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint64_t target = read_gpr(s, rn, false, true);
    if ((inst & 0xFFFFFC1Fu) == 0xD63F0000u) s.x[30] = cur_pc + 4;
    s.pc = target;
    return true;
  }
  // ERET.
  if (inst == 0xD69F03E0u) {
    if (!s.sys_mode || s.el == 0) GV_UNDEF();
    uint32_t spsr = (uint32_t)(s.spsr_el1 & 0xFFFFFFFFULL);
    uint32_t m = spsr & 0xFu;
    if (m != 0u && m != 4u && m != 5u) GV_UNDEF();
    s.nzcv = (spsr >> 28) & 0xFu;
    s.daif = (spsr >> 6) & 0xFu;
    if (m == 0u) {
      s.el = 0;
      s.sp_sel = 0;
    } else {
      s.el = 1;
      s.sp_sel = (m == 5u) ? 1u : 0u;
    }
    s.pc = s.elr_el1;
    return true;
  }
    GV_UNDEF();
  }
  case 0xC: {
  // LSE atomic memory operations: LDADD/LDCLR/LDEOR/LDSET/LDSMAX/LDSMIN/
  // LDUMAX/LDUMIN/SWP (and the ST* store aliases with Rt = XZR).
  if ((inst & 0x3F200C00u) == 0x38200000u) {
    uint32_t size = (inst >> 30) & 3u;
    unsigned nbytes = 1u << size;
    unsigned bits = nbytes * 8u;
    uint64_t mask = ones(bits);
    uint32_t rs = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rt = inst & 0x1Fu;
    uint32_t opc = (inst >> 12) & 0xFu;
    if (opc > 8u) GV_UNDEF();
    uint64_t addr = read_gpr(s, rn, true, true);
    uint64_t val = read_gpr(s, rs, false, size == 3) & mask;
    uint64_t raw = 0;
    if (!mem_read(s, addr, nbytes, raw)) GV_FAULT(addr);
    uint64_t old = raw & mask;
    uint64_t neu = old;
    switch (opc) {
      case 0: neu = (old + val) & mask; break;
      case 1: neu = (old & ~val) & mask; break;
      case 2: neu = (old ^ val) & mask; break;
      case 3: neu = (old | val) & mask; break;
      case 4: {
        int64_t a = (int64_t)sext(old, bits), b = (int64_t)sext(val, bits);
        neu = (uint64_t)(a > b ? a : b) & mask;
        break;
      }
      case 5: {
        int64_t a = (int64_t)sext(old, bits), b = (int64_t)sext(val, bits);
        neu = (uint64_t)(a < b ? a : b) & mask;
        break;
      }
      case 6: neu = (old > val ? old : val) & mask; break;
      case 7: neu = (old < val ? old : val) & mask; break;
      default: neu = val; break; // SWP
    }
    if (!mem_write(s, addr, nbytes, neu)) GV_FAULT(addr);
    write_gpr(s, rt, old, false, size == 3);
    return true;
  }
  // LSE CAS / CASP (compare and swap).
  if ((inst & 0x3FA07C00u) == 0x08A07C00u) {
    uint32_t size = (inst >> 30) & 3u;
    unsigned nbytes = 1u << size;
    uint64_t mask = ones(nbytes * 8u);
    uint32_t rs = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rt = inst & 0x1Fu;
    uint64_t addr = read_gpr(s, rn, true, true);
    uint64_t expected = read_gpr(s, rs, false, size == 3) & mask;
    uint64_t newval = read_gpr(s, rt, false, size == 3) & mask;
    uint64_t raw = 0;
    if (!mem_read(s, addr, nbytes, raw)) GV_FAULT(addr);
    uint64_t old = raw & mask;
    if (old == expected) {
      if (!mem_write(s, addr, nbytes, newval)) GV_FAULT(addr);
    }
    write_gpr(s, rs, old, false, size == 3);
    return true;
  }
  if ((inst & 0x3FA07C00u) == 0x08207C00u) { // CASP (pair)
    uint32_t sz = (inst >> 30) & 3u;
    if (sz > 1u) GV_UNDEF();
    bool is64 = (sz == 1u);
    unsigned nbytes = is64 ? 8u : 4u;
    uint64_t mask = is64 ? ~0ULL : 0xFFFFFFFFULL;
    uint32_t rs = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rt = inst & 0x1Fu;
    if ((rs & 1u) || (rt & 1u) || rs == 31 || rt == 31) GV_UNDEF();
    uint64_t addr = read_gpr(s, rn, true, true);
    uint64_t exp0 = read_gpr(s, rs, false, is64) & mask;
    uint64_t exp1 = read_gpr(s, rs + 1, false, is64) & mask;
    uint64_t new0 = read_gpr(s, rt, false, is64) & mask;
    uint64_t new1 = read_gpr(s, rt + 1, false, is64) & mask;
    uint64_t old0 = 0, old1 = 0;
    if (!mem_read(s, addr, nbytes, old0) ||
        !mem_read(s, addr + nbytes, nbytes, old1)) {
      GV_FAULT(addr);
    }
    old0 &= mask;
    old1 &= mask;
    if (old0 == exp0 && old1 == exp1) {
      if (!mem_write(s, addr, nbytes, new0) ||
          !mem_write(s, addr + nbytes, nbytes, new1)) {
        GV_FAULT(addr);
      }
    }
    write_gpr(s, rs, old0, false, is64);
    write_gpr(s, rs + 1, old1, false, is64);
    return true;
  }
  // Load/store register (single): bits 29-25 = 11100, bit 26 = 0.
  if ((inst & 0x3E000000u) == 0x38000000u) {
    uint32_t size = (inst >> 30) & 3u;
    unsigned nbytes = 1u << size;
    uint32_t opc = (inst >> 22) & 3u;
    uint32_t rt = inst & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    // PRFM (immediate / unscaled / register offset): prefetch hint, no-op.
    if (size == 3u && opc == 2u) return true;
    uint64_t base = read_gpr(s, rn, true, true);

    if (((inst >> 24) & 3u) == 1u) {
      // Unsigned immediate offset: imm12 scaled by size.
      uint64_t imm12 = (inst >> 10) & 0xFFFu;
      uint64_t addr = base + (imm12 << size);
      if (opc == 0) {
        uint64_t v = read_gpr(s, rt, false, size == 3);
        if (!mem_write(s, addr, nbytes, v)) GV_FAULT(addr);
      } else {
        uint64_t raw = 0;
        if (!mem_read(s, addr, nbytes, raw)) GV_FAULT(addr);
        uint64_t res;
        bool dest64;
        if (opc == 1) { res = raw & ones(nbytes * 8); dest64 = (size == 3); }
        else if (opc == 2) { if (size == 3) GV_UNDEF(); res = sext(raw, nbytes * 8); dest64 = true; }
        else { if (size == 3) GV_UNDEF(); res = sext(raw, nbytes * 8) & 0xFFFFFFFFULL; dest64 = false; }
        write_gpr(s, rt, res, false, dest64);
      }
      return true;
    }

    if (((inst >> 24) & 3u) == 0u && (((inst >> 21) & 1u) == 0u)) {
      // Unscaled immediate / post-index / pre-index / unprivileged (LDTR/STTR).
      // idx_mode 2 (STTR/LDTR) is treated like an unscaled offset access.
      uint32_t idx_mode = (inst >> 10) & 3u;
      int64_t imm9 = (int64_t)sext((inst >> 12) & 0x1FF, 9);
      uint64_t addr = base + (uint64_t)imm9;
      uint64_t access_addr = (idx_mode == 1u) ? base : addr; // 01 = post-index
      if (opc == 0) {
        uint64_t v = read_gpr(s, rt, false, size == 3);
        if (!mem_write(s, access_addr, nbytes, v)) GV_FAULT(access_addr);
      } else if (opc == 1) {
        uint64_t raw = 0;
        if (!mem_read(s, access_addr, nbytes, raw)) GV_FAULT(access_addr);
        write_gpr(s, rt, raw & ones(nbytes * 8), false, size == 3);
      } else {
        uint64_t raw = 0;
        if (!mem_read(s, access_addr, nbytes, raw)) GV_FAULT(access_addr);
        if (size == 3) GV_UNDEF();
        if (opc == 2) write_gpr(s, rt, sext(raw, nbytes * 8), false, true);
        else write_gpr(s, rt, sext(raw, nbytes * 8) & 0xFFFFFFFFULL, false, false);
      }
      if (idx_mode == 1u) { // post-index
        write_gpr(s, rn, base + (uint64_t)imm9, true, true);
      } else if (idx_mode == 3u) { // pre-index
        write_gpr(s, rn, addr, true, true);
      }
      return true;
    }

    if (((inst >> 24) & 3u) == 0u && (((inst >> 21) & 1u) != 0u)) {
      // Register offset.
      uint32_t rm = (inst >> 16) & 0x1Fu;
      uint32_t option = (inst >> 13) & 7u;
      bool scaled = ((inst >> 12) & 1u) != 0;
      uint64_t idx = extend_value(read_gpr(s, rm, false, true), option, true);
      if (scaled) idx <<= size;
      uint64_t addr = base + idx;
      if (opc == 0) {
        uint64_t v = read_gpr(s, rt, false, size == 3);
        if (!mem_write(s, addr, nbytes, v)) GV_FAULT(addr);
      } else {
        uint64_t raw = 0;
        if (!mem_read(s, addr, nbytes, raw)) GV_FAULT(addr);
        uint64_t res;
        bool dest64;
        if (opc == 1) { res = raw & ones(nbytes * 8); dest64 = (size == 3); }
        else if (opc == 2) { if (size == 3) GV_UNDEF(); res = sext(raw, nbytes * 8); dest64 = true; }
        else { if (size == 3) GV_UNDEF(); res = sext(raw, nbytes * 8) & 0xFFFFFFFFULL; dest64 = false; }
        write_gpr(s, rt, res, false, dest64);
      }
      return true;
    }
  }
  // Load register (literal): bits 29-27 = 011, bit 26 = 0.
  if ((inst & 0x3F000000u) == 0x18000000u) {
    uint32_t opc = (inst >> 30) & 3u;
    uint64_t off = sext((uint64_t)((inst >> 5) & 0x7FFFFu) << 2, 21);
    uint32_t rt = inst & 0x1Fu;
    if (opc == 3) return true; // PRFM: no-op
    uint64_t addr = cur_pc + off;
    uint64_t raw = 0;
    if (opc == 0) { // LDR Wt
      if (!mem_read(s, addr, 4, raw)) GV_FAULT(addr);
      write_gpr(s, rt, raw & 0xFFFFFFFFULL, false, false);
    } else if (opc == 1) { // LDR Xt
      if (!mem_read(s, addr, 8, raw)) GV_FAULT(addr);
      write_gpr(s, rt, raw, false, true);
    } else { // LDRSW
      if (!mem_read(s, addr, 4, raw)) GV_FAULT(addr);
      write_gpr(s, rt, sext(raw, 32), false, true);
    }
    return true;
  }
    GV_UNDEF();
  }
  case 0x4: {
  // Load/store register pair: bits 29-25 = 10100, bit 26 = 0.
  if ((inst & 0x3E000000u) == 0x28000000u) {
    uint32_t opc = (inst >> 30) & 3u;
    bool L = ((inst >> 22) & 1u) != 0;
    uint32_t mode = (inst >> 23) & 3u;
    uint32_t rt2 = (inst >> 10) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rt = inst & 0x1Fu;
    if (opc == 1 && !L) GV_UNDEF();
    if (opc == 3) GV_UNDEF();
    bool is64elem = (opc == 2);
    unsigned elemsize = is64elem ? 8u : 4u;
    int64_t imm7 = (int64_t)sext((inst >> 15) & 0x7F, 7);
    int64_t offset = imm7 * (int64_t)elemsize;
    uint64_t base = read_gpr(s, rn, true, true);
    uint64_t addr = base + (uint64_t)offset;
    uint64_t access_addr = (mode == 1) ? base : addr;
    if (L) {
      uint64_t v1 = 0, v2 = 0;
      if (!mem_read(s, access_addr, elemsize, v1) ||
          !mem_read(s, access_addr + elemsize, elemsize, v2)) {
        GV_FAULT(access_addr);
      }
      if (opc == 1) { // LDPSW
        write_gpr(s, rt, sext(v1, 32), false, true);
        write_gpr(s, rt2, sext(v2, 32), false, true);
      } else {
        write_gpr(s, rt, v1, false, is64elem);
        write_gpr(s, rt2, v2, false, is64elem);
      }
    } else {
      uint64_t v1 = read_gpr(s, rt, false, is64elem);
      uint64_t v2 = read_gpr(s, rt2, false, is64elem);
      if (!mem_write(s, access_addr, elemsize, v1) ||
          !mem_write(s, access_addr + elemsize, elemsize, v2)) {
        GV_FAULT(access_addr);
      }
    }
    if (mode == 1) { // post-index
      write_gpr(s, rn, base + (uint64_t)offset, true, true);
    } else if (mode == 3) { // pre-index
      write_gpr(s, rn, addr, true, true);
    }
    return true;
  }
  // Load/store exclusive and load-acquire/store-release (single register).
  if (((inst >> 24) & 0x3Fu) == 0x08u) {
    uint32_t size = (inst >> 30) & 3u;
    unsigned nbytes = 1u << size;
    bool o2 = ((inst >> 23) & 1u) != 0;
    bool L = ((inst >> 22) & 1u) != 0;
    bool o1 = ((inst >> 21) & 1u) != 0;
    uint32_t rs = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rt = inst & 0x1Fu;
    if (o1) {
      // Exclusive pair: LDXP/LDAXP/STXP/STLXP.
      if (size < 2u) GV_UNDEF();
      uint32_t rt2 = (inst >> 10) & 0x1Fu;
      uint64_t base = read_gpr(s, rn, false, true);
      unsigned total = nbytes * 2u;
      uint64_t mask = ones(nbytes * 8u);
      if (L) {
        uint64_t v1 = 0, v2 = 0;
        if (!mem_read(s, base, nbytes, v1) ||
            !mem_read(s, base + nbytes, nbytes, v2)) {
          GV_FAULT(base);
        }
        write_gpr(s, rt, v1 & mask, false, size == 3);
        write_gpr(s, rt2, v2 & mask, false, size == 3);
        if (s.smp_active && (!o2 || ((inst >> 15) & 1u))) GPUVM_SYS_FENCE();
        s.excl_valid = 1;
        s.excl_addr = base;
        s.excl_size = total;
        s.excl_val = v1 & mask;
        s.excl_val2 = v2 & mask;
      } else {
        uint64_t v1 = read_gpr(s, rt, false, size == 3) & mask;
        uint64_t v2 = read_gpr(s, rt2, false, size == 3) & mask;
        if (s.smp_active && (o2 || ((inst >> 15) & 1u))) GPUVM_SYS_FENCE();
        bool ok = (s.excl_valid != 0) && (s.excl_addr == base) && (s.excl_size == total);
        if (ok) {
          bool cas_ok = false;
          if (!mem_excl_cas(s, base, nbytes, s.excl_val, v1, cas_ok)) GV_FAULT(base);
          if (cas_ok) {
            bool cas_ok2 = false;
            if (!mem_excl_cas(s, base + nbytes, nbytes, s.excl_val2, v2, cas_ok2))
              GV_FAULT(base);
            if (!cas_ok2) {
              // Best-effort rollback of the first word keeps the pair atomic
              // enough for the rare 128-bit exclusive sequences.
              bool rb = false;
              mem_excl_cas(s, base, nbytes, v1, s.excl_val, rb);
              ok = false;
            }
          } else {
            ok = false;
          }
        }
        s.excl_valid = 0;
        write_gpr(s, rs, ok ? 0ULL : 1ULL, false, false);
      }
      return true;
    }
    uint64_t base = read_gpr(s, rn, false, true);
    uint64_t addr = base; // single-register form has no offset
    if (L) {
      uint64_t raw = 0;
      if (!mem_read(s, addr, nbytes, raw)) GV_FAULT(addr);
      uint64_t res = (size == 3) ? raw : (raw & ones(nbytes * 8));
      write_gpr(s, rt, res, false, size == 3);
      if (s.smp_active && (o2 || ((inst >> 15) & 1u))) GPUVM_SYS_FENCE();
      if (!o2) {
        s.excl_valid = 1;
        s.excl_addr = addr;
        s.excl_size = nbytes;
        s.excl_val = res;
      }
    } else {
      uint64_t v = read_gpr(s, rt, false, size == 3);
      if (!o2) {
        bool ok = (s.excl_valid != 0) && (s.excl_addr == addr) && (s.excl_size == nbytes);
        if (ok) {
          bool cas_ok = false;
          if (!mem_excl_cas(s, addr, nbytes, s.excl_val, v, cas_ok)) GV_FAULT(addr);
          ok = cas_ok;
        }
        s.excl_valid = 0;
        write_gpr(s, rs, ok ? 0ULL : 1ULL, false, false);
      } else {
        if (s.smp_active) GPUVM_SYS_FENCE();
        if (!mem_excl_store(s, addr, nbytes, v)) GV_FAULT(addr);
      }
    }
    return true;
  }
    GV_UNDEF();
  }
  case 0x8: {
  // ADR / ADRP: bits 28-24 = 10000.
  if ((inst & 0x1F000000u) == 0x10000000u) {
    bool is_adrp = (inst >> 31) & 1u;
    uint64_t immlo = (inst >> 29) & 3u;
    uint64_t immhi = (inst >> 5) & 0x7FFFFu;
    uint64_t imm = sext((immhi << 2) | immlo, 21);
    uint32_t rd = inst & 0x1Fu;
    uint64_t res;
    if (is_adrp) {
      res = (cur_pc & ~0xFFFULL) + (imm << 12);
    } else {
      res = cur_pc + imm;
    }
    write_gpr(s, rd, res, false, true);
    return true;
  }
  // ADD/SUB (immediate): bits 28-24 = 10001.
  if ((inst & 0x1F000000u) == 0x11000000u) {
    bool is64 = (inst >> 31) & 1u;
    bool is_sub = ((inst >> 30) & 1u) != 0;
    bool setflags = ((inst >> 29) & 1u) != 0;
    bool shift12 = ((inst >> 22) & 1u) != 0;
    uint32_t imm12 = (inst >> 10) & 0xFFFu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    uint64_t imm = shift12 ? ((uint64_t)imm12 << 12) : (uint64_t)imm12;
    uint64_t a = read_gpr(s, rn, true, is64);
    uint64_t res = is_sub ? sub_with_carry(s, a, imm, 1, is64, setflags)
                          : add_with_carry(s, a, imm & width_mask(is64), 0, is64, setflags);
    write_gpr(s, rd, res, !setflags, is64);
    return true;
  }
    GV_UNDEF();
  }
  case 0x9: {
  // Move wide (MOVN/MOVZ/MOVK): bits 28-23 = 100101.
  if ((inst & 0x1F800000u) == 0x12800000u) {
    bool is64 = (inst >> 31) & 1u;
    uint32_t opc = (inst >> 29) & 3u;
    uint32_t hw = (inst >> 21) & 3u;
    uint32_t imm16 = (inst >> 5) & 0xFFFFu;
    uint32_t rd = inst & 0x1Fu;
    if (!is64 && hw > 1) GV_UNDEF();
    uint64_t imm = (uint64_t)imm16 << (hw * 16);
    uint64_t res;
    if (opc == 0) { // MOVN
      res = (~imm) & width_mask(is64);
    } else if (opc == 2) { // MOVZ
      res = imm;
    } else if (opc == 3) { // MOVK
      uint64_t old = read_gpr(s, rd, false, is64);
      uint64_t m = 0xFFFFULL << (hw * 16);
      res = (old & ~m) | (imm & m);
    } else {
      GV_UNDEF();
    }
    write_gpr(s, rd, res, false, is64);
    return true;
  }
  // Logical (immediate): bits 28-23 = 100100.
  if ((inst & 0x1F800000u) == 0x12000000u) {
    bool is64 = (inst >> 31) & 1u;
    uint32_t opc = (inst >> 29) & 3u;
    uint32_t N = (inst >> 22) & 1u;
    uint32_t immr = (inst >> 16) & 0x3Fu;
    uint32_t imms = (inst >> 10) & 0x3Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    // Note: for 64-bit forms N may be 0 when the element size is < 64 and the
    // element pattern is replicated across the full register.
    uint64_t imm = 0;
    if (!decode_logical_imm(N, immr, imms, is64, imm)) GV_UNDEF();
    uint64_t a = read_gpr(s, rn, false, is64);
    uint64_t res;
    if (opc == 0) res = a & imm;
    else if (opc == 1) res = a | imm;
    else if (opc == 2) res = a ^ imm;
    else { res = a & imm; set_logic_flags(s, res, is64); }
    write_gpr(s, rd, res, false, is64);
    return true;
  }
  // Bitfield (SBFM/BFM/UBFM): bits 28-23 = 100110.
  if ((inst & 0x1F800000u) == 0x13000000u) {
    bool is64 = (inst >> 31) & 1u;
    uint32_t opc = (inst >> 29) & 3u;
    uint32_t N = (inst >> 22) & 1u;
    uint32_t immr = (inst >> 16) & 0x3Fu;
    uint32_t imms = (inst >> 10) & 0x3Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    unsigned width = is64 ? 64u : 32u;
    if ((is64 ? 1u : 0u) != N) GV_UNDEF();
    if (immr >= width || imms >= width) GV_UNDEF();
    uint64_t src = read_gpr(s, rn, false, is64) & width_mask(is64);
    bool upper = (imms >= immr);
    unsigned field_w = upper ? (imms - immr + 1) : (imms + 1);
    unsigned dest_pos = upper ? 0u : (width - immr);
    uint64_t field = upper ? ((src >> immr) & ones(field_w)) : (src & ones(field_w));
    uint64_t mask = (ones(field_w) << dest_pos) & width_mask(is64);
    uint64_t res;
    if (opc == 0) { // SBFM
      uint64_t sx = sext(field, field_w);
      res = (sx << dest_pos) & width_mask(is64);
    } else if (opc == 1) { // BFM
      uint64_t old = read_gpr(s, rd, false, is64);
      res = (old & ~mask) | ((field << dest_pos) & mask);
    } else if (opc == 2) { // UBFM
      res = (field << dest_pos) & width_mask(is64);
    } else {
      GV_UNDEF();
    }
    write_gpr(s, rd, res, false, is64);
    return true;
  }
  // Extract: bits 28-23 = 100111.
  if ((inst & 0x1F800000u) == 0x13800000u) {
    bool is64 = (inst >> 31) & 1u;
    uint32_t N = (inst >> 22) & 1u;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t imms = (inst >> 10) & 0x3Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    unsigned width = is64 ? 64u : 32u;
    if ((is64 ? 1u : 0u) != N) GV_UNDEF();
    if (imms >= width) GV_UNDEF();
    uint64_t a = read_gpr(s, rn, false, is64);
    uint64_t b = read_gpr(s, rm, false, is64);
    uint64_t res;
    if (imms == 0) {
      res = b;
    } else {
      res = ((b >> imms) | (a << (width - imms))) & width_mask(is64);
    }
    write_gpr(s, rd, res, false, is64);
    return true;
  }
    GV_UNDEF();
  }
  case 0x5: {
  // Logical (shifted register): bits 28-24 = 01010.
  if ((inst & 0x1F000000u) == 0x0A000000u) {
    bool is64 = (inst >> 31) & 1u;
    uint32_t opc = (inst >> 29) & 3u;
    uint32_t shift_type = (inst >> 22) & 3u;
    bool invert = ((inst >> 21) & 1u) != 0;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t imm6 = (inst >> 10) & 0x3Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (!is64 && imm6 >= 32) GV_UNDEF();
    uint64_t b = read_gpr(s, rm, false, is64);
    b = shift_value(b, shift_type, imm6, is64);
    if (invert) b = (~b) & width_mask(is64);
    uint64_t a = read_gpr(s, rn, false, is64);
    uint64_t res;
    if (opc == 0) res = a & b;
    else if (opc == 1) res = a | b;
    else if (opc == 2) res = a ^ b;
    else { res = a & b; set_logic_flags(s, res, is64); }
    write_gpr(s, rd, res, false, is64);
    return true;
  }
  // Add/subtract (shifted register): bits 28-24 = 01011, bit 21 = 0.
  if ((inst & 0x1F000000u) == 0x0B000000u && (((inst >> 21) & 1u) == 0u)) {
    bool is64 = (inst >> 31) & 1u;
    bool is_sub = ((inst >> 30) & 1u) != 0;
    bool setflags = ((inst >> 29) & 1u) != 0;
    uint32_t shift_type = (inst >> 22) & 3u;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t imm6 = (inst >> 10) & 0x3Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (shift_type == 3) GV_UNDEF();
    if (!is64 && imm6 >= 32) GV_UNDEF();
    uint64_t b = shift_value(read_gpr(s, rm, false, is64), shift_type, imm6, is64);
    uint64_t a = read_gpr(s, rn, false, is64);
    uint64_t res = is_sub ? sub_with_carry(s, a, b, 1, is64, setflags)
                          : add_with_carry(s, a, b, 0, is64, setflags);
    write_gpr(s, rd, res, false, is64);
    return true;
  }
  // Add/subtract (extended register): bits 28-24 = 01011, bit 21 = 1.
  if ((inst & 0x1F000000u) == 0x0B000000u && (((inst >> 21) & 1u) != 0u)) {
    bool is64 = (inst >> 31) & 1u;
    bool is_sub = ((inst >> 30) & 1u) != 0;
    bool setflags = ((inst >> 29) & 1u) != 0;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t option = (inst >> 13) & 7u;
    uint32_t imm3 = (inst >> 10) & 7u;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (imm3 > 4) GV_UNDEF();
    uint64_t b = extend_value(read_gpr(s, rm, false, true), option, is64);
    b = (b << imm3) & width_mask(is64);
    uint64_t a = read_gpr(s, rn, true, is64);
    uint64_t res = is_sub ? sub_with_carry(s, a, b, 1, is64, setflags)
                          : add_with_carry(s, a, b, 0, is64, setflags);
    write_gpr(s, rd, res, !setflags, is64);
    return true;
  }
    GV_UNDEF();
  }
  case 0xD: {
  // Add/subtract (with carry): bits 28-21 = 11010000.
  if ((inst & 0x1FE0FC00u) == 0x1A000000u) {
    bool is64 = (inst >> 31) & 1u;
    bool is_sub = ((inst >> 30) & 1u) != 0; // SBC
    bool setflags = ((inst >> 29) & 1u) != 0;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    uint64_t a = read_gpr(s, rn, false, is64);
    uint64_t b = read_gpr(s, rm, false, is64);
    uint32_t cin = flag_c(s) ? 1u : 0u;
    uint64_t res;
    if (is_sub) {
      res = sub_with_carry(s, a, b, cin, is64, setflags);
    } else {
      res = add_with_carry(s, a, b, cin, is64, setflags);
    }
    write_gpr(s, rd, res, false, is64);
    return true;
  }
  // Conditional compare (immediate): bits 28-21 = 11010010, bit 30 = op, bit 11 = 0? (immediate form).
  if ((inst & 0x3FE00400u) == 0x3A400000u) {
    bool is64 = (inst >> 31) & 1u;
    bool is_ccmp = ((inst >> 30) & 1u) != 0; // 1 = CCMP (sub), 0 = CCMN (add)
    bool is_imm = ((inst >> 11) & 1u) != 0;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t nzcv_imm = inst & 0xFu;
    uint32_t cond = (inst >> 12) & 0xFu;
    uint32_t op2 = (inst >> 16) & 0x1Fu;
    if (condition_holds(s, cond)) {
      uint64_t a = read_gpr(s, rn, false, is64);
      uint64_t b = is_imm ? (uint64_t)op2 : read_gpr(s, op2, false, is64);
      if (is_ccmp) sub_with_carry(s, a, b, 1, is64, true);
      else add_with_carry(s, a, b, 0, is64, true);
    } else {
      set_nzcv(s, nzcv_imm);
    }
    return true;
  }
  // Conditional select: bits 28-21 = 11010100, bit 29 = 0.
  if ((inst & 0x3FE00000u) == 0x1A800000u && (((inst >> 29) & 1u) == 0u)) {
    bool is64 = (inst >> 31) & 1u;
    bool op = ((inst >> 30) & 1u) != 0;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t cond = (inst >> 12) & 0xFu;
    bool op2 = ((inst >> 10) & 1u) != 0;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    uint64_t res;
    if (condition_holds(s, cond)) {
      res = read_gpr(s, rn, false, is64);
    } else {
      uint64_t b = read_gpr(s, rm, false, is64);
      if (op) b = (~b) & width_mask(is64);
      if (op2) b = (b + 1ULL) & width_mask(is64);
      res = b;
    }
    write_gpr(s, rd, res, false, is64);
    return true;
  }
  // Data-processing (2 source): bits 30-21 = 0011010110.
  if ((inst & 0x7FE00000u) == 0x1AC00000u) {
    bool is64 = (inst >> 31) & 1u;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t opcode = (inst >> 10) & 0x3Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    uint64_t a = read_gpr(s, rn, false, is64);
    uint64_t b = read_gpr(s, rm, false, is64);
    uint64_t res = 0;
    if (opcode == 2) { // UDIV
      if (b == 0) res = 0;
      else res = is64 ? (a / b) : (uint64_t)((uint32_t)a / (uint32_t)b);
    } else if (opcode == 3) { // SDIV
      if (b == 0) {
        res = 0;
      } else if (is64) {
        int64_t sa = (int64_t)a;
        int64_t sb = (int64_t)b;
        res = (uint64_t)(sa / sb);
      } else {
        int32_t sa = (int32_t)(uint32_t)a;
        int32_t sb = (int32_t)(uint32_t)b;
        res = (uint64_t)(uint32_t)(sa / sb);
      }
    } else if (opcode >= 8 && opcode <= 11) { // LSLV/LSRV/ASRV/RORV
      res = shift_value(a, opcode - 8, (uint32_t)b, is64);
    } else {
      GV_UNDEF();
    }
    write_gpr(s, rd, res, false, is64);
    return true;
  }
  // Data-processing (1 source): bits 30-21 = 1011010110.
  if ((inst & 0x7FE00000u) == 0x5AC00000u) {
    bool is64 = (inst >> 31) & 1u;
    uint32_t opcode = (inst >> 10) & 0x3Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    unsigned width = is64 ? 64u : 32u;
    uint64_t a = read_gpr(s, rn, false, is64);
    uint64_t res = 0;
    if (opcode == 0) { // RBIT
      res = reverse_bits(a, width);
    } else if (opcode == 1) { // REV16
      uint64_t r = 0;
      for (unsigned i = 0; i < width; i += 16) {
        uint64_t half = (a >> i) & 0xFFFFULL;
        r |= (reverse_bytes(half, 2) & 0xFFFFULL) << i;
      }
      res = r;
    } else if (opcode == 2) { // REV32
      if (is64) {
        uint64_t lo = reverse_bytes(a & 0xFFFFFFFFULL, 4);
        uint64_t hi = reverse_bytes((a >> 32) & 0xFFFFFFFFULL, 4);
        res = (lo & 0xFFFFFFFFULL) | (hi << 32);
      } else {
        res = reverse_bytes(a & 0xFFFFFFFFULL, 4);
      }
    } else if (opcode == 3) { // REV
      res = reverse_bytes(a, is64 ? 8 : 4);
    } else if (opcode == 4) { // CLZ
      res = (uint64_t)clz_width(a, is64);
    } else if (opcode == 5) { // CLS
      uint64_t shifted;
      if (is64) shifted = (uint64_t)((int64_t)a >> 1);
      else shifted = (uint64_t)(uint32_t)((int32_t)(uint32_t)a >> 1);
      uint64_t x = a ^ shifted;
      uint32_t lz = clz_width(x, is64);
      res = (uint64_t)(lz - 1u);
    } else {
      GV_UNDEF();
    }
    write_gpr(s, rd, res, false, is64);
    return true;
  }
  // Data-processing (3 source) MADD/MSUB/SMADDL/UMADDL: bits 28-24 = 11011.
  if ((inst & 0x1F000000u) == 0x1B000000u) {
    bool is64 = (inst >> 31) & 1u;
    uint32_t op31 = (inst >> 21) & 7u;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    bool o0 = ((inst >> 15) & 1u) != 0;
    uint32_t ra = (inst >> 10) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    uint64_t res = 0;
    if (op31 == 0) { // MADD/MSUB
      uint64_t a = read_gpr(s, rn, false, is64);
      uint64_t b = read_gpr(s, rm, false, is64);
      uint64_t acc = read_gpr(s, ra, false, is64);
      uint64_t prod = a * b;
      res = o0 ? (acc - prod) : (acc + prod);
      res &= width_mask(is64);
    } else if (op31 == 1) { // SMADDL/SMSUBL (32-bit signed x signed -> 64)
      if (!is64) GV_UNDEF();
      int64_t a = (int64_t)(int32_t)(uint32_t)read_gpr(s, rn, false, true);
      int64_t b = (int64_t)(int32_t)(uint32_t)read_gpr(s, rm, false, true);
      uint64_t acc = read_gpr(s, ra, false, true);
      uint64_t prod = (uint64_t)(a * b);
      res = o0 ? (acc - prod) : (acc + prod);
    } else if (op31 == 5) { // UMADDL/UMSUBL (32-bit unsigned x unsigned -> 64)
      if (!is64) GV_UNDEF();
      uint64_t a = (uint32_t)read_gpr(s, rn, false, true);
      uint64_t b = (uint32_t)read_gpr(s, rm, false, true);
      uint64_t acc = read_gpr(s, ra, false, true);
      uint64_t prod = a * b;
      res = o0 ? (acc - prod) : (acc + prod);
    } else if (op31 == 2) { // SMULH (high 64 bits of signed 64x64)
      if (!is64) GV_UNDEF();
      uint64_t a = read_gpr(s, rn, false, true);
      uint64_t b = read_gpr(s, rm, false, true);
      uint64_t hi = mul64_hi(a, b);
      if (a >> 63) hi -= b;
      if (b >> 63) hi -= a;
      res = hi;
    } else if (op31 == 6) { // UMULH (high 64 bits of unsigned 64x64)
      if (!is64) GV_UNDEF();
      uint64_t a = read_gpr(s, rn, false, true);
      uint64_t b = read_gpr(s, rm, false, true);
      res = mul64_hi(a, b);
    } else {
      GV_UNDEF();
    }
    write_gpr(s, rd, res, false, true);
    return true;
  }
    GV_UNDEF();
  }
  default:
    return a64_step_simd_fp(s, inst, cur_pc);
  }
#undef GV_UNDEF
#undef GV_FAULT
}

} // namespace gpuvm
