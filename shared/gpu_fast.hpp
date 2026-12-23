// GPUVM GPU-native fast interpreter path (v2).
//
// Design goals, driven by measurements on the target GPU (single-warp latency):
//   * No shared-memory access for the hot state: pc/sp/nzcv/MMU bits/fetch line
//     cache live in per-thread registers.
//   * Guest GPRs are distributed across the 32 warp lanes (lane r holds x[r],
//     lane 31 holds 0) and accessed with shfl.sync; reads/writes are branchless.
//   * Instruction fetch uses a 128-byte line cache held across the warp lanes
//     (lane k holds word k), so a line hit is one shfl.sync.
//   * Arithmetic, flag computation, shifts, extends and conditions are
//     evaluated branchlessly (SEL/masks) to avoid single-warp branch stalls.
//   * SYS mode (EL0/EL1 + MMU + devices) is a compile-time template parameter,
//     eliminating all sys_mode branches from the hot loop.
//   * Cold instructions (SIMD/FP, sysregs, atomics, exceptions, faults, MMIO)
//     fall back to the full a64_step() with a single synchronisation site.
#pragma once

#include <cstdint>

#if !defined(__CUDACC__)
// Host-side shim so the GPU fast interpreter can also be differential-tested
// on the CPU reference runner (hv --fast).
#define __device__
#define __forceinline__ inline
#define __noinline__
struct uint4 {
  uint32_t x, y, z, w;
};
#endif

#include "a64_isa.hpp"

namespace gpuvm {

static __device__ __noinline__ bool gpu_a64_step_slow(A64State& sh) {
  return a64_step(sh);
}

static __device__ __noinline__ uint64_t gpu_a64_translate_slow(A64State& sh, uint64_t va,
                                                               uint32_t write) {
  uint64_t pa = 0;
  uint32_t dfsc = 0;
  if (!a64_translate(sh, va, write != 0, false, pa, dfsc)) return ~0ULL;
  return pa;
}

// Instruction-fetch page translation with execute permission checks, used by the
// fast fetch path when the vCPU crosses into a new 4 KiB code page. Keeping the
// translation here avoids a full slow-interpreter step (and its decode/fault
// machinery) on every page crossing.
static __device__ __noinline__ uint64_t gpu_a64_fetch_translate_slow(A64State& sh, uint64_t va) {
  uint64_t pa = 0;
  uint32_t dfsc = 0;
  if (!a64_translate(sh, va, false, true, pa, dfsc)) return ~0ULL;
  return pa;
}

template <bool SYS>
struct FastState {
  uint64_t pc;
  uint64_t sp;
  uint32_t nzcv;
  uint32_t sp_slot;
  uint32_t el;
  uint32_t sp_sel;
  uint32_t daif;
  uint32_t irq_line;
  uint32_t mmio_done;
  uint64_t sctlr;
  uint64_t tcr;
  uint64_t ram;
  uint64_t ram_base;
  uint64_t ram_size;
  uint64_t dirty_map;
  uint64_t ifetch_va_page;
  uint64_t ifetch_pa_page;
  uint32_t ifetch_valid;
  uint32_t ifetch_el;
  uint32_t line_tag;   // 128-byte line number (pa >> 7), INVALID when empty
  uint32_t pending;    // pending IRQ/MMIO that must be serviced by the slow path
  uint64_t tc_va_page; // last data TLB entry (register cache)
  uint64_t tc_pa_page;
  uint32_t tc_flags;
  uint32_t tc_valid;
  uint32_t pf_ok;
  uint32_t pf_word;
  uint64_t pf_pc;
  uint64_t cur_pa;
  uint32_t dirty_last;
  uint32_t dirty_last_valid;
#if defined(GPUVM_PROFILE)
  uint64_t dbg_fast, dbg_fb_fetch, dbg_fb_exec, dbg_fb_irq, dbg_fb_mmio, dbg_tlb_slow;
  uint64_t dbg_p_fetch, dbg_p_exec, dbg_p_tlb;
#endif
};

static constexpr uint32_t FAST_LINE_INVALID = 0xFFFFFFFFu;

// ---------- state load / sync ----------

template <bool SYS>
static __device__ __forceinline__ void fast_load(const A64State& sh, FastState<SYS>& f) {
  f.pc = sh.pc;
  f.nzcv = sh.nzcv;
  f.el = sh.el;
  f.sp_sel = sh.sp_sel;
  f.daif = sh.daif;
  if (SYS) {
    f.sctlr = sh.sctlr_el1;
    f.tcr = sh.tcr_el1;
    f.ifetch_va_page = sh.ifetch_va_page;
    f.ifetch_pa_page = sh.ifetch_pa_page;
    f.ifetch_valid = sh.ifetch_valid;
    f.ifetch_el = sh.ifetch_el;
    f.irq_line = sh.irq_line;
    f.mmio_done = sh.mmio_done;
    if (sh.el != 0 && sh.sp_sel) {
      f.sp = sh.sp_el1;
      f.sp_slot = 2;
    } else {
      f.sp = sh.sp_el0;
      f.sp_slot = 1;
    }
  } else {
    f.sp = sh.sp;
    f.sp_slot = 0;
  }
  f.ram = (uint64_t)(uintptr_t)sh.ram;
  f.ram_base = sh.ram_base;
  f.ram_size = sh.ram_size;
  f.dirty_map = (uint64_t)(uintptr_t)sh.dirty_map;
  f.line_tag = FAST_LINE_INVALID;
  f.tc_valid = 0;
  f.pf_ok = 0;
  f.pf_pc = 0;
  f.pf_word = 0;
  f.cur_pa = 0;
  f.dirty_last = 0;
  f.dirty_last_valid = 0;
  if (SYS) {
    f.pending = (f.irq_line && (f.daif & 2u) == 0) ? 1u : (f.mmio_done ? 1u : 0u);
  } else {
    f.pending = 0;
  }
}

template <bool SYS>
static __device__ __forceinline__ void fast_sync_to(A64State& sh, FastState<SYS>& f) {
  sh.pc = f.pc;
  sh.nzcv = f.nzcv;
  if (SYS) {
    sh.el = f.el;
    sh.sp_sel = f.sp_sel;
    sh.daif = f.daif;
    sh.sctlr_el1 = f.sctlr;
    sh.tcr_el1 = f.tcr;
    sh.ifetch_va_page = f.ifetch_va_page;
    sh.ifetch_pa_page = f.ifetch_pa_page;
    sh.ifetch_valid = f.ifetch_valid;
    sh.ifetch_el = f.ifetch_el;
    if (f.sp_slot == 1) sh.sp_el0 = f.sp;
    else if (f.sp_slot == 2) sh.sp_el1 = f.sp;
  } else {
    sh.sp = f.sp;
  }
}

// ---------- branchless arithmetic helpers ----------

static __device__ __forceinline__ uint64_t fast_shift(uint64_t v, uint32_t type,
                                                      uint32_t amount, bool is64) {
  uint64_t mask = is64 ? ~0ULL : 0xFFFFFFFFULL;
  uint32_t amt = amount & (is64 ? 63u : 31u);
  v &= mask;
  uint64_t lsl = (v << amt) & mask;
  uint64_t lsr = v >> amt;
  int64_t sv = is64 ? (int64_t)v : (int64_t)(int32_t)(uint32_t)v;
  uint64_t asr = (uint64_t)(sv >> amt) & mask;
  uint32_t width = is64 ? 64u : 32u;
  uint64_t ror = ((v >> amt) | (v << ((width - amt) & 63u))) & mask;
  uint32_t t = type & 3u;
  uint64_t res = (t == 0u) ? lsl : ((t == 1u) ? lsr : ((t == 2u) ? asr : ror));
  return res & mask;
}

static __device__ __forceinline__ uint64_t fast_extend(uint64_t v, uint32_t option,
                                                       bool is64) {
  uint32_t o = option & 7u;
  uint32_t bits = ((o & 3u) == 3u) ? 64u : (8u << (o & 3u));
  uint64_t msk = (bits == 64u) ? ~0ULL : ((1ULL << bits) - 1ULL);
  uint64_t uext = v & msk;
  uint32_t sh = (64u - bits) & 63u;
  uint64_t sextv = (bits == 64u) ? v : (uint64_t)((int64_t)(v << sh) >> sh);
  uint64_t res = ((o & 4u) != 0u) ? sextv : uext;
  return res & (is64 ? ~0ULL : 0xFFFFFFFFULL);
}

template <bool SYS>
static __device__ __forceinline__ uint64_t fast_addc(FastState<SYS>& f, uint64_t a, uint64_t b,
                                                     uint32_t cin, bool is64, bool setf) {
  uint64_t mask = is64 ? ~0ULL : 0xFFFFFFFFULL;
  uint64_t aa = a & mask;
  uint64_t bb = b & mask;
  if (!setf) {
    return (aa + bb + (uint64_t)(cin & 1u)) & mask;
  }
  uint64_t s1 = aa + bb;
  bool c1 = s1 < aa;
  uint64_t s2 = s1 + (uint64_t)(cin & 1u);
  bool c2 = s2 < s1;
  bool carry = is64 ? (c1 | c2) : ((s2 >> 32) != 0ULL);
  uint64_t res = s2 & mask;
  uint32_t sh = is64 ? 63u : 31u;
  uint32_t sign = (uint32_t)((res >> sh) & 1ULL);
  uint32_t zero = (res == 0) ? 1u : 0u;
  uint32_t ovf = (uint32_t)((((aa ^ res) & (bb ^ res)) >> sh) & 1ULL);
  f.nzcv = (sign << 3) | (zero << 2) | ((carry ? 1u : 0u) << 1) | ovf;
  return res;
}

template <bool SYS>
static __device__ __forceinline__ uint64_t fast_subc(FastState<SYS>& f, uint64_t a, uint64_t b,
                                                     uint32_t cin, bool is64, bool setf) {
  uint64_t mask = is64 ? ~0ULL : 0xFFFFFFFFULL;
  return fast_addc(f, a & mask, (~b) & mask, cin, is64, setf);
}

template <bool SYS>
static __device__ __forceinline__ void fast_logic_flags(FastState<SYS>& f, uint64_t res,
                                                        bool is64) {
  uint32_t sh = is64 ? 63u : 31u;
  uint32_t sign = (uint32_t)((res >> sh) & 1ULL);
  uint32_t zero = (res == 0) ? 1u : 0u;
  f.nzcv = (sign << 3) | (zero << 2);
}

static __device__ __forceinline__ bool fast_cond(uint32_t nzcv, uint32_t cond) {
  bool N = ((nzcv >> 3) & 1u) != 0;
  bool Z = ((nzcv >> 2) & 1u) != 0;
  bool C = ((nzcv >> 1) & 1u) != 0;
  bool V = (nzcv & 1u) != 0;
  bool a0 = Z;
  bool a1 = C;
  bool a2 = N;
  bool a3 = V;
  bool a4 = C && !Z;
  bool a5 = (N == V);
  bool a6 = (!Z) && a5;
  bool a7 = true;
  uint32_t g = (cond >> 1) & 7u;
  bool hi = (g & 4u) ? ((g & 2u) ? ((g & 1u) ? a7 : a6) : ((g & 1u) ? a5 : a4))
                     : ((g & 2u) ? ((g & 1u) ? a3 : a2) : ((g & 1u) ? a1 : a0));
  return hi != ((cond & 1u) != 0u);
}

// Branchless logical-immediate decode. Returns false for reserved encodings.
static __device__ __forceinline__ bool fast_decode_logic_imm(uint32_t N, uint32_t immr,
                                                             uint32_t imms, bool is64,
                                                             uint64_t& imm) {
  uint32_t combined = (N << 6) | ((~imms) & 0x3Fu);
  int len = 63 - (int)clz64(combined);
  int clen = len < 0 ? 0 : len;
  uint32_t levels = (1u << (uint32_t)clen) - 1u;
  uint32_t s_val = imms & levels;
  uint32_t r_val = immr & levels;
  uint32_t esize = 1u << (uint32_t)clen;
  bool bad = (combined == 0u) || (len < 1) || (s_val == levels) ||
             (!is64 && esize > 32u);
  if (bad) {
    imm = 0;
    return false;
  }
  uint64_t welem = ones(s_val + 1u);
  uint32_t mask_bits = esize >= 64u ? 64u : esize;
  uint64_t emask = ones(mask_bits);
  uint32_t r = r_val & (esize - 1u);
  uint64_t elem = ((welem >> r) | (welem << ((esize - r) & 63u))) & emask;
  // Replicate element across the full register: multiply by ones(pattern)
  // whose bit fields are spaced esize apart (fields do not overlap).
  uint64_t m = 1ULL;
  m |= m << (esize & 63u);
  m |= m << ((2u * esize) & 63u);
  m |= m << ((4u * esize) & 63u);
  m |= m << ((8u * esize) & 63u);
  m |= m << ((16u * esize) & 63u);
  m |= m << ((32u * esize) & 63u);
  imm = (elem * m) & (is64 ? ~0ULL : 0xFFFFFFFFULL);
  return true;
}

// ---------- register file access (branchless) ----------

template <bool SYS>
static __device__ __forceinline__ uint64_t fast_r(const A64State& sh, const FastState<SYS>& f,
                                                  uint32_t r, bool use_sp, bool is64) {
  uint64_t v = sh.x[r];  // x[31] is a permanent zero slot
  bool is_sp = (r == 31u) && use_sp;
  v = is_sp ? f.sp : v;
  uint64_t mask = is64 ? ~0ULL : 0xFFFFFFFFULL;
  return v & mask;
}

template <bool SYS>
static __device__ __forceinline__ void fast_w(A64State& sh, FastState<SYS>& f, uint32_t r,
                                              uint64_t v, bool use_sp, bool is64) {
  uint64_t mask = is64 ? ~0ULL : 0xFFFFFFFFULL;
  v &= mask;
  bool is_sp = (r == 31u) && use_sp;
  f.sp = is_sp ? v : f.sp;
  if (r < 31u) sh.x[r] = v;
}

// ---------- memory access ----------

template <bool SYS>
static __device__ __forceinline__ bool fast_pa_in_ram(const FastState<SYS>& f, uint64_t pa,
                                                      unsigned size) {
  uint64_t off = pa - f.ram_base;
  return (f.ram != 0ULL) && (off <= (f.ram_size - (uint64_t)size));
}

template <bool SYS>
static __device__ __forceinline__ void fast_pa_read(const FastState<SYS>& f, uint64_t pa,
                                                    unsigned size, uint64_t& out) {
  uint64_t off = pa - f.ram_base;
  const uint8_t* p = (const uint8_t*)(f.ram + off);
  if (size == 8u && (off & 7ULL) == 0) {
    uint64_t v;
    __builtin_memcpy(&v, p, 8);
    out = v;
  } else if (size == 4u && (off & 3ULL) == 0) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    out = v;
  } else if (size == 2u && (off & 1ULL) == 0) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    out = v;
  } else if (size == 1u) {
    out = (uint64_t)p[0];
  } else {
    uint64_t v = 0;
    for (unsigned i = 0; i < size; ++i) v |= (uint64_t)p[i] << (8 * i);
    out = v;
  }
}

template <bool SYS>
static __device__ __forceinline__ void fast_pa_write(A64State& sh, FastState<SYS>& f,
                                                     uint64_t pa, unsigned size, uint64_t v) {
  uint64_t off = pa - f.ram_base;
  if (f.dirty_map) {
    uint32_t page = (uint32_t)(off >> 12);
    if (!f.dirty_last_valid || page != f.dirty_last) {
      uint8_t* dm = (uint8_t*)(f.dirty_map + page);
      *dm = 1;
      f.dirty_last = page;
      f.dirty_last_valid = 1;
    }
  }
  // Invalidate the fast instruction line cache if the store touches it.
  uint32_t ln1 = (uint32_t)(pa >> 7);
  uint32_t ln2 = (uint32_t)((pa + size - 1u) >> 7);
  bool hit = (ln1 == f.line_tag) | (ln2 == f.line_tag);
  f.line_tag = hit ? FAST_LINE_INVALID : f.line_tag;
  f.pf_ok = hit ? 0u : f.pf_ok;
  (void)sh;
  uint8_t* p = (uint8_t*)(f.ram + off);
  if (size == 8u && (off & 7ULL) == 0) {
    __builtin_memcpy(p, &v, 8);
  } else if (size == 4u && (off & 3ULL) == 0) {
    uint32_t x = (uint32_t)v;
    __builtin_memcpy(p, &x, 4);
  } else if (size == 2u && (off & 1ULL) == 0) {
    uint16_t x = (uint16_t)v;
    __builtin_memcpy(p, &x, 2);
  } else if (size == 1u) {
    p[0] = (uint8_t)v;
  } else {
    for (unsigned i = 0; i < size; ++i) p[i] = (uint8_t)((v >> (8 * i)) & 0xFF);
  }
}

// Resolve a guest VA to a host/device PA. Returns true on success.
// On a TLB miss the page-table walk is performed via a64_translate() (without
// re-running the whole slow instruction); faults and MMIO return false so the
// caller falls back to a64_step() for exact exception/MMIO semantics.
template <bool SYS>
static __device__ __forceinline__ bool fast_resolve(A64State& sh, FastState<SYS>& f,
                                                    uint64_t va, unsigned size, bool write,
                                                    uint64_t& pa) {
  if (!SYS) {
    pa = va;
    return fast_pa_in_ram(f, va, size);
  }
  if (size > 1u && ((unsigned)(va & 0xFFFULL) + size) > 0x1000u) {
#if defined(GPUVM_PROFILE)
    sh.fast_dbg[22]++;
#endif
    return false;
  }
  if ((f.sctlr & 1ULL) == 0) {
    pa = va;
    bool ok = fast_pa_in_ram(f, va, size);
#if defined(GPUVM_PROFILE)
    if (!ok) sh.fast_dbg[23]++;
#endif
    return ok;
  }
  // Mirror a64_translate's TLB lookup: determine TTBR0/TTBR1 selection and
  // apply TBI0/TBI1 masking (Linux sets TBI1, so kernel VAs have a non-zero
  // top byte and must be masked before the TLB page lookup).
  // Register single-entry TLB cache keyed on the raw VA page (hit for dense or
  // repeated accesses without re-decoding TCR/TBI on every access).
  uint32_t tf;
  uint64_t tpa;
  bool hit;
  uint64_t raw_page = va & ~0xFFFULL;
  if (f.tc_valid && f.tc_va_page == raw_page) {
    tf = f.tc_flags;
    tpa = f.tc_pa_page;
    hit = true;
  } else {
    uint32_t t0sz = (uint32_t)(f.tcr & 0x3Fu);
    uint32_t t1sz = (uint32_t)((f.tcr >> 16) & 0x3Fu);
    bool upper;
    if (t0sz >= 64u) upper = true;
    else if (t0sz == 0u) upper = false;
    else upper = (va >> (64u - t0sz)) != 0ULL;
    bool mask_top = upper ? (((f.tcr >> 38) & 1u) != 0u) : (((f.tcr >> 37) & 1u) != 0u);
    uint64_t tva = mask_top ? (va & 0x00FFFFFFFFFFFFFFULL) : va;
    uint64_t va_page = tva & ~0xFFFULL;
    unsigned idx = (unsigned)((tva >> 12) & (A64State::TLB_SIZE - 1u));
    tf = sh.tlb_flags[idx];
    tpa = sh.tlb_pa[idx];
    hit = ((tf & 1u) != 0u) && (sh.tlb_va[idx] == va_page);
    if (hit) {
      f.tc_valid = 1u;
      f.tc_va_page = raw_page;
      f.tc_pa_page = tpa;
      f.tc_flags = tf;
    }
  }
  bool ap1 = ((tf >> 1) & 1u) != 0;
  bool ap2 = ((tf >> 2) & 1u) != 0;
  bool dbm = ((tf >> 5) & 1u) != 0;
  bool allowed = true;
  if (f.el == 0) {
    allowed = ap1 && !(write && ap2);
  } else if (write && ap2) {
    allowed = dbm && (((f.sctlr >> 21) & 1ULL) != 0);
  }
  if (hit && allowed) {
    pa = tpa | (va & 0xFFFULL);
    bool ok = fast_pa_in_ram(f, pa, size);
#if defined(GPUVM_PROFILE)
    if (!ok) sh.fast_dbg[28]++;
#endif
    return ok;
  }
  if (hit) {
#if defined(GPUVM_PROFILE)
    sh.fast_dbg[27]++;
#endif
    return false;  // permission fault -> slow path delivers data abort
  }
#if defined(GPUVM_PROFILE)
  sh.fast_dbg[21]++;
#endif
  uint64_t spa = gpu_a64_translate_slow(sh, va, write ? 1u : 0u);
  if (spa == ~0ULL) {
#if defined(GPUVM_PROFILE)
    sh.fast_dbg[26]++;
#endif
    return false;
  }
  f.tc_valid = 0;
  pa = spa;
  bool ok = fast_pa_in_ram(f, pa, size);
#if defined(GPUVM_PROFILE)
  if (!ok) sh.fast_dbg[29]++;
#endif
  return ok;
}

// ---------- fetch ----------

template <bool SYS>
static __device__ __forceinline__ bool fast_fetch(A64State& sh, FastState<SYS>& f,
                                                  uint32_t& inst) {
  bool pf_hit = (f.pf_ok != 0u) && (f.pf_pc == f.pc);
  if (SYS) pf_hit = pf_hit && (f.pending == 0u);
  uint64_t pa;
  if (pf_hit) {
    inst = f.pf_word;
    pa = f.cur_pa;
  } else {
    bool page_ok = true;
    if (SYS) {
      bool mmu = (f.sctlr & 1ULL) != 0;
      uint64_t va_page = f.pc & ~0xFFFULL;
      page_ok = !mmu || (f.ifetch_valid && f.ifetch_va_page == va_page && f.ifetch_el == f.el);
      if (!page_ok && mmu && f.pending == 0u) {
        uint64_t tpa = gpu_a64_fetch_translate_slow(sh, f.pc);
        if (tpa != ~0ULL) {
          f.ifetch_va_page = va_page;
          f.ifetch_pa_page = tpa & ~0xFFFULL;
          f.ifetch_el = f.el;
          f.ifetch_valid = 1u;
          page_ok = true;
        }
      }
      pa = mmu ? (f.ifetch_pa_page | (f.pc & 0xFFFULL)) : f.pc;
    } else {
      pa = f.pc;
    }
    uint32_t ln = (uint32_t)(pa >> 7);
    uint32_t off = (uint32_t)((pa >> 2) & 31u);
    uint32_t w = sh.fast_line[off];
    bool special = !page_ok || (ln != f.line_tag) || (f.pending != 0u);
    if (special) {
      if (!page_ok || f.pending != 0u) {
#if defined(GPUVM_PROFILE)
        if (!page_ok) sh.fast_dbg[30]++;
#endif
        return false;
      }
      uint64_t line_pa = pa & ~(uint64_t)(A64State::ICACHE_LINE_BYTES - 1);
      if (!fast_pa_in_ram(f, line_pa, A64State::ICACHE_LINE_BYTES)) return false;
      const uint8_t* src = (const uint8_t*)(f.ram + (line_pa - f.ram_base));
      if ((((uintptr_t)src) & 15u) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(sh.fast_line);
        for (unsigned i = 0; i < A64State::ICACHE_LINE_BYTES / 16u; ++i) d4[i] = s4[i];
      } else {
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
        for (unsigned i = 0; i < 32u; ++i) sh.fast_line[i] = s32[i];
      }
      f.line_tag = ln;
      w = sh.fast_line[off];
    }
    inst = w;
  }
  // Schedule a prefetch of the sequential next instruction word (overlaps
  // with this instruction's execution). Same physical page + same 128B line.
  bool can_pf = ((pa & 0xFFFULL) <= 0xFFBULL);
  uint64_t pa_next = pa + 4ULL;
  f.cur_pa = pa_next;
  uint32_t ln_next = (uint32_t)(pa_next >> 7);
  bool pf = can_pf && (ln_next == f.line_tag);
  if (SYS) pf = pf && (f.pending == 0u);
  f.pf_ok = pf ? 1u : 0u;
  f.pf_pc = f.pc + 4;
  f.pf_word = sh.fast_line[(uint32_t)((pa_next >> 2) & 31u)];
  return true;
}

// ---------- fallback ----------

template <bool SYS>
static __device__ __forceinline__ bool fast_fallback(A64State& sh, FastState<SYS>& f) {
  fast_sync_to(sh, f);
  // The fast path does not maintain the slow interpreter's shared icache
  // (guest stores only invalidate the fast line cache); clear it before the
  // slow step so it refetches any patched instructions from RAM.
  for (unsigned i = 0; i < A64State::ICACHE_LINES; ++i)
    sh.icache_tags[i] = A64State::ICACHE_INVALID_TAG;
  bool cont = gpu_a64_step_slow(sh);
  if (!cont && sh.sys_mode && sh.trap == TRAP_NONE) cont = true;
  fast_load(sh, f);
  return cont;
}

// ---------- load/store helpers (shared by single/pair handlers) ----------

template <bool SYS>
static __device__ __forceinline__ int fast_do_store(A64State& sh, FastState<SYS>& f,
                                                    uint64_t addr, unsigned nbytes,
                                                    uint64_t val) {
  uint64_t pa = 0;
  if (!fast_resolve<SYS>(sh, f, addr, nbytes, true, pa)) return 0;
  fast_pa_write<SYS>(sh, f, pa, nbytes, val);
  return 1;
}

template <bool SYS>
static __device__ __forceinline__ int fast_do_load(A64State& sh, FastState<SYS>& f,
                                                   uint64_t addr, unsigned nbytes,
                                                   uint64_t& out) {
  uint64_t pa = 0;
  if (!fast_resolve<SYS>(sh, f, addr, nbytes, false, pa)) return 0;
  fast_pa_read<SYS>(f, pa, nbytes, out);
  return 1;
}

// ---------- instruction execution ----------

template <bool SYS>
static __device__ __forceinline__ int fast_exec(A64State& sh, FastState<SYS>& f, uint32_t inst,
                                                uint64_t cur_pc) {
  const uint64_t next_pc = cur_pc + 4;
#define FDONE()                                                                          \
  do {                                                                                   \
    f.pc = next_pc;                                                                      \
    return 1;                                                                            \
  } while (0)

  uint32_t op0 = (inst >> 25) & 0xFu;

  if (op0 == 0x5u) {
    if ((inst & 0x1F000000u) == 0x0B000000u) {  // add/sub shifted or extended register
      bool is64 = (inst >> 31) & 1u;
      bool is_sub = ((inst >> 30) & 1u) != 0;
      bool setf = ((inst >> 29) & 1u) != 0;
      bool extended = ((inst >> 21) & 1u) != 0;
      uint64_t a, b;
      uint32_t rd = inst & 0x1Fu;
      uint32_t rn = (inst >> 5) & 0x1Fu;
      bool use_sp_rd = false;
      uint32_t rm = (inst >> 16) & 0x1Fu;
      if (!extended) {
        uint32_t shift_type = (inst >> 22) & 3u;
        uint32_t imm6 = (inst >> 10) & 0x3Fu;
        bool bad = (shift_type == 3u) | (!is64 && (imm6 >= 32u));
        if (bad) return 0;
        b = fast_shift(fast_r<SYS>(sh, f, rm, false, is64), shift_type, imm6, is64);
        a = fast_r<SYS>(sh, f, rn, false, is64);
      } else {
        uint32_t option = (inst >> 13) & 7u;
        uint32_t imm3 = (inst >> 10) & 7u;
        if (imm3 > 4u) return 0;
        b = fast_extend(fast_r<SYS>(sh, f, rm, false, true), option, is64);
        b = (b << imm3) & (is64 ? ~0ULL : 0xFFFFFFFFULL);
        a = fast_r<SYS>(sh, f, rn, true, is64);
        use_sp_rd = !setf;
      }
      uint64_t res = is_sub ? fast_subc<SYS>(f, a, b, 1, is64, setf)
                            : fast_addc<SYS>(f, a, b, 0, is64, setf);
      fast_w<SYS>(sh, f, rd, res, use_sp_rd, is64);
      FDONE();
    }
    if ((inst & 0x1F000000u) == 0x0A000000u) {  // logical shifted register
      bool is64 = (inst >> 31) & 1u;
      uint32_t opc = (inst >> 29) & 3u;
      uint32_t shift_type = (inst >> 22) & 3u;
      bool invert = ((inst >> 21) & 1u) != 0;
      uint32_t rm = (inst >> 16) & 0x1Fu;
      uint32_t imm6 = (inst >> 10) & 0x3Fu;
      uint32_t rn = (inst >> 5) & 0x1Fu;
      uint32_t rd = inst & 0x1Fu;
      if (!is64 && imm6 >= 32u) return 0;
      uint64_t b = fast_shift(fast_r<SYS>(sh, f, rm, false, is64), shift_type, imm6, is64);
      uint64_t mask = is64 ? ~0ULL : 0xFFFFFFFFULL;
      if (invert) b = (~b) & mask;
      uint64_t a = fast_r<SYS>(sh, f, rn, false, is64);
      uint64_t res = (opc == 0u) ? (a & b) : ((opc == 1u) ? (a | b) : ((opc == 2u) ? (a ^ b) : (a & b)));
      if (opc == 3u) fast_logic_flags<SYS>(f, res, is64);
      fast_w<SYS>(sh, f, rd, res, false, is64);
      FDONE();
    }
    return 0;
  }

  // Add/sub + logical shifted register (op0 5) is the most frequent group.


  // Group A/B: branches, conditions, hints, sysregs. (B/BL also has op0 0xA.)
  if (op0 == 0xAu || op0 == 0xBu) {
    if ((inst & 0xFF000010u) == 0x54000000u) {  // B.cond (branchless target select)
      uint32_t cond = inst & 0xFu;
      uint64_t off = sext((uint64_t)((inst >> 5) & 0x7FFFFu) << 2, 21);
      f.pc = fast_cond(f.nzcv, cond) ? (cur_pc + off) : next_pc;
      return 1;
    }
    if ((inst & 0xFFFFF01Fu) == 0xD503201Fu) {  // hints (NOP/YIELD/SEV/WFE/WFI)
      if (SYS && inst == 0xD503207Fu) return 0;  // WFI traps; WFE is a no-op
      FDONE();
    }
    if ((inst & 0x7C000000u) == 0x14000000u) {  // B / BL
      uint64_t imm = sext((uint64_t)(inst & 0x03FFFFFFu) << 2, 28);
      if ((inst >> 31) != 0u) sh.x[30] = cur_pc + 4;
      f.pc = cur_pc + imm;
      return 1;
    }
    if ((inst & 0xFE000000u) == 0xD6000000u) {  // BR / BLR / RET
      uint32_t low = inst & 0xFFFFFC1Fu;
      bool is_br = low == 0xD61F0000u;
      bool is_blr = low == 0xD63F0000u;
      bool is_ret = low == 0xD65F0000u;
      if (!(is_br || is_blr || is_ret)) return 0;  // ERET etc.
      uint32_t rn = (inst >> 5) & 0x1Fu;
      uint64_t target = fast_r<SYS>(sh, f, rn, false, true);
      if (is_blr) sh.x[30] = cur_pc + 4;
      f.pc = target;
      return 1;
    }
    if ((inst & 0x7E000000u) == 0x34000000u) {  // CBZ / CBNZ
      bool is64 = (inst >> 31) & 1u;
      bool is_nz = ((inst >> 24) & 1u) != 0;
      uint32_t rt = inst & 0x1Fu;
      uint64_t off = sext((uint64_t)((inst >> 5) & 0x7FFFFu) << 2, 21);
      uint64_t val = fast_r<SYS>(sh, f, rt, false, is64);
      bool take = is_nz ? (val != 0) : (val == 0);
      f.pc = take ? (cur_pc + off) : next_pc;
      return 1;
    }
    if ((inst & 0x7E000000u) == 0x36000000u) {  // TBZ / TBNZ
      bool is_nz = ((inst >> 24) & 1u) != 0;
      uint32_t b5 = (inst >> 31) & 1u;
      uint32_t bitpos = (b5 << 5) | ((inst >> 19) & 0x1Fu);
      uint64_t off = sext((uint64_t)((inst >> 5) & 0x3FFFu) << 2, 16);
      uint32_t rt = inst & 0x1Fu;
      uint64_t val = fast_r<SYS>(sh, f, rt, false, true);
      bool bit = ((val >> bitpos) & 1ULL) != 0;
      bool take = is_nz ? bit : !bit;
      f.pc = take ? (cur_pc + off) : next_pc;
      return 1;
    }
    if ((inst & 0xFFFFF000u) == 0xD5033000u) {  // barriers (DMB/DSB/ISB)
      if (inst == 0xD5033F5Fu) return 0;        // CLREX
      if (SYS && sh.smp_active && inst != 0xD5033FDFu) GPUVM_SYS_FENCE();
      FDONE();
    }
    if ((inst & 0xFFFFF0DFu) == 0xD50340DFu) {  // DAIFSet / DAIFClr (bit5 = clr)
      uint32_t bits = (inst >> 8) & 0xFu;
      bool clr = ((inst >> 5) & 1u) != 0;
      f.daif = clr ? (f.daif & ~bits) : (f.daif | bits);
      if (SYS) f.pending = (f.irq_line && (f.daif & 2u) == 0) ? 1u : (f.mmio_done ? 1u : 0u);
      FDONE();
    }
    return 0;
  }

  if (op0 == 0xCu) {
    // LSE atomics share this opcode space; leave them to the slow path.
    if ((inst & 0x3F200C00u) == 0x38200000u) return 0;
    // Load/store register (single) and load literal.
    if ((inst & 0x3E000000u) == 0x38000000u) {
      uint32_t size = (inst >> 30) & 3u;
      unsigned nbytes = 1u << size;
      uint32_t opc = (inst >> 22) & 3u;
      uint32_t rt = inst & 0x1Fu;
      uint32_t rn = (inst >> 5) & 0x1Fu;
      uint32_t mode = (inst >> 24) & 3u;
      uint64_t base = fast_r<SYS>(sh, f, rn, true, true);
      uint64_t addr;
      uint32_t wb_kind = 0;
      uint64_t wb_val = 0;
      if (mode == 1u) {
        uint64_t imm12 = (inst >> 10) & 0xFFFu;
        addr = base + (imm12 << size);
      } else if (mode == 0u && (((inst >> 21) & 1u) == 0u)) {
        uint32_t idx_mode = (inst >> 10) & 3u;
        int64_t imm9 = (int64_t)sext((inst >> 12) & 0x1FFu, 9);
        uint64_t a2 = base + (uint64_t)imm9;
        addr = (idx_mode == 1u) ? base : a2;
        wb_kind = (idx_mode == 1u) ? 1u : ((idx_mode == 3u) ? 2u : 0u);
        wb_val = a2;
      } else if (mode == 0u && (((inst >> 10) & 3u) == 2u)) {
        uint32_t rm = (inst >> 16) & 0x1Fu;
        uint32_t option = (inst >> 13) & 7u;
        bool scaled = ((inst >> 12) & 1u) != 0;
        uint64_t idx = fast_extend(fast_r<SYS>(sh, f, rm, false, true), option, true);
        idx = scaled ? (idx << size) : idx;
        addr = base + idx;
      } else {
        return 0;
      }
      bool is_store = (opc == 0u);
      uint64_t raw = 0;
      if (is_store) {
        uint64_t v = fast_r<SYS>(sh, f, rt, false, size == 3);
        if (!fast_do_store<SYS>(sh, f, addr, nbytes, v)) return 0;
      } else {
        if (!fast_do_load<SYS>(sh, f, addr, nbytes, raw)) return 0;
        if (size == 3u && opc == 2u) FDONE();  // PRFM (prefetch hint, no-op)
        uint64_t res;
        bool dest64;
        if (opc == 1u) {
          res = raw & ones(nbytes * 8);
          dest64 = (size == 3);
        } else if (opc == 2u) {
          if (size == 3u) return 0;
          res = sext(raw, nbytes * 8);
          dest64 = true;
        } else {
          if (size == 3u) return 0;
          res = sext(raw, nbytes * 8) & 0xFFFFFFFFULL;
          dest64 = false;
        }
        fast_w<SYS>(sh, f, rt, res, false, dest64);
      }
      if (wb_kind != 0u) fast_w<SYS>(sh, f, rn, wb_val, true, true);
      FDONE();
    }
    if ((inst & 0x3F000000u) == 0x18000000u) {  // load literal
      uint32_t opc = (inst >> 30) & 3u;
      if (opc == 3u) FDONE();
      uint64_t off = sext((uint64_t)((inst >> 5) & 0x7FFFFu) << 2, 21);
      uint32_t rt = inst & 0x1Fu;
      uint64_t addr = cur_pc + off;
      unsigned nbytes = (opc == 1u) ? 8u : 4u;
      uint64_t raw = 0;
      if (!fast_do_load<SYS>(sh, f, addr, nbytes, raw)) return 0;
      if (opc == 0u) fast_w<SYS>(sh, f, rt, raw & 0xFFFFFFFFULL, false, false);
      else if (opc == 1u) fast_w<SYS>(sh, f, rt, raw, false, true);
      else fast_w<SYS>(sh, f, rt, sext(raw, 32), false, true);
      FDONE();
    }
    return 0;
  }

  if (op0 == 0x4u) {
    if ((inst & 0x3E000000u) == 0x28000000u) {  // LDP / STP
      uint32_t opc = (inst >> 30) & 3u;
      bool L = ((inst >> 22) & 1u) != 0;
      uint32_t mode = (inst >> 23) & 3u;
      if ((opc == 1u && !L) || opc == 3u) return 0;
      uint32_t rt2 = (inst >> 10) & 0x1Fu;
      uint32_t rn = (inst >> 5) & 0x1Fu;
      uint32_t rt = inst & 0x1Fu;
      bool is64elem = (opc == 2u);
      unsigned elemsize = is64elem ? 8u : 4u;
      int64_t imm7 = (int64_t)sext((inst >> 15) & 0x7Fu, 7);
      int64_t offset = imm7 * (int64_t)elemsize;
      uint64_t base = fast_r<SYS>(sh, f, rn, true, true);
      uint64_t addr = base + (uint64_t)offset;
      uint64_t access_addr = (mode == 1u) ? base : addr;
      uint64_t pa1 = 0;
      // L=1 is a load (read-only access); L=0 a store.
      if (!fast_resolve<SYS>(sh, f, access_addr, elemsize * 2u, !L, pa1)) return 0;
      uint64_t pa2 = pa1 + elemsize;
      if (L) {
        uint64_t v1 = 0, v2 = 0;
        fast_pa_read<SYS>(f, pa1, elemsize, v1);
        fast_pa_read<SYS>(f, pa2, elemsize, v2);
        if (opc == 1u) {
          fast_w<SYS>(sh, f, rt, sext(v1, 32), false, true);
          fast_w<SYS>(sh, f, rt2, sext(v2, 32), false, true);
        } else {
          fast_w<SYS>(sh, f, rt, v1, false, is64elem);
          fast_w<SYS>(sh, f, rt2, v2, false, is64elem);
        }
      } else {
        uint64_t v1 = fast_r<SYS>(sh, f, rt, false, is64elem);
        uint64_t v2 = fast_r<SYS>(sh, f, rt2, false, is64elem);
        fast_pa_write<SYS>(sh, f, pa1, elemsize, v1);
        fast_pa_write<SYS>(sh, f, pa2, elemsize, v2);
      }
      if (mode == 1u) fast_w<SYS>(sh, f, rn, base + (uint64_t)offset, true, true);
      else if (mode == 3u) fast_w<SYS>(sh, f, rn, addr, true, true);
      FDONE();
    }
    return 0;
  }

  if (op0 == 0x8u) {
    if ((inst & 0x1F000000u) == 0x11000000u) {  // ADD/SUB immediate
      bool is64 = (inst >> 31) & 1u;
      bool is_sub = ((inst >> 30) & 1u) != 0;
      bool setf = ((inst >> 29) & 1u) != 0;
      bool shift12 = ((inst >> 22) & 1u) != 0;
      uint32_t imm12 = (inst >> 10) & 0xFFFu;
      uint32_t rn = (inst >> 5) & 0x1Fu;
      uint32_t rd = inst & 0x1Fu;
      uint64_t imm = shift12 ? ((uint64_t)imm12 << 12) : (uint64_t)imm12;
      uint64_t a = fast_r<SYS>(sh, f, rn, true, is64);
      uint64_t res = is_sub ? fast_subc<SYS>(f, a, imm, 1, is64, setf)
                            : fast_addc<SYS>(f, a, imm, 0, is64, setf);
      fast_w<SYS>(sh, f, rd, res, !setf, is64);
      FDONE();
    }
    if ((inst & 0x1F000000u) == 0x10000000u) {  // ADR / ADRP
      bool is_adrp = (inst >> 31) & 1u;
      uint64_t immlo = (inst >> 29) & 3u;
      uint64_t immhi = (inst >> 5) & 0x7FFFFu;
      uint64_t imm = sext((immhi << 2) | immlo, 21);
      uint32_t rd = inst & 0x1Fu;
      uint64_t res = is_adrp ? ((cur_pc & ~0xFFFULL) + (imm << 12)) : (cur_pc + imm);
      fast_w<SYS>(sh, f, rd, res, false, true);
      FDONE();
    }
    return 0;
  }

  if (op0 == 0x9u) {
    if ((inst & 0x1F800000u) == 0x12800000u) {  // MOVN / MOVZ / MOVK
      bool is64 = (inst >> 31) & 1u;
      uint32_t opc = (inst >> 29) & 3u;
      uint32_t hw = (inst >> 21) & 3u;
      uint32_t imm16 = (inst >> 5) & 0xFFFFu;
      uint32_t rd = inst & 0x1Fu;
      if (!is64 && hw > 1u) return 0;
      if (opc == 1u) return 0;
      uint64_t mask = is64 ? ~0ULL : 0xFFFFFFFFULL;
      uint64_t imm = (uint64_t)imm16 << (hw * 16);
      uint64_t m = 0xFFFFULL << (hw * 16);
      uint64_t movn = (~imm) & mask;
      uint64_t movz = imm & mask;
      uint64_t old = fast_r<SYS>(sh, f, rd, false, is64);
      uint64_t movk = ((old & ~m) | (imm & m)) & mask;
      uint64_t res = (opc == 0u) ? movn : ((opc == 2u) ? movz : movk);
      fast_w<SYS>(sh, f, rd, res, false, is64);
      FDONE();
    }
    if ((inst & 0x1F800000u) == 0x12000000u) {  // logical immediate
      bool is64 = (inst >> 31) & 1u;
      uint32_t opc = (inst >> 29) & 3u;
      uint32_t N = (inst >> 22) & 1u;
      uint32_t immr = (inst >> 16) & 0x3Fu;
      uint32_t imms = (inst >> 10) & 0x3Fu;
      uint32_t rn = (inst >> 5) & 0x1Fu;
      uint32_t rd = inst & 0x1Fu;
      uint64_t imm = 0;
      if (!fast_decode_logic_imm(N, immr, imms, is64, imm)) return 0;
      uint64_t a = fast_r<SYS>(sh, f, rn, false, is64);
      uint64_t res = (opc == 0u) ? (a & imm) : ((opc == 1u) ? (a | imm) : ((opc == 2u) ? (a ^ imm) : (a & imm)));
      if (opc == 3u) fast_logic_flags<SYS>(f, res, is64);
      fast_w<SYS>(sh, f, rd, res, false, is64);
      FDONE();
    }
    if ((inst & 0x1F800000u) == 0x13000000u) {  // bitfield
      bool is64 = (inst >> 31) & 1u;
      uint32_t opc = (inst >> 29) & 3u;
      uint32_t N = (inst >> 22) & 1u;
      uint32_t immr = (inst >> 16) & 0x3Fu;
      uint32_t imms = (inst >> 10) & 0x3Fu;
      uint32_t rn = (inst >> 5) & 0x1Fu;
      uint32_t rd = inst & 0x1Fu;
      unsigned width = is64 ? 64u : 32u;
      bool bad = ((is64 ? 1u : 0u) != N) || immr >= width || imms >= width || opc == 3u;
      if (bad) return 0;
      uint64_t mask = width_mask(is64);
      uint64_t src = fast_r<SYS>(sh, f, rn, false, is64) & mask;
      bool upper = imms >= immr;
      unsigned field_w = upper ? (imms - immr + 1u) : (imms + 1u);
      unsigned dest_pos = upper ? 0u : (width - immr);
      unsigned shamt = upper ? immr : 0u;
      uint64_t field = (src >> shamt) & ones(field_w);
      uint64_t res;
      if (opc == 0u) {
        uint64_t sx = sext(field, field_w);
        res = (sx << dest_pos) & mask;
      } else if (opc == 1u) {
        uint64_t old = fast_r<SYS>(sh, f, rd, false, is64);
        uint64_t dm = (ones(field_w) << dest_pos) & mask;
        res = (old & ~dm) | ((field << dest_pos) & dm);
      } else {
        res = (field << dest_pos) & mask;
      }
      fast_w<SYS>(sh, f, rd, res, false, is64);
      FDONE();
    }
    if ((inst & 0x1F800000u) == 0x13800000u) {  // EXTR
      bool is64 = (inst >> 31) & 1u;
      uint32_t N = (inst >> 22) & 1u;
      uint32_t rm = (inst >> 16) & 0x1Fu;
      uint32_t imms = (inst >> 10) & 0x3Fu;
      uint32_t rn = (inst >> 5) & 0x1Fu;
      uint32_t rd = inst & 0x1Fu;
      unsigned width = is64 ? 64u : 32u;
      if (((is64 ? 1u : 0u) != N) || imms >= width) return 0;
      uint64_t a = fast_r<SYS>(sh, f, rn, false, is64);
      uint64_t b = fast_r<SYS>(sh, f, rm, false, is64);
      uint64_t res = (imms == 0u) ? b : (((b >> imms) | (a << (width - imms))) & width_mask(is64));
      fast_w<SYS>(sh, f, rd, res, false, is64);
      FDONE();
    }
    return 0;
  }

  if (op0 == 0xDu) {
    if ((inst & 0x1FE0FC00u) == 0x1A000000u) {  // ADC / SBC
      bool is64 = (inst >> 31) & 1u;
      bool is_sub = ((inst >> 30) & 1u) != 0;
      bool setf = ((inst >> 29) & 1u) != 0;
      uint32_t rm = (inst >> 16) & 0x1Fu;
      uint32_t rn = (inst >> 5) & 0x1Fu;
      uint32_t rd = inst & 0x1Fu;
      uint64_t a = fast_r<SYS>(sh, f, rn, false, is64);
      uint64_t b = fast_r<SYS>(sh, f, rm, false, is64);
      uint32_t cin = (f.nzcv >> 1) & 1u;
      uint64_t res = is_sub ? fast_subc<SYS>(f, a, b, cin, is64, setf)
                            : fast_addc<SYS>(f, a, b, cin, is64, setf);
      fast_w<SYS>(sh, f, rd, res, false, is64);
      FDONE();
    }
    if ((inst & 0x3FE00000u) == 0x1A800000u && (((inst >> 29) & 1u) == 0u)) {
      // Conditional select (branchless: read both operands, select).
      bool is64 = (inst >> 31) & 1u;
      bool op = ((inst >> 30) & 1u) != 0;
      uint32_t rm = (inst >> 16) & 0x1Fu;
      uint32_t cond = (inst >> 12) & 0xFu;
      bool op2 = ((inst >> 10) & 1u) != 0;
      uint32_t rn = (inst >> 5) & 0x1Fu;
      uint32_t rd = inst & 0x1Fu;
      uint64_t av = fast_r<SYS>(sh, f, rn, false, is64);
      uint64_t bv = fast_r<SYS>(sh, f, rm, false, is64);
      uint64_t mask = is64 ? ~0ULL : 0xFFFFFFFFULL;
      if (op) bv = (~bv) & mask;
      if (op2) bv = (bv + 1ULL) & mask;
      uint64_t res = fast_cond(f.nzcv, cond) ? av : bv;
      fast_w<SYS>(sh, f, rd, res, false, is64);
      FDONE();
    }
    return 0;
  }

  return 0;
#undef FDONE
}

template <bool SYS>
static __device__ __forceinline__ bool fast_step(A64State& sh, FastState<SYS>& f) {
  uint32_t inst = 0;
#if defined(GPUVM_PROFILE)
  uint64_t _t0 = clock64();
#endif
  if (!fast_fetch<SYS>(sh, f, inst)) {
#if defined(GPUVM_PROFILE)
    sh.fast_dbg[3]++;
#endif
    return fast_fallback<SYS>(sh, f);
  }
#if defined(GPUVM_PROFILE)
  uint64_t _t1 = clock64();
#endif
  int r = fast_exec<SYS>(sh, f, inst, f.pc);
#if defined(GPUVM_PROFILE)
  uint64_t _t2 = clock64();
  uint32_t op0d = (inst >> 25) & 0xFu;
  sh.fast_dbg[64] += _t1 - _t0;       // fetch cycles
  sh.fast_dbg[65] += _t2 - _t1;       // exec cycles
  sh.fast_dbg[32 + op0d] += _t2 - _t1;  // exec cycles by op0
#endif
  if (r == 0) {
#if defined(GPUVM_PROFILE)
    sh.fast_dbg[4]++;
    sh.fast_dbg[5 + ((inst >> 25) & 0xFu)]++;
#endif
    return fast_fallback<SYS>(sh, f);
  }
#if defined(GPUVM_PROFILE)
  sh.fast_dbg[0]++;
  sh.fast_dbg[48 + ((inst >> 25) & 0xFu)]++;
#endif
  return true;
}

}  // namespace gpuvm
