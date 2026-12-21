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

#if defined(__CUDACC__)
#define GPUVM_HD __host__ __device__ inline
#else
#define GPUVM_HD inline
#endif

namespace gpuvm {

enum TrapReason : uint32_t {
  TRAP_NONE = 0,
  TRAP_SVC = 1,
  TRAP_BRK = 2,
  TRAP_HLT = 3,
  TRAP_UNDEFINED = 4,
  TRAP_MEMFAULT = 5,
};

struct A64State {
  uint64_t x[31];
  uint64_t sp;
  uint64_t pc;
  uint32_t nzcv; // N=8, Z=4, C=2, V=1
  uint32_t trap;
  uint32_t trap_imm;
  uint64_t fault_addr;
  uint8_t* ram;
  uint64_t ram_base;
  uint64_t ram_size;
  // Local exclusive monitor (single vCPU); LDXR/STXR and CLREX use this.
  uint64_t excl_addr;
  uint32_t excl_valid;
  uint32_t excl_size;
  // 32 x 128-bit FP/SIMD registers (scalar subset uses vlo; Q uses vhi too).
  uint64_t vlo[32];
  uint64_t vhi[32];
  // Minimal system register state.
  uint64_t fpcr;
  uint32_t fpsr;
  uint64_t tpidr_el0;
  uint64_t tpidrro_el0;
};

GPUVM_HD void a64_init(A64State& s) {
  for (int i = 0; i < 31; ++i) s.x[i] = 0;
  s.sp = 0;
  s.pc = 0;
  s.nzcv = 0;
  s.trap = TRAP_NONE;
  s.trap_imm = 0;
  s.fault_addr = 0;
  s.ram = nullptr;
  s.ram_base = 0;
  s.ram_size = 0;
  s.excl_addr = 0;
  s.excl_valid = 0;
  s.excl_size = 0;
  for (int i = 0; i < 32; ++i) {
    s.vlo[i] = 0;
    s.vhi[i] = 0;
  }
  s.fpcr = 0;
  s.fpsr = 0;
  s.tpidr_el0 = 0;
  s.tpidrro_el0 = 0;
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

GPUVM_HD uint64_t replicate_bits(uint64_t elem, unsigned esize, unsigned width) {
  uint64_t res = 0;
  uint64_t m = ones(esize);
  for (unsigned shift = 0; shift < width; shift += esize) {
    res |= (elem & m) << shift;
  }
  return res & ones(width);
}

// ---------- memory ----------

GPUVM_HD bool mem_read(const A64State& s, uint64_t addr, unsigned size, uint64_t& out) {
  if (!s.ram || addr < s.ram_base) return false;
  uint64_t off = addr - s.ram_base;
  if (off > s.ram_size || s.ram_size - off < size) return false;
  uint64_t v = 0;
  for (unsigned i = 0; i < size; ++i) {
    v |= (uint64_t)s.ram[off + i] << (8 * i);
  }
  out = v;
  return true;
}

GPUVM_HD bool mem_write(A64State& s, uint64_t addr, unsigned size, uint64_t v) {
  if (!s.ram || addr < s.ram_base) return false;
  uint64_t off = addr - s.ram_base;
  if (off > s.ram_size || s.ram_size - off < size) return false;
  for (unsigned i = 0; i < size; ++i) {
    s.ram[off + i] = (uint8_t)((v >> (8 * i)) & 0xFF);
  }
  return true;
}

// ---------- registers / flags ----------

GPUVM_HD uint64_t read_gpr(const A64State& s, uint32_t r, bool use_sp, bool is64) {
  uint64_t v;
  if (r == 31) {
    v = use_sp ? s.sp : 0ULL;
  } else {
    v = s.x[r];
  }
  return is64 ? v : (v & 0xFFFFFFFFULL);
}

GPUVM_HD void write_gpr(A64State& s, uint32_t r, uint64_t v, bool use_sp, bool is64) {
  if (!is64) v &= 0xFFFFFFFFULL;
  if (r == 31) {
    if (use_sp) s.sp = v; // WSP writes zero-extend to SP.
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

// Executes one instruction. Returns true if execution continues; on a trap
// returns false and leaves s.pc pointing at the trapping instruction.
GPUVM_HD bool a64_step(A64State& s) {
  if (s.trap != TRAP_NONE) return false;

  uint64_t inst64 = 0;
  if (!mem_read(s, s.pc, 4, inst64)) {
    s.trap = TRAP_MEMFAULT;
    s.fault_addr = s.pc;
    return false;
  }
  uint32_t inst = (uint32_t)inst64;
  uint64_t cur_pc = s.pc;
  s.pc = cur_pc + 4;

#define GV_UNDEF() do { s.pc = cur_pc; s.trap = TRAP_UNDEFINED; s.trap_imm = inst; return false; } while (0)
#define GV_FAULT(addr) do { s.pc = cur_pc; s.trap = TRAP_MEMFAULT; s.fault_addr = (addr); return false; } while (0)

  // Unconditional branch / BL: bits 30-26 = 00101.
  if ((inst & 0x7C000000u) == 0x14000000u) {
    uint64_t imm = sext((uint64_t)(inst & 0x03FFFFFFu) << 2, 28);
    if (inst & 0x80000000u) s.x[30] = cur_pc + 4;
    s.pc = cur_pc + imm;
    return true;
  }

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

  // SVC / BRK / HLT.
  if ((inst & 0xFFE0001Fu) == 0xD4000001u) {
    s.pc = cur_pc;
    s.trap = TRAP_SVC;
    s.trap_imm = (inst >> 5) & 0xFFFFu;
    return false;
  }
  if ((inst & 0xFFE0001Fu) == 0xD4200000u) {
    s.pc = cur_pc;
    s.trap = TRAP_BRK;
    s.trap_imm = (inst >> 5) & 0xFFFFu;
    return false;
  }
  if ((inst & 0xFFE0001Fu) == 0xD4400000u) {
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

  // Hints (NOP/YIELD/WFE/WFI/SEV) and barriers (DMB/DSB/ISB): no-ops for now.
  if ((inst & 0xFFFFF01Fu) == 0xD503201Fu) return true;
  if ((inst & 0xFFFFF000u) == 0xD5033000u) return true;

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
    if (o1) GV_UNDEF(); // pair exclusives / LDAPR variants unsupported
    uint64_t base = read_gpr(s, rn, false, true);
    uint64_t addr = base; // single-register form has no offset
    if (L) {
      uint64_t raw = 0;
      if (!mem_read(s, addr, nbytes, raw)) GV_FAULT(addr);
      uint64_t res = (size == 3) ? raw : (raw & ones(nbytes * 8));
      write_gpr(s, rt, res, false, size == 3);
      if (!o2) {
        s.excl_valid = 1;
        s.excl_addr = addr;
        s.excl_size = nbytes;
      }
    } else {
      uint64_t v = read_gpr(s, rt, false, size == 3);
      if (!o2) {
        bool ok = (s.excl_valid != 0) && (s.excl_addr == addr) && (s.excl_size == nbytes);
        if (ok) {
          if (!mem_write(s, addr, nbytes, v)) GV_FAULT(addr);
        }
        s.excl_valid = 0;
        write_gpr(s, rs, ok ? 0ULL : 1ULL, false, false);
      } else {
        if (!mem_write(s, addr, nbytes, v)) GV_FAULT(addr);
      }
    }
    return true;
  }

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

  // ADD/SUB (immediate): bits 28-24 = 10001.
  if ((inst & 0x1F000000u) == 0x11000000u) {
    bool is64 = (inst >> 31) & 1u;
    bool is_sub = ((inst >> 30) & 1u) != 0;
    bool setflags = ((inst >> 29) & 1u) != 0;
    bool shift12 = ((inst >> 22) & 1u) != 0;
    uint32_t imm12 = (inst >> 10) & 0xFFFu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (!is64 && shift12) GV_UNDEF();
    uint64_t imm = shift12 ? ((uint64_t)imm12 << 12) : (uint64_t)imm12;
    uint64_t a = read_gpr(s, rn, true, is64);
    uint64_t res = is_sub ? sub_with_carry(s, a, imm, 1, is64, setflags)
                          : add_with_carry(s, a, imm & width_mask(is64), 0, is64, setflags);
    write_gpr(s, rd, res, !setflags, is64);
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
    if ((is64 ? 1u : 0u) != N) GV_UNDEF();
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
  if ((inst & 0x3FE00C00u) == 0x3A400000u) {
    bool is64 = (inst >> 31) & 1u;
    bool is_neg = ((inst >> 30) & 1u) != 0; // 1 = CCMN (add), 0 = CCMP (sub)
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t nzcv_imm = inst & 0xFu;
    uint32_t cond = (inst >> 12) & 0xFu;
    uint32_t imm5 = (inst >> 16) & 0x1Fu;
    if (condition_holds(s, cond)) {
      uint64_t a = read_gpr(s, rn, false, is64);
      if (is_neg) add_with_carry(s, a, (uint64_t)imm5, 0, is64, true);
      else sub_with_carry(s, a, (uint64_t)imm5, 1, is64, true);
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
    } else {
      GV_UNDEF();
    }
    write_gpr(s, rd, res, false, true);
    return true;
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

  // Load/store register pair: bits 29-27 = 101, bit 26 = 0.
  if ((inst & 0x3C000000u) == 0x28000000u) {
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

  // SIMD&FP load/store register (S/D scalars): bits 29-27 = 111, bit 26 = 1.
  if ((inst & 0x3C000000u) == 0x3C000000u) {
    uint32_t size = (inst >> 30) & 3u;
    uint32_t opc = (inst >> 22) & 3u;
    uint32_t rt = inst & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    bool is_q = (size == 0 && (opc == 2 || opc == 3));
    bool is_scalar = ((size == 2 || size == 3) && (opc == 0 || opc == 1));
    if (!is_q && !is_scalar) GV_UNDEF();
    bool is_d = (size == 3);
    unsigned nbytes = is_q ? 16u : (is_d ? 8u : 4u);
    bool is_load = is_q ? (opc == 3) : (opc == 1);
    unsigned scale = is_q ? 4u : size;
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
      if (idx_mode == 2u) GV_UNDEF();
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
    if (is_load) {
      if (is_q) {
        uint64_t lo = 0, hi = 0;
        if (!mem_read(s, access_addr, 8, lo) || !mem_read(s, access_addr + 8, 8, hi)) {
          GV_FAULT(access_addr);
        }
        s.vlo[rt] = lo;
        s.vhi[rt] = hi;
      } else {
        uint64_t raw = 0;
        if (!mem_read(s, access_addr, nbytes, raw)) GV_FAULT(access_addr);
        s.vlo[rt] = is_d ? raw : (raw & 0xFFFFFFFFULL);
        s.vhi[rt] = 0;
      }
    } else {
      if (is_q) {
        if (!mem_write(s, access_addr, 8, s.vlo[rt]) ||
            !mem_write(s, access_addr + 8, 8, s.vhi[rt])) {
          GV_FAULT(access_addr);
        }
      } else {
        uint64_t raw = is_d ? s.vlo[rt] : (s.vlo[rt] & 0xFFFFFFFFULL);
        if (!mem_write(s, access_addr, nbytes, raw)) GV_FAULT(access_addr);
      }
    }
    if (writeback) write_gpr(s, rn, wb_val, true, true);
    return true;
  }

  // Load/store register (single): bits 29-27 = 111, bit 26 = 0.
  if ((inst & 0x3C000000u) == 0x38000000u) {
    uint32_t size = (inst >> 30) & 3u;
    unsigned nbytes = 1u << size;
    uint32_t opc = (inst >> 22) & 3u;
    uint32_t rt = inst & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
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
      // Unscaled immediate / post-index / pre-index.
      uint32_t idx_mode = (inst >> 10) & 3u;
      if (idx_mode == 2u) GV_UNDEF(); // LDTR/STTR style is not supported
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

  // FCMP/FCMpe (register).
  if ((inst & 0xFF20FC0Fu) == 0x1E202000u) {
    bool is_d = (inst >> 22) & 1u;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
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
    if (unordered) nzcv = 0x3u;      // C=1,V=1
    else if (equal) nzcv = 0x6u;     // Z=1,C=1
    else if (less) nzcv = 0x8u;      // N=1
    else nzcv = 0x2u;                // greater: C=1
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
    if (opcode == 1) { // FABS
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

  // Advanced SIMD three same: vector add/sub and logical operations.
  if (((inst >> 24) & 0x1Fu) == 0x0Eu && (((inst >> 30) & 1u) != 0u) &&
      (((inst >> 21) & 1u) != 0u) && (((inst >> 10) & 1u) != 0u)) {
    bool U = ((inst >> 29) & 1u) != 0;
    uint32_t opcode = (inst >> 11) & 0x1Fu;
    uint32_t rm = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (opcode == 0x10u) { // ADD / SUB (vector)
      uint32_t size = (inst >> 22) & 3u;
      unsigned bits = 8u << size;
      unsigned lanes = 128u / bits;
      uint64_t mask = ones(bits);
      for (unsigned i = 0; i < lanes; ++i) {
        uint64_t a = vec_get_lane(s, rn, i, bits);
        uint64_t b = vec_get_lane(s, rm, i, bits);
        uint64_t r = U ? ((a - b) & mask) : ((a + b) & mask);
        vec_set_lane(s, rd, i, bits, r);
      }
      return true;
    }
    if (opcode == 0x03u) { // AND / ORR / EOR / BIC
      bool b23 = ((inst >> 23) & 1u) != 0;
      if (U && b23) {
        s.vlo[rd] = s.vlo[rn] & ~s.vlo[rm];
        s.vhi[rd] = s.vhi[rn] & ~s.vhi[rm];
      } else if (U) {
        s.vlo[rd] = s.vlo[rn] ^ s.vlo[rm];
        s.vhi[rd] = s.vhi[rn] ^ s.vhi[rm];
      } else if (b23) {
        s.vlo[rd] = s.vlo[rn] | s.vlo[rm];
        s.vhi[rd] = s.vhi[rn] | s.vhi[rm];
      } else {
        s.vlo[rd] = s.vlo[rn] & s.vlo[rm];
        s.vhi[rd] = s.vhi[rn] & s.vhi[rm];
      }
      return true;
    }
    if (opcode == 0x12u || opcode == 0x13u) { // MLA / MUL (vector)
      uint32_t size = (inst >> 22) & 3u;
      if (size > 2) GV_UNDEF();
      unsigned bits = 8u << size;
      unsigned lanes = 128u / bits;
      uint64_t mask = ones(bits);
      for (unsigned i = 0; i < lanes; ++i) {
        uint64_t a = vec_get_lane(s, rn, i, bits);
        uint64_t b = vec_get_lane(s, rm, i, bits);
        uint64_t acc = (opcode == 0x12u) ? vec_get_lane(s, rd, i, bits) : 0ULL;
        uint64_t r = (acc + a * b) & mask;
        vec_set_lane(s, rd, i, bits, r);
      }
      return true;
    }
    if (opcode == 0x06u) { // CMGT (signed) / CMHI (unsigned)
      uint32_t size = (inst >> 22) & 3u;
      unsigned bits = 8u << size;
      unsigned lanes = 128u / bits;
      uint64_t mask = ones(bits);
      for (unsigned i = 0; i < lanes; ++i) {
        uint64_t a = vec_get_lane(s, rn, i, bits);
        uint64_t b = vec_get_lane(s, rm, i, bits);
        bool cmp;
        if (U) cmp = a > b;
        else cmp = (int64_t)sext(a, bits) > (int64_t)sext(b, bits);
        vec_set_lane(s, rd, i, bits, cmp ? mask : 0ULL);
      }
      return true;
    }
  }

  // DUP (general): duplicate a GPR lane into all lanes of Vd.
  if (((inst >> 24) & 0x1Fu) == 0x0Eu && (((inst >> 30) & 1u) != 0u) &&
      (((inst >> 29) & 1u) == 0u) && (((inst >> 21) & 1u) == 0u) &&
      (((inst >> 10) & 0x3Fu) == 0x03u)) {
    uint32_t imm5 = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    unsigned size = 32;
    for (unsigned k = 0; k < 4; ++k) {
      if (imm5 == (1u << k)) size = k;
    }
    if (size > 3) GV_UNDEF();
    unsigned bits = 8u << size;
    unsigned lanes = 128u / bits;
    uint64_t mask = ones(bits);
    uint64_t v = read_gpr(s, rn, false, size == 3) & mask;
    for (unsigned i = 0; i < lanes; ++i) vec_set_lane(s, rd, i, bits, v);
    return true;
  }

  // UMOV / INS (vector element <-> GPR).
  if (((inst >> 24) & 0x1Fu) == 0x0Eu && (((inst >> 29) & 1u) == 0u) &&
      (((inst >> 21) & 1u) == 0u) &&
      (((inst >> 10) & 0x3Fu) == 0x0Fu || ((inst >> 10) & 0x3Fu) == 0x07u)) {
    bool is_umov = (((inst >> 10) & 0x3Fu) == 0x0Fu);
    uint32_t imm5 = (inst >> 16) & 0x1Fu;
    uint32_t rn = (inst >> 5) & 0x1Fu;
    uint32_t rd = inst & 0x1Fu;
    if (imm5 == 0) GV_UNDEF();
    unsigned size = 0;
    while (((imm5 >> size) & 1u) == 0u && size < 4) ++size;
    if (size > 3) GV_UNDEF();
    unsigned bits = 8u << size;
    unsigned lane = imm5 >> (size + 1);
    if (lane >= 128u / bits) GV_UNDEF();
    if (is_umov) {
      uint64_t v = vec_get_lane(s, rn, lane, bits);
      write_gpr(s, rd, v, false, size == 3);
    } else {
      uint64_t v = read_gpr(s, rn, false, size == 3);
      vec_set_lane(s, rd, lane, bits, v);
    }
    return true;
  }

  // MRS / MSR (subset of system registers).
  if ((inst & 0xFFC00000u) == 0xD5000000u) {
    bool L = ((inst >> 21) & 1u) != 0;
    uint32_t op0 = (inst >> 19) & 3u;
    uint32_t op1 = (inst >> 16) & 7u;
    uint32_t crn = (inst >> 12) & 0xFu;
    uint32_t crm = (inst >> 8) & 0xFu;
    uint32_t op2 = (inst >> 5) & 7u;
    uint32_t rt = inst & 0x1Fu;
    if (op0 == 3 && op1 == 3 && crn == 13 && crm == 0 && op2 == 2) { // TPIDR_EL0
      if (L) write_gpr(s, rt, s.tpidr_el0, false, true);
      else s.tpidr_el0 = read_gpr(s, rt, false, true);
      return true;
    }
    if (op0 == 3 && op1 == 3 && crn == 13 && crm == 0 && op2 == 3) { // TPIDRRO_EL0
      if (L) write_gpr(s, rt, s.tpidrro_el0, false, true);
      else s.tpidrro_el0 = read_gpr(s, rt, false, true);
      return true;
    }
    if (op0 == 3 && op1 == 3 && crn == 4 && crm == 2 && op2 == 0) { // NZCV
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
    if (op0 == 3 && op1 == 3 && crn == 4 && crm == 4 && op2 == 0) { // FPCR
      if (L) write_gpr(s, rt, s.fpcr, false, true);
      else s.fpcr = read_gpr(s, rt, false, true);
      return true;
    }
    if (op0 == 3 && op1 == 3 && crn == 4 && crm == 4 && op2 == 1) { // FPSR
      if (L) write_gpr(s, rt, (uint64_t)s.fpsr, false, true);
      else s.fpsr = (uint32_t)read_gpr(s, rt, false, false);
      return true;
    }
    if (op0 == 3 && op1 == 3 && crn == 14 && crm == 0 && op2 == 0) { // CNTFRQ_EL0
      if (L) write_gpr(s, rt, 62500000ULL, false, true);
      return true;
    }
    if (op0 == 3 && op1 == 3 && crn == 14 && crm == 0 && op2 == 2) { // CNTVCT_EL0 (placeholder)
      if (L) write_gpr(s, rt, 0ULL, false, true);
      return true;
    }
    if (op0 == 3 && op1 == 0 && crn == 0 && crm == 0 && op2 == 0) { // MIDR_EL1 (Cortex-A72 profile)
      if (L) write_gpr(s, rt, 0x410FD083ULL, false, true);
      return true;
    }
    if (op0 == 3 && op1 == 0 && crn == 0 && crm == 0 && op2 == 5) { // MPIDR_EL1
      if (L) write_gpr(s, rt, 0x80000000ULL, false, true);
      return true;
    }
    GV_UNDEF();
  }

  GV_UNDEF();
#undef GV_UNDEF
#undef GV_FAULT
}

} // namespace gpuvm
