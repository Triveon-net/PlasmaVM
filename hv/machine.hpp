// GPUVM virtual platform: GICv2, arch timer plumbing, PL011 UART, PSCI,
// virtio-mmio (blk/rng/net) and the host-side trap helpers. Runs on the host
// CPU and is shared with the GPU system runner (devices stay on the host; the
// GPU vCPU traps out for MMIO/WFI/PSCI/timer).
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <string>
#include <sys/random.h>
#include <unistd.h>
#include <vector>

#include "../shared/a64_isa.hpp"

namespace gpuvm {

constexpr uint64_t GPUVM_RAM_BASE = 0x40000000ULL;
constexpr uint64_t GPUVM_GICD_BASE = 0x08000000ULL;
constexpr uint64_t GPUVM_GICC_BASE = 0x08010000ULL;
constexpr uint64_t GPUVM_GICH_BASE = 0x08020000ULL;
constexpr uint64_t GPUVM_GICV_BASE = 0x08040000ULL;
constexpr uint64_t GPUVM_GICR_BASE = 0x10000000ULL;
constexpr uint64_t GPUVM_GICR_STRIDE = 0x20000ULL;
constexpr uint64_t GPUVM_UART_BASE = 0x09000000ULL;
constexpr uint64_t GPUVM_VIRTIO_BASE = 0x0a000000ULL;
constexpr uint64_t GPUVM_VIRTIO_STRIDE = 0x200ULL;
constexpr uint32_t GPUVM_VIRTIO_SLOTS = 4;
constexpr uint32_t GPUVM_VIRTIO_IRQ_BASE = 48;
constexpr uint32_t GPUVM_UART_IRQ = 33;
constexpr uint32_t GPUVM_TIMER_NS_PPI = 14;   // IRQ 30
constexpr uint32_t GPUVM_TIMER_VIRT_PPI = 11; // IRQ 27
constexpr uint64_t GPUVM_CNTFRQ = 62500000ULL; // 16 ns per tick

inline uint64_t gpuvm_rd64(const uint8_t* p) {
  uint64_t v;
  memcpy(&v, p, 8);
  return v;
}
inline uint32_t gpuvm_rd32(const uint8_t* p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return v;
}
inline uint16_t gpuvm_rd16(const uint8_t* p) {
  uint16_t v;
  memcpy(&v, p, 2);
  return v;
}
inline void gpuvm_wr64(uint8_t* p, uint64_t v) { memcpy(p, &v, 8); }
inline void gpuvm_wr32(uint8_t* p, uint32_t v) { memcpy(p, &v, 4); }
inline void gpuvm_wr16(uint8_t* p, uint16_t v) { memcpy(p, &v, 2); }

// ---------------- GICv2 (distributor + per-CPU interface) ----------------

static constexpr unsigned GIC_MAX_IRQ = 128;
static constexpr unsigned GIC_NWORDS = GIC_MAX_IRQ / 32;

// Per-CPU GIC CPU-interface state (banked registers + per-CPU active/pending
// for SGI/PPI). SPIs (IRQ 32+) are distributor-global and routed by target[].
struct GicCpu {
  uint32_t ctl = 0;   // GICC_CTLR / GICv3 IGRPEN1
  uint32_t pmr = 0xFF, bpr = 0, abpr = 0;
  uint32_t active[GIC_NWORDS] = {};
  uint32_t pending[GIC_NWORDS] = {};  // SGI(0-15)/PPI(16-31)/delivered-SPI pending
  uint32_t level[GIC_NWORDS] = {};    // PPI(16-31) private level
  // GICv3 CPU interface state.
  uint32_t icc_ctlr = (4u << 8) | (1u << 11); // 5 priority bits, ID bits
  uint32_t sre = 1, igrpen1 = 0, igrpen0 = 0;
};

struct Gic {
  uint32_t ctl = 0;                     // GICD_CTLR (distributor enable)
  uint32_t enabled[GIC_NWORDS] = {};
  uint32_t group[GIC_NWORDS] = {};
  uint32_t priority[GIC_MAX_IRQ] = {};
  uint8_t target[GIC_MAX_IRQ] = {};     // bitmask of CPUs (bit i = CPU i)
  uint32_t config[GIC_MAX_IRQ / 16] = {};
  uint32_t spi_level[GIC_NWORDS] = {};  // SPI(32+) shared level
  uint32_t spi_pending[GIC_NWORDS] = {};// SPI(32+) shared pending
  // GICv3 state.
  bool v3 = false;
  uint32_t dist_ctlr = 0;
  std::vector<uint32_t> route;     // GICD_IROUTER affinity for SPIs
  std::vector<uint32_t> rd_waker;  // GICR_WAKER
  std::vector<uint32_t> rd_ctlr;   // GICR_CTLR
  std::vector<GicCpu> cpus;

  void set_cpu_count(unsigned n) {
    cpus.resize(n > 0 ? n : 1);
    route.assign(GIC_MAX_IRQ, 0);
    rd_waker.assign(n > 0 ? n : 1, 0);
    rd_ctlr.assign(n > 0 ? n : 1, 0);
  }

  static uint32_t bit_of(unsigned irq) { return 1u << (irq & 31u); }
  // GICv2: SGIs (0-15) and PPIs (16-31) are always enabled; the distributor
  // enable registers (GICD_ISENABLER) only govern SPIs (IRQ >= 32). Returning
  // false here made every IPI (SGI) and timer tick (PPI) undeliverable.
  bool enabled_bit(unsigned irq) const {
    if (irq < 32) return true;
    return (enabled[irq >> 5] & bit_of(irq)) != 0;
  }
  bool group_is1(unsigned irq) const { return (group[irq >> 5] & bit_of(irq)) != 0; }
  bool active_bit(unsigned cpu, unsigned irq) const { return (cpus[cpu].active[irq >> 5] & bit_of(irq)) != 0; }
  bool pending_bit(unsigned cpu, unsigned irq) const {
    if (irq < 32) return (cpus[cpu].pending[irq >> 5] & bit_of(irq)) != 0;
    if (v3) {
      uint32_t t = (irq < route.size()) ? (route[irq] & 0x00FFFFFFu) : 0u;
      if (gpuvm_mpidr_to_cpu(t) != cpu) return false;
      return (spi_pending[irq >> 5] & bit_of(irq)) != 0;
    }
    uint8_t t = target[irq];
    if (t == 0) t = 1;  // default: route to CPU 0
    if ((t & (1u << cpu)) == 0) return false;
    return (spi_pending[irq >> 5] & bit_of(irq)) != 0;
  }
  bool level_bit(unsigned irq) const {
    if (irq < 32) return false; // PPI handled per-CPU in pending/level
    return (spi_level[irq >> 5] & bit_of(irq)) != 0;
  }

  // Deliver/clear a private (PPI) interrupt level on a specific CPU.
  void set_ppi_level(unsigned cpu, unsigned irq, bool high) {
    if (irq >= 32 || cpu >= cpus.size()) return;
    GicCpu& c = cpus[cpu];
    uint32_t b = bit_of(irq);
    if (high) {
      c.level[irq >> 5] |= b;
      if (!(c.active[irq >> 5] & b)) c.pending[irq >> 5] |= b;
    } else {
      c.level[irq >> 5] &= ~b;
      if (!(c.active[irq >> 5] & b)) c.pending[irq >> 5] &= ~b;
    }
  }

  // Deliver/clear a shared (SPI) interrupt level.
  void set_spi_level(unsigned irq, bool high) {
    if (irq < 32 || irq >= GIC_MAX_IRQ) return;
    uint32_t b = bit_of(irq);
    if (high) {
      spi_level[irq >> 5] |= b;
      spi_pending[irq >> 5] |= b;
    } else {
      spi_level[irq >> 5] &= ~b;
      spi_pending[irq >> 5] &= ~b;
    }
  }

  // Raise an SGI (IPI) to a specific CPU. Pending is independent of active:
  // a second SGI with the same ID arriving while one is active must be taken
  // after EOI, otherwise Linux IPIs (RCU sync, TLB shootdown) get lost.
  void send_sgi(unsigned cpu, unsigned sgi) {
    if (sgi >= 16 || cpu >= cpus.size()) return;
    GicCpu& c = cpus[cpu];
    uint32_t b = bit_of(sgi);
    c.pending[sgi >> 5] |= b;
  }

  int highest_pending(unsigned cpu) const {
    if (cpu >= cpus.size()) return 1023;
    const GicCpu& c = cpus[cpu];
    if ((ctl & 1u) == 0) return 1023;
    if ((c.ctl & 1u) == 0 && (c.ctl & 2u) == 0) return 1023;
    int best = -1;
    uint32_t best_prio = 0xFFFFFFFFu;
    for (unsigned i = 0; i < GIC_MAX_IRQ; ++i) {
      if (!pending_bit(cpu, i) || !enabled_bit(i) || active_bit(cpu, i)) continue;
      bool grp = group_is1(i);
      if (grp && (c.ctl & 2u) == 0) continue;
      if (!grp && (c.ctl & 1u) == 0) continue;
      uint32_t p = priority[i];
      if (p >= c.pmr) continue;
      if (p < best_prio) { best_prio = p; best = (int)i; }
    }
    return best < 0 ? 1023 : best;
  }

  bool has_pending(unsigned cpu) const { return highest_pending(cpu) != 1023; }

  unsigned m_cpu_count_for_gic() const { return (unsigned)cpus.size(); }

  uint32_t ack(unsigned cpu) {
    int irq = highest_pending(cpu);
    if (irq == 1023 || cpu >= cpus.size()) return 1023u;
    unsigned u = (unsigned)irq;
    if (irq < 32) {
      cpus[cpu].pending[u >> 5] &= ~bit_of(u);
    } else {
      spi_pending[u >> 5] &= ~bit_of(u);
    }
    cpus[cpu].active[u >> 5] |= bit_of(u);
    return u;
  }

  // Acknowledge a specific IRQ (used when syncing the device-side ICC model).
  void ack_irq(unsigned cpu, unsigned irq) {
    if (cpu >= cpus.size() || irq >= GIC_MAX_IRQ) return;
    GicCpu& c = cpus[cpu];
    uint32_t b = bit_of(irq);
    if (irq < 32) c.pending[irq >> 5] &= ~b;
    else spi_pending[irq >> 5] &= ~b;
    c.active[irq >> 5] |= b;
  }

  void eoi(unsigned cpu, unsigned irq) {
    if (irq >= GIC_MAX_IRQ || cpu >= cpus.size()) return;
    GicCpu& c = cpus[cpu];
    c.active[irq >> 5] &= ~bit_of(irq);
    if (irq < 32) {
      if (c.level[irq >> 5] & bit_of(irq)) c.pending[irq >> 5] |= bit_of(irq);
    } else if (spi_level[irq >> 5] & bit_of(irq)) {
      spi_pending[irq >> 5] |= bit_of(irq);
    }
  }

  void deactivate(unsigned cpu, unsigned irq) {
    if (irq >= GIC_MAX_IRQ || cpu >= cpus.size()) return;
    GicCpu& c = cpus[cpu];
    c.active[irq >> 5] &= ~bit_of(irq);
    if (irq < 32) {
      if (c.level[irq >> 5] & bit_of(irq)) c.pending[irq >> 5] |= bit_of(irq);
    } else if (spi_level[irq >> 5] & bit_of(irq)) {
      spi_pending[irq >> 5] |= bit_of(irq);
    }
  }

  // ---------- GICv3 distributor / redistributor / CPU interface ----------
  uint64_t read_dist_v3(uint64_t off, unsigned size, unsigned cpu) {
    (void)cpu;
    // Single security state (no EL3): GICD_CTLR.DS is RAO/WI on GICv3.
    if (off == 0x0000) return dist_ctlr | (1u << 6);
    if (off == 0x0004) return (uint64_t)((GIC_NWORDS - 1) | (0u << 5));
    if (off == 0x0008) return 0x0100043Bu; // GICD_IIDR
    if (off >= 0x0080 && off < 0x0080 + GIC_NWORDS * 4) return group[(off - 0x0080) / 4];
    if (off >= 0x0100 && off < 0x0100 + GIC_NWORDS * 4) return enabled[(off - 0x0100) / 4];
    if (off >= 0x0180 && off < 0x0180 + GIC_NWORDS * 4) return enabled[(off - 0x0180) / 4];
    if (off >= 0x0200 && off < 0x0200 + GIC_NWORDS * 4) return spi_pending[(off - 0x0200) / 4];
    if (off >= 0x0280 && off < 0x0280 + GIC_NWORDS * 4) return spi_pending[(off - 0x0280) / 4];
    if (off >= 0x0300 && off < 0x0300 + GIC_NWORDS * 4) return 0;
    if (off >= 0x0380 && off < 0x0380 + GIC_NWORDS * 4) return 0;
    if (off >= 0x0400 && off < 0x0400 + GIC_MAX_IRQ) {
      uint64_t idx = off - 0x0400, v = 0;
      for (unsigned i = 0; i < size && idx + i < GIC_MAX_IRQ; ++i)
        v |= (uint64_t)priority[idx + i] << (8 * i);
      return v;
    }
    if (off >= 0x0C00 && off < 0x0C00 + (GIC_MAX_IRQ / 16) * 4) {
      // ICFGR0 (32-bit per 16 IRQs).
      uint64_t idx = off - 0x0C00;
      return config[idx / 4];
    }
    if (off >= 0x0D00 && off < 0x0D00 + GIC_NWORDS * 4) return group[(off - 0x0D00) / 4];
    if (off >= 0x6000 && off < 0x6000 + GIC_MAX_IRQ * 8) {
      uint64_t idx = (off - 0x6000) / 8;
      if (idx < 32 || idx >= GIC_MAX_IRQ) return 0;
      uint32_t aff = route.empty() ? 0u : route[idx];
      return ((off & 4) == 0) ? (uint64_t)aff : 0ULL;
    }
    if (off == 0x0FE8 || off == 0x0FFE8) return 0x30; // PIDR2: arch rev 3
    if (off >= 0x0FFD0 && off <= 0x0FFFC) return 0x0D; // CIDR/PIDR presence
    return 0;
  }

  void write_dist_v3(uint64_t off, unsigned size, uint64_t val) {
    (void)size;
    uint32_t v = (uint32_t)val;
    if (off == 0x0000) {
      dist_ctlr = v;
      ctl = (v & 0x12u) ? 3u : (v ? 1u : 0u);
      return;
    }
    if (off >= 0x0080 && off < 0x0080 + GIC_NWORDS * 4) { group[(off - 0x0080) / 4] = v; return; }
    if (off >= 0x0100 && off < 0x0100 + GIC_NWORDS * 4) { enabled[(off - 0x0100) / 4] |= v; return; }
    if (off >= 0x0180 && off < 0x0180 + GIC_NWORDS * 4) { enabled[(off - 0x0180) / 4] &= ~v; return; }
    if (off >= 0x0200 && off < 0x0200 + GIC_NWORDS * 4) { spi_pending[(off - 0x0200) / 4] |= v; return; }
    if (off >= 0x0280 && off < 0x0280 + GIC_NWORDS * 4) { spi_pending[(off - 0x0280) / 4] &= ~v; return; }
    if (off >= 0x0300 && off < 0x0300 + GIC_NWORDS * 4) return;
    if (off >= 0x0380 && off < 0x0380 + GIC_NWORDS * 4) return;
    if (off >= 0x0400 && off < 0x0400 + GIC_MAX_IRQ) {
      uint64_t idx = off - 0x0400;
      for (unsigned i = 0; i < size && idx + i < GIC_MAX_IRQ; ++i)
        priority[idx + i] = (uint8_t)((val >> (8 * i)) & 0xFF);
      return;
    }
    if (off >= 0x0C00 && off < 0x0C00 + (GIC_MAX_IRQ / 16) * 4) {
      uint64_t idx = off - 0x0C00;
      config[idx / 4] = v;
      return;
    }
    if (off >= 0x0D00 && off < 0x0D00 + GIC_NWORDS * 4) { group[(off - 0x0D00) / 4] = v; return; }
    if (off >= 0x6000 && off < 0x6000 + GIC_MAX_IRQ * 8) {
      uint64_t idx = (off - 0x6000) / 8;
      if (idx < 32 || idx >= GIC_MAX_IRQ) return;
      if ((off & 4) == 0) route[idx] = v & 0x00FFFFFFu;
      return;
    }
  }

  uint64_t read_rdist(uint64_t off, unsigned size, unsigned cpu) {
    if (cpu >= cpus.size()) return 0;
    if (off >= GPUVM_GICR_STRIDE) off %= GPUVM_GICR_STRIDE;
    if (off >= 0x10000) {
      uint64_t o = off - 0x10000;
      GicCpu& c = cpus[cpu];
      if (o == 0x0080) return group[0];
      if (o == 0x0100) return enabled[0] | 0xFFFFFFFFu; // SGIs/PPIs always enabled
      if (o == 0x0180) return enabled[0] | 0xFFFFFFFFu;
      if (o == 0x0200) return c.pending[0];
      if (o == 0x0280) return c.pending[0];
      if (o == 0x0300) return c.active[0];
      if (o == 0x0380) return c.active[0];
      if (o >= 0x0400 && o < 0x0420) {
        uint64_t idx = o - 0x0400, v = 0;
        for (unsigned i = 0; i < size && idx + i < 32; ++i)
          v |= (uint64_t)priority[idx + i] << (8 * i);
        return v;
      }
      if (o == 0x0C00) return config[0];
      if (o == 0x0D00) return group[0];
      if (o == 0x0FE8 || o == 0x0FFE8) return 0x30;
      if (o >= 0x0FFD0 && o <= 0x0FFFC) return 0x0D;
      return 0;
    }
    if (off == 0x0000) return rd_ctlr[cpu];
    if (off == 0x0004) return 0x0100043Bu;
    if (off == 0x0008 || off == 0x000C) {
      uint32_t aff = gpuvm_mpidr_aff(cpu);
      uint64_t low = ((uint64_t)(cpu & 0xFFFFu) << 8) |
                     ((cpu + 1 == cpus.size()) ? 0x10u : 0u);
      uint64_t typer = ((uint64_t)aff << 32) | low;
      if (size == 8) return typer;
      return (off == 0x0008) ? (typer & 0xFFFFFFFFULL) : (typer >> 32);
    }
    if (off == 0x0014) {
      uint32_t w = rd_waker[cpu];
      return w | ((w & 2u) ? 4u : 0u);
    }
    if (off == 0x0010 || off == 0x0070) return 0; // PROPBASER/PENDBASER
    if (off == 0x0FE8 || off == 0x0FFE8) return 0x30; // GICR_PIDR2 -> GICv3
    if (off >= 0x0FFD0 && off <= 0x0FFFC) return 0x0D;
    return 0;
  }

  void write_rdist(uint64_t off, unsigned size, uint64_t val, unsigned cpu) {
    if (cpu >= cpus.size()) return;
    if (off >= GPUVM_GICR_STRIDE) off %= GPUVM_GICR_STRIDE;
    if (off >= 0x10000) {
      uint64_t o = off - 0x10000;
      GicCpu& c = cpus[cpu];
      uint32_t v = (uint32_t)val;
      if (o == 0x0080) { group[0] = v; return; }
      if (o == 0x0100) { enabled[0] |= v; return; }
      if (o == 0x0180) { enabled[0] &= ~v; return; }
      if (o == 0x0200) { c.pending[0] |= v; return; }
      if (o == 0x0280) { c.pending[0] &= ~v; return; }
      if (o == 0x0300) { c.active[0] |= v; return; }
      if (o == 0x0380) { c.active[0] &= ~v; return; }
      if (o >= 0x0400 && o < 0x0420) {
        uint64_t idx = o - 0x0400;
        for (unsigned i = 0; i < 4 && idx + i < 32; ++i)
          priority[idx + i] = (uint8_t)((val >> (8 * i)) & 0xFF);
        return;
      }
      if (o == 0x0C00) { config[0] = v; return; }
      if (o == 0x0D00) { group[0] = v; return; }
      return;
    }
    if (off == 0x0000) { rd_ctlr[cpu] = (uint32_t)val; return; }
    if (off == 0x0014) { rd_waker[cpu] = (uint32_t)val & 2u; return; }
    if (off == 0x0010 || off == 0x0070) return;
  }

  void send_sgi1r(uint64_t val, unsigned sender) {
    uint32_t intid = (uint32_t)((val >> 24) & 0xFu);
    if (intid >= 16) return;
    bool irm = ((val >> 40) & 1u) != 0;
    if (irm) {
      for (unsigned c = 0; c < cpus.size(); ++c)
        if (c != sender) send_sgi(c, intid);
      return;
    }
    uint32_t list = (uint32_t)(val & 0xFFFFu);
    uint32_t aff = (uint32_t)(((val >> 16) & 0xFFu) << 8) |
                   (uint32_t)(((val >> 32) & 0xFFu) << 16) |
                   (uint32_t)(((val >> 48) & 0xFFu) << 24);
    for (unsigned n = 0; n < 16; ++n) {
      if (!(list & (1u << n))) continue;
      uint32_t a = aff | n;
      unsigned cpu = gpuvm_mpidr_to_cpu(a);
      if (cpu < cpus.size()) send_sgi(cpu, intid);
    }
  }

  // Host-side handler for trapped ICC_*_EL1 accesses.
  void icc_access(unsigned cpu, uint32_t reg, bool write, uint64_t val, uint64_t& out) {
    out = 0;
    if (cpu >= cpus.size()) return;
    GicCpu& c = cpus[cpu];
    switch (reg) {
      case VGIC_PMR: if (write) c.pmr = (uint32_t)val & 0xFFu; else out = c.pmr; break;
      case VGIC_BPR1: if (write) c.bpr = (uint32_t)val & 7u; else out = c.bpr; break;
      case VGIC_BPR0: if (write) c.abpr = (uint32_t)val & 7u; else out = c.abpr; break;
      case VGIC_CTLR:
        if (write) c.icc_ctlr = ((uint32_t)val & 0xFFFFu) | (4u << 8) | (1u << 11);
        else out = c.icc_ctlr;
        break;
      case VGIC_SRE: if (write) c.sre = (uint32_t)val & 7u; else out = c.sre; break;
      case VGIC_IGRPEN1:
        if (write) { c.igrpen1 = (uint32_t)val & 1u; c.ctl = c.igrpen1 ? 3u : 0u; }
        else out = c.igrpen1;
        break;
      case VGIC_IGRPEN0:
        if (write) { c.igrpen0 = (uint32_t)val & 1u; if (c.igrpen0) c.ctl |= 1u; }
        else out = c.igrpen0;
        break;
      case VGIC_IAR1: case VGIC_IAR0:
        if (write) out = 0; else out = ack(cpu);
        break;
      case VGIC_EOIR1: case VGIC_EOIR0:
        if (write) {
          // With EOImode=1, EOIR only drops priority; DIR deactivates.
          if ((c.icc_ctlr & 2u) == 0) eoi(cpu, (unsigned)(val & 0xFFFFFFu));
        }
        out = 0;
        break;
      case VGIC_DIR:
        if (write) deactivate(cpu, (unsigned)(val & 0xFFFFFFu));
        out = 0;
        break;
      case VGIC_HPPIR1: case VGIC_HPPIR0:
        out = (uint64_t)highest_pending(cpu);
        break;
      case VGIC_RPR: out = 0xFF; break;
      case VGIC_AP0R0: case VGIC_AP1R0: out = 0; break;
      case VGIC_SGI1R: case VGIC_ASGI1R: case VGIC_SGI0R:
        if (write) {
          if (smp_active_hint()) send_sgi1r(val, cpu);
        }
        out = 0;
        break;
      default: out = 0; break;
    }
  }
  // SGI sends always go through host; helper kept simple.
  bool smp_active_hint() const { return true; }

  uint64_t read_dist(uint64_t off, unsigned size, unsigned cpu) {
    if (v3) return read_dist_v3(off, size, cpu);
    if (off < 0x1000) {
      if (off == 0x000) return ctl;
      if (off == 0x004) return (uint32_t)((GIC_NWORDS - 1) | ((cpus.size() - 1) << 5));
      if (off == 0x008) return 0x0102043B;
      if (off >= 0x080 && off < 0x080 + GIC_NWORDS * 4) return group[(off - 0x080) / 4];
      if (off >= 0x100 && off < 0x100 + GIC_NWORDS * 4) return enabled[(off - 0x100) / 4];
      if (off >= 0x180 && off < 0x180 + GIC_NWORDS * 4) return enabled[(off - 0x180) / 4];
      if (off >= 0x200 && off < 0x200 + GIC_NWORDS * 4) {
        // pending: merge SPIs + (for banked view) leave SPIs; return SPI pending
        uint32_t v = spi_pending[(off - 0x200) / 4];
        return v;
      }
      if (off >= 0x280 && off < 0x280 + GIC_NWORDS * 4) return spi_pending[(off - 0x280) / 4];
      if (off >= 0x300 && off < 0x300 + GIC_NWORDS * 4) return 0; // active is per-CPU
      if (off >= 0x380 && off < 0x380 + GIC_NWORDS * 4) return 0;
      if (off >= 0x400 && off < 0x400 + GIC_MAX_IRQ) {
        uint64_t idx = off - 0x400;
        uint32_t v = 0;
        for (unsigned i = 0; i < size && idx + i < GIC_MAX_IRQ; ++i)
          v |= (uint32_t)priority[idx + i] << (8 * i);
        return v;
      }
      if (off >= 0x800 && off < 0x800 + GIC_MAX_IRQ) {
        uint64_t idx = off - 0x800;
        if (idx < 32) {
          // SGI/PPI target registers are banked per CPU: each CPU reads its own
          // routing (CPU `cpu` -> byte mask 1<<cpu). Returning CPU0 for every
          // CPU made gic_cpu_map[] collapse to CPU0 and all IPIs target CPU0.
          uint32_t byte = (cpu < cpus.size()) ? (1u << cpu) : 1u;
          return byte * 0x01010101u;
        }
        uint32_t v = 0;
        for (unsigned i = 0; i < size && idx + i < GIC_MAX_IRQ; ++i) {
          uint32_t t = target[idx + i] ? target[idx + i] : 1u;
          v |= t << (8 * i);
        }
        return v;
      }
      if (off >= 0xc00 && off < 0xc00 + (GIC_MAX_IRQ / 16) * 4)
        return config[(off - 0xc00) / 4];
      return 0;
    }
    return 0;
  }

  void write_dist(uint64_t off, unsigned size, uint64_t val64) {
    if (v3) { write_dist_v3(off, size, val64); return; }
    uint32_t val = (uint32_t)val64;
    (void)size;
    if (off >= 0x1000) return;
    if (off == 0x000) { ctl = val & 3u; return; }
    if (off >= 0x080 && off < 0x080 + GIC_NWORDS * 4) { group[(off - 0x080) / 4] = val; return; }
    if (off >= 0x100 && off < 0x100 + GIC_NWORDS * 4) { enabled[(off - 0x100) / 4] |= val; return; }
    if (off >= 0x180 && off < 0x180 + GIC_NWORDS * 4) { enabled[(off - 0x180) / 4] &= ~val; return; }
    if (off >= 0x200 && off < 0x200 + GIC_NWORDS * 4) { spi_pending[(off - 0x200) / 4] |= val; return; }
    if (off >= 0x280 && off < 0x280 + GIC_NWORDS * 4) { spi_pending[(off - 0x280) / 4] &= ~val; return; }
    if (off >= 0x300 && off < 0x300 + GIC_NWORDS * 4) return; // active: read-only-ish
    if (off >= 0x380 && off < 0x380 + GIC_NWORDS * 4) return;
    if (off >= 0x400 && off < 0x400 + GIC_MAX_IRQ) {
      uint64_t idx = off - 0x400;
      for (unsigned i = 0; i < 4 && idx + i < GIC_MAX_IRQ; ++i)
        priority[idx + i] = (uint8_t)((val >> (8 * i)) & 0xFF);
      return;
    }
    if (off >= 0x800 && off < 0x800 + GIC_MAX_IRQ) {
      uint64_t idx = off - 0x800;
      if (idx < 32) return; // banked per-CPU for SGI/PPI
      for (unsigned i = 0; i < 4 && idx + i < GIC_MAX_IRQ; ++i)
        target[idx + i] = (uint8_t)((val >> (8 * i)) & 0xFF);
      return;
    }
    if (off >= 0xc00 && off < 0xc00 + (GIC_MAX_IRQ / 16) * 4) { config[(off - 0xc00) / 4] = val; return; }
    if (off == 0xf00) { // GICD_SGIR
      uint32_t filter = (val >> 24) & 3u;
      uint32_t list = (val >> 16) & 0xFFu;
      unsigned sgi = val & 0xFu;
      if (sgi >= 16) return;
      if (filter == 0) {
        for (unsigned cpu = 0; cpu < cpus.size(); ++cpu)
          if (list & (1u << cpu)) send_sgi(cpu, sgi);
      } else if (filter == 1) {
        for (unsigned cpu = 0; cpu < cpus.size(); ++cpu) send_sgi(cpu, sgi);
      } else if (filter == 2) {
        for (unsigned cpu = 0; cpu < cpus.size(); ++cpu)
          if (!(list & (1u << cpu))) send_sgi(cpu, sgi);
      }
      return;
    }
  }

  uint32_t read_cpu(unsigned cpu, uint64_t off, unsigned size) {
    (void)size;
    if (cpu >= cpus.size()) return 0;
    GicCpu& c = cpus[cpu];
    switch (off) {
      case 0x0000: return c.ctl;
      case 0x0004: return c.pmr;
      case 0x0008: return c.bpr;
      case 0x000c: return ack(cpu); // IAR
      case 0x0010: return 0;
      case 0x0014: return 0; // RPR
      case 0x0018: return (uint32_t)highest_pending(cpu);
      case 0x001c: return c.abpr;
      case 0x0020: return ack(cpu); // AIAR
      case 0x0024: return 0;
      case 0x0028: return (uint32_t)highest_pending(cpu);
      case 0x00d0: return 0;
      case 0x00e0: return 0;
      case 0x00fc: return 0x0201143B;
      default: return 0;
    }
  }

  void write_cpu(unsigned cpu, uint64_t off, unsigned size, uint32_t val) {
    (void)size;
    if (cpu >= cpus.size()) return;
    GicCpu& c = cpus[cpu];
    switch (off) {
      case 0x0000: c.ctl = val & 0x3FFu; return;
      case 0x0004: c.pmr = val & 0xFFu; return;
      case 0x0008: c.bpr = val & 7u; return;
      case 0x0010: eoi(cpu, val); return; // EOIR
      case 0x001c: c.abpr = val & 7u; return;
      case 0x0024: eoi(cpu, val); return; // AEOIR
      case 0x1000: deactivate(cpu, val); return; // DIR
      default: return;
    }
  }
};

// ---------------- PL011 UART ----------------

struct Pl011 {
  uint32_t ibrd = 0, fbrd = 0, lcr_h = 0, cr = 0, ifls = 0, imsc = 0;
  bool output = true;
  uint64_t tx_bytes = 0;
  uint64_t tx_host_bytes = 0;
  std::string log;
  std::deque<uint8_t> rx;

  bool rx_irq_active() const {
    return !rx.empty() && (cr & 0x200u) && (imsc & 0x10u);
  }

  uint32_t read(uint64_t off, unsigned size) {
    (void)size;
    switch (off) {
      case 0x00: { // DR
        if (rx.empty()) return 0;
        uint8_t c = rx.front();
        rx.pop_front();
        return c;
      }
      case 0x04: return 0; // RSR/ECR
      case 0x18: { // FR: TXFE | RXFE (+ RXFF)
        uint32_t fr = 0x80u;
        if (rx.empty()) fr |= 0x10u;
        if (rx.size() >= 16) fr |= 0x40u;
        return fr;
      }
      case 0x24: return ibrd;
      case 0x28: return fbrd;
      case 0x2c: return lcr_h;
      case 0x30: return cr;
      case 0x34: return ifls;
      case 0x38: return imsc;
      case 0x3c: return rx_irq_active() ? 0x10u : 0u; // RIS
      case 0x40: return rx_irq_active() ? 0x10u : 0u; // MIS
      default: return 0;
    }
  }

  void write(uint64_t off, unsigned size, uint32_t val) {
    (void)size;
    switch (off) {
      case 0x00: {
        char c = (char)(val & 0xFF);
        ++tx_bytes;
        if (log.size() < (1u << 20)) log.push_back(c);
        if (output) {
          ssize_t wr = ::write(1, &c, 1);
          if (wr == 1) ++tx_host_bytes;
        }
        return;
      }
      case 0x24: ibrd = val & 0xFFFF; return;
      case 0x28: fbrd = val & 0x3F; return;
      case 0x2c: lcr_h = val & 0xFF; return;
      case 0x30: cr = val & 0xFFFF; return;
      case 0x34: ifls = val & 0x3F; return;
      case 0x38: imsc = val & 0x7FF; return;
      case 0x44: return; // ICR
      default: return;
    }
  }
};

// ---------------- virtio-mmio ----------------

struct NetBackend {
  virtual ~NetBackend() {}
  // Guest -> host frame (without virtio-net header).
  virtual void send(const uint8_t* pkt, size_t len) = 0;
  // Guest posted fresh RX buffers (virtqueue notify on q0).
  virtual void kick_rx() {}
};

struct Virtqueue {
  uint32_t num = 0;
  bool ready = false;
  uint64_t desc = 0;
  uint64_t avail = 0;
  uint64_t used = 0;
  uint16_t last_avail = 0;
  uint16_t used_idx = 0;
};

struct VirtioMmio {
  uint32_t device_id = 0; // 1 net, 2 blk, 4 rng
  uint32_t slot = 0;
  uint32_t irq = 0;
  uint32_t status = 0;
  uint32_t device_features_sel = 0;
  uint32_t driver_features_sel = 0;
  uint64_t driver_features = 0;
  uint32_t queue_sel = 0;
  uint32_t interrupt_status = 0;
  uint32_t config_generation = 0;
  Virtqueue q[2];
  // block device
  int disk_fd = -1;
  uint64_t disk_sectors = 0;
  bool disk_ro = false;
  std::string disk_path;
  // net device
  uint8_t mac[6] = {0x52, 0x54, 0x00, 0x12, 0x34, 0x56};
  bool link_up = true;
};

// ---------------- Machine ----------------

struct Machine {
  uint64_t ram_base = GPUVM_RAM_BASE;
  uint64_t ram_size = 0;
  uint8_t* ram = nullptr; // canonical host RAM

  int cpu_count = 1;
  Gic gic;
  Pl011 uart;
  VirtioMmio vdev[GPUVM_VIRTIO_SLOTS];
  uint32_t vdev_count = 0;
  NetBackend* net = nullptr;

  bool power_off = false;
  bool reset_requested = false;
  int exit_code = 0;
  bool quiet = false;

  // Live virtio-blk traffic counters (bytes moved between guest and disk image).
  uint64_t disk_read_bytes = 0;
  uint64_t disk_write_bytes = 0;

  // Optional host-side dirty map (byte per 4 KiB page) used by the GPU VRAM
  // cache: host device writes mark pages so they can be refreshed into VRAM.
  uint8_t* host_dirty_map = nullptr;

  // ----- RAM helpers -----
  uint8_t* ram_at(uint64_t pa, uint64_t len) {
    if (!ram || pa < ram_base) return nullptr;
    uint64_t off = pa - ram_base;
    if (off > ram_size || ram_size - off < len) return nullptr;
    return ram + off;
  }
  const uint8_t* ram_at(uint64_t pa, uint64_t len) const {
    if (!ram || pa < ram_base) return nullptr;
    uint64_t off = pa - ram_base;
    if (off > ram_size || ram_size - off < len) return nullptr;
    return ram + off;
  }
  bool ram_read_bytes(uint64_t pa, void* out, uint64_t len) {
    const uint8_t* p = ram_at(pa, len);
    if (!p) return false;
    memcpy(out, p, (size_t)len);
    return true;
  }
  bool ram_write_bytes(uint64_t pa, const void* in, uint64_t len) {
    uint8_t* p = ram_at(pa, len);
    if (!p) return false;
    memcpy(p, in, (size_t)len);
    if (host_dirty_map) {
      uint64_t page = (pa - ram_base) >> 12;
      uint64_t last = (pa + len - 1 - ram_base) >> 12;
      for (uint64_t i = page; i <= last; ++i) host_dirty_map[i] = 1;
    }
    return true;
  }
  uint64_t ram_rd64(uint64_t pa) {
    uint64_t v = 0;
    ram_read_bytes(pa, &v, 8);
    return v;
  }
  uint32_t ram_rd32(uint64_t pa) {
    uint32_t v = 0;
    ram_read_bytes(pa, &v, 4);
    return v;
  }
  uint16_t ram_rd16(uint64_t pa) {
    uint16_t v = 0;
    ram_read_bytes(pa, &v, 2);
    return v;
  }
  uint8_t ram_rd8(uint64_t pa) {
    uint8_t v = 0;
    ram_read_bytes(pa, &v, 1);
    return v;
  }
  bool ram_wr64(uint64_t pa, uint64_t v) { return ram_write_bytes(pa, &v, 8); }
  bool ram_wr32(uint64_t pa, uint32_t v) { return ram_write_bytes(pa, &v, 4); }
  bool ram_wr16(uint64_t pa, uint16_t v) { return ram_write_bytes(pa, &v, 2); }

  // ----- virtio device setup -----
  VirtioMmio* add_virtio_blk(const std::string& path, bool ro) {
    if (vdev_count >= GPUVM_VIRTIO_SLOTS) return nullptr;
    VirtioMmio& v = vdev[vdev_count];
    v = VirtioMmio();
    v.device_id = 2;
    v.slot = vdev_count;
    v.irq = GPUVM_VIRTIO_IRQ_BASE + v.slot;
    v.disk_path = path;
    v.disk_ro = ro;
    v.disk_fd = ::open(path.c_str(), ro ? O_RDONLY : O_RDWR);
    if (v.disk_fd < 0) return nullptr;
    off_t end = ::lseek(v.disk_fd, 0, SEEK_END);
    v.disk_sectors = end > 0 ? (uint64_t)end / 512 : 0;
    ++vdev_count;
    return &vdev[vdev_count - 1];
  }

  VirtioMmio* add_virtio_rng() {
    if (vdev_count >= GPUVM_VIRTIO_SLOTS) return nullptr;
    VirtioMmio& v = vdev[vdev_count];
    v = VirtioMmio();
    v.device_id = 4;
    v.slot = vdev_count;
    v.irq = GPUVM_VIRTIO_IRQ_BASE + v.slot;
    ++vdev_count;
    return &vdev[vdev_count - 1];
  }

  VirtioMmio* add_virtio_net(const uint8_t mac[6]) {
    if (vdev_count >= GPUVM_VIRTIO_SLOTS) return nullptr;
    VirtioMmio& v = vdev[vdev_count];
    v = VirtioMmio();
    v.device_id = 1;
    v.slot = vdev_count;
    v.irq = GPUVM_VIRTIO_IRQ_BASE + v.slot;
    if (mac) memcpy(v.mac, mac, 6);
    ++vdev_count;
    return &vdev[vdev_count - 1];
  }

  void close_devices() {
    for (uint32_t i = 0; i < vdev_count; ++i) {
      if (vdev[i].disk_fd >= 0) {
        ::close(vdev[i].disk_fd);
        vdev[i].disk_fd = -1;
      }
    }
  }

  // ----- GIC helpers -----
  void raise_irq(uint32_t irq) { gic.set_spi_level(irq, true); }
  void lower_irq(uint32_t irq) { gic.set_spi_level(irq, false); }

  // Host -> guest serial input (PL011 RX).
  bool uart_inject(uint8_t c) {
    if (uart.rx.size() >= 4096) return false;
    uart.rx.push_back(c);
    gic.set_spi_level(GPUVM_UART_IRQ, uart.rx_irq_active());
    return true;
  }
  void refresh_uart_irq() { gic.set_spi_level(GPUVM_UART_IRQ, uart.rx_irq_active()); }

  static uint64_t ticks_from_ns(uint64_t ns) { return ns / 16ULL; }

  void update_timer(A64State& s, int cpu, uint64_t now_ns) {
    s.cntpct = ticks_from_ns(now_ns);
    bool phys = (s.cntp_ctl_el0 & 1u) && ((s.cntp_ctl_el0 & 2u) == 0) &&
                (s.cntp_cval_el0 <= s.cntpct);
    bool virt = (s.cntv_ctl_el0 & 1u) && ((s.cntv_ctl_el0 & 2u) == 0) &&
                (s.cntv_cval_el0 <= s.cntpct);
    gic.set_ppi_level(cpu, 16 + GPUVM_TIMER_NS_PPI, phys);
    gic.set_ppi_level(cpu, 16 + GPUVM_TIMER_VIRT_PPI, virt);
  }

  void sync_irq(A64State& s, int cpu) { s.irq_line = gic.has_pending(cpu) ? 1u : 0u; }

  // ----- MMIO bus -----
  bool mmio_read(int cpu, uint64_t pa, unsigned size, uint64_t& val) {
    val = 0;
    if (pa >= GPUVM_GICD_BASE && pa < GPUVM_GICD_BASE + 0x10000) {
      val = gic.read_dist(pa - GPUVM_GICD_BASE, size, (unsigned)cpu);
      return true;
    }
    if (pa >= GPUVM_GICR_BASE &&
        pa < GPUVM_GICR_BASE + GPUVM_GICR_STRIDE * (uint64_t)gic.cpus.size()) {
      uint64_t rel = pa - GPUVM_GICR_BASE;
      unsigned c = (unsigned)(rel / GPUVM_GICR_STRIDE);
      val = gic.read_rdist(rel % GPUVM_GICR_STRIDE, size, c);
      return true;
    }
    if (pa >= GPUVM_GICC_BASE && pa < GPUVM_GICC_BASE + 0x10000) {
      val = gic.read_cpu(cpu, pa - GPUVM_GICC_BASE, size);
      return true;
    }
    if (pa >= GPUVM_GICH_BASE && pa < GPUVM_GICV_BASE + 0x20000) return true;
    if (pa >= GPUVM_UART_BASE && pa < GPUVM_UART_BASE + 0x1000) {
      uint64_t off = pa - GPUVM_UART_BASE;
      val = uart.read(off, size);
      if (off == 0x00) refresh_uart_irq();
      return true;
    }
    if (pa >= GPUVM_VIRTIO_BASE &&
        pa < GPUVM_VIRTIO_BASE + GPUVM_VIRTIO_SLOTS * GPUVM_VIRTIO_STRIDE) {
      uint64_t rel = pa - GPUVM_VIRTIO_BASE;
      uint32_t slot = (uint32_t)(rel / GPUVM_VIRTIO_STRIDE);
      uint64_t off = rel % GPUVM_VIRTIO_STRIDE;
      if (slot < vdev_count) {
        val = virtio_read(slot, off, size);
        return true;
      }
      return true;
    }
    return false;
  }

  bool mmio_write(int cpu, uint64_t pa, unsigned size, uint64_t val) {
    if (pa >= GPUVM_GICD_BASE && pa < GPUVM_GICD_BASE + 0x10000) {
      gic.write_dist(pa - GPUVM_GICD_BASE, size, val);
      return true;
    }
    if (pa >= GPUVM_GICR_BASE &&
        pa < GPUVM_GICR_BASE + GPUVM_GICR_STRIDE * (uint64_t)gic.cpus.size()) {
      uint64_t rel = pa - GPUVM_GICR_BASE;
      unsigned c = (unsigned)(rel / GPUVM_GICR_STRIDE);
      gic.write_rdist(rel % GPUVM_GICR_STRIDE, size, val, c);
      return true;
    }
    if (pa >= GPUVM_GICC_BASE && pa < GPUVM_GICC_BASE + 0x10000) {
      gic.write_cpu(cpu, pa - GPUVM_GICC_BASE, size, (uint32_t)val);
      return true;
    }
    if (pa >= GPUVM_GICH_BASE && pa < GPUVM_GICV_BASE + 0x20000) return true;
    if (pa >= GPUVM_UART_BASE && pa < GPUVM_UART_BASE + 0x1000) {
      uart.write(pa - GPUVM_UART_BASE, size, (uint32_t)val);
      refresh_uart_irq();
      return true;
    }
    if (pa >= GPUVM_VIRTIO_BASE &&
        pa < GPUVM_VIRTIO_BASE + GPUVM_VIRTIO_SLOTS * GPUVM_VIRTIO_STRIDE) {
      uint64_t rel = pa - GPUVM_VIRTIO_BASE;
      uint32_t slot = (uint32_t)(rel / GPUVM_VIRTIO_STRIDE);
      uint64_t off = rel % GPUVM_VIRTIO_STRIDE;
      if (slot < vdev_count) virtio_write(slot, off, size, (uint32_t)val);
      return true;
    }
    return false;
  }

  // ----- virtio implementation -----
  uint64_t virtio_device_features(uint32_t slot, uint32_t sel) {
    VirtioMmio& v = vdev[slot];
    if (sel == 1) return 1ULL; // VIRTIO_F_VERSION_1 (bit 32)
    if (sel != 0) return 0;
    if (v.device_id == 2) { // blk
      uint64_t f = (1ULL << 6) | (1ULL << 9); // BLK_SIZE | FLUSH
      if (v.disk_ro) f |= (1ULL << 5);        // BLK_RO
      return f;
    }
    if (v.device_id == 1) { // net
      return (1ULL << 5) | (1ULL << 15) | (1ULL << 16); // MAC | MRG_RXBUF | STATUS
    }
    return 0; // rng
  }

  uint32_t virtio_read(uint32_t slot, uint64_t off, unsigned size) {
    VirtioMmio& v = vdev[slot];
    (void)size;
    switch (off) {
      case 0x000: return 0x74726976u; // "virt"
      case 0x004: return 2u;          // modern
      case 0x008: return v.device_id;
      case 0x00c: return 0x554d4551u; // "QEMU"
      case 0x010: return (uint32_t)virtio_device_features(slot, v.device_features_sel);
      case 0x014: return 0;
      case 0x020: return (uint32_t)(v.driver_features >> 32);
      case 0x024: return 0;
      case 0x030: return v.queue_sel;
      case 0x034: return 256; // QueueNumMax
      case 0x038: return v.q[v.queue_sel & 1].num;
      case 0x044: return v.q[v.queue_sel & 1].ready ? 1u : 0u;
      case 0x060: return v.interrupt_status;
      case 0x070: return v.status;
      case 0x080: return (uint32_t)(v.q[v.queue_sel & 1].desc & 0xFFFFFFFFu);
      case 0x084: return (uint32_t)(v.q[v.queue_sel & 1].desc >> 32);
      case 0x090: return (uint32_t)(v.q[v.queue_sel & 1].avail & 0xFFFFFFFFu);
      case 0x094: return (uint32_t)(v.q[v.queue_sel & 1].avail >> 32);
      case 0x0a0: return (uint32_t)(v.q[v.queue_sel & 1].used & 0xFFFFFFFFu);
      case 0x0a4: return (uint32_t)(v.q[v.queue_sel & 1].used >> 32);
      case 0x0fc: return v.config_generation;
      default: break;
    }
    if (off >= 0x100) {
      uint64_t coff = off - 0x100;
      if (v.device_id == 2) { // blk config
        if (coff == 0x00) return (uint32_t)(v.disk_sectors & 0xFFFFFFFFu);
        if (coff == 0x04) return (uint32_t)(v.disk_sectors >> 32);
        if (coff == 0x14) return 512; // blk_size
        return 0;
      }
      if (v.device_id == 1) { // net config
        if (coff < 6) return v.mac[coff];
        if (coff == 6) return (v.link_up ? 1u : 0u); // status u16
        if (coff == 8) return 1u; // max_virtqueue_pairs
        if (coff == 10) return 1500u; // mtu
        return 0;
      }
      return 0;
    }
    return 0;
  }

  void virtio_reset(uint32_t slot) {
    VirtioMmio& v = vdev[slot];
    v.status = 0;
    v.driver_features = 0;
    v.device_features_sel = 0;
    v.driver_features_sel = 0;
    v.queue_sel = 0;
    v.interrupt_status = 0;
    for (int i = 0; i < 2; ++i) v.q[i] = Virtqueue();
    gic.set_spi_level(v.irq, false);
  }

  void virtio_write(uint32_t slot, uint64_t off, unsigned size, uint32_t val) {
    VirtioMmio& v = vdev[slot];
    (void)size;
    Virtqueue& q = v.q[v.queue_sel & 1];
    switch (off) {
      case 0x014: v.device_features_sel = val; return;
      case 0x020:
        v.driver_features = (v.driver_features & ~0xFFFFFFFFULL) | val;
        return;
      case 0x024: v.driver_features_sel = val; return;
      case 0x030: v.queue_sel = val; return;
      case 0x038: q.num = val > 256 ? 256 : val; return;
      case 0x044:
        if (val == 0) {
          q.ready = false;
        } else {
          q.ready = true;
          q.last_avail = 0;
          q.used_idx = ram_rd16(q.used + 2);
        }
        return;
      case 0x050:
        process_queue(slot, val);
        return;
      case 0x064:
        v.interrupt_status &= ~val;
        if (v.interrupt_status == 0) gic.set_spi_level(v.irq, false);
        return;
      case 0x070:
        if (val == 0) {
          virtio_reset(slot);
        } else {
          v.status = val;
        }
        return;
      case 0x080:
        q.desc = (q.desc & ~0xFFFFFFFFULL) | val;
        return;
      case 0x084: q.desc = (q.desc & 0xFFFFFFFFULL) | ((uint64_t)val << 32); return;
      case 0x090: q.avail = (q.avail & ~0xFFFFFFFFULL) | val; return;
      case 0x094: q.avail = (q.avail & 0xFFFFFFFFULL) | ((uint64_t)val << 32); return;
      case 0x0a0: q.used = (q.used & ~0xFFFFFFFFULL) | val; return;
      case 0x0a4: q.used = (q.used & 0xFFFFFFFFULL) | ((uint64_t)val << 32); return;
      default: return;
    }
  }

  void virtio_complete(VirtioMmio& v, Virtqueue& q, uint32_t head, uint32_t len) {
    if (q.used == 0) return;
    uint32_t slot_idx = q.used_idx % q.num;
    uint8_t* entry = ram_at(q.used + 4 + 8ULL * slot_idx, 8);
    if (!entry) return;
    gpuvm_wr32(entry, head);
    gpuvm_wr32(entry + 4, len);
    q.used_idx = (uint16_t)(q.used_idx + 1);
    ram_wr16(q.used + 2, q.used_idx);
    v.interrupt_status |= 1u;
    gic.set_spi_level(v.irq, true);
  }

  // Walk a descriptor chain, collecting up to max entries.
  struct Desc {
    uint64_t addr;
    uint32_t len;
    uint16_t flags;
    uint16_t next;
  };
  bool read_desc(Virtqueue& q, uint32_t idx, Desc& d) {
    if (idx >= q.num) return false;
    uint8_t* p = ram_at(q.desc + 16ULL * idx, 16);
    if (!p) return false;
    d.addr = gpuvm_rd64(p);
    d.len = gpuvm_rd32(p + 8);
    d.flags = gpuvm_rd16(p + 12);
    d.next = gpuvm_rd16(p + 14);
    return true;
  }

  bool descriptor_ok(Virtqueue& q, const Desc& d) {
    (void)q;
    return ram_at(d.addr, d.len) != nullptr;
  }

  void process_queue(uint32_t slot, uint32_t qidx) {
    VirtioMmio& v = vdev[slot];
    if (qidx > 1) return;
    Virtqueue& q = v.q[qidx];
    if (!q.ready || q.num == 0 || q.desc == 0 || q.avail == 0 || q.used == 0) return;
    if (v.device_id == 1 && qidx == 0) {
      // RX ring: buffers stay in the avail ring until net_receive() consumes
      // them, so do not walk/advance the ring here.
      if (net) net->kick_rx();
      return;
    }
    uint16_t avail_idx = ram_rd16(q.avail + 2);
    while (q.last_avail != avail_idx) {
      uint16_t ridx = (uint16_t)(q.last_avail % q.num);
      uint32_t head = ram_rd16(q.avail + 4 + 2ULL * ridx);
      q.last_avail = (uint16_t)(q.last_avail + 1);
      if (v.device_id == 2) {
        handle_blk(v, q, head);
      } else if (v.device_id == 4) {
        handle_rng(v, q, head);
      } else if (v.device_id == 1) {
        if (qidx == 1) handle_net_tx(v, q, head);
        // RX (qidx 0) is filled by net_receive()
      }
      // re-read avail idx in case guest added more? keep snapshot for now
    }
    if (v.device_id == 1 && qidx == 0 && net) net->kick_rx();
  }

  void handle_blk(VirtioMmio& v, Virtqueue& q, uint32_t head) {
    Desc chain[64];
    uint32_t n = 0;
    uint32_t idx = head;
    while (n < 64) {
      Desc d;
      if (!read_desc(q, idx, d)) break;
      chain[n++] = d;
      if ((d.flags & 1u) == 0) break;
      idx = d.next;
    }
    if (n < 2) {
      // malformed: complete with error status if possible
      virtio_complete(v, q, head, 0);
      return;
    }
    const Desc& hdr = chain[0];
    if (hdr.len < 16 || !descriptor_ok(q, hdr)) {
      virtio_complete(v, q, head, 0);
      return;
    }
    uint8_t hdrbuf[16];
    ram_read_bytes(hdr.addr, hdrbuf, 16);
    uint32_t type = gpuvm_rd32(hdrbuf);
    uint64_t sector = gpuvm_rd64(hdrbuf + 8);
    // Last descriptor is the 1-byte status.
    Desc status_desc = chain[n - 1];
    bool has_status = (status_desc.flags & 2u) && status_desc.len >= 1 &&
                      ram_at(status_desc.addr, 1) != nullptr;
    uint32_t data_count = has_status ? n - 2 : n - 1;
    uint8_t status_val = 0; // OK
    uint32_t total_written = 0;
    uint64_t offset = sector * 512ULL;
    if (type == 0) { // IN: read from disk into guest buffers
      for (uint32_t i = 1; i < 1 + data_count; ++i) {
        const Desc& d = chain[i];
        if (d.len == 0) continue;
        if (!descriptor_ok(q, d)) { status_val = 1; break; }
        ssize_t got = ::pread(v.disk_fd, ram_at(d.addr, d.len), d.len, (off_t)offset);
        if (got < 0) { status_val = 1; break; }
        // zero-fill short reads
        if ((uint32_t)got < d.len) {
          memset(ram_at(d.addr, d.len) + got, 0, d.len - (size_t)got);
        }
        offset += d.len;
        total_written += (uint32_t)got;
        if (got > 0) disk_read_bytes += (uint64_t)got;
      }
    } else if (type == 1) { // OUT: write guest buffers to disk
      if (v.disk_ro) {
        status_val = 1;
      } else {
        for (uint32_t i = 1; i < 1 + data_count; ++i) {
          const Desc& d = chain[i];
          if (d.len == 0) continue;
          if (!descriptor_ok(q, d)) { status_val = 1; break; }
          ssize_t put = ::pwrite(v.disk_fd, ram_at(d.addr, d.len), d.len, (off_t)offset);
          if (put != (ssize_t)d.len) { status_val = 1; break; }
          offset += d.len;
          disk_write_bytes += (uint64_t)put;
        }
      }
    } else if (type == 4) { // FLUSH
      if (!v.disk_ro && v.disk_fd >= 0) ::fsync(v.disk_fd);
    } else if (type == 8) { // GET_ID: 20-byte serial number in first data buffer
      if (data_count >= 1) {
        const Desc& d = chain[1];
        if (descriptor_ok(q, d) && d.len >= 20) {
          char idbuf[20];
          memset(idbuf, 0, sizeof(idbuf));
          memcpy(idbuf, "gpuvm-virtio", 12);
          ram_write_bytes(d.addr, idbuf, 20);
          total_written = 20;
        } else {
          status_val = 1;
        }
      } else {
        status_val = 1;
      }
    } else {
      if (!quiet) fprintf(stderr, "virtio-blk: unsupported request type %u\n", type);
      status_val = 2; // UNSUPP
    }
    if (status_val != 0 && !quiet)
      fprintf(stderr, "virtio-blk: request type=%u sector=%llu status=%u\n", type,
              (unsigned long long)sector, status_val);
    if (has_status) ram_write_bytes(status_desc.addr, &status_val, 1);
    virtio_complete(v, q, head, total_written);
  }

  void handle_rng(VirtioMmio& v, Virtqueue& q, uint32_t head) {
    uint32_t idx = head;
    uint32_t total = 0;
    for (uint32_t steps = 0; steps < 64; ++steps) {
      Desc d;
      if (!read_desc(q, idx, d)) break;
      if ((d.flags & 2u) && d.len > 0 && descriptor_ok(q, d)) {
        uint8_t* dst = ram_at(d.addr, d.len);
        size_t got = 0;
        while (got < d.len) {
          ssize_t r = ::getrandom(dst + got, d.len - got, 0);
          if (r <= 0) break;
          got += (size_t)r;
        }
        total += (uint32_t)got;
      }
      if ((d.flags & 1u) == 0) break;
      idx = d.next;
    }
    virtio_complete(v, q, head, total);
  }

  void handle_net_tx(VirtioMmio& v, Virtqueue& q, uint32_t head) {
    (void)v;
    // First descriptor is the 12-byte virtio-net header; remaining are frame bytes.
    Desc first;
    if (!read_desc(q, head, first)) {
      virtio_complete(v, q, head, 0);
      return;
    }
    std::vector<uint8_t> frame;
    uint32_t idx = head;
    bool first_desc = true;
    for (uint32_t steps = 0; steps < 64; ++steps) {
      Desc d;
      if (!read_desc(q, idx, d)) break;
      if (descriptor_ok(q, d)) {
        const uint8_t* src = ram_at(d.addr, d.len);
        uint32_t skip = 0;
        uint32_t start = 0;
        if (first_desc) {
          skip = d.len < 12 ? d.len : 12;
          start = skip;
          first_desc = false;
        }
        if (d.len > start) frame.insert(frame.end(), src + start, src + d.len);
      }
      if ((d.flags & 1u) == 0) break;
      idx = d.next;
    }
    if (net && !frame.empty()) net->send(frame.data(), frame.size());
    virtio_complete(v, q, head, 0);
  }

  // Host/network backend injects an Ethernet frame into the guest RX queue (q0).
  bool net_receive(const uint8_t* pkt, size_t len) {
    for (uint32_t s = 0; s < vdev_count; ++s) {
      VirtioMmio& v = vdev[s];
      if (v.device_id != 1) continue;
      Virtqueue& q = v.q[0];
      if (!q.ready || q.num == 0 || q.avail == 0 || q.used == 0) return false;
      uint16_t avail_idx = ram_rd16(q.avail + 2);
      if (q.last_avail == avail_idx) return false;
      uint16_t ridx = (uint16_t)(q.last_avail % q.num);
      uint32_t head = ram_rd16(q.avail + 4 + 2ULL * ridx);
      q.last_avail = (uint16_t)(q.last_avail + 1);
      // Write 12-byte virtio-net header (num_buffers = 1) + frame.
      std::vector<uint8_t> out(12 + len, 0);
      out[10] = 1; // num_buffers = 1 (mergeable RX buffers)
      memcpy(out.data() + 12, pkt, len);
      uint32_t offset = 0;
      uint32_t idx = head;
      uint32_t used_len = 0;
      for (uint32_t steps = 0; steps < 64 && offset < out.size(); ++steps) {
        Desc d;
        if (!read_desc(q, idx, d)) break;
        if ((d.flags & 2u) && descriptor_ok(q, d) && d.len > 0) {
          uint32_t take = (uint32_t)(out.size() - offset);
          if (take > d.len) take = d.len;
          ram_write_bytes(d.addr, out.data() + offset, take);
          offset += take;
          used_len += take;
        }
        if ((d.flags & 1u) == 0) break;
        idx = d.next;
      }
      virtio_complete(v, q, head, used_len);
      return offset == out.size();
    }
    return false;
  }
};

} // namespace gpuvm
