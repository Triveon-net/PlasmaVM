// GPUVM Phase 3: system-mode runner (CPU reference implementation of the VM
// platform). Boots a real Linux Image + optional initrd/root disk with the
// virtual board from hv/machine.hpp: GICv2, arch timer, PL011, PSCI, virtio.
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "dtb.hpp"
#include "machine.hpp"

using namespace gpuvm;

static bool read_file(const std::string& path, std::vector<uint8_t>& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  f.seekg(0, std::ios::end);
  std::streamoff len = f.tellg();
  if (len < 0) return false;
  f.seekg(0, std::ios::beg);
  out.resize((size_t)len);
  if (len > 0) f.read(reinterpret_cast<char*>(out.data()), len);
  return (bool)f || f.eof();
}

static bool parse_u64(const char* s, uint64_t& out) {
  if (!s || !*s) return false;
  errno = 0;
  char* end = nullptr;
  unsigned long long v = strtoull(s, &end, 0);
  if (errno || !end || *end) return false;
  out = (uint64_t)v;
  return true;
}

static uint64_t now_ns() {
  using namespace std::chrono;
  return (uint64_t)duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

static std::vector<uint8_t> build_dtb(Machine& m, uint64_t ram_size, uint64_t dtb_addr,
                                      uint64_t initrd_addr, uint64_t initrd_end,
                                      const std::string& bootargs) {
  FdtBuilder f;
  f.begin_node(""); // root
  f.prop_u32("#address-cells", 2);
  f.prop_u32("#size-cells", 2);
  f.prop_strings("compatible", {"linux,dummy-virt", "gpuvm,virt"});
  f.prop_string("model", "GPUVM ARM64 Virtual Machine");
  f.prop_u32("interrupt-parent", 1); // GIC phandle

  f.begin_node("chosen");
  f.prop_string("bootargs", bootargs);
  f.prop_string("stdout-path", "/pl011@9000000");
  if (initrd_addr != 0 && initrd_end > initrd_addr) {
    f.prop_u64("linux,initrd-start", initrd_addr);
    f.prop_u64("linux,initrd-end", initrd_end);
  }
  f.end_node();

  f.begin_node("psci");
  f.prop_strings("compatible", {"arm,psci-1.0", "arm,psci-0.2"});
  f.prop_string("method", "hvc");
  f.end_node();

  f.begin_node("cpus");
  f.prop_u32("#address-cells", 1);
  f.prop_u32("#size-cells", 0);
  f.begin_node("cpu@0");
  f.prop_string("device_type", "cpu");
  f.prop_string("compatible", "arm,cortex-a72");
  f.prop_u32("reg", 0);
  f.prop_string("enable-method", "psci");
  f.end_node();
  f.end_node();

  f.begin_node("memory@40000000");
  f.prop_string("device_type", "memory");
  f.prop_u32s("reg", {0u, (uint32_t)GPUVM_RAM_BASE, 0u, (uint32_t)ram_size});
  f.end_node();

  f.begin_node("timer");
  f.prop_strings("compatible", {"arm,armv8-timer"});
  f.prop_u32s("interrupts", {1, 13, 0xf04, 1, 14, 0xf04, 1, 11, 0xf04, 1, 10, 0xf04});
  f.prop_empty("always-on");
  f.end_node();

  f.begin_node("interrupt-controller@8000000");
  f.prop_string("compatible", "arm,cortex-a15-gic");
  f.prop_u32("#interrupt-cells", 3);
  f.prop_empty("interrupt-controller");
  f.prop_u32s("reg", {0u, (uint32_t)GPUVM_GICD_BASE, 0u, 0x10000u,
                      0u, (uint32_t)GPUVM_GICC_BASE, 0u, 0x10000u,
                      0u, (uint32_t)GPUVM_GICH_BASE, 0u, 0x2000u,
                      0u, (uint32_t)GPUVM_GICV_BASE, 0u, 0x2000u});
  f.prop_u32("phandle", 1);
  f.prop_u32s("interrupts", {1, 9, 0xf04});
  f.end_node();

  f.begin_node("clock@0");
  f.prop_string("compatible", "fixed-clock");
  f.prop_u32("#clock-cells", 0);
  f.prop_u32("clock-frequency", 24000000);
  f.prop_u32("phandle", 2);
  f.end_node();

  f.begin_node("pl011@9000000");
  f.prop_strings("compatible", {"arm,pl011", "arm,primecell"});
  f.prop_u32s("reg", {0u, (uint32_t)GPUVM_UART_BASE, 0u, 0x1000u});
  f.prop_u32s("interrupts", {0, (GPUVM_UART_IRQ - 32), 4});
  f.prop_u32s("clocks", {2u, 2u});
  f.prop_strings("clock-names", {"uartclk", "apb_pclk"});
  f.prop_u32("arm,primecell-periphid", 0x00341011u);
  f.end_node();

  for (uint32_t i = 0; i < m.vdev_count; ++i) {
    uint64_t base = GPUVM_VIRTIO_BASE + i * GPUVM_VIRTIO_STRIDE;
    uint32_t irq = GPUVM_VIRTIO_IRQ_BASE + i;
    char name[64];
    snprintf(name, sizeof(name), "virtio_mmio@%llx", (unsigned long long)base);
    f.begin_node(name);
    f.prop_string("compatible", "virtio,mmio");
    f.prop_u32s("reg", {0u, (uint32_t)base, 0u, (uint32_t)GPUVM_VIRTIO_STRIDE});
    f.prop_u32s("interrupts", {0, (irq - 32), 4});
    f.prop_empty("dma-coherent");
    f.end_node();
  }

  f.end_node(); // root
  (void)dtb_addr;
  return f.finish();
}

static void handle_psci(A64State& s, Machine& m) {
  uint64_t fn = s.x[0];
  uint32_t low = (uint32_t)(fn & 0xFFFFu);
  bool known = ((fn & 0xFFFF0000ULL) == 0x84000000ULL) ||
               ((fn & 0xFFFF0000ULL) == 0xC4000000ULL);
  uint64_t ret = (uint64_t)-1; // NOT_SUPPORTED
  if (known) {
    switch (low) {
      case 0: ret = 0x00010000ULL; break; // PSCI_VERSION 1.0
      case 1: ret = 0; break;            // CPU_SUSPEND
      case 2: ret = 0; break;            // CPU_OFF
      case 3: {                          // CPU_ON
        uint64_t target = s.x[1];
        if (target == 0) ret = (uint64_t)-4; // ALREADY_ON
        else ret = (uint64_t)-2;             // INVALID_PARAMS
        break;
      }
      case 4: { // AFFINITY_INFO
        uint64_t target = s.x[1];
        ret = (target == 0) ? 0ULL : (uint64_t)-2; // 0 = ON
        break;
      }
      case 6: ret = 2; break; // MIGRATE_INFO_TYPE: no secure OS
      case 8: // SYSTEM_OFF
        m.power_off = true;
        m.exit_code = 0;
        ret = 0;
        break;
      case 9: // SYSTEM_RESET
        m.reset_requested = true;
        ret = 0;
        break;
      case 10: { // FEATURES
        uint64_t q = s.x[1];
        uint32_t qf = (uint32_t)(q & 0xFFFFu);
        bool ok = (qf == 8 || qf == 9 || qf == 10);
        ret = ok ? 0ULL : (uint64_t)-1;
        break;
      }
      default: ret = (uint64_t)-1; break;
    }
  }
  s.x[0] = ret;
  if (!m.power_off && !m.reset_requested) s.pc += 4;
}

int main(int argc, char** argv) {
  std::string kernelPath, initrdPath, diskPath, bootargs;
  std::string dtbOut, uartLogPath;
  uint64_t ramSize = 512ULL * 1024 * 1024;
  uint64_t maxSteps = 500000000ULL;
  bool trace = false, quietUart = false, wantRng = false;
  bool bootargsSet = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](std::string& dst) -> bool {
      if (i + 1 >= argc) return false;
      dst = argv[++i];
      return true;
    };
    if (a == "--kernel") {
      if (!next(kernelPath)) { fprintf(stderr, "missing --kernel value\n"); return 2; }
    } else if (a == "--initrd") {
      if (!next(initrdPath)) { fprintf(stderr, "missing --initrd value\n"); return 2; }
    } else if (a == "--disk") {
      if (!next(diskPath)) { fprintf(stderr, "missing --disk value\n"); return 2; }
    } else if (a == "--bootargs") {
      if (!next(bootargs)) { fprintf(stderr, "missing --bootargs value\n"); return 2; }
      bootargsSet = true;
    } else if (a == "--dtb-out") {
      if (!next(dtbOut)) { fprintf(stderr, "missing --dtb-out value\n"); return 2; }
    } else if (a == "--uart-log") {
      if (!next(uartLogPath)) { fprintf(stderr, "missing --uart-log value\n"); return 2; }
    } else if (a == "--ram-mb") {
      std::string v;
      if (!next(v) || !parse_u64(v.c_str(), ramSize)) { fprintf(stderr, "bad --ram-mb\n"); return 2; }
      ramSize *= 1024 * 1024;
    } else if (a == "--max-steps") {
      std::string v;
      if (!next(v) || !parse_u64(v.c_str(), maxSteps)) { fprintf(stderr, "bad --max-steps\n"); return 2; }
    } else if (a == "--trace") {
      trace = true;
    } else if (a == "--no-uart") {
      quietUart = true;
    } else if (a == "--rng") {
      wantRng = true;
    } else if (a == "--help" || a == "-h") {
      fprintf(stderr,
              "usage: %s --kernel <Image> [--initrd <file>] [--disk <img>] [--ram-mb N]\n"
              "          [--bootargs \"...\"] [--dtb-out file] [--rng] [--max-steps N]\n",
              argv[0]);
      return 0;
    } else {
      fprintf(stderr, "hv: unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (kernelPath.empty()) {
    fprintf(stderr, "hv: --kernel required\n");
    return 2;
  }
  if (ramSize < 64ULL * 1024 * 1024) {
    fprintf(stderr, "hv: --ram-mb too small\n");
    return 2;
  }

  std::vector<uint8_t> kernel;
  if (!read_file(kernelPath, kernel)) {
    fprintf(stderr, "hv: cannot read kernel %s\n", kernelPath.c_str());
    return 2;
  }
  if (kernel.size() < 64 || memcmp(kernel.data() + 56, "ARM\x64", 4) != 0) {
    fprintf(stderr, "hv: kernel is not a raw AArch64 Image (missing ARM\\x64 magic)\n");
    return 2;
  }
  uint64_t textOffset = gpuvm_rd64(kernel.data() + 8);
  if (textOffset == 0) textOffset = 0x80000;
  if (textOffset > ramSize || kernel.size() > ramSize - textOffset) {
    fprintf(stderr, "hv: kernel does not fit in RAM\n");
    return 2;
  }

  std::vector<uint8_t> initrd;
  if (!initrdPath.empty() && !read_file(initrdPath, initrd)) {
    fprintf(stderr, "hv: cannot read initrd %s\n", initrdPath.c_str());
    return 2;
  }

  std::vector<uint8_t> ram((size_t)ramSize, 0);
  uint64_t kernelEntry = GPUVM_RAM_BASE + textOffset;
  memcpy(ram.data() + textOffset, kernel.data(), kernel.size());

  uint64_t dtbAddr = GPUVM_RAM_BASE;
  uint64_t initrdAddr = 0, initrdEnd = 0;
  if (!initrd.empty()) {
    if (initrd.size() + 0x100000 > ramSize) {
      fprintf(stderr, "hv: initrd too large\n");
      return 2;
    }
    initrdEnd = (GPUVM_RAM_BASE + ramSize) & ~0xFFFULL;
    initrdAddr = (initrdEnd - initrd.size()) & ~0xFFFULL;
    memcpy(ram.data() + (initrdAddr - GPUVM_RAM_BASE), initrd.data(), initrd.size());
  }

  Machine m;
  m.ram = ram.data();
  m.ram_base = GPUVM_RAM_BASE;
  m.ram_size = ramSize;
  m.uart.output = !quietUart;

  if (!diskPath.empty()) {
    if (!m.add_virtio_blk(diskPath, false)) {
      fprintf(stderr, "hv: cannot open disk %s: %s\n", diskPath.c_str(), strerror(errno));
      return 2;
    }
  }
  if (wantRng) m.add_virtio_rng();

  if (!bootargsSet) {
    bootargs = "console=ttyAMA0,115200 earlycon=pl011,0x09000000 loglevel=7 panic=-1";
    if (!diskPath.empty()) bootargs += " root=/dev/vda rw rootwait";
  }

  std::vector<uint8_t> dtb = build_dtb(m, ramSize, dtbAddr, initrdAddr, initrdEnd, bootargs);
  if (dtb.size() > 0x70000) {
    fprintf(stderr, "hv: DTB too large (%zu)\n", dtb.size());
    return 2;
  }
  memcpy(ram.data() + (dtbAddr - GPUVM_RAM_BASE), dtb.data(), dtb.size());
  if (!dtbOut.empty()) {
    std::ofstream f(dtbOut, std::ios::binary);
    f.write(reinterpret_cast<const char*>(dtb.data()), (std::streamsize)dtb.size());
  }

  if (initrd.empty()) {
    fprintf(stderr,
            "hv: kernel=0x%llx (%zu bytes) initrd=none dtb=0x%llx ram=%lluMB bootargs=\"%s\"\n",
            (unsigned long long)kernelEntry, kernel.size(), (unsigned long long)dtbAddr,
            (unsigned long long)(ramSize >> 20), bootargs.c_str());
  } else {
    fprintf(stderr,
            "hv: kernel=0x%llx (%zu bytes) initrd=0x%llx..0x%llx dtb=0x%llx ram=%lluMB "
            "bootargs=\"%s\"\n",
            (unsigned long long)kernelEntry, kernel.size(), (unsigned long long)initrdAddr,
            (unsigned long long)initrdEnd, (unsigned long long)dtbAddr,
            (unsigned long long)(ramSize >> 20), bootargs.c_str());
  }
  for (uint32_t i = 0; i < m.vdev_count; ++i) {
    fprintf(stderr, "hv: virtio slot %u device=%u irq=%u%s%s\n", i, m.vdev[i].device_id,
            m.vdev[i].irq, m.vdev[i].disk_fd >= 0 ? " disk=" : "",
            m.vdev[i].disk_fd >= 0 ? m.vdev[i].disk_path.c_str() : "");
  }

  A64State s;
  a64_init(s);
  s.sys_mode = 1;
  s.el = 1;
  s.sp_sel = 1;
  s.daif = 0xFu;
  s.ram = ram.data();
  s.ram_base = GPUVM_RAM_BASE;
  s.ram_size = ramSize;
  s.pc = kernelEntry;
  s.x[0] = dtbAddr;
  s.sp_el1 = (GPUVM_RAM_BASE + ramSize - 0x1000ULL) & ~0xFULL;
  s.cntfrq_el0 = GPUVM_CNTFRQ;

  uint64_t t0 = now_ns();
  m.update_timer(s, 0);
  m.sync_irq(s);

  uint64_t steps = 0;
  uint64_t lastReport = 0;
  uint64_t wfiCount = 0;
  uint64_t lastUndefCount = 0;
  uint64_t lastExcCount = 0;
  bool stop = false;
  while (!stop && !m.power_off && !m.reset_requested && steps < maxSteps) {
    if ((steps & 0x3FFu) == 0) {
      uint64_t ns = now_ns() - t0;
      m.update_timer(s, ns);
      m.sync_irq(s);
    }
    uint64_t excBefore = s.exc_count;
    if (trace && steps < 200) {
      fprintf(stderr, "[hv %llu] pc=0x%llx el=%u sp=0x%llx trap=%u\n",
              (unsigned long long)steps, (unsigned long long)s.pc, s.el,
              (unsigned long long)read_sp(s), s.trap);
    }
    bool cont = a64_step(s);
    ++steps;
    if (s.undef_count != lastUndefCount) {
      lastUndefCount = s.undef_count;
      if (lastUndefCount <= 30) {
        fprintf(stderr, "hv: UNDEF #%llu inst=0x%08x pc=0x%llx el=%u\n",
                (unsigned long long)s.undef_count, s.undef_inst,
                (unsigned long long)s.undef_pc, s.el);
      }
    }
    if (s.exc_count != lastExcCount) {
      lastExcCount = s.exc_count;
      if (lastExcCount <= 30 && s.undef_count == 0) {
        fprintf(stderr, "hv: EXC #%llu esr=0x%08x elr=0x%llx far=0x%llx\n",
                (unsigned long long)s.exc_count, s.exc_last_esr,
                (unsigned long long)s.exc_last_elr, (unsigned long long)s.exc_last_far);
      }
    }
    if ((steps % 10000000ULL) == 0) {
      fprintf(stderr, "hv: progress steps=%llu pc=0x%llx el=%u exc=%llu undef=%llu uart=%zu\n",
              (unsigned long long)steps, (unsigned long long)s.pc, s.el,
              (unsigned long long)s.exc_count, (unsigned long long)s.undef_count,
              m.uart.log.size());
    }
    if (trace && s.exc_count != excBefore && s.exc_count <= 20) {
      fprintf(stderr,
              "[hv] EXC #%llu esr=0x%08x elr=0x%llx far=0x%llx vec=0x%llx -> pc=0x%llx "
              "sctlr=0x%llx ttbr0=0x%llx ttbr1=0x%llx tcr=0x%llx vbar=0x%llx spsr=0x%llx\n",
              (unsigned long long)s.exc_count, s.exc_last_esr,
              (unsigned long long)s.exc_last_elr, (unsigned long long)s.exc_last_far,
              (unsigned long long)s.exc_last_vec, (unsigned long long)s.pc,
              (unsigned long long)s.sctlr_el1, (unsigned long long)s.ttbr0_el1,
              (unsigned long long)s.ttbr1_el1, (unsigned long long)s.tcr_el1,
              (unsigned long long)s.vbar_el1, (unsigned long long)(s.spsr_el1 & 0xFFFFFFFFULL));
    }
    if (cont) continue;
    if (s.trap == TRAP_NONE) continue; // exception delivered internally

    if (s.trap == TRAP_MMIO) {
      if (s.mmio_write) {
        if (!m.mmio_write(s.mmio_pa, s.mmio_size, s.mmio_val) && !m.quiet) {
          fprintf(stderr, "hv: unhandled MMIO write pa=0x%llx size=%u val=0x%llx pc=0x%llx\n",
                  (unsigned long long)s.mmio_pa, s.mmio_size,
                  (unsigned long long)s.mmio_val, (unsigned long long)s.insn_pc);
        }
      } else {
        uint64_t val = 0;
        if (!m.mmio_read(s.mmio_pa, s.mmio_size, val) && !m.quiet) {
          fprintf(stderr, "hv: unhandled MMIO read pa=0x%llx size=%u pc=0x%llx\n",
                  (unsigned long long)s.mmio_pa, s.mmio_size,
                  (unsigned long long)s.insn_pc);
        }
        s.mmio_rdata = val;
      }
      s.mmio_done = 1;
      s.trap = TRAP_NONE;
      uint64_t ns = now_ns() - t0;
      m.update_timer(s, ns);
      m.sync_irq(s);
      continue;
    }
    if (s.trap == TRAP_WFI) {
      if (wfiCount < 4) {
        uint64_t ns = now_ns() - t0;
        uint64_t lpa = 0;
        uint32_t ldfsc = 0;
        uint32_t lockval = 0;
        if (a64_translate(s, s.x[19], false, false, lpa, ldfsc) && m.ram_at(lpa, 4))
          lockval = m.ram_rd32(lpa);
        fprintf(stderr,
                "hv: WFI pc=0x%llx el=%u daif=0x%x irq_line=%u gic_pend=%d ctl=%u "
                "cval=%llu ctl_p=%u cval_v=%llu now_ns=%llu x0=0x%llx x19=0x%llx "
                "x30=0x%llx lock@x19=0x%x exc=%llu last_esr=0x%08x@elr=0x%llx far=0x%llx "
                "undef=%llu uart=%zu\n",
                (unsigned long long)s.pc, s.el, s.daif, s.irq_line,
                m.gic.has_pending() ? 1 : 0, s.cntp_ctl_el0,
                (unsigned long long)s.cntp_cval_el0, s.cntv_ctl_el0,
                (unsigned long long)s.cntv_cval_el0, (unsigned long long)ns,
                (unsigned long long)s.x[0], (unsigned long long)s.x[19],
                (unsigned long long)s.x[30], lockval, (unsigned long long)s.exc_count,
                s.exc_last_esr, (unsigned long long)s.exc_last_elr,
                (unsigned long long)s.exc_last_far, (unsigned long long)s.undef_count,
                m.uart.log.size());
      }
      ++wfiCount;
      s.trap = TRAP_NONE;
      s.pc += 4; // retire WFI (wakeup is modeled at instruction boundaries)
      uint64_t ns = now_ns() - t0;
      m.update_timer(s, ns);
      m.sync_irq(s);
      if (!s.irq_line) {
        // Sleep briefly until the next timer interrupt or device event.
        usleep(200);
      }
      continue;
    }
    if (s.trap == TRAP_HVC || s.trap == TRAP_SMC) {
      handle_psci(s, m);
      s.trap = TRAP_NONE;
      uint64_t ns = now_ns() - t0;
      m.update_timer(s, ns);
      m.sync_irq(s);
      continue;
    }
    fprintf(stderr, "hv: host trap=%u pc=0x%llx fault=0x%llx imm=0x%x\n", s.trap,
            (unsigned long long)s.pc, (unsigned long long)s.fault_addr, s.trap_imm);
    m.exit_code = 3;
    stop = true;
  }

  uint64_t elapsed = now_ns() - t0;
  double mips = elapsed > 0 ? ((double)steps / ((double)elapsed / 1e9)) / 1e6 : 0.0;
  fprintf(stderr,
          "\nhv: steps=%llu time_ms=%.2f mips=%.2f el=%u pc=0x%llx power_off=%d reset=%d "
          "undef=%llu last_undef=0x%08x@0x%llx sysreg_unknown=%llu last=0x%08x@0x%llx "
          "exc=%llu last_esr=0x%08x@elr=0x%llx far=0x%llx wfi=%llu uart_bytes=%zu\n",
          // note: format/args kept in sync below
          (unsigned long long)steps, (double)elapsed / 1e6, mips, s.el,
          (unsigned long long)s.pc, m.power_off ? 1 : 0, m.reset_requested ? 1 : 0,
          (unsigned long long)s.undef_count, s.undef_inst,
          (unsigned long long)s.undef_pc, (unsigned long long)s.sysreg_unknown_count,
          s.sysreg_unknown_last, (unsigned long long)s.sysreg_unknown_pc,
          (unsigned long long)s.exc_count, s.exc_last_esr,
          (unsigned long long)s.exc_last_elr, (unsigned long long)s.exc_last_far,
          (unsigned long long)wfiCount, m.uart.log.size());
  (void)lastReport;
  if (!uartLogPath.empty()) {
    std::ofstream f(uartLogPath, std::ios::binary);
    f.write(m.uart.log.data(), (std::streamsize)m.uart.log.size());
  }
  m.close_devices();
  if (steps >= maxSteps && !m.power_off) return 124;
  return m.exit_code;
}
