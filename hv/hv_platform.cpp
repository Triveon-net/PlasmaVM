// Implementation of the shared host-side VM platform (see hv_platform.hpp).
#include "hv_platform.hpp"
#include <csignal>
#include <ctime>
#ifdef GPUVM_HAVE_SLIRP
#include "net_slirp.hpp"
#endif

namespace gpuvm {

int HvVm::init() {
  // libslirp writes to host sockets with send(); a closed peer must not kill
  // the hypervisor via SIGPIPE.
  signal(SIGPIPE, SIG_IGN);
  if (!hv_read_file(opt.kernelPath, kernel)) {
    fprintf(stderr, "hv: cannot read kernel %s\n", opt.kernelPath.c_str());
    return 2;
  }
  if (kernel.size() < 64 || memcmp(kernel.data() + 56, "ARM\x64", 4) != 0) {
    fprintf(stderr, "hv: kernel is not a raw AArch64 Image (missing ARM\\x64 magic)\n");
    return 2;
  }
  uint64_t textOffset = gpuvm_rd64(kernel.data() + 8);
  // Modern arm64 kernels have text_offset == 0 and must be placed at a 2 MiB
  // aligned address; loading at 0x80000 makes the kernel's KASLR/virtual slide
  // misaligned (and corrupts symbol/address expectations).
  if (textOffset < 0x200000) textOffset = 0x200000;
  if (textOffset > opt.ramSize || kernel.size() > opt.ramSize - textOffset) {
    fprintf(stderr, "hv: kernel does not fit in RAM\n");
    return 2;
  }
  if (!opt.initrdPath.empty() && !hv_read_file(opt.initrdPath, initrd)) {
    fprintf(stderr, "hv: cannot read initrd %s\n", opt.initrdPath.c_str());
    return 2;
  }
  if (externalRam) {
    ramPtr = externalRam;
    memset(ramPtr, 0, (size_t)opt.ramSize);
  } else {
    ram.assign((size_t)opt.ramSize, 0);
    ramPtr = ram.data();
  }
  uint64_t kernelEntry = GPUVM_RAM_BASE + textOffset;
  memcpy(ramPtr + textOffset, kernel.data(), kernel.size());

  uint64_t dtbAddr = GPUVM_RAM_BASE;
  uint64_t initrdAddr = 0, initrdEnd = 0;
  if (!initrd.empty()) {
    if (initrd.size() + 0x100000 > opt.ramSize) {
      fprintf(stderr, "hv: initrd too large\n");
      return 2;
    }
    initrdEnd = (GPUVM_RAM_BASE + opt.ramSize) & ~0xFFFULL;
    initrdAddr = (initrdEnd - initrd.size()) & ~0xFFFULL;
    memcpy(ramPtr + (initrdAddr - GPUVM_RAM_BASE), initrd.data(), initrd.size());
  }

  m.ram = ramPtr;
  m.ram_base = GPUVM_RAM_BASE;
  m.ram_size = opt.ramSize;
  m.uart.output = !opt.quietUart;

  if (opt.vcpus < 1) opt.vcpus = 1;
  // GICv3 supports many more CPUs; the kernel image must be built with a
  // matching CONFIG_NR_CPUS. Allow up to 4096 vCPUs (MPIDR affinity scheme).
  int maxVcpus = 4096;
  if (const char* e = getenv("GPUVM_MAX_VCPUS")) {
    int v = atoi(e);
    if (v > 0) maxVcpus = v;
  }
  if (maxVcpus > 4096) maxVcpus = 4096;
  if (opt.vcpus > maxVcpus) {
    fprintf(stderr, "hv: clamping vCPUs %d -> %d (GPUVM_MAX_VCPUS)\n", opt.vcpus, maxVcpus);
    opt.vcpus = maxVcpus;
  }
  m.cpu_count = opt.vcpus;
  m.gic.v3 = true;
  m.gic.set_cpu_count((unsigned)opt.vcpus);
  extra.resize((size_t)(opt.vcpus > 1 ? opt.vcpus - 1 : 0));

  if (!opt.diskPath.empty()) {
    if (!m.add_virtio_blk(opt.diskPath, false)) {
      fprintf(stderr, "hv: cannot open disk %s: %s\n", opt.diskPath.c_str(), strerror(errno));
      return 2;
    }
  }
  if (opt.wantRng) m.add_virtio_rng();
#ifdef GPUVM_HAVE_SLIRP
  if (opt.wantNet) {
    slirp = new SlirpBackend(&m, "gpuvm");
    if (!slirp->ok()) {
      fprintf(stderr, "hv: libslirp initialization failed\n");
      return 2;
    }
    m.add_virtio_net(slirp->mac());
    for (const auto& hf : opt.hostfwds) {
      // tcp|udp:hostport:guestip:guestport
      std::string proto, hp, ga, gp;
      size_t p1 = hf.find(':');
      size_t p2 = p1 == std::string::npos ? std::string::npos : hf.find(':', p1 + 1);
      size_t p3 = p2 == std::string::npos ? std::string::npos : hf.find(':', p2 + 1);
      if (p1 == std::string::npos || p2 == std::string::npos || p3 == std::string::npos) {
        fprintf(stderr, "hv: bad --hostfwd %s\n", hf.c_str());
        return 2;
      }
      proto = hf.substr(0, p1);
      hp = hf.substr(p1 + 1, p2 - p1 - 1);
      ga = hf.substr(p2 + 1, p3 - p2 - 1);
      gp = hf.substr(p3 + 1);
      bool ok = slirp->add_hostfwd(proto == "udp", "0.0.0.0", atoi(hp.c_str()),
                                   ga.c_str(), atoi(gp.c_str()));
      if (!ok) fprintf(stderr, "hv: hostfwd failed %s\n", hf.c_str());
    }
  }
#else
  if (opt.wantNet) {
    fprintf(stderr, "hv: --net requires building with -DGPUVM_HAVE_SLIRP and libslirp\n");
    return 2;
  }
#endif

  if (!opt.bootargsSet) {
    opt.bootargs = "console=ttyAMA0,115200 earlycon=pl011,0x09000000 loglevel=7 panic=-1";
    if (!opt.diskPath.empty()) opt.bootargs += " root=/dev/vda rw rootwait";
  }
  if (opt.bootargs.find("gpuvm.wallclock=") == std::string::npos) {
    char wc[64];
    snprintf(wc, sizeof wc, " gpuvm.wallclock=%lld", (long long)time(nullptr));
    opt.bootargs += wc;
  }

  std::vector<uint8_t> dtb = build_dtb(m, opt.ramSize, dtbAddr, initrdAddr, initrdEnd,
                                         opt.bootargs, opt.vcpus);
  // DTB sits at RAM_BASE below the 2 MiB-aligned kernel image.
  if (dtb.size() > 0x1F0000) {
    fprintf(stderr, "hv: DTB too large (%zu)\n", dtb.size());
    return 2;
  }
  memcpy(ramPtr + (dtbAddr - GPUVM_RAM_BASE), dtb.data(), dtb.size());
  if (!opt.dtbOut.empty()) {
    std::ofstream f(opt.dtbOut, std::ios::binary);
    f.write(reinterpret_cast<const char*>(dtb.data()), (std::streamsize)dtb.size());
  }

  if (initrd.empty()) {
    fprintf(stderr,
            "hv: kernel=0x%llx (%zu bytes) initrd=none dtb=0x%llx ram=%lluMB bootargs=\"%s\"\n",
            (unsigned long long)kernelEntry, kernel.size(), (unsigned long long)dtbAddr,
            (unsigned long long)(opt.ramSize >> 20), opt.bootargs.c_str());
  } else {
    fprintf(stderr,
            "hv: kernel=0x%llx (%zu bytes) initrd=0x%llx..0x%llx dtb=0x%llx ram=%lluMB "
            "bootargs=\"%s\"\n",
            (unsigned long long)kernelEntry, kernel.size(), (unsigned long long)initrdAddr,
            (unsigned long long)initrdEnd, (unsigned long long)dtbAddr,
            (unsigned long long)(opt.ramSize >> 20), opt.bootargs.c_str());
  }
  for (uint32_t i = 0; i < m.vdev_count; ++i) {
    fprintf(stderr, "hv: virtio slot %u device=%u irq=%u%s%s\n", i, m.vdev[i].device_id,
            m.vdev[i].irq, m.vdev[i].disk_fd >= 0 ? " disk=" : "",
            m.vdev[i].disk_fd >= 0 ? m.vdev[i].disk_path.c_str() : "");
  }

  for (int i = 0; i < opt.vcpus; ++i) {
    A64State& st = vcpu(i);
    a64_init(st);
    st.sys_mode = 1;
    st.el = 1;
    st.sp_sel = 1;
    st.daif = 0xFu;
    st.ram = ramPtr;
    st.ram_base = GPUVM_RAM_BASE;
    st.ram_size = opt.ramSize;
    st.cpu_id = (uint32_t)i;
    // Per-vCPU stacks live just below the initrd (or top of RAM), so they
    // never overlap the initrd image.
    uint64_t stackTop = (initrdAddr != 0) ? initrdAddr : (GPUVM_RAM_BASE + opt.ramSize);
    st.sp_el1 = (stackTop - 0x10000ULL * (uint64_t)(i + 1)) & ~0xFULL;
    st.cntfrq_el0 = GPUVM_CNTFRQ;
  }
  s.pc = kernelEntry;
  s.x[0] = dtbAddr;
  s.running = 1;
  t0 = hv_now_ns();
  for (int i = 0; i < opt.vcpus; ++i) {
    m.update_timer(vcpu(i), i, 0);
    m.sync_irq(vcpu(i), i);
  }
  return 0;
}

// PSCI conduit (SMC/HVC). CPU_ON/CPU_OFF/AFFINITY_INFO manage secondary vCPUs;
// returns false on fatal internal error (not expected).
bool HvVm::psci(A64State& cs) {
  uint64_t fn = cs.x[0];
  uint32_t low = (uint32_t)(fn & 0xFFFFu);
  bool known = ((fn & 0xFFFF0000ULL) == 0x84000000ULL) ||
               ((fn & 0xFFFF0000ULL) == 0xC4000000ULL);
  uint64_t ret = (uint64_t)-1; // NOT_SUPPORTED
  if (known) {
    switch (low) {
      case 0: ret = 0x00010000ULL; break; // PSCI_VERSION 1.0
      case 1: ret = 0; break;            // CPU_SUSPEND (idle, treated as no-op)
      case 2: {                          // CPU_OFF (self)
        cs.running = 0;
        cs.wfi_wait = 0;
        cs.trap = TRAP_NONE;
        ret = 0;
        break;
      }
      case 3: {                          // CPU_ON
        uint64_t target = cs.x[1];
        unsigned tcpu = gpuvm_mpidr_to_cpu((uint32_t)(target & 0x00FFFFFFULL));
        if (tcpu == 0) {
          ret = (uint64_t)-4;            // ALREADY_ON
        } else if (tcpu >= (uint64_t)m.cpu_count) {
          ret = (uint64_t)-2;            // INVALID_PARAMS
        } else if (vcpu((int)tcpu).running) {
          ret = (uint64_t)-4;            // ALREADY_ON
        } else {
          A64State& st = vcpu((int)tcpu);
          st.pc = cs.x[2];
          st.x[0] = cs.x[3];
          st.trap = TRAP_NONE;
          st.wfi_wait = 0;
          st.running = 1;
          ret = 0;
        }
        if (getenv("GPUVM_PSCIDBG"))
          fprintf(stderr, "hv: psci CPU_ON target=0x%llx tcpu=%u ret=%lld\n",
                  (unsigned long long)target, tcpu, (long long)ret);
        break;
      }
      case 4: { // AFFINITY_INFO: 0 = ON, 1 = OFF
        uint64_t target = cs.x[1];
        unsigned tcpu = gpuvm_mpidr_to_cpu((uint32_t)(target & 0x00FFFFFFULL));
        if (tcpu >= (uint64_t)m.cpu_count) ret = (uint64_t)-2;
        else ret = vcpu((int)tcpu).running ? 0ULL : 1ULL;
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
        uint64_t q = cs.x[1];
        uint32_t qf = (uint32_t)(q & 0xFFFFu);
        bool ok = (qf == 8 || qf == 9 || qf == 10);
        ret = ok ? 0ULL : (uint64_t)-1;
        break;
      }
      default: ret = (uint64_t)-1; break;
    }
  }
  cs.x[0] = ret;
  if (!m.power_off && !m.reset_requested) cs.pc += 4;
  return true;
}

// Periodic host-side servicing: timers, slirp sockets, GIC -> vCPU IRQ line.

void HvVm::sync_vgic(int cpu) {
  A64State& s = vcpu(cpu);
  if (!s.local_vgic) return;
  Gic& g = m.gic;
  if (cpu < 0 || (unsigned)cpu >= g.cpus.size()) return;
  GicCpu& c = g.cpus[cpu];
  c.pmr = s.vgic_pmr & 0xFFu;
  c.bpr = s.vgic_bpr1 & 7u;
  c.abpr = s.vgic_bpr0 & 7u;
  c.icc_ctlr = (s.vgic_ctlr & 0xFFFFu) | (4u << 8) | (1u << 11);
  c.sre = s.vgic_sre & 7u;
  c.igrpen0 = s.vgic_igrpen0 & 1u;
  c.igrpen1 = s.vgic_igrpen1 & 1u;
  c.ctl = (c.igrpen1 ? 3u : 0u) | (c.igrpen0 ? 1u : 0u);
  while (s.vgic_evq_head != s.vgic_evq_tail) {
    uint32_t ev = s.vgic_evq[s.vgic_evq_head & (A64State::VGIC_EVQ_SIZE - 1u)];
    s.vgic_evq_head++;
    uint32_t type = ev >> 24;
    uint32_t val = ev & 0xFFFFFFu;
    if (type == 1u) {
      g.ack_irq((unsigned)cpu, val);
    } else if (type == 2u) {
      // With EOImode=1, EOIR only drops priority; DIR deactivates.
      if ((c.icc_ctlr & 2u) == 0) g.eoi((unsigned)cpu, val);
    } else if (type == 3u) {
      g.deactivate((unsigned)cpu, val);
    }
  }
  s.vgic_evq_head = 0;
  s.vgic_evq_tail = 0;
}

void HvVm::tick_events(int cpu, uint64_t step_phase) {
  uint64_t ns = hv_now_ns() - t0;
  m.update_timer(vcpu(cpu), cpu, ns);
#ifdef GPUVM_HAVE_SLIRP
  if (slirp && cpu == 0) slirp->tick();
#else
  (void)step_phase;
#endif
  m.sync_irq(vcpu(cpu), cpu);
  if (vcpu(cpu).local_vgic) {
    int irq = m.gic.highest_pending((unsigned)cpu);
    vcpu(cpu).vgic_pending = (irq == 1023) ? 1023u : (uint32_t)irq;
  }
}

// Handles a trap reported by the vCPU step loop. Returns false when the VM
// should stop (shutdown request or fatal host trap).

bool HvVm::handle_trap(int cpu) {
  A64State& s = vcpu(cpu);
  if (s.trap == TRAP_NONE) return true;
  if (s.trap == TRAP_MMIO) {
    if (s.mmio_write) {
      if (!m.mmio_write(cpu, s.mmio_pa, s.mmio_size, s.mmio_val) && !m.quiet) {
        fprintf(stderr, "hv: unhandled MMIO write pa=0x%llx size=%u val=0x%llx pc=0x%llx\n",
                (unsigned long long)s.mmio_pa, s.mmio_size,
                (unsigned long long)s.mmio_val, (unsigned long long)s.insn_pc);
      }
    } else {
      uint64_t val = 0;
      if (!m.mmio_read(cpu, s.mmio_pa, s.mmio_size, val) && !m.quiet) {
        fprintf(stderr, "hv: unhandled MMIO read pa=0x%llx size=%u pc=0x%llx\n",
                (unsigned long long)s.mmio_pa, s.mmio_size,
                (unsigned long long)s.insn_pc);
      }
      s.mmio_rdata = val;
    }
    s.mmio_done = 1;
    s.trap = TRAP_NONE;
    tick_events(cpu, 0x1000u); // force a slirp tick too
    return true;
  }
  if (s.trap == TRAP_WFI) {
    if (wfiCount < 4 && verbose_trap_log) {
      uint64_t ns = hv_now_ns() - t0;
      fprintf(stderr,
              "hv: WFI cpu=%d pc=0x%llx el=%u daif=0x%x irq_line=%u gic_pend=%d ctl=%u "
              "cval=%llu ctl_p=%u cval_v=%llu now_ns=%llu exc=%llu undef=%llu uart=%zu\n",
              cpu, (unsigned long long)s.pc, s.el, s.daif, s.irq_line,
              m.gic.has_pending((unsigned)cpu) ? 1 : 0, s.cntp_ctl_el0,
              (unsigned long long)s.cntp_cval_el0, s.cntv_ctl_el0,
              (unsigned long long)s.cntv_cval_el0, (unsigned long long)ns,
              (unsigned long long)s.exc_count, (unsigned long long)s.undef_count,
              m.uart.log.size());
    }
    ++wfiCount;
    s.trap = TRAP_NONE;
    tick_events(cpu, 0x1000u);
    if (s.irq_line || m.gic.has_pending((unsigned)cpu)) {
      // An interrupt is pending: WFI completes and execution continues at
      // the next instruction (the IRQ itself is delivered at the next step
      // boundary, with ELR set to pc after the WFI).
      s.wfi_wait = 0;
      s.pc += 4;
    } else {
      // No event pending: park the vCPU at the WFI until the host raises an
      // interrupt. It is excluded from GPU launches meanwhile, so idle
      // secondary CPUs cost neither GPU time nor synthetic boot latency.
      s.wfi_wait = 1;
    }
    return true;
  }
  if (s.trap == TRAP_VGIC) {
    uint64_t out = 0;
    m.gic.icc_access((unsigned)cpu, s.vgic_reg, s.vgic_write != 0, s.vgic_val, out);
    s.vgic_rdata = out;
    s.vgic_done = 1;
    s.trap = TRAP_NONE;
    // IAR/EOI/DIR/SGI1R change pending/IRQ-line state immediately.
    tick_events(cpu, 0x1000u);
    return true;
  }
  if (s.trap == TRAP_HVC || s.trap == TRAP_SMC) {
    if (!psci(s)) { m.exit_code = 3; return false; }
    s.trap = TRAP_NONE;
    tick_events(cpu, 0x1000u);
    return true;
  }
  fprintf(stderr, "hv: host trap=%u pc=0x%llx fault=0x%llx imm=0x%x\n", s.trap,
          (unsigned long long)s.pc, (unsigned long long)s.fault_addr, s.trap_imm);
  m.exit_code = 3;
  return false;
}

// Writes UART log and prints the final stats line.
void HvVm::finish_stats(const char* label, uint64_t steps, double vcpu_ms, double wall_ms,
                    double mips) {
  if (!opt.uartLogPath.empty()) {
    std::ofstream f(opt.uartLogPath, std::ios::binary);
    f.write(m.uart.log.data(), (std::streamsize)m.uart.log.size());
  }
  fprintf(stderr,
          "\n%s: steps=%llu time_ms=%.2f mips=%.2f el=%u pc=0x%llx power_off=%d reset=%d "
          "undef=%llu last_undef=0x%08x@0x%llx sysreg_unknown=%llu last=0x%08x@0x%llx "
          "exc=%llu last_esr=0x%08x@elr=0x%llx far=0x%llx wfi=%llu uart_bytes=%zu "
          "uart_tx=%llu uart_host=%llu uart_out=%d\n",
          label, (unsigned long long)steps, vcpu_ms, mips, s.el,
          (unsigned long long)s.pc, m.power_off ? 1 : 0, m.reset_requested ? 1 : 0,
          (unsigned long long)s.undef_count, s.undef_inst,
          (unsigned long long)s.undef_pc, (unsigned long long)s.sysreg_unknown_count,
          s.sysreg_unknown_last, (unsigned long long)s.sysreg_unknown_pc,
          (unsigned long long)s.exc_count, s.exc_last_esr,
          (unsigned long long)s.exc_last_elr, (unsigned long long)s.exc_last_far,
          (unsigned long long)wfiCount, m.uart.log.size(),
          (unsigned long long)m.uart.tx_bytes, (unsigned long long)m.uart.tx_host_bytes,
          m.uart.output ? 1 : 0);
  (void)wall_ms;
}

void HvVm::cleanup() {
  m.close_devices();
#ifdef GPUVM_HAVE_SLIRP
  delete slirp;
  slirp = nullptr;
#endif
}

}  // namespace gpuvm
