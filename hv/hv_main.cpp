// GPUVM system-mode runner (CPU reference implementation of the VM platform).
// Boots a real Linux Image + optional initrd/root disk with the virtual board
// from hv/machine.hpp: GICv2, arch timer, PL011, PSCI, virtio, slirp network.
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "hv_platform.hpp"
#include "gpu_fast.hpp"
#include <poll.h>

using namespace gpuvm;

int main(int argc, char** argv) {
  HvVm vm;
  HvOptions& opt = vm.opt;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](std::string& dst) -> bool {
      if (i + 1 >= argc) return false;
      dst = argv[++i];
      return true;
    };
    if (a == "--kernel") {
      if (!next(opt.kernelPath)) { fprintf(stderr, "missing --kernel value\n"); return 2; }
    } else if (a == "--initrd") {
      if (!next(opt.initrdPath)) { fprintf(stderr, "missing --initrd value\n"); return 2; }
    } else if (a == "--disk") {
      if (!next(opt.diskPath)) { fprintf(stderr, "missing --disk value\n"); return 2; }
    } else if (a == "--bootargs") {
      if (!next(opt.bootargs)) { fprintf(stderr, "missing --bootargs value\n"); return 2; }
      opt.bootargsSet = true;
    } else if (a == "--dtb-out") {
      if (!next(opt.dtbOut)) { fprintf(stderr, "missing --dtb-out value\n"); return 2; }
    } else if (a == "--uart-log") {
      if (!next(opt.uartLogPath)) { fprintf(stderr, "missing --uart-log value\n"); return 2; }
    } else if (a == "--ram-mb") {
      std::string v;
      if (!next(v) || !hv_parse_u64(v.c_str(), opt.ramSize)) {
        fprintf(stderr, "bad --ram-mb\n"); return 2;
      }
      opt.ramSize *= 1024 * 1024;
    } else if (a == "--vcpus") {
      std::string v;
      uint64_t vc = 0;
      if (!next(v) || !hv_parse_u64(v.c_str(), vc) || vc < 1 || vc > 4096) {
        fprintf(stderr, "bad --vcpus (1..4096)\n"); return 2;
      }
      opt.vcpus = (int)vc;
    } else if (a == "--max-steps") {
      std::string v;
      if (!next(v) || !hv_parse_u64(v.c_str(), opt.maxSteps)) {
        fprintf(stderr, "bad --max-steps\n"); return 2;
      }
    } else if (a == "--trace") {
      opt.trace = true;
    } else if (a == "--no-uart") {
      opt.quietUart = true;
    } else if (a == "--rng") {
      opt.wantRng = true;
    } else if (a == "--net") {
      opt.wantNet = true;
    } else if (a == "--hostfwd") {
      std::string v;
      if (!next(v)) { fprintf(stderr, "missing --hostfwd value\n"); return 2; }
      opt.hostfwds.push_back(v);
    } else if (a == "--help" || a == "-h") {
      fprintf(stderr,
              "usage: %s --kernel <Image> [--initrd <file>] [--disk <img>] [--ram-mb N]\n"
              "          [--bootargs \"...\"] [--dtb-out file] [--rng] [--net]\n"
              "          [--hostfwd tcp|udp:hostport:guestip:guestport] [--max-steps N]\n",
              argv[0]);
      return 0;
    } else {
      fprintf(stderr, "hv: unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (opt.kernelPath.empty()) {
    fprintf(stderr, "hv: --kernel required\n");
    return 2;
  }
  if (opt.ramSize < 64ULL * 1024 * 1024) {
    fprintf(stderr, "hv: --ram-mb too small\n");
    return 2;
  }
  if (opt.maxSteps == 0) opt.maxSteps = ~0ULL; // 0 = unlimited

  int rc = vm.init();
  if (rc != 0) return rc;

  Machine& m = vm.m;
  uint64_t t0 = vm.t0;
  uint64_t steps = 0;
  uint64_t lastUndefCount = 0;
  uint64_t lastExcCount = 0;
  uint64_t lastTelemetryNs = t0;
  uint64_t lastTelemetrySteps = 0;
  bool stop = false;
  bool trace = opt.trace;
  bool stdinOpen = true;

  int curCpu = 0;
  uint64_t kSlice = 512; // guest instructions per vCPU before switching
  if (const char* e = getenv("HV_SLICE")) {
    uint64_t v = 0;
    if (hv_parse_u64(e, v) && v > 0) kSlice = v;
  }
  bool useFast = getenv("HV_FAST") && getenv("HV_FAST")[0] == '1';
  if (getenv("HV_LOCAL_VGIC") && getenv("HV_LOCAL_VGIC")[0] == '1') {
    for (int i = 0; i < opt.vcpus; ++i) vm.vcpu(i).local_vgic = 1u;
  }
  while (!stop && !m.power_off && !m.reset_requested && steps < opt.maxSteps) {
    int cpu = -1;
    for (int k = 0; k < opt.vcpus; ++k) {
      int c = (curCpu + k) % opt.vcpus;
      if (vm.vcpu(c).running) { cpu = c; break; }
    }
    if (cpu < 0) { usleep(200); curCpu = 0; continue; }
    curCpu = (cpu + 1) % opt.vcpus;
    A64State& s = vm.vcpu(cpu);

    if (s.wfi_wait) {
      vm.tick_events(cpu, steps);
      if (s.irq_line) {
        s.wfi_wait = 0;
        s.pc += 4;
      } else {
        usleep(100);
        continue;
      }
    }

    if ((steps & 0x3FFu) == 0) {
      vm.tick_events(cpu, steps);
      if (cpu == 0 && stdinOpen) {
        struct pollfd pfd;
        pfd.fd = 0;
        pfd.events = POLLIN;
        pfd.revents = 0;
        while (::poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
          uint8_t buf[64];
          ssize_t n = ::read(0, buf, sizeof buf);
          if (n <= 0) { stdinOpen = false; break; }
          for (ssize_t i = 0; i < n; ++i) vm.m.uart_inject(buf[i]);
          if (n < (ssize_t)sizeof buf) break;
        }
        if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) stdinOpen = false;
      }
      uint64_t now = hv_now_ns();
      if (now - lastTelemetryNs >= 1000000000ULL) {
        double dt = (double)(now - lastTelemetryNs) / 1e9;
        double mips = dt > 0 ? ((double)(steps - lastTelemetrySteps) / dt) / 1e6 : 0.0;
        fprintf(stderr,
                "hv: telemetry steps=%llu mips=%.2f pc=0x%llx el=%u exc=%llu undef=%llu uart=%zu "
                "disk_read=%llu disk_write=%llu gpu_busy=0.0\n",
                (unsigned long long)steps, mips, (unsigned long long)s.pc, s.el,
                (unsigned long long)s.exc_count, (unsigned long long)s.undef_count,
                m.uart.log.size(), (unsigned long long)m.disk_read_bytes,
                (unsigned long long)m.disk_write_bytes);
        lastTelemetryNs = now;
        lastTelemetrySteps = steps;
      }
    }

    gpuvm::FastState<true> fS{};
    bool fastLoaded = false;
    for (uint64_t sl = 0; sl < kSlice && steps < opt.maxSteps; ++sl) {
      uint64_t excBefore = s.exc_count;
      if (trace && steps < 200) {
        if (useFast && s.sys_mode && fastLoaded) gpuvm::fast_sync_to<true>(s, fS);
        fprintf(stderr, "[hv %llu cpu=%d] pc=0x%llx el=%u sp=0x%llx trap=%u\n",
                (unsigned long long)steps, cpu, (unsigned long long)s.pc, s.el,
                (unsigned long long)read_sp(s), s.trap);
        if (useFast && s.sys_mode) { gpuvm::fast_load<true>(s, fS); fastLoaded = true; }
      }
      bool cont;
      if (useFast && s.sys_mode) {
        if (!fastLoaded) { gpuvm::fast_load<true>(s, fS); fastLoaded = true; }
        cont = gpuvm::fast_step<true>(s, fS);
      } else {
        cont = a64_step(s);
      }
      ++steps;
      if (s.undef_count != lastUndefCount) {
        lastUndefCount = s.undef_count;
        if (lastUndefCount <= 30) {
          fprintf(stderr, "hv: UNDEF #%llu inst=0x%08x pc=0x%llx el=%u cpu=%d\n",
                  (unsigned long long)s.undef_count, s.undef_inst,
                  (unsigned long long)s.undef_pc, s.el, cpu);
        }
      }
      if (s.exc_count != lastExcCount) {
        lastExcCount = s.exc_count;
        if (lastExcCount <= 30 && s.undef_count == 0) {
          fprintf(stderr, "hv: EXC #%llu esr=0x%08x elr=0x%llx far=0x%llx cpu=%d\n",
                  (unsigned long long)s.exc_count, s.exc_last_esr,
                  (unsigned long long)s.exc_last_elr, (unsigned long long)s.exc_last_far, cpu);
        }
      }
      if ((steps % 10000000ULL) == 0) {
        fprintf(stderr, "hv: progress steps=%llu pc=0x%llx el=%u exc=%llu undef=%llu uart=%zu cpu=%d\n",
                (unsigned long long)steps, (unsigned long long)s.pc, s.el,
                (unsigned long long)s.exc_count, (unsigned long long)s.undef_count,
                m.uart.log.size(), cpu);
      }
      if (trace && s.exc_count != excBefore) {
        fprintf(stderr,
                "[hv] EXC #%llu esr=0x%08x elr=0x%llx far=0x%llx vec=0x%llx -> pc=0x%llx\n",
                (unsigned long long)s.exc_count, s.exc_last_esr,
                (unsigned long long)s.exc_last_elr, (unsigned long long)s.exc_last_far,
                (unsigned long long)s.exc_last_vec, (unsigned long long)s.pc);
      }
      if (cont) continue;
      if (useFast && s.sys_mode && fastLoaded) {
        gpuvm::fast_sync_to<true>(s, fS);
        fastLoaded = false;
      }
      vm.sync_vgic(cpu);
      if (s.trap == TRAP_NONE) continue; // exception delivered internally
      if (!vm.handle_trap(cpu)) { stop = true; }
      break;
    }
    if (useFast && s.sys_mode && fastLoaded) gpuvm::fast_sync_to<true>(s, fS);
    vm.sync_vgic(cpu);
  }

  uint64_t elapsed = hv_now_ns() - t0;
  double mips = elapsed > 0 ? ((double)steps / ((double)elapsed / 1e9)) / 1e6 : 0.0;
#if defined(GPUVM_HIST)
  {
    uint64_t tot = 0;
    for (int i = 0; i < 43; ++i) tot += g_a64_hist[i];
    fprintf(stderr, "HIST total=%llu\n", (unsigned long long)tot);
    for (int i = 1; i < 43; ++i) {
      if (!g_a64_hist[i]) continue;
      fprintf(stderr, "HIST %-14s %12llu %6.2f%%\n", g_a64_hist_names[i],
              (unsigned long long)g_a64_hist[i], 100.0 * (double)g_a64_hist[i] / (double)tot);
    }
  }
#endif
  vm.finish_stats("hv", steps, (double)elapsed / 1e6, (double)elapsed / 1e6, mips);
  vm.cleanup();
  if (m.reset_requested) {
    fprintf(stderr, "hv: reboot requested (PSCI SYSTEM_RESET), restarting VM\n");
    fflush(stderr);
    execv("/proc/self/exe", argv);
    return 0;
  }
  if (steps >= opt.maxSteps && !m.power_off) return 124;
  return m.exit_code;
}
