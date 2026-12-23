// GPUVM system-mode runner: executes the Linux/Ubuntu guest vCPUs as CUDA
// threads while guest RAM stays canonical in pinned host RAM (zero-copy mapped
// over PCIe). One vCPU = one CUDA thread. Host-side devices (GIC/timer/UART/
// virtio/slirp) are serviced on the CPU between GPU slices/traps, reusing
// hv/hv_platform.hpp.
#include <cuda_runtime.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <string>
#include <vector>

#include "a64_isa.hpp"
#include "gpu_fast.hpp"
#include "hv_platform.hpp"

#define CUDA_CHECK(call)                                                                  \
  do {                                                                                    \
    cudaError_t err__ = (call);                                                           \
    if (err__ != cudaSuccess) {                                                           \
      fprintf(stderr, "gpuvm-sys: CUDA error %s at %s:%d\n", cudaGetErrorString(err__),   \
              __FILE__, __LINE__);                                                        \
      exit(1);                                                                            \
    }                                                                                     \
  } while (0)

// One block per vCPU; thread 0 of the block runs the GPU-native fast path
// (hot scalar state in registers, GPRs in shared A64State). Inactive lanes idle.
__global__ void __launch_bounds__(32, 1) vcpu_sys_kernel(gpuvm::A64State* states,
                                                         int nvcpus, uint64_t slice,
                                                         uint64_t* steps_done,
                                                         uint64_t* trace_pc,
                                                         volatile unsigned* trap_flag,
                                                         unsigned trap_seq,
                                                         int nofast) {
  __shared__ gpuvm::A64State sh;
  int idx = blockIdx.x;
  if (idx >= nvcpus || threadIdx.x != 0) return;
  sh = states[idx];
  uint64_t steps = 0;
  if (!sh.running) {
    steps_done[idx] = 0;
    return;
  }
  for (unsigned i = 0; i < gpuvm::A64State::ICACHE_LINES; ++i)
    sh.icache_tags[i] = gpuvm::A64State::ICACHE_INVALID_TAG;
  (void)trace_pc;
  if (sh.trap != gpuvm::TRAP_NONE) {
    states[idx] = sh;
    steps_done[idx] = 1;
    return;
  }
  if (!sh.sys_mode || nofast) {
    while (steps < slice) {
      bool cont = gpuvm::gpu_a64_step_slow(sh);
      ++steps;
      if (!cont && !(sh.sys_mode && sh.trap == gpuvm::TRAP_NONE)) break;
    }
    states[idx] = sh;
    steps_done[idx] = steps;
    return;
  }
  gpuvm::FastState<true> f{};
  gpuvm::fast_load<true>(sh, f);
#if defined(GPUVM_PROFILE)
  uint64_t prof_acc = 0;
#endif
  while (steps < slice) {
    // Stop early when another vCPU trapped: the host has to service its
    // MMIO/IPI/timer trap now, not after this whole slice.
    if ((steps & 31u) == 0u && *trap_flag == trap_seq) break;
#if defined(GPUVM_PROFILE)
    uint64_t _t0 = clock64();
#endif
    bool cont = gpuvm::fast_step<true>(sh, f);
#if defined(GPUVM_PROFILE)
    prof_acc += clock64() - _t0;
#endif
    ++steps;
    if (!cont) {
      if (sh.trap != gpuvm::TRAP_NONE) *trap_flag = trap_seq;
      break;
    }
  }
#if defined(GPUVM_PROFILE)
  sh.prof_total_cycles += prof_acc;
#endif
  gpuvm::fast_sync_to<true>(sh, f);
  states[idx] = sh;
  steps_done[idx] = steps;
}

static void usage(const char* p) {
  fprintf(stderr,
          "usage: %s --kernel <Image> [--initrd <file>] [--disk <img>] [--ram-mb N]\n"
          "          [--vcpus N] [--bootargs \"...\"] [--dtb-out file] [--uart-log file]\n"
          "          [--rng] [--net] [--hostfwd tcp|udp:hp:gip:gport] [--max-steps N]\n"
          "          [--gpu-slice N] [--no-uart] [--trace]\n",
          p);
}

int main(int argc, char** argv) {
  gpuvm::HvVm vm;
  gpuvm::HvOptions& opt = vm.opt;
  uint64_t gpuSlice = 32768;
  // VRAM cache is opt-in. Zero-copy is the safe default: profiling showed the
  // VRAM mirror does not improve MIPS (single-warp latency, not RAM/PCIe, is the
  // bottleneck) and the per-slice dirty sync adds host-side overhead for large
  // guests. Enable with GPUVM_VRAM_CACHE=1.
  const char* vramEnv = getenv("GPUVM_VRAM_CACHE");
  bool useVramCache = (vramEnv && vramEnv[0] == '1');
  const char* nofastEnv = getenv("GPUVM_NOFAST");
  const int nofast = (nofastEnv && nofastEnv[0] == '1') ? 1 : 0;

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
      if (!next(v) || !gpuvm::hv_parse_u64(v.c_str(), opt.ramSize)) {
        fprintf(stderr, "bad --ram-mb\n"); return 2;
      }
      opt.ramSize *= 1024 * 1024;
    } else if (a == "--vcpus") {
      std::string v;
      uint64_t vc = 0;
      if (!next(v) || !gpuvm::hv_parse_u64(v.c_str(), vc) || vc < 1 || vc > 4096) {
        fprintf(stderr, "bad --vcpus (1..4096)\n"); return 2;
      }
      opt.vcpus = (int)vc;
    } else if (a == "--max-steps") {
      std::string v;
      if (!next(v) || !gpuvm::hv_parse_u64(v.c_str(), opt.maxSteps)) {
        fprintf(stderr, "bad --max-steps\n"); return 2;
      }
    } else if (a == "--gpu-slice") {
      std::string v;
      if (!next(v) || !gpuvm::hv_parse_u64(v.c_str(), gpuSlice) || gpuSlice == 0) {
        fprintf(stderr, "bad --gpu-slice\n"); return 2;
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
      usage(argv[0]);
      return 0;
    } else {
      fprintf(stderr, "gpuvm-sys: unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (opt.kernelPath.empty()) {
    fprintf(stderr, "gpuvm-sys: --kernel required\n");
    return 2;
  }
  if (opt.ramSize < 64ULL * 1024 * 1024) {
    fprintf(stderr, "gpuvm-sys: --ram-mb too small\n");
    return 2;
  }
  if (opt.maxSteps == 0) opt.maxSteps = ~0ULL; // 0 = unlimited

  // Blocking sync avoids busy-spinning the host CPU while a GPU slice runs.
  CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));

  // Canonical guest RAM: pinned, device-mapped host RAM (zero-copy / UVA).
  uint8_t* hostRam = nullptr;
  CUDA_CHECK(cudaHostAlloc((void**)&hostRam, (size_t)opt.ramSize, cudaHostAllocMapped));
  uint8_t* devRam = nullptr;
  CUDA_CHECK(cudaHostGetDevicePointer((void**)&devRam, hostRam, 0));

  vm.externalRam = hostRam;
  int rc = vm.init();
  if (rc != 0) {
    cudaFreeHost(hostRam);
    return rc;
  }
  const int nvcpus = opt.vcpus;
  // GPU runner: emulate the hot GICv3 CPU-interface registers inside the vCPU
  // and sync pending/ack/eoi state with the host GIC at slice boundaries.
  for (int i = 0; i < nvcpus; ++i) vm.vcpu(i).local_vgic = 1u;

  // VRAM page cache for guest RAM (opt-in). Guest RAM stays canonical in host
  // RAM; only dirty pages are refreshed/written back at each slice boundary.
  uint64_t nRamPages = (uint64_t)opt.ramSize >> 12;
  uint8_t* vramMirror = nullptr;
  uint8_t* devDirty = nullptr;
  std::vector<uint8_t> hostDirty((size_t)nRamPages, 0);
  std::vector<uint8_t> devDirtyHost((size_t)nRamPages, 0);
  if (useVramCache) {
    CUDA_CHECK(cudaMalloc((void**)&vramMirror, (size_t)opt.ramSize));
    CUDA_CHECK(cudaMemcpy(vramMirror, hostRam, (size_t)opt.ramSize, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc((void**)&devDirty, (size_t)nRamPages));
    CUDA_CHECK(cudaMemset(devDirty, 0, (size_t)nRamPages));
    vm.m.host_dirty_map = hostDirty.data();
  }

  gpuvm::A64State* deviceStates = nullptr;
  uint64_t* deviceSteps = nullptr;
  uint64_t* deviceTrace = nullptr;
  volatile unsigned* deviceTrapFlag = nullptr;
  CUDA_CHECK(cudaMalloc((void**)&deviceStates, (size_t)nvcpus * sizeof(gpuvm::A64State)));
  CUDA_CHECK(cudaMalloc((void**)&deviceSteps, (size_t)nvcpus * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc((void**)&deviceTrapFlag, sizeof(unsigned)));
  CUDA_CHECK(cudaMemset((void*)deviceTrapFlag, 0, sizeof(unsigned)));
  unsigned trapSeq = 0;
  if (getenv("GPUVM_TRACE")) {
    CUDA_CHECK(cudaMalloc((void**)&deviceTrace, 1024 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(deviceTrace, 0, 1024 * sizeof(uint64_t)));
  }
  std::vector<gpuvm::A64State> hostStates((size_t)nvcpus);
  std::vector<uint64_t> hostSteps((size_t)nvcpus, 0);
  std::vector<uint64_t> hostTrace(1024, 0);

  uint64_t totalSteps = 0;
  bool stop = false;
  bool stdinOpen = true;
  double kernelMs = 0.0;
  auto wallStart = std::chrono::steady_clock::now();
  auto lastTelemetry = wallStart;
  uint64_t lastTelemetrySteps = 0;
  double lastTelemetryKernelMs = 0.0;
  cudaEvent_t evStart, evStop;
  CUDA_CHECK(cudaEventCreate(&evStart));
  CUDA_CHECK(cudaEventCreate(&evStop));
  for (int i = 0; i < nvcpus; ++i) vm.tick_events(i, 0);

  while (!stop && !vm.m.power_off && !vm.m.reset_requested && totalSteps < opt.maxSteps) {
    // Host -> guest serial input (PL011 RX).
    if (stdinOpen) {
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

    uint64_t budget = opt.maxSteps - totalSteps;
    if (budget > gpuSlice) budget = gpuSlice;

    // Refresh VRAM cache with host-dirtied pages.
    if (useVramCache) {
      uint64_t i = 0;
      while (i < nRamPages) {
        if (!hostDirty[(size_t)i]) { ++i; continue; }
        uint64_t start = i;
        while (i < nRamPages && hostDirty[(size_t)i]) ++i;
        size_t bytes = (size_t)((i - start) << 12);
        CUDA_CHECK(cudaMemcpy(vramMirror + (start << 12), hostRam + (start << 12),
                              bytes, cudaMemcpyHostToDevice));
        memset(&hostDirty[(size_t)start], 0, (size_t)(i - start));
      }
    }

    // Compact: only transfer/launch running vCPUs. During early boot most of a
    // large vCPU set is off (PSCI CPU_ON hasn't run yet), so copying their full
    // ~15 KB state every slice would dominate host CPU and kill throughput.
    // Waking parked (WFI) vCPUs: if an IRQ is now pending, let WFI retire so
    // the interrupt is delivered on the next step with ELR = WFI + 4.
    for (int i = 0; i < nvcpus; ++i) {
      gpuvm::A64State& st = vm.vcpu(i);
      if (st.running && st.wfi_wait && st.irq_line) {
        st.wfi_wait = 0;
        st.pc += 4;
      }
    }
    std::vector<int> runIdx;
    runIdx.reserve((size_t)nvcpus);
    for (int i = 0; i < nvcpus; ++i) {
      gpuvm::A64State& st = vm.vcpu(i);
      if (!st.running) continue;
      if (st.wfi_wait && !st.irq_line && st.trap == gpuvm::TRAP_NONE) continue;
      runIdx.push_back(i);
    }
    const int runCount = (int)runIdx.size();

    uint64_t ran = 0;
    if (runCount > 0) {
      for (int k = 0; k < runCount; ++k) {
        int i = runIdx[(size_t)k];
        hostStates[(size_t)k] = vm.vcpu(i);
        hostStates[(size_t)k].ram = useVramCache ? vramMirror : devRam;
        hostStates[(size_t)k].dirty_map = useVramCache ? devDirty : nullptr;
        hostStates[(size_t)k].smp_active = (runCount > 1) ? 1u : 0u;
      }
      CUDA_CHECK(cudaMemcpy(deviceStates, hostStates.data(),
                            (size_t)runCount * sizeof(gpuvm::A64State), cudaMemcpyHostToDevice));

      ++trapSeq;
      if (trapSeq == 0) { // wrapped; reset flag and start over
        CUDA_CHECK(cudaMemset((void*)deviceTrapFlag, 0, sizeof(unsigned)));
        trapSeq = 1;
      }
      CUDA_CHECK(cudaEventRecord(evStart));
      vcpu_sys_kernel<<<runCount, 32>>>(deviceStates, runCount, budget, deviceSteps, deviceTrace,
                                        deviceTrapFlag, trapSeq, nofast);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaEventRecord(evStop));
      CUDA_CHECK(cudaStreamSynchronize(0));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));
      kernelMs += ms;

      CUDA_CHECK(cudaMemcpy(hostSteps.data(), deviceSteps,
                            (size_t)runCount * sizeof(uint64_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hostStates.data(), deviceStates,
                            (size_t)runCount * sizeof(gpuvm::A64State), cudaMemcpyDeviceToHost));
      if (deviceTrace) {
        CUDA_CHECK(cudaMemcpy(hostTrace.data(), deviceTrace,
                              1024 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
      }

      for (int k = 0; k < runCount; ++k) {
        int i = runIdx[(size_t)k];
        ran += hostSteps[(size_t)k];
        vm.vcpu(i) = hostStates[(size_t)k];
        vm.vcpu(i).ram = hostRam;
        vm.vcpu(i).dirty_map = nullptr;
        vm.sync_vgic(i);
      }
    }

    // Write back guest-dirtied pages from VRAM to canonical host RAM.
    if (useVramCache) {
      CUDA_CHECK(cudaMemcpy(devDirtyHost.data(), devDirty, (size_t)nRamPages,
                            cudaMemcpyDeviceToHost));
      uint64_t i = 0;
      while (i < nRamPages) {
        if (!devDirtyHost[(size_t)i]) { ++i; continue; }
        uint64_t start = i;
        while (i < nRamPages && devDirtyHost[(size_t)i]) ++i;
        size_t bytes = (size_t)((i - start) << 12);
        CUDA_CHECK(cudaMemcpy(hostRam + (start << 12), vramMirror + (start << 12),
                              bytes, cudaMemcpyDeviceToHost));
      }
      CUDA_CHECK(cudaMemset(devDirty, 0, (size_t)nRamPages));
    }

    totalSteps += ran;
    if (ran == 0) {
      // All vCPUs are off or nothing ran; avoid a hot spin.
      usleep(500);
    }

    auto nowWall = std::chrono::steady_clock::now();
    if (nowWall - lastTelemetry >= std::chrono::seconds(1)) {
      double dt = std::chrono::duration<double>(nowWall - lastTelemetry).count();
      double mips = dt > 0 ? ((double)(totalSteps - lastTelemetrySteps) / dt) / 1e6 : 0.0;
      double gpuBusy = dt > 0 ? ((kernelMs - lastTelemetryKernelMs) / (dt * 1000.0)) * 100.0 : 0.0;
      if (gpuBusy < 0.0) gpuBusy = 0.0;
      if (gpuBusy > 100.0) gpuBusy = 100.0;
      fprintf(stderr,
              "gpuvm-sys: telemetry steps=%llu mips=%.2f pc=0x%llx el=%u exc=%llu undef=%llu uart=%zu "
              "disk_read=%llu disk_write=%llu gpu_busy=%.1f cpus=%d "
              "last_esr=0x%08x last_elr=0x%llx last_far=0x%llx "
              "undef_inst=0x%08x undef_pc=0x%llx sysreg_unknown=%llu\n",
              (unsigned long long)totalSteps, mips, (unsigned long long)vm.s.pc, vm.s.el,
              (unsigned long long)vm.s.exc_count, (unsigned long long)vm.s.undef_count,
              vm.m.uart.log.size(), (unsigned long long)vm.m.disk_read_bytes,
              (unsigned long long)vm.m.disk_write_bytes, gpuBusy, nvcpus,
              vm.s.exc_last_esr, (unsigned long long)vm.s.exc_last_elr,
              (unsigned long long)vm.s.exc_last_far, vm.s.undef_inst,
              (unsigned long long)vm.s.undef_pc,
              (unsigned long long)vm.s.sysreg_unknown_count);
      if (getenv("GPUVM_CPUDBG")) {
        fprintf(stderr, "gpuvm-sys: vcpus:");
        for (int i = 0; i < nvcpus; ++i) {
          const gpuvm::A64State& st = vm.vcpu(i);
          fprintf(stderr, " [%d r=%u w=%u irq=%u t=%u pc=0x%llx evq=%u/%u]",
                  i, st.running, st.wfi_wait, st.irq_line, st.trap,
                  (unsigned long long)st.pc, st.vgic_evq_head, st.vgic_evq_tail);
        }
        fprintf(stderr, "\n");
      }
      if (getenv("GPUVM_IRQDBG")) {
        const gpuvm::Gic& g = vm.m.gic;
        int hp = g.highest_pending(0);
        fprintf(stderr,
                "gpuvm-sys: irqdbg hpend=%d ctl=%u pmr=%u gctl=%u spi_p48=%u spi_l48=%u "
                "pend48=%u act48=%u en48=%u grp48=%u prio48=%u rt48=%u dist=%u\n",
                hp, g.cpus[0].ctl, g.cpus[0].pmr, g.ctl,
                (g.spi_pending[48 >> 5] >> (48 & 31)) & 1u,
                (g.spi_level[48 >> 5] >> (48 & 31)) & 1u,
                (g.cpus[0].pending[1] >> (30 - 16)) & 1u,
                (g.cpus[0].active[48 >> 5] >> (48 & 31)) & 1u,
                (g.enabled[48 >> 5] >> (48 & 31)) & 1u,
                (g.group[48 >> 5] >> (48 & 31)) & 1u,
                g.priority[48], g.route.empty() ? 0u : g.route[48], g.dist_ctlr);
      }
      lastTelemetry = nowWall;
      lastTelemetrySteps = totalSteps;
      lastTelemetryKernelMs = kernelMs;
    }

    // Service traps and timers for every running vCPU.
    for (int i = 0; i < nvcpus; ++i) {
      if (!vm.vcpu(i).running) continue;
      if (vm.vcpu(i).trap != gpuvm::TRAP_NONE) {
        if (!vm.handle_trap(i)) { stop = true; break; }
      } else {
        vm.tick_events(i, totalSteps);
      }
    }
  }

  CUDA_CHECK(cudaEventDestroy(evStart));
  CUDA_CHECK(cudaEventDestroy(evStop));
  auto wallEnd = std::chrono::steady_clock::now();
  double wallMs = std::chrono::duration<double, std::milli>(wallEnd - wallStart).count();
  double mips = kernelMs > 0 ? ((double)totalSteps / (kernelMs / 1000.0)) / 1e6 : 0.0;
  fprintf(stderr,
          "gpuvm-sys: backend=cuda-zero-copy steps=%llu kernel_ms=%.3f wall_ms=%.3f "
          "kernel_mips=%.2f slice=%llu cpus=%d\n",
          (unsigned long long)totalSteps, kernelMs, wallMs, mips,
          (unsigned long long)gpuSlice, nvcpus);
#if defined(GPUVM_PROFILE)
  if (totalSteps > 0) {
    double per = (double)vm.s.prof_total_cycles / (double)totalSteps;
    fprintf(stderr,
            "gpuvm-sys: profile cycles/step=%.0f fetch=%.1f%% mem=%.1f%% translate=%.1f%% compute=%.1f%%\n",
            per,
            100.0 * (double)vm.s.prof_fetch_cycles / (double)vm.s.prof_total_cycles,
            100.0 * (double)vm.s.prof_mem_cycles / (double)vm.s.prof_total_cycles,
            100.0 * (double)vm.s.prof_translate_cycles / (double)vm.s.prof_total_cycles,
            100.0 * (double)(vm.s.prof_total_cycles - vm.s.prof_fetch_cycles - vm.s.prof_mem_cycles) /
                (double)vm.s.prof_total_cycles);
    fprintf(stderr, "gpuvm-sys: fastdbg");
    for (int di = 0; di < 72; ++di)
      fprintf(stderr, " %d=%.4f", di, (double)vm.s.fast_dbg[di] / (double)totalSteps);
    fprintf(stderr, "\n");
  }
#endif
  vm.finish_stats("gpuvm-sys", totalSteps, kernelMs, wallMs, mips);
  vm.cleanup();

  cudaFree(deviceSteps);
  cudaFree(deviceStates);
  if (vramMirror) cudaFree(vramMirror);
  if (devDirty) cudaFree(devDirty);
  cudaFreeHost(hostRam);
  if (vm.m.reset_requested) {
    fprintf(stderr, "gpuvm-sys: reboot requested (PSCI SYSTEM_RESET), restarting VM\n");
    fflush(stderr);
    execv("/proc/self/exe", argv);
    return 0;
  }
  if (totalSteps >= opt.maxSteps && !vm.m.power_off) return 124;
  return vm.m.exit_code;
}
