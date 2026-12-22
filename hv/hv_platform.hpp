// Shared host-side platform for the system-mode runner (CPU reference and GPU
// runner). Owns guest RAM, the virtual board (GIC/timer/UART/virtio/slirp) and
// the trap/MMIO/timer service loop around the AArch64 vCPU state.
#pragma once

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

namespace gpuvm {

inline bool hv_read_file(const std::string& path, std::vector<uint8_t>& out) {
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

inline bool hv_parse_u64(const char* s, uint64_t& out) {
  if (!s || !*s) return false;
  errno = 0;
  char* end = nullptr;
  unsigned long long v = strtoull(s, &end, 0);
  if (errno || !end || *end) return false;
  out = (uint64_t)v;
  return true;
}

inline uint64_t hv_now_ns() {
  using namespace std::chrono;
  return (uint64_t)duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

inline std::vector<uint8_t> build_dtb(Machine& m, uint64_t ram_size, uint64_t dtb_addr,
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
  	// reg is 64-bit: high/low address word + high/low size word. Truncating the
  	// size to 32 bits breaks RAM sizes like 4096 MiB (0x100000000 -> 0).
  	f.prop_u32s("reg", {0u, (uint32_t)GPUVM_RAM_BASE,
  	                    (uint32_t)(ram_size >> 32), (uint32_t)ram_size});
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

inline void handle_psci(A64State& s, Machine& m) {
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

struct HvOptions {
  std::string kernelPath, initrdPath, diskPath, bootargs;
  std::string dtbOut, uartLogPath;
  uint64_t ramSize = 512ULL * 1024 * 1024;
  uint64_t maxSteps = 500000000ULL;
  bool trace = false, quietUart = false, wantRng = false, wantNet = false;
  std::vector<std::string> hostfwds;
  bool bootargsSet = false;
};

// Forward declaration; defined in net_slirp.hpp when built with libslirp.
class SlirpBackend;

// The virtual machine platform (devices + guest RAM + vCPU state) that both
// the CPU reference runner and the GPU system runner drive.
struct HvVm {
  HvOptions opt;
  std::vector<uint8_t> kernel, initrd, ram;
  // Optional externally owned (e.g. CUDA pinned/mapped) guest RAM buffer.
  uint8_t* externalRam = nullptr;
  uint8_t* ramPtr = nullptr;
  Machine m;
  A64State s;
  SlirpBackend* slirp = nullptr;
  uint64_t t0 = 0;
  uint64_t wfiCount = 0;
  bool verbose_trap_log = true;

  int init();
  void tick_events(uint64_t step_phase);
  bool handle_trap();
  void finish_stats(const char* label, uint64_t steps, double vcpu_ms, double wall_ms,
                    double mips);
  void cleanup();
};

}  // namespace gpuvm
