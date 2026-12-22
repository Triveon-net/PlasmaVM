// GPUVM Phase 1: run AArch64 guest code in a CUDA kernel.
//
// One CUDA thread executes one vCPU using the shared A64 interpreter core.
// Guest RAM remains canonical in pinned host RAM:
//   --cache=vram       GPU executes against a VRAM mirror, flushed back on traps
//   --cache=zero-copy  GPU accesses the mapped host RAM directly over PCIe
//
// The runner emulates the same write/exit syscalls as the CPU reference so the
// exact same assembly test programs run on QEMU, CPU reference and GPU.
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "a64_isa.hpp"

#define CUDA_CHECK(call)                                                                  \
  do {                                                                                    \
    cudaError_t err__ = (call);                                                           \
    if (err__ != cudaSuccess) {                                                           \
      fprintf(stderr, "gpuvm-gpu: CUDA error %s at %s:%d\n", cudaGetErrorString(err__),  \
              __FILE__, __LINE__);                                                        \
      exit(1);                                                                            \
    }                                                                                     \
  } while (0)

__global__ void __launch_bounds__(32, 1)
vcpu_run_kernel(gpuvm::A64State* states, int num_vcpus, uint64_t max_steps,
                uint64_t* steps_done) {
  // Keep the CPU state in shared memory (latency/bandwidth vs per-thread local
  // memory), same layout as the system-mode kernel.
  __shared__ gpuvm::A64State sh;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_vcpus) return;

  sh = states[idx];
  for (unsigned i = 0; i < gpuvm::A64State::ICACHE_LINES; ++i)
    sh.icache_tags[i] = gpuvm::A64State::ICACHE_INVALID_TAG;
  uint64_t steps = 0;
  while (steps < max_steps) {
    bool cont = gpuvm::a64_step(sh);
    ++steps;
    if (!cont) {
      if (sh.sys_mode && sh.trap == gpuvm::TRAP_NONE) continue; // exception delivered
      break;
    }
  }
  states[idx] = sh;
  steps_done[idx] = steps;
}

static bool parseU64(const char* text, uint64_t& out) {
  if (!text || !*text) return false;
  errno = 0;
  char* end = nullptr;
  unsigned long long v = strtoull(text, &end, 0);
  if (errno != 0 || !end || *end != '\0') return false;
  out = (uint64_t)v;
  return true;
}

static bool readFile(const std::string& path, std::vector<uint8_t>& out) {
  std::ifstream file(path, std::ios::binary);
  if (!file) return false;
  file.seekg(0, std::ios::end);
  std::streamoff len = file.tellg();
  if (len < 0) return false;
  file.seekg(0, std::ios::beg);
  out.resize((size_t)len);
  if (len > 0) file.read(reinterpret_cast<char*>(out.data()), len);
  return file.good() || file.eof();
}

static void usage(const char* argv0) {
  fprintf(stderr,
          "usage: %s --raw <file> [--base 0x400000] [--size 16777216] "
          "[--max-steps N] [--cache vram|zero-copy]\n",
          argv0);
}

int main(int argc, char** argv) {
  std::string rawPath;
  std::string cacheMode = "vram";
  uint64_t base = 0x400000;
  uint64_t ramSize = 16ULL * 1024 * 1024;
  uint64_t maxSteps = 50ULL * 1000 * 1000;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--raw" && i + 1 < argc) {
      rawPath = argv[++i];
    } else if (arg == "--base" && i + 1 < argc) {
      if (!parseU64(argv[++i], base)) { usage(argv[0]); return 2; }
    } else if (arg == "--size" && i + 1 < argc) {
      if (!parseU64(argv[++i], ramSize)) { usage(argv[0]); return 2; }
    } else if (arg == "--max-steps" && i + 1 < argc) {
      if (!parseU64(argv[++i], maxSteps)) { usage(argv[0]); return 2; }
    } else if (arg == "--cache" && i + 1 < argc) {
      cacheMode = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      return 0;
    } else {
      fprintf(stderr, "gpuvm-gpu: unknown argument %s\n", arg.c_str());
      usage(argv[0]);
      return 2;
    }
  }
  if (rawPath.empty()) { usage(argv[0]); return 2; }
  if (cacheMode != "vram" && cacheMode != "zero-copy") {
    fprintf(stderr, "gpuvm-gpu: --cache must be vram or zero-copy\n");
    return 2;
  }

  std::vector<uint8_t> image;
  if (!readFile(rawPath, image)) {
    fprintf(stderr, "gpuvm-gpu: cannot read %s\n", rawPath.c_str());
    return 2;
  }
  if (image.size() > ramSize) {
    fprintf(stderr, "gpuvm-gpu: image larger than guest RAM\n");
    return 2;
  }

  // Canonical guest RAM lives in pinned, device-mapped host memory.
  uint8_t* hostRam = nullptr;
  CUDA_CHECK(cudaHostAlloc((void**)&hostRam, (size_t)ramSize, cudaHostAllocMapped));
  memset(hostRam, 0, (size_t)ramSize);
  if (!image.empty()) memcpy(hostRam, image.data(), image.size());

  uint8_t* deviceRamPtr = nullptr;
  uint8_t* vramMirror = nullptr;
  bool useVram = (cacheMode == "vram");

  if (useVram) {
    CUDA_CHECK(cudaMalloc((void**)&vramMirror, (size_t)ramSize));
    CUDA_CHECK(cudaMemcpy(vramMirror, hostRam, (size_t)ramSize, cudaMemcpyHostToDevice));
    deviceRamPtr = vramMirror;
  } else {
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&deviceRamPtr, hostRam, 0));
  }

  gpuvm::A64State hostState;
  gpuvm::a64_init(hostState);
  hostState.ram = hostRam; // host-visible canonical RAM
  hostState.ram_base = base;
  hostState.ram_size = ramSize;
  hostState.pc = base;
  hostState.sp = (base + ramSize - 0x1000ULL) & ~0xFULL;

  gpuvm::A64State* deviceState = nullptr;
  uint64_t* deviceSteps = nullptr;
  CUDA_CHECK(cudaMalloc((void**)&deviceState, sizeof(gpuvm::A64State)));
  CUDA_CHECK(cudaMalloc((void**)&deviceSteps, sizeof(uint64_t)));

  auto flushVramToHost = [&]() {
    if (useVram) {
      CUDA_CHECK(cudaMemcpy(hostRam, vramMirror, (size_t)ramSize, cudaMemcpyDeviceToHost));
    }
  };

  uint64_t totalSteps = 0;
  int exitCode = 0;
  bool finished = false;
  double kernelMs = 0.0;
  auto wallStart = std::chrono::steady_clock::now();

  while (!finished && totalSteps < maxSteps) {
    uint64_t budget = maxSteps - totalSteps;
    gpuvm::A64State devCopy = hostState;
    devCopy.ram = deviceRamPtr;
    CUDA_CHECK(cudaMemcpy(deviceState, &devCopy, sizeof(gpuvm::A64State), cudaMemcpyHostToDevice));

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));
    CUDA_CHECK(cudaEventRecord(evStart));
    vcpu_run_kernel<<<1, 1>>>(deviceState, 1, budget, deviceSteps);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(evStop));
    CUDA_CHECK(cudaEventSynchronize(evStop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));
    kernelMs += ms;
    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));

    uint64_t ran = 0;
    CUDA_CHECK(cudaMemcpy(&ran, deviceSteps, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hostState, deviceState, sizeof(gpuvm::A64State), cudaMemcpyDeviceToHost));
    hostState.ram = hostRam;
    totalSteps += ran;

    if (hostState.trap == gpuvm::TRAP_NONE) {
      if (ran == 0) break;
      continue;
    }

    if (hostState.trap == gpuvm::TRAP_SVC) {
      uint64_t pc = hostState.pc;
      uint64_t nr = hostState.x[8];
      if (nr == 64) { // write(fd, buf, len)
        flushVramToHost();
        uint64_t fd = hostState.x[0];
        uint64_t buf = hostState.x[1];
        uint64_t len = hostState.x[2];
        if (fd == 1 || fd == 2) {
          std::vector<uint8_t> chunk;
          chunk.resize((size_t)len);
          bool ok = true;
          for (uint64_t i = 0; i < len; ++i) {
            uint64_t byte = 0;
            if (!gpuvm::mem_read(hostState, buf + i, 1, byte)) { ok = false; break; }
            chunk[(size_t)i] = (uint8_t)byte;
          }
          if (!ok) {
            fprintf(stderr, "gpuvm-gpu: write buffer out of range (0x%llx, %llu)\n",
                    (unsigned long long)buf, (unsigned long long)len);
            exitCode = 3;
            finished = true;
            break;
          }
          if (!chunk.empty()) {
            FILE* out = (fd == 1) ? stdout : stderr;
            fwrite(chunk.data(), 1, chunk.size(), out);
            fflush(out);
          }
          hostState.x[0] = len;
        } else {
          hostState.x[0] = (uint64_t)-9;
        }
        hostState.trap = gpuvm::TRAP_NONE;
        hostState.pc = pc + 4;
        continue;
      }
      if (nr == 93 || nr == 94) {
        exitCode = (int)(hostState.x[0] & 0xFF);
        finished = true;
        break;
      }
      fprintf(stderr, "gpuvm-gpu: unsupported syscall %llu at pc=0x%llx\n",
              (unsigned long long)nr, (unsigned long long)pc);
      exitCode = 99;
      finished = true;
      break;
    }

    if (hostState.trap == gpuvm::TRAP_HLT || hostState.trap == gpuvm::TRAP_BRK) {
      exitCode = 0;
      finished = true;
      break;
    }

    fprintf(stderr, "gpuvm-gpu: trap=%u at pc=0x%llx fault=0x%llx\n",
            hostState.trap, (unsigned long long)hostState.pc,
            (unsigned long long)hostState.fault_addr);
    exitCode = 3;
    finished = true;
    break;
  }

  flushVramToHost();
  auto wallEnd = std::chrono::steady_clock::now();
  double wallMs = std::chrono::duration<double, std::milli>(wallEnd - wallStart).count();
  double mips = kernelMs > 0 ? ((double)totalSteps / (kernelMs / 1000.0)) / 1e6 : 0.0;

  fprintf(stderr,
          "gpuvm-gpu: mode=%s steps=%llu kernel_ms=%.3f wall_ms=%.3f kernel_mips=%.2f "
          "trap=%u pc=0x%llx\n",
          cacheMode.c_str(), (unsigned long long)totalSteps, kernelMs, wallMs, mips,
          hostState.trap, (unsigned long long)hostState.pc);

  cudaFree(deviceSteps);
  cudaFree(deviceState);
  if (vramMirror) cudaFree(vramMirror);
  cudaFreeHost(hostRam);

  if (!finished && totalSteps >= maxSteps) {
    fprintf(stderr, "gpuvm-gpu: step limit reached\n");
    return 124;
  }
  return exitCode;
}
