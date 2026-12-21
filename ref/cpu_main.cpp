// CPU reference interpreter for GPUVM (Phase 0).
// Loads a raw AArch64 image at --base, executes it, emulates Linux write/exit
// syscalls (so the same test programs run under QEMU user-mode as oracle),
// and prints execution statistics to stderr.
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "a64_isa.hpp"

static bool parseU64(const char* text, uint64_t& out) {
  if (!text || !*text) return false;
  errno = 0;
  char* end = nullptr;
  unsigned long long value = strtoull(text, &end, 0);
  if (errno != 0 || !end || *end != '\0') return false;
  out = (uint64_t)value;
  return true;
}

static void usage(const char* argv0) {
  fprintf(stderr,
          "usage: %s --raw <file> [--base 0x400000] [--size 16777216] [--max-steps N] [--trace]\n",
          argv0);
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

int main(int argc, char** argv) {
  std::string rawPath;
  uint64_t base = 0x400000;
  uint64_t ramSize = 16ULL * 1024 * 1024;
  uint64_t maxSteps = 50ULL * 1000 * 1000;
  bool trace = false;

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
    } else if (arg == "--trace") {
      trace = true;
    } else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      return 0;
    } else {
      fprintf(stderr, "a64ref: unknown argument %s\n", arg.c_str());
      usage(argv[0]);
      return 2;
    }
  }
  if (rawPath.empty()) { usage(argv[0]); return 2; }

  std::vector<uint8_t> image;
  if (!readFile(rawPath, image)) {
    fprintf(stderr, "a64ref: cannot read %s\n", rawPath.c_str());
    return 2;
  }
  if (image.size() > ramSize) {
    fprintf(stderr, "a64ref: image (%zu bytes) larger than RAM (%llu bytes)\n",
            image.size(), (unsigned long long)ramSize);
    return 2;
  }

  std::vector<uint8_t> mem((size_t)ramSize, 0);
  if (!image.empty()) memcpy(mem.data(), image.data(), image.size());

  gpuvm::A64State s;
  gpuvm::a64_init(s);
  s.ram = mem.data();
  s.ram_base = base;
  s.ram_size = ramSize;
  s.pc = base;
  s.sp = (base + ramSize - 0x1000ULL) & ~0xFULL;

  auto t0 = std::chrono::steady_clock::now();
  uint64_t steps = 0;
  int exitCode = 0;
  bool finished = false;

  while (steps < maxSteps) {
    uint64_t pc = s.pc;
    uint64_t inst = 0;
    gpuvm::mem_read(s, pc, 4, inst);
    bool cont = gpuvm::a64_step(s);
    ++steps;
    if (trace && steps <= 500) {
      fprintf(stderr, "[%llu] pc=0x%llx inst=0x%08x -> pc=0x%llx trap=%u\n",
              (unsigned long long)steps, (unsigned long long)pc,
              (unsigned)(inst & 0xFFFFFFFFu), (unsigned long long)s.pc, s.trap);
    }
    if (cont) continue;

    if (s.trap == gpuvm::TRAP_SVC) {
      uint64_t nr = s.x[8];
      if (nr == 64) { // write(fd, buf, len)
        uint64_t fd = s.x[0];
        uint64_t buf = s.x[1];
        uint64_t len = s.x[2];
        if (fd == 1 || fd == 2) {
          std::vector<uint8_t> chunk((size_t)len);
          bool ok = true;
          for (uint64_t i = 0; i < len; ++i) {
            uint64_t byte = 0;
            if (!gpuvm::mem_read(s, buf + i, 1, byte)) { ok = false; break; }
            chunk[(size_t)i] = (uint8_t)byte;
          }
          if (!ok) {
            fprintf(stderr, "a64ref: write buffer out of range (0x%llx, %llu)\n",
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
          s.x[0] = len;
        } else {
          s.x[0] = (uint64_t)-9; // EBADF
        }
        s.trap = gpuvm::TRAP_NONE;
        s.pc = pc + 4;
        continue;
      }
      if (nr == 93 || nr == 94) { // exit / exit_group
        exitCode = (int)(s.x[0] & 0xFF);
        finished = true;
        break;
      }
      fprintf(stderr, "a64ref: unsupported syscall %llu at pc=0x%llx\n",
              (unsigned long long)nr, (unsigned long long)pc);
      exitCode = 99;
      finished = true;
      break;
    }

    if (s.trap == gpuvm::TRAP_HLT || s.trap == gpuvm::TRAP_BRK) {
      exitCode = 0;
      finished = true;
      break;
    }

    fprintf(stderr, "a64ref: trap=%u at pc=0x%llx fault=0x%llx inst=0x%08x\n",
            s.trap, (unsigned long long)pc, (unsigned long long)s.fault_addr,
            (unsigned)(inst & 0xFFFFFFFFu));
    exitCode = 3;
    finished = true;
    break;
  }

  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  double mips = ms > 0 ? ((double)steps / (ms / 1000.0)) / 1e6 : 0.0;
  fprintf(stderr, "a64ref: steps=%llu time=%.3f ms mips=%.2f trap=%u pc=0x%llx\n",
          (unsigned long long)steps, ms, mips, s.trap, (unsigned long long)s.pc);

  if (!finished && steps >= maxSteps) {
    fprintf(stderr, "a64ref: step limit reached\n");
    return 124;
  }
  return exitCode;
}
