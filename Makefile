CXX ?= g++
NVCC ?= nvcc

# Optional libslirp (user-mode networking) from .tools/root (see scripts/fetch_tools.sh)
SLIRP_DIR ?= .tools/root
SLIRP_A := $(SLIRP_DIR)/usr/lib/x86_64-linux-gnu/libslirp.a
SLIRP_INC := $(SLIRP_DIR)/usr/include
GLIB_SO := $(firstword $(wildcard /lib/x86_64-linux-gnu/libglib-2.0.so.0 \
                                 /usr/lib/x86_64-linux-gnu/libglib-2.0.so.0 \
                                 $(SLIRP_DIR)/usr/lib/x86_64-linux-gnu/libglib-2.0.so.0))
ifneq ($(wildcard $(SLIRP_A)),)
  HV_DEFS = -DGPUVM_HAVE_SLIRP -I$(SLIRP_INC)
  HV_LIBS = -L$(dir $(SLIRP_A)) -l:libslirp.a -L$(dir $(GLIB_SO)) -l:$(notdir $(GLIB_SO))
else
  HV_DEFS =
  HV_LIBS =
endif

CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
NVCC_ARCH ?= sm_75

.PHONY: all cpu-ref gpu-runner hv gpu-sys test panel-test clean

all: cpu-ref gpu-runner hv gpu-sys

cpu-ref: ref/a64ref

gpu-runner: gpu/gpuvm-gpu

hv: hv/hv

gpu-sys: gpu/gpuvm-sys

ref/a64ref: ref/cpu_main.cpp shared/a64_isa.hpp
	$(CXX) $(CXXFLAGS) -Ishared ref/cpu_main.cpp -o $@

gpu/gpuvm-gpu: gpu/vcpu_runner.cu shared/a64_isa.hpp
	$(NVCC) -O2 -std=c++17 -arch=$(NVCC_ARCH) -Ishared gpu/vcpu_runner.cu -o $@

hv/hv: hv/hv_main.cpp hv/hv_platform.cpp hv/hv_platform.hpp hv/machine.hpp hv/dtb.hpp hv/net_slirp.hpp $(wildcard shared/*.hpp)
	$(CXX) $(CXXFLAGS) $(HV_DEFS) -Ishared -Ihv hv/hv_main.cpp hv/hv_platform.cpp $(HV_LIBS) -o $@

gpu/gpuvm-sys: gpu/gpuvm_sys.cu hv/hv_platform.cpp hv/hv_platform.hpp hv/machine.hpp hv/dtb.hpp hv/net_slirp.hpp $(wildcard shared/*.hpp)
	$(CXX) $(CXXFLAGS) $(HV_DEFS) -Ishared -Ihv -c hv/hv_platform.cpp -o hv/hv_platform.o
	$(NVCC) -O2 -std=c++17 -arch=$(NVCC_ARCH) $(HV_DEFS) -Ishared -Ihv gpu/gpuvm_sys.cu hv/hv_platform.o $(HV_LIBS) -o $@

test: cpu-ref hv
	./scripts/run_isa_tests.sh

panel-test:
	cd panel && go test ./...

clean:
	rm -f ref/a64ref gpu/gpuvm-gpu gpu/gpuvm-sys hv/hv hv/hv_platform.o
