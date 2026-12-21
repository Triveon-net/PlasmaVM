CXX ?= g++
NVCC ?= nvcc

.PHONY: all cpu-ref gpu-runner test panel-test clean

all: cpu-ref gpu-runner

cpu-ref: ref/a64ref

gpu-runner: gpu/gpuvm-gpu

ref/a64ref: ref/cpu_main.cpp shared/a64_isa.hpp
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Ishared ref/cpu_main.cpp -o $@

gpu/gpuvm-gpu: gpu/vcpu_runner.cu shared/a64_isa.hpp
	$(NVCC) -O2 -std=c++17 -arch=sm_75 -Ishared gpu/vcpu_runner.cu -o $@

test: cpu-ref
	./scripts/run_isa_tests.sh

panel-test:
	cd panel && go test ./...

clean:
	rm -f ref/a64ref gpu/gpuvm-gpu
