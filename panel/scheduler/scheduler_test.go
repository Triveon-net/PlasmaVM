package scheduler

import (
	"errors"
	"net/http"
	"testing"

	"github.com/gpuvm/gpuvm/panel/model"
)

func testNodes() []model.Node {
	return []model.Node{
		{
			ID: "node-1", Name: "gpu-node-01", Status: model.NodeStatusOnline, MemTotalMB: 16384,
			GPUs: []model.GPU{
				{ID: "node-1-gpu0", NodeID: "node-1", Index: 0, Name: "RTX 2060", Cores: 1920, VramTotalMB: 6144, Status: model.GPUStatusReady},
				{ID: "node-1-gpu1", NodeID: "node-1", Index: 1, Name: "RTX 3060", Cores: 3584, VramTotalMB: 12288, Status: model.GPUStatusReady},
			},
		},
		{
			ID: "node-2", Name: "gpu-node-02", Status: model.NodeStatusOffline, MemTotalMB: 16384,
			GPUs: []model.GPU{
				{ID: "node-2-gpu0", NodeID: "node-2", Index: 0, Name: "RTX 4090", Cores: 16384, VramTotalMB: 24576, Status: model.GPUStatusReady},
			},
		},
	}
}

func errCode(t *testing.T, err error) string {
	t.Helper()
	if err == nil {
		t.Fatal("expected an error, got nil")
	}
	var se *Error
	if !errors.As(err, &se) {
		t.Fatalf("expected *scheduler.Error, got %T: %v", err, err)
	}
	return se.Code
}

func TestValidatePlacement(t *testing.T) {
	nodes := testNodes()
	tests := []struct {
		name     string
		req      PlacementRequest
		vms      []model.VM
		wantCode string
		wantHTTP int
	}{
		{
			name: "valid single GPU placement",
			req:  PlacementRequest{NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 4, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: true},
		},
		{
			name:     "vm vcpus may not exceed gpu cores",
			req:      PlacementRequest{NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 1921, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: true},
			wantCode: CodeGPUCoresExceeded, wantHTTP: http.StatusUnprocessableEntity,
		},
		{
			name: "exactly gpu cores is allowed",
			req:  PlacementRequest{NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 1920, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: true},
		},
		{
			name:     "gpu on another node is rejected",
			req:      PlacementRequest{NodeID: "node-1", GPUID: "node-2-gpu0", VCPUs: 4, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: true},
			wantCode: CodeGPUMismatch, wantHTTP: http.StatusConflict,
		},
		{
			name:     "gpu is required (no cross-gpu vm)",
			req:      PlacementRequest{NodeID: "node-1", GPUID: "", VCPUs: 4, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: true},
			wantCode: CodeGPURequired, wantHTTP: http.StatusUnprocessableEntity,
		},
		{
			name:     "offline node rejected for placement",
			req:      PlacementRequest{NodeID: "node-2", GPUID: "node-2-gpu0", VCPUs: 4, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: true},
			wantCode: CodeNodeOffline, wantHTTP: http.StatusConflict,
		},
		{
			name: "offline node accepted when not required",
			req:  PlacementRequest{NodeID: "node-2", GPUID: "node-2-gpu0", VCPUs: 4, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: false},
		},
		{
			name:     "unknown node",
			req:      PlacementRequest{NodeID: "nope", GPUID: "nope-gpu0", VCPUs: 4, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: true},
			wantCode: CodeNodeNotFound, wantHTTP: http.StatusNotFound,
		},
		{
			name:     "unknown gpu",
			req:      PlacementRequest{NodeID: "node-1", GPUID: "missing-gpu", VCPUs: 4, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: true},
			wantCode: CodeGPUNotFound, wantHTTP: http.StatusNotFound,
		},
		{
			name:     "gpu core overcommit across vms",
			req:      PlacementRequest{NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 4, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: true},
			vms:      []model.VM{{ID: "vm-1", NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 1918, VramMB: 1024}},
			wantCode: CodeInsufficientCores, wantHTTP: http.StatusConflict,
		},
		{
			name: "excluded vm frees capacity",
			req:  PlacementRequest{NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 1920, MemoryMB: 1024, VramMB: 512, ExcludeVMID: "vm-1", RequireNodeOnline: true},
			vms:  []model.VM{{ID: "vm-1", NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 1920, VramMB: 1024}},
		},
		{
			name:     "gpu vram overcommit",
			req:      PlacementRequest{NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 4, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: true},
			vms:      []model.VM{{ID: "vm-1", NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 4, VramMB: 6000}},
			wantCode: CodeInsufficientVram, wantHTTP: http.StatusConflict,
		},
		{
			name:     "node memory overcommit",
			req:      PlacementRequest{NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 4, MemoryMB: 1024, VramMB: 512, RequireNodeOnline: true},
			vms:      []model.VM{{ID: "vm-1", NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 4, VramMB: 512, MemoryMB: 16000}},
			wantCode: CodeInsufficientMemory, wantHTTP: http.StatusConflict,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := ValidatePlacement(tt.req, nodes, tt.vms)
			if tt.wantCode == "" {
				if err != nil {
					t.Fatalf("expected nil, got %v", err)
				}
				return
			}
			if code := errCode(t, err); code != tt.wantCode {
				t.Fatalf("code = %q, want %q", code, tt.wantCode)
			}
			var se *Error
			errors.As(err, &se)
			if tt.wantHTTP != 0 && se.Status != tt.wantHTTP {
				t.Fatalf("status = %d, want %d", se.Status, tt.wantHTTP)
			}
		})
	}
}

func TestValidateAction(t *testing.T) {
	tests := []struct {
		name     string
		status   string
		action   string
		wantCode string
	}{
		{"start stopped", model.VMStatusStopped, "start", ""},
		{"start error", model.VMStatusError, "start", ""},
		{"start running", model.VMStatusRunning, "start", CodeInvalidState},
		{"stop running", model.VMStatusRunning, "stop", ""},
		{"stop paused", model.VMStatusPaused, "stop", ""},
		{"stop stopped", model.VMStatusStopped, "stop", CodeInvalidState},
		{"reboot running", model.VMStatusRunning, "reboot", ""},
		{"reboot stopped", model.VMStatusStopped, "reboot", CodeInvalidState},
		{"kill running", model.VMStatusRunning, "kill", ""},
		{"kill stopped", model.VMStatusStopped, "kill", CodeInvalidState},
		{"unknown action", model.VMStatusStopped, "explode", CodeUnknownAction},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := ValidateAction(model.VM{Name: "vm", Status: tt.status}, tt.action)
			if tt.wantCode == "" {
				if err != nil {
					t.Fatalf("expected nil, got %v", err)
				}
				return
			}
			if code := errCode(t, err); code != tt.wantCode {
				t.Fatalf("code = %q, want %q", code, tt.wantCode)
			}
		})
	}
}

func TestValidateUpdate(t *testing.T) {
	nodes := testNodes()
	vm := model.VM{ID: "vm-1", Name: "vm", NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 4, MemoryMB: 1024, VramMB: 512, Status: model.VMStatusRunning}
	same := PlacementRequest{NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 4, MemoryMB: 1024, VramMB: 512}

	if err := ValidateUpdate(vm, same, nodes, []model.VM{vm}); err != nil {
		t.Fatalf("unchanged placement on running VM should pass: %v", err)
	}

	changed := same
	changed.VCPUs = 8
	if code := errCode(t, ValidateUpdate(vm, changed, nodes, []model.VM{vm})); code != CodeVMRunning {
		t.Fatalf("changing running VM placement: code = %q, want %q", code, CodeVMRunning)
	}

	stopped := vm
	stopped.Status = model.VMStatusStopped
	changed.VCPUs = 8
	if err := ValidateUpdate(stopped, changed, nodes, []model.VM{stopped}); err != nil {
		t.Fatalf("changing stopped VM placement should pass: %v", err)
	}
	changed.VCPUs = 2000
	if code := errCode(t, ValidateUpdate(stopped, changed, nodes, []model.VM{stopped})); code != CodeGPUCoresExceeded {
		t.Fatalf("code = %q, want %q", code, CodeGPUCoresExceeded)
	}
}
