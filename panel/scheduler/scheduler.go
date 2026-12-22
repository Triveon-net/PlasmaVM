// Package scheduler enforces the hard GPUVM placement invariants:
//
//  1. A VM is pinned to exactly one GPU and never spans multiple GPUs.
//  2. A VM can never use more vCPUs than the cores of its GPU.
//  3. The sum of allocated vCPUs/VRAM on a GPU never exceeds that GPU's capacity.
package scheduler

import (
	"fmt"
	"net/http"
	"strings"

	"github.com/gpuvm/gpuvm/panel/model"
)

const (
	CodeInvalidRequest     = "invalid_request"
	CodeNodeRequired       = "node_required"
	CodeNodeNotFound       = "node_not_found"
	CodeNodeOffline        = "node_offline"
	CodeGPURequired        = "gpu_required"
	CodeGPUNotFound        = "gpu_not_found"
	CodeGPUMismatch        = "gpu_node_mismatch"
	CodeGPUUnavailable     = "gpu_unavailable"
	CodeGPUCoresExceeded   = "gpu_cores_exceeded"
	CodeInsufficientCores  = "insufficient_gpu_cores"
	CodeInsufficientVram   = "insufficient_gpu_vram"
	CodeInsufficientMemory = "insufficient_node_memory"
	CodeVMRunning          = "vm_running"
	CodeInvalidState       = "invalid_state"
	CodeUnknownAction      = "unknown_action"
)

// Error is a placement/state rule violation with an HTTP status and machine code.
type Error struct {
	Code    string
	Message string
	Status  int
}

func (e *Error) Error() string { return e.Message }

func errf(status int, code, format string, args ...any) *Error {
	return &Error{Code: code, Message: fmt.Sprintf(format, args...), Status: status}
}

// PlacementRequest describes the resources a VM wants on a single node/GPU.
type PlacementRequest struct {
	NodeID            string
	GPUID             string
	VCPUs             int
	MemoryMB          int
	VramMB            int
	ExcludeVMID       string
	RequireNodeOnline bool
}

// ValidatePlacement checks all hard invariants and capacity limits.
func ValidatePlacement(req PlacementRequest, nodes []model.Node, vms []model.VM) error {
	if req.VCPUs < 1 {
		return errf(http.StatusUnprocessableEntity, CodeInvalidRequest, "vcpus must be at least 1")
	}
	if req.MemoryMB < 128 {
		return errf(http.StatusUnprocessableEntity, CodeInvalidRequest, "memory_mb must be at least 128")
	}
	if req.VramMB < 0 {
		return errf(http.StatusUnprocessableEntity, CodeInvalidRequest, "vram_mb must not be negative")
	}
	if strings.TrimSpace(req.NodeID) == "" {
		return errf(http.StatusUnprocessableEntity, CodeNodeRequired, "node_id is required")
	}

	var node *model.Node
	for i := range nodes {
		if nodes[i].ID == req.NodeID {
			node = &nodes[i]
			break
		}
	}
	if node == nil {
		return errf(http.StatusNotFound, CodeNodeNotFound, "node %q not found", req.NodeID)
	}
	if req.RequireNodeOnline && node.Status != model.NodeStatusOnline {
		return errf(http.StatusConflict, CodeNodeOffline, "node %s is offline; cannot place or start a VM on it", node.Name)
	}
	if strings.TrimSpace(req.GPUID) == "" {
		return errf(http.StatusUnprocessableEntity, CodeGPURequired, "gpu_id is required: a VM must be pinned to exactly one GPU")
	}

	var gpu *model.GPU
	for i := range node.GPUs {
		if node.GPUs[i].ID == req.GPUID {
			gpu = &node.GPUs[i]
			break
		}
	}
	if gpu == nil {
		// Give a precise error if the GPU exists on another node.
		for i := range nodes {
			for j := range nodes[i].GPUs {
				if nodes[i].GPUs[j].ID == req.GPUID {
					return errf(http.StatusConflict, CodeGPUMismatch,
						"GPU %s belongs to node %s, not %s; a VM is pinned to one node and one GPU",
						nodes[i].GPUs[j].Name, nodes[i].Name, node.Name)
				}
			}
		}
		return errf(http.StatusNotFound, CodeGPUNotFound, "GPU %q not found on node %s", req.GPUID, node.Name)
	}
	if gpu.Status != model.GPUStatusReady {
		return errf(http.StatusConflict, CodeGPUUnavailable, "GPU %s is not ready (status: %s)", gpu.Name, gpu.Status)
	}

	// Hard rule: a VM can never exceed the cores of its GPU.
	if req.VCPUs > gpu.Cores {
		return errf(http.StatusUnprocessableEntity, CodeGPUCoresExceeded,
			"VM requests %d vCPUs, but GPU %s has only %d cores; a VM can never use more cores than one GPU has",
			req.VCPUs, gpu.Name, gpu.Cores)
	}

	allocatedCores := 0
	allocatedVram := 0
	nodeMemory := 0
	for _, vm := range vms {
		if vm.ID == req.ExcludeVMID {
			continue
		}
		if vm.GPUID == gpu.ID {
			allocatedCores += vm.VCPUs
			allocatedVram += vm.VramMB
		}
		if vm.NodeID == node.ID {
			nodeMemory += vm.MemoryMB
		}
	}

	if allocatedCores+req.VCPUs > gpu.Cores {
		return errf(http.StatusConflict, CodeInsufficientCores,
			"GPU %s has only %d free cores (needs %d vCPUs)", gpu.Name, gpu.Cores-allocatedCores, req.VCPUs)
	}
	if allocatedVram+req.VramMB > gpu.VramTotalMB {
		return errf(http.StatusConflict, CodeInsufficientVram,
			"GPU %s has only %d MB free VRAM (needs %d MB)", gpu.Name, gpu.VramTotalMB-allocatedVram, req.VramMB)
	}
	if node.MemTotalMB > 0 && nodeMemory+req.MemoryMB > node.MemTotalMB {
		return errf(http.StatusConflict, CodeInsufficientMemory,
			"node %s has only %d MB free RAM (needs %d MB)",
			node.Name, node.MemTotalMB-nodeMemory, req.MemoryMB)
	}

	return nil
}

// ValidateAction checks whether a VM lifecycle action is valid for its current state.
func ValidateAction(vm model.VM, action string) error {
	switch action {
	case "start":
		if vm.Status == model.VMStatusRunning {
			return errf(http.StatusConflict, CodeInvalidState, "VM %s is already running", vm.Name)
		}
		if vm.Status != model.VMStatusStopped && vm.Status != model.VMStatusError {
			return errf(http.StatusConflict, CodeInvalidState, "VM %s cannot be started from state %q", vm.Name, vm.Status)
		}
	case "stop":
		if vm.Status == model.VMStatusStopped {
			return errf(http.StatusConflict, CodeInvalidState, "VM %s is already stopped", vm.Name)
		}
		if vm.Status != model.VMStatusRunning && vm.Status != model.VMStatusPaused &&
			vm.Status != model.VMStatusStarting {
			return errf(http.StatusConflict, CodeInvalidState, "VM %s cannot be stopped from state %q", vm.Name, vm.Status)
		}
	case "reboot":
		if vm.Status != model.VMStatusRunning {
			return errf(http.StatusConflict, CodeInvalidState, "VM %s must be running to reboot (state: %s)", vm.Name, vm.Status)
		}
	case "kill":
		if vm.Status == model.VMStatusStopped {
			return errf(http.StatusConflict, CodeInvalidState, "VM %s is already stopped", vm.Name)
		}
	default:
		return errf(http.StatusUnprocessableEntity, CodeUnknownAction,
			"unknown action %q (allowed: start, stop, reboot, kill)", action)
	}
	return nil
}

// ValidateUpdate enforces that placement fields cannot change while a VM is not stopped.
func ValidateUpdate(current model.VM, req PlacementRequest, nodes []model.Node, vms []model.VM) error {
	if current.Status != model.VMStatusStopped && current.Status != model.VMStatusError {
		changed := req.NodeID != current.NodeID ||
			req.GPUID != current.GPUID ||
			req.VCPUs != current.VCPUs ||
			req.MemoryMB != current.MemoryMB ||
			req.VramMB != current.VramMB
		if changed {
			return errf(http.StatusConflict, CodeVMRunning,
				"VM %s must be stopped before changing node, GPU, vCPUs, memory or VRAM", current.Name)
		}
	}
	req.ExcludeVMID = current.ID
	req.RequireNodeOnline = false
	return ValidatePlacement(req, nodes, vms)
}
