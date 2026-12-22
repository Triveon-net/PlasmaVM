package controllers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	nethttp "net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/goravel/framework/contracts/http"
	"golang.org/x/net/websocket"

	"github.com/gpuvm/gpuvm/panel/app/http/middleware"
	"github.com/gpuvm/gpuvm/panel/app/services"
	"github.com/gpuvm/gpuvm/panel/model"
)

const (
	vmStreamInterval = 250 * time.Millisecond
	nodeAPITimeout   = 500 * time.Millisecond
)

type vmStreamVM struct {
	ID             string  `json:"id"`
	Status         string  `json:"status"`
	VCPUs          int     `json:"vcpus"`
	GPUCores       int     `json:"gpu_cores"`
	MemoryMB       int     `json:"memory_mb"`
	DiskGB         int     `json:"disk_gb"`
	ThroughputMips float64 `json:"throughput_mips"`
	CPUPercent     float64 `json:"cpu_percent"`
	GPUPercent     float64 `json:"gpu_percent"`
	GPUMemMB       int     `json:"gpu_mem_mb"`
	RAMUsedMB      int     `json:"ram_used_mb"`
	DiskReadBytes  uint64  `json:"disk_read_bytes"`
	DiskWriteBytes uint64  `json:"disk_write_bytes"`
	DiskReadBps    float64 `json:"disk_read_bps"`
	DiskWriteBps   float64 `json:"disk_write_bps"`
	Steps          uint64  `json:"steps"`
	PC             string  `json:"pc"`
	Backend        string  `json:"backend"`
	Error          string  `json:"error,omitempty"`
}

type vmStreamMessage struct {
	Type         string     `json:"type"`
	Time         time.Time  `json:"time"`
	Source       string     `json:"source"`
	VM           vmStreamVM `json:"vm"`
	Console      string     `json:"console,omitempty"`
	ConsoleReset bool       `json:"console_reset,omitempty"`
}

type vmStreamInput struct {
	Type string `json:"type"`
	Data string `json:"data"`
}

type vmStreamState struct {
	offset           uint64
	lastStoreConsole string
	first            bool
	nodeDownUntil    time.Time
}

// VMConsoleWS upgrades /api/vms/{id}/ws to a WebSocket that streams live
// vCPU/RAM/disk telemetry and the raw serial console, and accepts keyboard
// input for the guest console.
func (c *APIController) VMConsoleWS(ctx http.Context) http.Response {
	id := ctx.Request().Route("id")
	if _, _, ok := c.store.VMSnapshot(id); !ok {
		return c.notFound(ctx, fmt.Sprintf("VM %q not found", id))
	}
	session, _ := middleware.SessionFrom(ctx)
	canInput := services.CanWrite(session.Role)
	writer := ctx.Response().Writer()
	req := ctx.Request().Origin()
	websocket.Handler(func(ws *websocket.Conn) {
		c.serveVMConsole(ws, id, canInput)
	}).ServeHTTP(writer, req)
	return nil
}

func (c *APIController) serveVMConsole(ws *websocket.Conn, vmID string, canInput bool) {
	defer ws.Close()
	token := services.Env("CLUSTER_TOKEN", "gpuvm-dev-token")
	client := &nethttp.Client{Timeout: nodeAPITimeout}
	done := make(chan struct{})
	var closeOnce sync.Once
	stop := func() { closeOnce.Do(func() { close(done) }) }

	go func() {
		defer stop()
		for {
			var raw string
			if err := websocket.Message.Receive(ws, &raw); err != nil {
				return
			}
			if !canInput {
				continue
			}
			var in vmStreamInput
			if err := json.Unmarshal([]byte(raw), &in); err != nil {
				continue
			}
			if in.Type != "input" || in.Data == "" {
				continue
			}
			c.forwardConsoleInput(vmID, in.Data, token, client)
		}
	}()

	state := vmStreamState{first: true}
	ticker := time.NewTicker(vmStreamInterval)
	defer ticker.Stop()

	send := func() bool {
		msg, err := c.buildVMStreamMessage(vmID, &state, token, client)
		if err != nil {
			_ = websocket.Message.Send(ws, `{"type":"closed","reason":"not_found"}`)
			return false
		}
		payload, err := json.Marshal(msg)
		if err != nil {
			return true
		}
		return websocket.Message.Send(ws, string(payload)) == nil
	}

	if !send() {
		return
	}
	for {
		select {
		case <-done:
			return
		case <-ticker.C:
			if !send() {
				return
			}
		}
	}
}

func (c *APIController) buildVMStreamMessage(vmID string, state *vmStreamState, token string, client *nethttp.Client) (vmStreamMessage, error) {
	vm, node, ok := c.store.VMSnapshot(vmID)
	if !ok {
		return vmStreamMessage{}, fmt.Errorf("VM %q not found", vmID)
	}
	now := time.Now().UTC()
	gpuCores := 0
	for _, g := range node.GPUs {
		if g.ID == vm.GPUID {
			gpuCores = g.Cores
			break
		}
	}
	if node.Address != "" && time.Now().After(state.nodeDownUntil) {
		snap, err := fetchNodeSnapshot(client, node.Address, token, vmID, state.offset)
		if err == nil {
			state.offset = snap.NextOffset
			state.first = false
			out := vmStreamFromHeartbeat(&vm, snap.VM)
			out.GPUCores = gpuCores
			return vmStreamMessage{
				Type:         "vm",
				Time:         now,
				Source:       "node",
				VM:           out,
				Console:      snap.Console,
				ConsoleReset: snap.Reset,
			}, nil
		}
		// Node local API unreachable: fall back to coordinator heartbeat data
		// and retry the direct path after a short backoff.
		state.nodeDownUntil = time.Now().Add(3 * time.Second)
	}

	current := strings.Join(vm.Console, "")
	reset := false
	delta := current
	if !state.first {
		if strings.HasPrefix(current, state.lastStoreConsole) {
			delta = current[len(state.lastStoreConsole):]
		} else {
			reset = true
		}
	}
	state.lastStoreConsole = current
	state.first = false
	out := vmStreamFromModel(vm)
	out.GPUCores = gpuCores
	return vmStreamMessage{
		Type:         "vm",
		Time:         now,
		Source:       "store",
		VM:           out,
		Console:      delta,
		ConsoleReset: reset,
	}, nil
}

func vmStreamFromModel(vm model.VM) vmStreamVM {
	return vmStreamVM{
		ID:             vm.ID,
		Status:         vm.Status,
		VCPUs:          vm.VCPUs,
		MemoryMB:       vm.MemoryMB,
		DiskGB:         vm.DiskGB,
		ThroughputMips: vm.ThroughputMips,
		CPUPercent:     vm.CPUPercent,
		GPUPercent:     vm.GPUPercent,
		GPUMemMB:       vm.GPUMemMB,
		RAMUsedMB:      vm.RAMUsedMB,
		DiskReadBytes:  vm.DiskReadBytes,
		DiskWriteBytes: vm.DiskWriteBytes,
		DiskReadBps:    vm.DiskReadBps,
		DiskWriteBps:   vm.DiskWriteBps,
		Steps:          vm.Steps,
		PC:             vm.PC,
		Backend:        vm.Backend,
		Error:          vm.Error,
	}
}

func vmStreamFromHeartbeat(vm *model.VM, hb model.HeartbeatVM) vmStreamVM {
	out := vmStreamFromModel(*vm)
	if hb.Status != "" {
		out.Status = hb.Status
	}
	out.ThroughputMips = hb.Mips
	out.CPUPercent = hb.CPUPercent
	out.GPUPercent = hb.GPUPercent
	out.GPUMemMB = hb.GPUMemMB
	out.RAMUsedMB = hb.RAMUsedMB
	out.DiskReadBytes = hb.DiskReadBytes
	out.DiskWriteBytes = hb.DiskWriteBytes
	out.DiskReadBps = hb.DiskReadBps
	out.DiskWriteBps = hb.DiskWriteBps
	out.Steps = hb.Steps
	out.PC = hb.PC
	if hb.Backend != "" {
		out.Backend = hb.Backend
	}
	out.Error = hb.Error
	if out.Status == model.VMStatusStopped || out.Status == model.VMStatusError {
		out.CPUPercent = 0
		out.GPUPercent = 0
		out.GPUMemMB = 0
		out.RAMUsedMB = 0
		out.DiskReadBps = 0
		out.DiskWriteBps = 0
	}
	return out
}

func nodeAPIBase(address string) string {
	a := strings.TrimSpace(address)
	if a == "" {
		return ""
	}
	if !strings.Contains(a, "://") {
		a = "http://" + a
	}
	return strings.TrimRight(a, "/")
}

func fetchNodeSnapshot(client *nethttp.Client, address, token, vmID string, offset uint64) (model.VMConsoleSnapshot, error) {
	var snap model.VMConsoleSnapshot
	base := nodeAPIBase(address)
	if base == "" {
		return snap, fmt.Errorf("node address is empty")
	}
	u := base + "/api/v1/vm/snapshot?id=" + url.QueryEscape(vmID) +
		"&offset=" + strconv.FormatUint(offset, 10)
	req, err := nethttp.NewRequest(nethttp.MethodGet, u, nil)
	if err != nil {
		return snap, err
	}
	req.Header.Set("X-Cluster-Token", token)
	resp, err := client.Do(req)
	if err != nil {
		return snap, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != nethttp.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return snap, fmt.Errorf("node api returned %s", resp.Status)
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 2<<20)).Decode(&snap); err != nil {
		return snap, err
	}
	return snap, nil
}

func (c *APIController) forwardConsoleInput(vmID, data, token string, client *nethttp.Client) {
	_, node, ok := c.store.VMSnapshot(vmID)
	if !ok {
		return
	}
	if base := nodeAPIBase(node.Address); base != "" {
		body, err := json.Marshal(map[string]string{"vm_id": vmID, "data": data})
		if err == nil {
			req, err := nethttp.NewRequest(nethttp.MethodPost, base+"/api/v1/vm/input", bytes.NewReader(body))
			if err == nil {
				req.Header.Set("Content-Type", "application/json")
				req.Header.Set("X-Cluster-Token", token)
				if resp, err := client.Do(req); err == nil {
					_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
					resp.Body.Close()
					if resp.StatusCode == nethttp.StatusOK {
						return
					}
				}
			}
		}
	}
	_ = c.store.QueueConsoleInput(vmID, data)
}
