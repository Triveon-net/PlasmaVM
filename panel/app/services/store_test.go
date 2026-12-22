package services

import (
	"errors"
	"net/http"
	"path/filepath"
	"testing"
	"time"

	"github.com/gpuvm/gpuvm/panel/model"
	"github.com/gpuvm/gpuvm/panel/scheduler"
)

func newStoreWithConfig(t *testing.T, cfg StoreConfig) *Store {
	t.Helper()
	st, err := NewStore(cfg)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(st.Close)
	return st
}

func newTestStore(t *testing.T, path string) *Store {
	t.Helper()
	return newStoreWithConfig(t, StoreConfig{Path: path, DemoMode: true})
}

func wantSchedCode(t *testing.T, err error, code string) {
	t.Helper()
	if err == nil {
		t.Fatalf("expected scheduler error %q, got nil", code)
	}
	var se *scheduler.Error
	if !errors.As(err, &se) {
		t.Fatalf("expected *scheduler.Error, got %T: %v", err, err)
	}
	if se.Code != code {
		t.Fatalf("scheduler code = %q, want %q (%v)", se.Code, code, err)
	}
}

func wantOpStatus(t *testing.T, err error, status int) {
	t.Helper()
	if err == nil {
		t.Fatalf("expected OpError with status %d, got nil", status)
	}
	var oe *OpError
	if !errors.As(err, &oe) {
		t.Fatalf("expected *OpError, got %T: %v", err, err)
	}
	if oe.Status != status {
		t.Fatalf("status = %d, want %d (%v)", oe.Status, status, err)
	}
}

func TestSeedState(t *testing.T) {
	st := newTestStore(t, "")
	state := st.State()

	if state.Overview.NodesTotal != 3 || state.Overview.NodesOnline != 2 {
		t.Fatalf("nodes: total=%d online=%d", state.Overview.NodesTotal, state.Overview.NodesOnline)
	}
	if state.Overview.GPUsTotal != 4 {
		t.Fatalf("gpus = %d, want 4", state.Overview.GPUsTotal)
	}
	if state.Overview.VMsTotal != 4 || state.Overview.VMsRunning != 2 {
		t.Fatalf("vms: total=%d running=%d", state.Overview.VMsTotal, state.Overview.VMsRunning)
	}
	if state.Overview.ThroughputMips <= 0 {
		t.Fatalf("running VMs should have throughput, got %v", state.Overview.ThroughputMips)
	}

	var node1 *model.Node
	for i := range state.Nodes {
		if state.Nodes[i].ID == "node-1" {
			node1 = &state.Nodes[i]
		}
	}
	if node1 == nil || len(node1.GPUs) != 2 {
		t.Fatalf("node-1 should have 2 GPUs, got %+v", node1)
	}
	if node1.GPUs[0].CoresUsed != 4 || node1.GPUs[1].CoresUsed != 16 {
		t.Fatalf("unexpected allocated cores: gpu0=%d gpu1=%d", node1.GPUs[0].CoresUsed, node1.GPUs[1].CoresUsed)
	}
	if node1.GPUs[0].VMCount != 1 || node1.GPUs[1].VMCount != 1 {
		t.Fatalf("unexpected GPU VM counts: %d / %d", node1.GPUs[0].VMCount, node1.GPUs[1].VMCount)
	}
}

func TestCreateVMInvariants(t *testing.T) {
	st := newTestStore(t, "")

	_, err := st.CreateVM(model.CreateVMRequest{
		Name: "too-big", NodeID: "node-1", GPUID: "node-1-gpu0",
		VCPUs: 20000, MemoryMB: 1024, VramMB: 512,
	})
	wantSchedCode(t, err, scheduler.CodeGPUCoresExceeded)

	_, err = st.CreateVM(model.CreateVMRequest{
		Name: "cross-gpu", NodeID: "node-1", GPUID: "node-2-gpu0",
		VCPUs: 2, MemoryMB: 1024, VramMB: 512,
	})
	wantSchedCode(t, err, scheduler.CodeGPUMismatch)

	_, err = st.CreateVM(model.CreateVMRequest{
		Name: "offline", NodeID: "node-3", GPUID: "node-3-gpu0",
		VCPUs: 2, MemoryMB: 1024, VramMB: 512,
	})
	wantSchedCode(t, err, scheduler.CodeNodeOffline)

	_, err = st.CreateVM(model.CreateVMRequest{
		Name: "", NodeID: "node-1", GPUID: "node-1-gpu0",
		VCPUs: 2, MemoryMB: 1024, VramMB: 512,
	})
	wantOpStatus(t, err, http.StatusUnprocessableEntity)

	vm, err := st.CreateVM(model.CreateVMRequest{
		Name: "test-vm", NodeID: "node-1", GPUID: "node-1-gpu0",
		VCPUs: 4, MemoryMB: 1024, VramMB: 512, DiskGB: 20, Image: "ubuntu-24.04-arm64.ext4",
	})
	if err != nil {
		t.Fatalf("CreateVM: %v", err)
	}
	if vm.ID != "vm-105" || vm.Status != model.VMStatusStopped || vm.GPUID != "node-1-gpu0" {
		t.Fatalf("unexpected created VM: %+v", vm)
	}
	if vm.MAC == "" || vm.Network != "vmbr0" {
		t.Fatalf("expected MAC and network defaults: %+v", vm)
	}

	// node-1-gpu0 now has 4 (vm-101) + 4 (vm-105) = 8 allocated of 1920 cores.
	_, err = st.CreateVM(model.CreateVMRequest{
		Name: "overcommit", NodeID: "node-1", GPUID: "node-1-gpu0",
		VCPUs: 1913, MemoryMB: 1024, VramMB: 512,
	})
	wantSchedCode(t, err, scheduler.CodeInsufficientCores)

	// Exactly filling the remaining cores is allowed.
	exact, err := st.CreateVM(model.CreateVMRequest{
		Name: "exact-fill", NodeID: "node-1", GPUID: "node-1-gpu0",
		VCPUs: 1912, MemoryMB: 1024, VramMB: 512,
	})
	if err != nil {
		t.Fatalf("exact core fill should succeed: %v", err)
	}

	state := st.State()
	for _, n := range state.Nodes {
		if n.ID != "node-1" {
			continue
		}
		gpu := n.GPUs[0]
		if gpu.CoresUsed != gpu.Cores || gpu.CoresFree != 0 {
			t.Fatalf("gpu0 should be fully allocated: used=%d free=%d", gpu.CoresUsed, gpu.CoresFree)
		}
	}
	if err := st.DeleteVM(exact.ID); err != nil {
		t.Fatalf("DeleteVM: %v", err)
	}
}

func TestVMActionsAndUpdates(t *testing.T) {
	st := newTestStore(t, "")
	vm, err := st.CreateVM(model.CreateVMRequest{
		Name: "lifecycle", NodeID: "node-2", GPUID: "node-2-gpu0",
		VCPUs: 8, MemoryMB: 2048, VramMB: 1024, DiskGB: 30,
	})
	if err != nil {
		t.Fatalf("CreateVM: %v", err)
	}

	started, err := st.ActionVM(vm.ID, "start")
	if err != nil {
		t.Fatalf("start: %v", err)
	}
	if started.Status != model.VMStatusRunning || started.BootCount != 1 || started.IP == "" || started.ThroughputMips <= 0 {
		t.Fatalf("unexpected started VM: %+v", started)
	}

	_, err = st.ActionVM(vm.ID, "start")
	wantSchedCode(t, err, scheduler.CodeInvalidState)

	_, err = st.UpdateVM(vm.ID, model.CreateVMRequest{
		Name: "lifecycle", NodeID: "node-2", GPUID: "node-2-gpu0",
		VCPUs: 16, MemoryMB: 2048, VramMB: 1024, DiskGB: 30,
	})
	wantSchedCode(t, err, scheduler.CodeVMRunning)

	renamed, err := st.UpdateVM(vm.ID, model.CreateVMRequest{
		Name: "lifecycle-renamed", NodeID: "node-2", GPUID: "node-2-gpu0",
		VCPUs: 8, MemoryMB: 2048, VramMB: 1024, DiskGB: 30,
	})
	if err != nil {
		t.Fatalf("renaming a running VM should be allowed: %v", err)
	}
	if renamed.Name != "lifecycle-renamed" {
		t.Fatalf("name = %q", renamed.Name)
	}

	rebooted, err := st.ActionVM(vm.ID, "reboot")
	if err != nil {
		t.Fatalf("reboot: %v", err)
	}
	if rebooted.Status != model.VMStatusRunning || rebooted.BootCount != 2 {
		t.Fatalf("unexpected reboot state: %+v", rebooted)
	}

	stopped, err := st.ActionVM(vm.ID, "stop")
	if err != nil {
		t.Fatalf("stop: %v", err)
	}
	if stopped.Status != model.VMStatusStopped || stopped.IP != "" {
		t.Fatalf("unexpected stopped VM: %+v", stopped)
	}

	updated, err := st.UpdateVM(vm.ID, model.CreateVMRequest{
		Name: "lifecycle-renamed", NodeID: "node-2", GPUID: "node-2-gpu0",
		VCPUs: 16, MemoryMB: 4096, VramMB: 2048, DiskGB: 50,
	})
	if err != nil {
		t.Fatalf("update stopped VM: %v", err)
	}
	if updated.VCPUs != 16 || updated.MemoryMB != 4096 || updated.DiskGB != 50 {
		t.Fatalf("unexpected updated VM: %+v", updated)
	}

	_, err = st.ActionVM(vm.ID, "kill")
	wantSchedCode(t, err, scheduler.CodeInvalidState)

	started, err = st.ActionVM(vm.ID, "start")
	if err != nil {
		t.Fatalf("restart: %v", err)
	}
	killed, err := st.ActionVM(vm.ID, "kill")
	if err != nil {
		t.Fatalf("kill: %v", err)
	}
	if killed.Status != model.VMStatusStopped || killed.IP != "" {
		t.Fatalf("unexpected killed VM: %+v", killed)
	}

	_, err = st.ActionVM(vm.ID, "explode")
	wantSchedCode(t, err, scheduler.CodeUnknownAction)

	_, err = st.ActionVM("vm-does-not-exist", "start")
	wantOpStatus(t, err, http.StatusNotFound)

	paused, err := st.ActionVM(vm.ID, "start")
	if err != nil {
		t.Fatalf("start for delete test: %v", err)
	}
	_ = paused
	wantOpStatus(t, st.DeleteVM(vm.ID), http.StatusConflict)
	if _, err := st.ActionVM(vm.ID, "stop"); err != nil {
		t.Fatalf("stop: %v", err)
	}
	if err := st.DeleteVM(vm.ID); err != nil {
		t.Fatalf("DeleteVM stopped: %v", err)
	}

	// Seeded running VM cannot be deleted.
	wantOpStatus(t, st.DeleteVM("vm-101"), http.StatusConflict)
}

func TestSimulateNodeMultiGPU(t *testing.T) {
	st := newTestStore(t, "")

	_, err := st.SimulateNode(model.SimulateNodeRequest{Name: "", GPUModel: "rtx3060", GPUCount: 1})
	wantOpStatus(t, err, http.StatusUnprocessableEntity)
	_, err = st.SimulateNode(model.SimulateNodeRequest{Name: "x", GPUModel: "bogus", GPUCount: 1})
	wantOpStatus(t, err, http.StatusUnprocessableEntity)
	_, err = st.SimulateNode(model.SimulateNodeRequest{Name: "x", GPUModel: "rtx3060", GPUCount: 9})
	wantOpStatus(t, err, http.StatusUnprocessableEntity)

	node, err := st.SimulateNode(model.SimulateNodeRequest{Name: "sim-node", GPUModel: "rtx3060", GPUCount: 2})
	if err != nil {
		t.Fatalf("SimulateNode: %v", err)
	}
	if node.ID != "node-sim-1" || !node.Simulated || node.Status != model.NodeStatusOnline {
		t.Fatalf("unexpected simulated node: %+v", node)
	}
	if len(node.GPUs) != 2 || node.GPUs[0].ID != "node-sim-1-gpu0" || node.GPUs[1].ID != "node-sim-1-gpu1" {
		t.Fatalf("unexpected simulated GPUs: %+v", node.GPUs)
	}
	for _, gpu := range node.GPUs {
		if gpu.Cores != 3584 || gpu.VramTotalMB != 12288 {
			t.Fatalf("unexpected GPU profile: %+v", gpu)
		}
	}

	// A VM can use the full core count of exactly one GPU.
	full, err := st.CreateVM(model.CreateVMRequest{
		Name: "full-gpu-vm", NodeID: node.ID, GPUID: "node-sim-1-gpu1",
		VCPUs: 3584, MemoryMB: 1024, VramMB: 1024, DiskGB: 10,
	})
	if err != nil {
		t.Fatalf("full GPU core allocation should be allowed: %v", err)
	}
	_, err = st.CreateVM(model.CreateVMRequest{
		Name: "one-more-core", NodeID: node.ID, GPUID: "node-sim-1-gpu1",
		VCPUs: 1, MemoryMB: 1024, VramMB: 512,
	})
	wantSchedCode(t, err, scheduler.CodeInsufficientCores)

	other, err := st.CreateVM(model.CreateVMRequest{
		Name: "other-gpu-vm", NodeID: node.ID, GPUID: "node-sim-1-gpu0",
		VCPUs: 4, MemoryMB: 1024, VramMB: 512,
	})
	if err != nil {
		t.Fatalf("second GPU should still accept VMs: %v", err)
	}

	wantOpStatus(t, st.DeleteNode(node.ID), http.StatusConflict)
	for _, id := range []string{full.ID, other.ID} {
		if err := st.DeleteVM(id); err != nil {
			t.Fatalf("DeleteVM %s: %v", id, err)
		}
	}
	if err := st.DeleteNode(node.ID); err != nil {
		t.Fatalf("DeleteNode: %v", err)
	}
	wantOpStatus(t, st.DeleteNode(node.ID), http.StatusNotFound)
}

func TestRegisterNodeAndHeartbeat(t *testing.T) {
	st := newTestStore(t, "")

	_, err := st.RegisterNode(model.RegisterNodeRequest{ID: "bad id", Name: "bad", GPUs: []model.RegisterGPURequest{{Index: 0, Name: "x", Cores: 1, VramTotalMB: 1}}})
	wantOpStatus(t, err, http.StatusUnprocessableEntity)
	_, err = st.RegisterNode(model.RegisterNodeRequest{ID: "node-4", Name: "node-4"})
	wantOpStatus(t, err, http.StatusUnprocessableEntity)
	_, err = st.RegisterNode(model.RegisterNodeRequest{ID: "node-4", Name: "node-4", GPUs: []model.RegisterGPURequest{{Index: 0, Name: "x", Cores: 0, VramTotalMB: 1024}}})
	wantOpStatus(t, err, http.StatusUnprocessableEntity)

	req := model.RegisterNodeRequest{
		ID: "node-4", Name: "gpu-node-04", Address: "10.10.0.14", Version: "0.1.0-agent", MemTotalMB: 65536,
		GPUs: []model.RegisterGPURequest{
			{Index: 0, Name: "NVIDIA GeForce RTX 4090", PCIBus: "0000:01:00.0", ComputeCapability: "8.9", SMCount: 128, Cores: 16384, VramTotalMB: 24576},
			{Index: 1, Name: "NVIDIA GeForce RTX 3060", PCIBus: "0000:02:00.0", ComputeCapability: "8.6", SMCount: 28, Cores: 3584, VramTotalMB: 12288},
		},
	}
	node, err := st.RegisterNode(req)
	if err != nil {
		t.Fatalf("RegisterNode: %v", err)
	}
	if node.Simulated || node.Status != model.NodeStatusOnline || len(node.GPUs) != 2 {
		t.Fatalf("unexpected registered node: %+v", node)
	}
	if node.GPUs[0].ID != "node-4-gpu0" || node.GPUs[1].ID != "node-4-gpu1" {
		t.Fatalf("unexpected GPU ids: %+v", node.GPUs)
	}

	hb, err := st.HeartbeatNode("node-4", model.HeartbeatRequest{
		CPUPercent: 11.5, MemUsedMB: 2048,
		GPUs: []model.HeartbeatGPU{{Index: 0, UtilizationPct: 33, TempC: 42, PowerW: 55}},
	})
	if err != nil {
		t.Fatalf("HeartbeatNode: %v", err)
	}
	if hb.CPUPercent != 11.5 || hb.MemUsedMB != 2048 || hb.GPUs[0].UtilizationPct != 33 || hb.GPUs[0].TempC != 42 || hb.GPUs[0].PowerW != 55 {
		t.Fatalf("heartbeat metrics not applied: %+v", hb)
	}
	if time.Since(hb.LastSeen) > 5*time.Second {
		t.Fatalf("last_seen not refreshed: %v", hb.LastSeen)
	}
	_, err = st.HeartbeatNode("missing", model.HeartbeatRequest{})
	wantOpStatus(t, err, http.StatusNotFound)

	vm, err := st.CreateVM(model.CreateVMRequest{
		Name: "agent-vm", NodeID: "node-4", GPUID: "node-4-gpu0",
		VCPUs: 8, MemoryMB: 1024, VramMB: 1024, DiskGB: 10,
	})
	if err != nil {
		t.Fatalf("CreateVM on registered node: %v", err)
	}

	// Reducing GPU cores below allocated VM vCPUs must be rejected.
	reduced := req
	reduced.GPUs = []model.RegisterGPURequest{
		{Index: 0, Name: "NVIDIA GeForce RTX 4090", Cores: 4, VramTotalMB: 24576},
		{Index: 1, Name: "NVIDIA GeForce RTX 3060", Cores: 3584, VramTotalMB: 12288},
	}
	_, err = st.RegisterNode(reduced)
	wantOpStatus(t, err, http.StatusConflict)

	// Removing a GPU that still has VMs assigned must be rejected.
	removed := req
	removed.GPUs = []model.RegisterGPURequest{{Index: 1, Name: "NVIDIA GeForce RTX 3060", Cores: 3584, VramTotalMB: 12288}}
	_, err = st.RegisterNode(removed)
	wantOpStatus(t, err, http.StatusConflict)

	// External node goes offline after missed heartbeats, then comes back on heartbeat.
	now := time.Now().UTC()
	st.mu.Lock()
	st.nodes["node-4"].LastSeen = now.Add(-20 * time.Second)
	st.mu.Unlock()
	st.tickSimulation(now)
	state := st.State()
	var n4 *model.Node
	for i := range state.Nodes {
		if state.Nodes[i].ID == "node-4" {
			n4 = &state.Nodes[i]
		}
	}
	if n4 == nil || n4.Status != model.NodeStatusOffline {
		t.Fatalf("stale external node should be offline, got %+v", n4)
	}
	_, err = st.ActionVM(vm.ID, "start")
	wantSchedCode(t, err, scheduler.CodeNodeOffline)

	if _, err := st.HeartbeatNode("node-4", model.HeartbeatRequest{CPUPercent: 5}); err != nil {
		t.Fatalf("HeartbeatNode after offline: %v", err)
	}
	if _, err := st.ActionVM(vm.ID, "start"); err != nil {
		t.Fatalf("start after node came back online: %v", err)
	}

	// Simulated nodes stay online across ticks.
	st.tickSimulation(time.Now().UTC().Add(20 * time.Second))
	for _, n := range st.State().Nodes {
		if n.ID == "node-1" && n.Status != model.NodeStatusOnline {
			t.Fatalf("simulated node-1 should stay online, got %s", n.Status)
		}
	}
}

func TestPersistenceRoundtrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "panel_state.json")

	st, err := NewStore(StoreConfig{Path: path, DemoMode: true})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	vm, err := st.CreateVM(model.CreateVMRequest{
		Name: "persisted", NodeID: "node-2", GPUID: "node-2-gpu0",
		VCPUs: 4, MemoryMB: 2048, VramMB: 1024, DiskGB: 15,
	})
	if err != nil {
		t.Fatalf("CreateVM: %v", err)
	}
	if _, err := st.ActionVM(vm.ID, "start"); err != nil {
		t.Fatalf("start: %v", err)
	}
	st.Close()

	reloaded, err := NewStore(StoreConfig{Path: path, DemoMode: true})
	if err != nil {
		t.Fatalf("reload NewStore: %v", err)
	}
	defer reloaded.Close()

	state := reloaded.State()
	found := false
	for _, v := range state.VMs {
		if v.ID == vm.ID {
			found = true
			if v.Name != "persisted" || v.Status != model.VMStatusRunning || v.VCPUs != 4 {
				t.Fatalf("unexpected reloaded VM: %+v", v)
			}
		}
	}
	if !found {
		t.Fatalf("VM %s missing after reload", vm.ID)
	}
	if state.Overview.VMsTotal != 5 {
		t.Fatalf("vm total after reload = %d, want 5", state.Overview.VMsTotal)
	}

	next, err := reloaded.CreateVM(model.CreateVMRequest{
		Name: "after-reload", NodeID: "node-2", GPUID: "node-2-gpu0",
		VCPUs: 2, MemoryMB: 1024, VramMB: 512, DiskGB: 10,
	})
	if err != nil {
		t.Fatalf("CreateVM after reload: %v", err)
	}
	if next.ID != "vm-106" {
		t.Fatalf("next VM id = %s, want vm-106", next.ID)
	}
}

func TestRealModeHasNoFakeData(t *testing.T) {
	st := newStoreWithConfig(t, StoreConfig{DemoMode: false})
	state := st.State()
	if state.Cluster.DemoMode {
		t.Fatal("real mode must report demo_mode=false")
	}
	if len(state.Nodes) != 0 || len(state.VMs) != 0 || len(state.Events) != 0 {
		t.Fatalf("real mode must start empty, got nodes=%d vms=%d events=%d", len(state.Nodes), len(state.VMs), len(state.Events))
	}
	if state.Overview.GPUsTotal != 0 || state.Overview.CoresTotal != 0 || state.Overview.ThroughputMips != 0 || state.Overview.ExitRate != 0 {
		t.Fatalf("real mode must not invent overview values: %+v", state.Overview)
	}

	// No simulated nodes / fake VM lifecycles in real mode.
	_, err := st.SimulateNode(model.SimulateNodeRequest{Name: "fake", GPUModel: "rtx4090", GPUCount: 1})
	wantOpStatus(t, err, http.StatusForbidden)
	// Real mode has no runtime data before a node agent registers: VMs cannot
	// be placed and no fake transitions/metrics are invented.
	if _, err := st.CreateVM(model.CreateVMRequest{Name: "fake", NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 1, MemoryMB: 1024, VramMB: 512}); err == nil {
		t.Fatal("CreateVM without a registered node must fail")
	}
	wantOpStatus(t, st.DeleteVM("vm-101"), http.StatusNotFound)
	_, err = st.ActionVM("vm-101", "start")
	wantOpStatus(t, err, http.StatusNotFound)
	if state := st.State(); len(state.VMs) != 0 {
		t.Fatalf("failed VM operations must not create state: %+v", state.VMs)
	}

	// Real node-agent registration and heartbeats are the only data source.
	node, err := st.RegisterNode(model.RegisterNodeRequest{
		ID: "node-real", Name: "real-gpu-host", Address: "10.20.0.5", MemTotalMB: 65536,
		GPUs: []model.RegisterGPURequest{{
			Index: 0, Name: "NVIDIA GeForce RTX 2060", PCIBus: "0000:01:00.0",
			ComputeCapability: "7.5", SMCount: 30, Cores: 1920, VramTotalMB: 6144,
		}},
	})
	if err != nil {
		t.Fatalf("RegisterNode real: %v", err)
	}
	if node.Simulated {
		t.Fatal("registered node must not be simulated")
	}
	hb, err := st.HeartbeatNode("node-real", model.HeartbeatRequest{
		CPUPercent: 11.5, MemUsedMB: 2048,
		GPUs: []model.HeartbeatGPU{{Index: 0, UtilizationPct: 33, TempC: 42, PowerW: 55}},
	})
	if err != nil {
		t.Fatalf("HeartbeatNode real: %v", err)
	}
	if hb.CPUPercent != 11.5 || hb.MemUsedMB != 2048 || hb.GPUs[0].UtilizationPct != 33 || hb.GPUs[0].TempC != 42 || hb.GPUs[0].PowerW != 55 {
		t.Fatalf("real heartbeat values must be stored verbatim: %+v", hb)
	}

	// Ticker must not jitter or synthesise anything for real nodes.
	st.tickSimulation(time.Now().UTC())
	state = st.State()
	if len(state.VMs) != 0 || state.Overview.ThroughputMips != 0 || state.Overview.ExitRate != 0 {
		t.Fatalf("real mode ticker invented VM/metric data: vms=%d throughput=%v exit=%v", len(state.VMs), state.Overview.ThroughputMips, state.Overview.ExitRate)
	}
	n := state.Nodes[0]
	if n.CPUPercent != 11.5 || n.MemUsedMB != 2048 {
		t.Fatalf("real node metrics were modified without a heartbeat: cpu=%v mem=%d", n.CPUPercent, n.MemUsedMB)
	}
	if n.GPUs[0].UtilizationPct != 33 || n.GPUs[0].TempC != 42 || n.GPUs[0].PowerW != 55 {
		t.Fatalf("real GPU metrics were modified without a heartbeat: %+v", n.GPUs[0])
	}

	// Offline detection is real logic and still allowed in real mode.
	st.mu.Lock()
	st.nodes["node-real"].LastSeen = time.Now().UTC().Add(-20 * time.Second)
	st.mu.Unlock()
	st.tickSimulation(time.Now().UTC())
	state = st.State()
	if state.Nodes[0].Status != model.NodeStatusOffline {
		t.Fatalf("stale real node should go offline, got %s", state.Nodes[0].Status)
	}
	if len(state.Events) == 0 || state.Events[0].Kind != "node.offline" {
		t.Fatalf("expected a real node.offline event, got %+v", state.Events)
	}

	// Demo state files must never be loaded into real mode.
	dir := t.TempDir()
	path := filepath.Join(dir, "state.json")
	demoStore, err := NewStore(StoreConfig{Path: path, DemoMode: true})
	if err != nil {
		t.Fatalf("demo store: %v", err)
	}
	if _, err := demoStore.CreateVM(model.CreateVMRequest{Name: "demo", NodeID: "node-1", GPUID: "node-1-gpu0", VCPUs: 4, MemoryMB: 1024, VramMB: 512}); err != nil {
		t.Fatalf("demo CreateVM: %v", err)
	}
	demoStore.Close()
	realStore := newStoreWithConfig(t, StoreConfig{Path: path, DemoMode: false})
	rs := realStore.State()
	if len(rs.Nodes) != 0 || len(rs.VMs) != 0 || len(rs.Events) != 0 {
		t.Fatalf("real store loaded demo state: nodes=%d vms=%d events=%d", len(rs.Nodes), len(rs.VMs), len(rs.Events))
	}
}

func TestClusterAuthHelpers(t *testing.T) {
	auth := NewAuthFromEnv()
	session, err := auth.Authenticate("admin", "admin")
	if err != nil {
		t.Fatalf("default admin login failed: %v", err)
	}
	if session.Role != RoleAdmin {
		t.Fatalf("role = %q", session.Role)
	}
	if _, err := auth.Authenticate("admin", "wrong"); !errors.Is(err, ErrInvalidCredentials) {
		t.Fatalf("wrong password: %v", err)
	}
	if !CanWrite(RoleAdmin) || !CanWrite(RoleOperator) || CanWrite(RoleViewer) {
		t.Fatal("role write capability mismatch")
	}
}

func TestRealModeVMRuntimeLifecycle(t *testing.T) {
	st := newStoreWithConfig(t, StoreConfig{DemoMode: false})
	_, err := st.RegisterNode(model.RegisterNodeRequest{
		ID: "node-real", Name: "real-gpu-host", Address: "10.20.0.5", MemTotalMB: 65536,
		GPUs: []model.RegisterGPURequest{{
			Index: 0, Name: "NVIDIA GeForce RTX 2060", PCIBus: "0000:01:00.0",
			ComputeCapability: "7.5", SMCount: 30, Cores: 1920, VramTotalMB: 6144,
		}},
	})
	if err != nil {
		t.Fatalf("RegisterNode: %v", err)
	}
	if _, err := st.HeartbeatNode("node-real", model.HeartbeatRequest{}); err != nil {
		t.Fatalf("HeartbeatNode online: %v", err)
	}
	vm, err := st.CreateVM(model.CreateVMRequest{
		Name: "ubuntu", NodeID: "node-real", GPUID: "node-real-gpu0",
		VCPUs: 1, MemoryMB: 512, VramMB: 512, DiskGB: 10, Image: "test.ext4",
	})
	if err != nil {
		t.Fatalf("CreateVM real: %v", err)
	}
	if vm.Status != model.VMStatusStopped || len(vm.Console) != 0 || vm.ThroughputMips != 0 {
		t.Fatalf("new real VM must be stopped with no fake values: %+v", vm)
	}
	started, err := st.ActionVM(vm.ID, "start")
	if err != nil {
		t.Fatalf("ActionVM start: %v", err)
	}
	if started.Status != model.VMStatusStarting {
		t.Fatalf("start status = %q, want starting", started.Status)
	}
	// Next heartbeat carries the start command to the node agent.
	_, cmds, err := st.HeartbeatNodeFull("node-real", model.HeartbeatRequest{VMs: []model.HeartbeatVM{{ID: vm.ID, Status: model.VMStatusStopped, Mips: 0}}})
	if err != nil {
		t.Fatalf("HeartbeatNodeFull: %v", err)
	}
	if len(cmds) != 1 || cmds[0].Action != "start" || cmds[0].VMID != vm.ID {
		t.Fatalf("expected start command, got %+v", cmds)
	}
	// Console input falls back to the heartbeat command queue.
	if err := st.QueueConsoleInput(vm.ID, "ls\n"); err != nil {
		t.Fatalf("QueueConsoleInput: %v", err)
	}
	_, inputCmds, err := st.HeartbeatNodeFull("node-real", model.HeartbeatRequest{})
	if err != nil {
		t.Fatalf("HeartbeatNodeFull input: %v", err)
	}
	if len(inputCmds) != 1 || inputCmds[0].Action != "console_input" || inputCmds[0].Input != "ls\n" {
		t.Fatalf("expected console_input command, got %+v", inputCmds)
	}
	// The agent reports real telemetry + console from the gpuvm process.
	_, _, err = st.HeartbeatNodeFull("node-real", model.HeartbeatRequest{
		VMs: []model.HeartbeatVM{{
			ID: vm.ID, Status: model.VMStatusRunning, Mips: 3.25, Steps: 123456,
			PC: "0xffff800008000000", Backend: "cpu", CPUPercent: 42.5,
			GPUPercent: 88.5, GPUMemMB: 256,
			RAMUsedMB: 310, DiskReadBytes: 4096, DiskWriteBytes: 8192,
			DiskReadBps: 1024, DiskWriteBps: 2048,
			Console: []string{"[    0.000000] Booting Linux", "login:"},
		}},
	})
	if err != nil {
		t.Fatalf("HeartbeatNodeFull report: %v", err)
	}
	state := st.State()
	if len(state.VMs) != 1 {
		t.Fatalf("expected 1 VM, got %d", len(state.VMs))
	}
	got := state.VMs[0]
	if got.Status != model.VMStatusRunning || got.ThroughputMips != 3.25 || got.Steps != 123456 ||
		got.PC != "0xffff800008000000" || got.Backend != "cpu" || len(got.Console) != 2 {
		t.Fatalf("real VM telemetry/console not stored: %+v", got)
	}
	if got.CPUPercent != 42.5 || got.GPUPercent != 88.5 || got.GPUMemMB != 256 ||
		got.RAMUsedMB != 310 || got.DiskReadBytes != 4096 ||
		got.DiskWriteBytes != 8192 || got.DiskReadBps != 1024 || got.DiskWriteBps != 2048 {
		t.Fatalf("real VM live metrics not stored: %+v", got)
	}
	if _, err := st.ActionVM(vm.ID, "stop"); err != nil {
		t.Fatalf("ActionVM stop: %v", err)
	}
	_, _, err = st.HeartbeatNodeFull("node-real", model.HeartbeatRequest{
		VMs: []model.HeartbeatVM{{ID: vm.ID, Status: model.VMStatusStopped, Mips: 0}},
	})
	if err != nil {
		t.Fatalf("HeartbeatNodeFull stopped: %v", err)
	}
	// Updating an errored VM changes its image and resets it to stopped.
	_, _, err = st.HeartbeatNodeFull("node-real", model.HeartbeatRequest{
		VMs: []model.HeartbeatVM{{ID: vm.ID, Status: model.VMStatusError, Error: "disk image not readable"}},
	})
	if err != nil {
		t.Fatalf("HeartbeatNodeFull error: %v", err)
	}
	updated, err := st.UpdateVM(vm.ID, model.CreateVMRequest{
		Name: vm.Name, NodeID: "node-real", GPUID: "node-real-gpu0",
		VCPUs: 2, MemoryMB: 1024, VramMB: 512, DiskGB: 10, Image: "gpuvm-root.ext4",
	})
	if err != nil {
		t.Fatalf("UpdateVM image: %v", err)
	}
	if updated.Image != "gpuvm-root.ext4" || updated.Status != model.VMStatusStopped || updated.Error != "" {
		t.Fatalf("image/error state not updated: %+v", updated)
	}
	if err := st.DeleteVM(vm.ID); err != nil {
		t.Fatalf("DeleteVM after stop: %v", err)
	}
}
