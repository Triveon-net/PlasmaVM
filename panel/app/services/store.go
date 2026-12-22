package services

import (
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gpuvm/gpuvm/panel/model"
	"github.com/gpuvm/gpuvm/panel/scheduler"
)

const (
	CodeNotFound            = "not_found"
	CodeConflict            = "conflict"
	CodeInvalidInput        = "invalid_input"
	CodeDemoModeDisabled    = "demo_mode_disabled"
	CodeRuntimeNotConnected = "runtime_not_connected"
)

// OpError is a service-layer error carrying an HTTP status and machine code.
type OpError struct {
	Status  int
	Code    string
	Message string
}

func (e *OpError) Error() string { return e.Message }

func opErr(status int, code, format string, args ...any) *OpError {
	return &OpError{Status: status, Code: code, Message: fmt.Sprintf(format, args...)}
}

var nodeIDPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`)

type persistedState struct {
	ClusterName string        `json:"cluster_name"`
	DemoMode    bool          `json:"demo_mode"`
	Nodes       []model.Node  `json:"nodes"`
	VMs         []model.VM    `json:"vms"`
	Events      []model.Event `json:"events"`
	NextVMID    int           `json:"next_vm_id"`
	NextEventID uint64        `json:"next_event_id"`
	NextNodeID  int           `json:"next_node_id"`
}

// Store is the control-plane state: cluster nodes, GPU inventory, VMs and events.
// It is safe for concurrent use and persists to a JSON file on mutations.
type Store struct {
	mu          sync.RWMutex
	path        string
	demoMode    bool
	nodes       map[string]*model.Node
	vms         map[string]*model.VM
	events      []model.Event
	nextVMID    int
	nextEventID uint64
	nextNodeID  int
	clusterName string
	startedAt   time.Time
	rng         *rand.Rand
	stopCh      chan struct{}
	stopOnce    sync.Once
	// pending VM lifecycle commands per node (delivered via heartbeat)
	commands      map[string][]model.VMCommand
	nextCommandID uint64
}

// StoreConfig controls store behaviour. DemoMode is an explicit opt-in:
// only in demo mode are seed data, simulated nodes, synthetic metrics and
// simulated VM lifecycles allowed. Real mode must only ever contain values
// reported by node agents / the hypervisor runtime.
type StoreConfig struct {
	Path           string
	DemoMode       bool
	StartSimulator bool
}

func envBool(key string, fallback bool) bool {
	raw := strings.ToLower(strings.TrimSpace(envLookup(key)))
	switch raw {
	case "1", "true", "yes", "on":
		return true
	case "0", "false", "no", "off":
		return false
	default:
		return fallback
	}
}

var (
	defaultStoreOnce sync.Once
	defaultStore     *Store
)

// DefaultStore returns the process-wide store used by the web controllers.
// Demo mode is opt-in via PANEL_DEMO_MODE (default: false). Real mode uses a
// separate default state file so demo data can never leak into production.
func DefaultStore() *Store {
	defaultStoreOnce.Do(func() {
		demo := envBool("PANEL_DEMO_MODE", false)
		path := os.Getenv("PANEL_STATE_PATH")
		if strings.TrimSpace(path) == "" {
			name := "panel_state.json"
			if demo {
				name = "panel_demo_state.json"
			}
			path = filepath.Join("storage", name)
		}
		cfg := StoreConfig{Path: path, DemoMode: demo, StartSimulator: true}
		st, err := NewStore(cfg)
		if err != nil {
			fmt.Fprintf(os.Stderr, "gpuvm: could not load state %q (%v); using in-memory state\n", path, err)
			cfg.Path = ""
			st, _ = NewStore(cfg)
		}
		defaultStore = st
	})
	return defaultStore
}

// NewStore loads state from cfg.Path. In demo mode it seeds demo state when the
// file is missing and starts the simulator; in real mode it starts empty and
// only real node-agent/hypervisor data is accepted. Demo and real state files
// are never mixed.
func NewStore(cfg StoreConfig) (*Store, error) {
	now := time.Now().UTC()
	s := &Store{
		path:        cfg.Path,
		demoMode:    cfg.DemoMode,
		nodes:       map[string]*model.Node{},
		vms:         map[string]*model.VM{},
		nextVMID:    101,
		nextEventID: 1,
		nextNodeID:  1,
		clusterName: envOr("CLUSTER_NAME", "gpuvm-cluster"),
		startedAt:   now,
		rng:         rand.New(rand.NewSource(now.UnixNano())),
		stopCh:      make(chan struct{}),
		commands:    map[string][]model.VMCommand{},
	}

	loaded := false
	if cfg.Path != "" {
		if raw, err := os.ReadFile(cfg.Path); err == nil {
			var p persistedState
			if err := json.Unmarshal(raw, &p); err != nil {
				return nil, fmt.Errorf("parse persisted state: %w", err)
			}
			// Never load demo state into real mode or vice versa.
			if p.DemoMode != cfg.DemoMode {
				loaded = false
			} else {
				if p.ClusterName != "" {
					s.clusterName = p.ClusterName
				}
				for i := range p.Nodes {
					n := p.Nodes[i]
					if n.GPUs == nil {
						n.GPUs = []model.GPU{}
					}
					s.nodes[n.ID] = &n
				}
				for i := range p.VMs {
					v := p.VMs[i]
					if v.Console == nil {
						v.Console = []string{}
					}
					s.vms[v.ID] = &v
				}
				s.events = p.Events
				s.nextVMID = p.NextVMID
				s.nextEventID = p.NextEventID
				s.nextNodeID = p.NextNodeID
				loaded = true
			}
		} else if !errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("read persisted state: %w", err)
		}
	}

	s.mu.Lock()
	if !loaded && cfg.DemoMode {
		s.seedLocked(now)
	} else if loaded {
		s.recoverCountersLocked()
		s.recomputeLocked()
	} else {
		s.recomputeLocked()
	}
	s.mu.Unlock()

	if cfg.StartSimulator {
		go s.runSimulator()
	}
	return s, nil
}

func (s *Store) recoverCountersLocked() {
	for id := range s.nodes {
		if n, ok := parseSuffix(id, "node-sim-"); ok && n >= s.nextNodeID {
			s.nextNodeID = n + 1
		}
	}
	for id := range s.vms {
		if n, ok := parseSuffix(id, "vm-"); ok && n >= s.nextVMID {
			s.nextVMID = n + 1
		}
	}
	if s.nextVMID == 0 {
		s.nextVMID = 1
	}
	if s.nextNodeID == 0 {
		s.nextNodeID = 1
	}
	if len(s.events) > 0 {
		maxID := uint64(0)
		for _, ev := range s.events {
			if ev.ID > maxID {
				maxID = ev.ID
			}
		}
		if maxID >= s.nextEventID {
			s.nextEventID = maxID + 1
		}
	}
}

func parseSuffix(id, prefix string) (int, bool) {
	if !strings.HasPrefix(id, prefix) {
		return 0, false
	}
	n, err := strconv.Atoi(strings.TrimPrefix(id, prefix))
	if err != nil {
		return 0, false
	}
	return n, true
}

// Close stops the simulator goroutine.
func (s *Store) Close() {
	s.stopOnce.Do(func() { close(s.stopCh) })
}

// ---------- Seed data ----------

func (s *Store) seedLocked(now time.Time) {
	s.nodes["node-1"] = &model.Node{
		ID: "node-1", Name: "gpu-node-01", Address: "10.10.0.11", Version: "0.1.0-dev",
		Status: model.NodeStatusOnline, Simulated: true,
		LastSeen: now, RegisteredAt: now.Add(-48 * time.Hour), UptimeSec: 172800,
		CPUPercent: 17.5, MemUsedMB: 12288, MemTotalMB: 65536,
		GPUs: []model.GPU{
			{
				ID: "node-1-gpu0", NodeID: "node-1", Index: 0, Name: "NVIDIA GeForce RTX 2060",
				PCIBus: "0000:01:00.0", ComputeCapability: "7.5", SMCount: 30, Cores: 1920,
				VramTotalMB: 6144, UtilizationPct: 14, TempC: 41, PowerW: 29, Status: model.GPUStatusReady,
			},
			{
				ID: "node-1-gpu1", NodeID: "node-1", Index: 1, Name: "NVIDIA GeForce RTX 3060",
				PCIBus: "0000:02:00.0", ComputeCapability: "8.6", SMCount: 28, Cores: 3584,
				VramTotalMB: 12288, UtilizationPct: 6, TempC: 37, PowerW: 24, Status: model.GPUStatusReady,
			},
		},
	}
	s.nodes["node-2"] = &model.Node{
		ID: "node-2", Name: "gpu-node-02", Address: "10.10.0.12", Version: "0.1.0-dev",
		Status: model.NodeStatusOnline, Simulated: true,
		LastSeen: now, RegisteredAt: now.Add(-24 * time.Hour), UptimeSec: 86400,
		CPUPercent: 22.0, MemUsedMB: 24576, MemTotalMB: 131072,
		GPUs: []model.GPU{
			{
				ID: "node-2-gpu0", NodeID: "node-2", Index: 0, Name: "NVIDIA GeForce RTX 4090",
				PCIBus: "0000:01:00.0", ComputeCapability: "8.9", SMCount: 128, Cores: 16384,
				VramTotalMB: 24576, UtilizationPct: 11, TempC: 44, PowerW: 68, Status: model.GPUStatusReady,
			},
		},
	}
	offlineSeen := now.Add(-6 * time.Hour)
	s.nodes["node-3"] = &model.Node{
		ID: "node-3", Name: "gpu-node-03", Address: "10.10.0.13", Version: "0.1.0-dev",
		Status: model.NodeStatusOffline, Simulated: false,
		LastSeen: offlineSeen, RegisteredAt: offlineSeen.Add(-72 * time.Hour), UptimeSec: 0,
		CPUPercent: 0, MemUsedMB: 0, MemTotalMB: 65536,
		GPUs: []model.GPU{
			{
				ID: "node-3-gpu0", NodeID: "node-3", Index: 0, Name: "NVIDIA RTX A5000",
				PCIBus: "0000:01:00.0", ComputeCapability: "8.6", SMCount: 64, Cores: 8192,
				VramTotalMB: 24576, UtilizationPct: 0, TempC: 0, PowerW: 0, Status: model.GPUStatusReady,
			},
		},
	}

	s.vms["vm-101"] = &model.VM{
		ID: "vm-101", Name: "ubuntu-dev", NodeID: "node-1", GPUID: "node-1-gpu0",
		VCPUs: 4, MemoryMB: 4096, VramMB: 2048, DiskGB: 40, Image: "ubuntu-24.04-arm64.ext4",
		Status: model.VMStatusRunning, IP: "10.42.0.103", MAC: "52:54:00:00:00:65",
		Network: "vmbr0", Description: "Ubuntu 24.04 ARM64 development VM on RTX 2060",
		BootCount: 1, ThroughputMips: 5.1, CPUPercent: 74,
		CreatedAt: now.Add(-20 * time.Hour), UpdatedAt: now.Add(-2 * time.Hour),
	}
	s.vms["vm-102"] = &model.VM{
		ID: "vm-102", Name: "ubuntu-net", NodeID: "node-2", GPUID: "node-2-gpu0",
		VCPUs: 8, MemoryMB: 8192, VramMB: 4096, DiskGB: 60, Image: "ubuntu-24.04-arm64.ext4",
		Status: model.VMStatusRunning, IP: "10.42.0.104", MAC: "52:54:00:00:00:66",
		Network: "vmbr0", Description: "Ubuntu 24.04 ARM64 network / gateway test VM",
		BootCount: 2, ThroughputMips: 10.4, CPUPercent: 81,
		CreatedAt: now.Add(-12 * time.Hour), UpdatedAt: now.Add(-45 * time.Minute),
	}
	s.vms["vm-103"] = &model.VM{
		ID: "vm-103", Name: "arm64-build", NodeID: "node-1", GPUID: "node-1-gpu1",
		VCPUs: 16, MemoryMB: 16384, VramMB: 8192, DiskGB: 120, Image: "debian-12-arm64.ext4",
		Status: model.VMStatusStopped, MAC: "52:54:00:00:00:67",
		Network: "vmbr0", Description: "ARM64 build box (stopped)",
		ThroughputMips: 0, CPUPercent: 0,
		CreatedAt: now.Add(-6 * time.Hour), UpdatedAt: now.Add(-1 * time.Hour),
	}
	s.vms["vm-104"] = &model.VM{
		ID: "vm-104", Name: "edge-node", NodeID: "node-3", GPUID: "node-3-gpu0",
		VCPUs: 4, MemoryMB: 2048, VramMB: 1024, DiskGB: 20, Image: "alpine-3.20-arm64.ext4",
		Status: model.VMStatusStopped, MAC: "52:54:00:00:00:68",
		Network: "vmbr0", Description: "Test VM on an offline node",
		ThroughputMips: 0, CPUPercent: 0,
		CreatedAt: now.Add(-3 * time.Hour), UpdatedAt: now.Add(-3 * time.Hour),
	}
	s.nextVMID = 105

	s.seedConsoleLocked(s.vms["vm-101"])
	s.seedConsoleLocked(s.vms["vm-102"])
	s.seedConsoleLocked(s.vms["vm-103"])
	s.seedConsoleLocked(s.vms["vm-104"])

	s.addEventAtLocked(now.Add(-48*time.Hour), model.EventLevelInfo, "node.register", model.EventStatusOK,
		"Node gpu-node-01 registered with 2 GPUs (RTX 2060, RTX 3060)", "node-1", "", "")
	s.addEventAtLocked(now.Add(-24*time.Hour), model.EventLevelInfo, "node.register", model.EventStatusOK,
		"Node gpu-node-02 registered with 1 GPU (RTX 4090)", "node-2", "", "")
	s.addEventAtLocked(now.Add(-20*time.Hour), model.EventLevelInfo, "vm.start", model.EventStatusOK,
		`VM "ubuntu-dev" started on gpu-node-01 / RTX 2060`, "node-1", "node-1-gpu0", "vm-101")
	s.addEventAtLocked(now.Add(-6*time.Hour), model.EventLevelWarn, "node.offline", model.EventStatusFailed,
		"Node gpu-node-03 missed heartbeats and went offline", "node-3", "", "")
	s.addEventAtLocked(now.Add(-45*time.Minute), model.EventLevelInfo, "vm.reboot", model.EventStatusOK,
		`VM "ubuntu-net" rebooted on gpu-node-02 / RTX 4090`, "node-2", "node-2-gpu0", "vm-102")
	s.addEventAtLocked(now.Add(-10*time.Minute), model.EventLevelInfo, "scheduler.reject", model.EventStatusFailed,
		"Scheduler rejected VM request: 20000 vCPUs exceed RTX 2060 core capacity (1920)", "node-1", "node-1-gpu0", "")

	s.recomputeLocked()
}

func (s *Store) seedConsoleLocked(vm *model.VM) {
	lines := []string{
		"[gpuvm] VM " + vm.ID + " (" + vm.Name + ")\n",
		fmt.Sprintf("[gpuvm] pinned to GPU %s - %d vCPUs allocated (1 vCPU = 1 CUDA thread)\n", vm.GPUID, vm.VCPUs),
		fmt.Sprintf("[gpuvm] guest RAM: %d MB in host RAM (zero-copy mapped)\n", vm.MemoryMB),
	}
	if vm.Status == model.VMStatusRunning {
		lines = append(lines,
			"[gpuvm] guest running (simulated console - hypervisor core is under construction)\n",
			"[    0.000000] Linux version 6.8.0-gpuvm-generic (aarch64)\n",
			"[    0.000000] Machine model: GPUVM arm64 virt\n",
			"[    0.000000] Virtio blk: root=/dev/vda  virtio-net: vmbr0\n",
		)
	} else {
		lines = append(lines, "[gpuvm] VM is stopped\n")
	}
	vm.Console = lines
}

// ---------- Simulation ----------

func (s *Store) runSimulator() {
	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-s.stopCh:
			return
		case now := <-ticker.C:
			s.tickSimulation(now.UTC())
		}
	}
}

func (s *Store) tickSimulation(now time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()

	persistNeeded := false
	for _, n := range s.nodes {
		if !n.Simulated {
			// Real nodes are marked offline when heartbeats stop (both modes).
			if n.Status == model.NodeStatusOnline && now.Sub(n.LastSeen) > 15*time.Second {
				n.Status = model.NodeStatusOffline
				n.CPUPercent = 0
				for i := range n.GPUs {
					n.GPUs[i].UtilizationPct = 0
				}
				s.addEventAtLocked(now, model.EventLevelWarn, "node.offline", model.EventStatusFailed,
					fmt.Sprintf("Node %s missed heartbeats and went offline", n.Name), n.ID, "", "")
				persistNeeded = true
			}
			continue
		}
		// Simulated nodes and synthetic metrics exist only in explicit demo mode.
		if !s.demoMode || n.Status != model.NodeStatusOnline {
			continue
		}

		n.LastSeen = now
		n.UptimeSec += 2
		n.CPUPercent = clamp(n.CPUPercent+(s.rng.Float64()*8-4), 2, 95)
		n.MemUsedMB = int(clamp(float64(n.MemUsedMB)+s.rng.Float64()*128-64, 1024, float64(n.MemTotalMB)*0.85))

		runningByGPU := map[string]int{}
		for _, vm := range s.vms {
			if vm.NodeID != n.ID {
				continue
			}
			if vm.Status == model.VMStatusRunning {
				runningByGPU[vm.GPUID]++
				vm.ThroughputMips = float64(vm.VCPUs) * (1.05 + s.rng.Float64()*0.35)
				vm.CPUPercent = clamp(55+s.rng.Float64()*40, 5, 99)
			} else {
				vm.ThroughputMips = 0
				vm.CPUPercent = 0
			}
		}

		for i := range n.GPUs {
			g := &n.GPUs[i]
			loadPct := 0.0
			if g.Cores > 0 {
				loadPct = float64(g.CoresUsed) / float64(g.Cores) * 100
			}
			target := 3 + loadPct*6 + float64(runningByGPU[g.ID])*12
			if target > 98 {
				target = 98
			}
			g.UtilizationPct = clamp(g.UtilizationPct+(target-g.UtilizationPct)*0.25+(s.rng.Float64()*4-2), 0, 100)
			tempTarget := 35 + g.UtilizationPct*0.38
			g.TempC = clamp(g.TempC+(tempTarget-g.TempC)*0.2+(s.rng.Float64()*1.2-0.6), 25, 92)
			powerTarget := 18 + g.UtilizationPct*1.35
			g.PowerW = clamp(g.PowerW+(powerTarget-g.PowerW)*0.25+(s.rng.Float64()*2-1), 10, 450)
		}
	}

	s.recomputeLocked()
	if persistNeeded {
		s.persistLocked()
	}
}

func clamp(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// ---------- Derived state ----------

func (s *Store) recomputeLocked() {
	for _, n := range s.nodes {
		n.GPUCount = len(n.GPUs)
		n.VMCount = 0
		n.RunningVMs = 0
		for i := range n.GPUs {
			g := &n.GPUs[i]
			g.CoresUsed = 0
			g.VramUsedMB = 0
			g.VMIDs = []string{}
			g.VMCount = 0
		}
	}

	for _, vm := range s.vms {
		n, ok := s.nodes[vm.NodeID]
		if !ok {
			continue
		}
		n.VMCount++
		if vm.Status == model.VMStatusRunning {
			n.RunningVMs++
		}
		for i := range n.GPUs {
			g := &n.GPUs[i]
			if g.ID == vm.GPUID {
				g.CoresUsed += vm.VCPUs
				g.VramUsedMB += vm.VramMB
				g.VMIDs = append(g.VMIDs, vm.ID)
				g.VMCount++
				break
			}
		}
		if vm.Status != model.VMStatusRunning {
			vm.ThroughputMips = 0
			vm.CPUPercent = 0
			vm.GPUPercent = 0
			vm.GPUMemMB = 0
			vm.RAMUsedMB = 0
			vm.DiskReadBps = 0
			vm.DiskWriteBps = 0
		} else if s.demoMode && vm.ThroughputMips <= 0 {
			// Never synthesise VM metrics in real mode; they must come from the hypervisor.
			vm.ThroughputMips = float64(vm.VCPUs) * 1.2
			vm.CPUPercent = 70
		}
	}

	for _, n := range s.nodes {
		for i := range n.GPUs {
			g := &n.GPUs[i]
			sort.Strings(g.VMIDs)
			g.CoresFree = g.Cores - g.CoresUsed
			if g.CoresFree < 0 {
				g.CoresFree = 0
			}
			g.VramFreeMB = g.VramTotalMB - g.VramUsedMB
			if g.VramFreeMB < 0 {
				g.VramFreeMB = 0
			}
		}
	}
}

func cloneNode(n *model.Node) model.Node {
	c := *n
	c.Images = append([]string{}, n.Images...)
	c.GPUs = make([]model.GPU, len(n.GPUs))
	for i, g := range n.GPUs {
		cg := g
		cg.VMIDs = append([]string{}, g.VMIDs...)
		c.GPUs[i] = cg
	}
	return c
}

func cloneVM(v *model.VM) model.VM {
	c := *v
	c.Console = append([]string{}, v.Console...)
	return c
}

// State returns a deep-copied snapshot of the whole cluster state for the panel.
func (s *Store) State() model.State {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.recomputeLocked()
	now := time.Now().UTC()

	nodes := make([]model.Node, 0, len(s.nodes))
	for _, n := range s.nodes {
		nodes = append(nodes, cloneNode(n))
	}
	sort.Slice(nodes, func(i, j int) bool { return nodes[i].ID < nodes[j].ID })

	vms := make([]model.VM, 0, len(s.vms))
	for _, v := range s.vms {
		vms = append(vms, cloneVM(v))
	}
	sort.Slice(vms, func(i, j int) bool { return vms[i].ID < vms[j].ID })

	events := make([]model.Event, 0, len(s.events))
	for i := len(s.events) - 1; i >= 0 && len(events) < 200; i-- {
		events = append(events, s.events[i])
	}

	ov := model.Overview{
		NodesTotal: len(nodes),
		VMsTotal:   len(vms),
	}
	throughput := 0.0
	exitRate := 0.0
	for _, n := range nodes {
		if n.Status == model.NodeStatusOnline {
			ov.NodesOnline++
		}
		for _, g := range n.GPUs {
			ov.GPUsTotal++
			ov.CoresTotal += g.Cores
			ov.CoresUsed += g.CoresUsed
			ov.VramTotalMB += g.VramTotalMB
			ov.VramUsedMB += g.VramUsedMB
		}
	}
	for _, vm := range vms {
		switch vm.Status {
		case model.VMStatusRunning:
			ov.VMsRunning++
			throughput += vm.ThroughputMips
			if s.demoMode {
				exitRate += float64(vm.VCPUs) * 37.5
			}
		case model.VMStatusStopped:
			ov.VMsStopped++
		case model.VMStatusPaused:
			ov.VMsPaused++
		}
	}
	ov.CoresFree = ov.CoresTotal - ov.CoresUsed
	if ov.CoresFree < 0 {
		ov.CoresFree = 0
	}
	ov.ThroughputMips = throughput
	ov.ExitRate = exitRate

	return model.State{
		Cluster: model.ClusterInfo{
			Name:           s.clusterName,
			Version:        "0.1.0-dev",
			Mode:           "coordinator",
			DemoMode:       s.demoMode,
			Time:           now,
			UptimeSec:      uint64(time.Since(s.startedAt).Seconds()),
			ThroughputMips: throughput,
			ExitRate:       exitRate,
		},
		Overview: ov,
		Nodes:    nodes,
		VMs:      vms,
		Events:   events,
	}
}

// ---------- Events ----------

func (s *Store) addEventAtLocked(t time.Time, level, kind, status, message, nodeID, gpuID, vmID string) model.Event {
	ev := model.Event{
		ID:      s.nextEventID,
		Time:    t.UTC(),
		Level:   level,
		Kind:    kind,
		Message: message,
		NodeID:  nodeID,
		GPUID:   gpuID,
		VMID:    vmID,
		Status:  status,
	}
	s.nextEventID++
	s.events = append(s.events, ev)
	if len(s.events) > 500 {
		s.events = s.events[len(s.events)-500:]
	}
	return ev
}

func (s *Store) appendConsoleLocked(vm *model.VM, t time.Time, lines ...string) {
	stamp := t.UTC().Format("15:04:05")
	for _, line := range lines {
		vm.Console = append(vm.Console, "["+stamp+"] "+line+"\n")
	}
	if len(vm.Console) > 120 {
		vm.Console = vm.Console[len(vm.Console)-120:]
	}
}

// VMSnapshot returns a copy of one VM and its node without recomputing the
// whole cluster (used by the live WebSocket stream).
func (s *Store) VMSnapshot(id string) (model.VM, model.Node, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	vm, ok := s.vms[id]
	if !ok {
		return model.VM{}, model.Node{}, false
	}
	var node model.Node
	if n, ok := s.nodes[vm.NodeID]; ok {
		node = cloneNode(n)
	}
	return cloneVM(vm), node, true
}

// QueueConsoleInput queues raw serial input for a node agent. It is the
// fallback path when the node's local API is not directly reachable.
func (s *Store) QueueConsoleInput(vmID, data string) error {
	if data == "" {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	vm, ok := s.vms[vmID]
	if !ok {
		return opErr(http.StatusNotFound, CodeNotFound, "VM %q not found", vmID)
	}
	queue := s.commands[vm.NodeID]
	if len(queue) > 512 {
		return opErr(http.StatusTooManyRequests, "queue_full", "node %q command queue is full", vm.NodeID)
	}
	s.nextCommandID++
	queue = append(queue, model.VMCommand{
		ID: s.nextCommandID, VMID: vmID, Action: "console_input", Input: data,
	})
	s.commands[vm.NodeID] = queue
	return nil
}

// ---------- Persistence ----------

func (s *Store) persistLocked() {
	if s.path == "" {
		return
	}
	p := persistedState{
		ClusterName: s.clusterName,
		DemoMode:    s.demoMode,
		Nodes:       make([]model.Node, 0, len(s.nodes)),
		VMs:         make([]model.VM, 0, len(s.vms)),
		Events:      append([]model.Event{}, s.events...),
		NextVMID:    s.nextVMID,
		NextEventID: s.nextEventID,
		NextNodeID:  s.nextNodeID,
	}
	for _, n := range s.nodes {
		p.Nodes = append(p.Nodes, cloneNode(n))
	}
	sort.Slice(p.Nodes, func(i, j int) bool { return p.Nodes[i].ID < p.Nodes[j].ID })
	for _, v := range s.vms {
		p.VMs = append(p.VMs, cloneVM(v))
	}
	sort.Slice(p.VMs, func(i, j int) bool { return p.VMs[i].ID < p.VMs[j].ID })

	raw, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "gpuvm: marshal state: %v\n", err)
		return
	}
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "gpuvm: create state dir: %v\n", err)
		return
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		fmt.Fprintf(os.Stderr, "gpuvm: write state: %v\n", err)
		return
	}
	if err := os.Rename(tmp, s.path); err != nil {
		fmt.Fprintf(os.Stderr, "gpuvm: rename state: %v\n", err)
	}
}

// ---------- VM operations ----------

func (s *Store) placementSlicesLocked() ([]model.Node, []model.VM) {
	nodes := make([]model.Node, 0, len(s.nodes))
	for _, n := range s.nodes {
		nodes = append(nodes, cloneNode(n))
	}
	sort.Slice(nodes, func(i, j int) bool { return nodes[i].ID < nodes[j].ID })
	vms := make([]model.VM, 0, len(s.vms))
	for _, v := range s.vms {
		vms = append(vms, cloneVM(v))
	}
	return nodes, vms
}

func validateVMInput(req model.CreateVMRequest) error {
	if strings.TrimSpace(req.Name) == "" {
		return opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "name is required")
	}
	if len(req.Name) > 80 {
		return opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "name must be at most 80 characters")
	}
	if req.DiskGB > 0 && req.DiskGB < 1 {
		return opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "disk_gb must be positive")
	}
	if req.VramMB < 128 {
		return opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "vram_mb must be at least 128")
	}
	return nil
}

func (s *Store) vmMACLocked(id string) string {
	num, _ := parseSuffix(id, "vm-")
	return fmt.Sprintf("52:54:00:%02x:%02x:%02x", (num>>16)&0xff, (num>>8)&0xff, num&0xff)
}

func (s *Store) vmIPLocked(id string) string {
	num, _ := parseSuffix(id, "vm-")
	return fmt.Sprintf("10.42.0.%d", (num%250)+2)
}

// CreateVM validates placement (node online, one GPU, cores/VRAM limits) and stores a stopped VM.
// In real mode the VM is a description only: it is executed by the node agent on the
// selected host/GPU, which reports real state and telemetry via heartbeats.
func (s *Store) CreateVM(req model.CreateVMRequest) (model.VM, error) {
	if err := validateVMInput(req); err != nil {
		return model.VM{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	nodes, vms := s.placementSlicesLocked()
	err := scheduler.ValidatePlacement(scheduler.PlacementRequest{
		NodeID:            req.NodeID,
		GPUID:             req.GPUID,
		VCPUs:             req.VCPUs,
		MemoryMB:          req.MemoryMB,
		VramMB:            req.VramMB,
		RequireNodeOnline: true,
	}, nodes, vms)
	if err != nil {
		return model.VM{}, err
	}

	now := time.Now().UTC()
	id := fmt.Sprintf("vm-%d", s.nextVMID)
	s.nextVMID++

	image := strings.TrimSpace(req.Image)
	if image == "" {
		image = "ubuntu-24.04-arm64.ext4"
	}
	disk := req.DiskGB
	if disk <= 0 {
		disk = 20
	}
	vm := &model.VM{
		ID: id, Name: strings.TrimSpace(req.Name), NodeID: req.NodeID, GPUID: req.GPUID,
		VCPUs: req.VCPUs, MemoryMB: req.MemoryMB, VramMB: req.VramMB, DiskGB: disk,
		Image: image, Status: model.VMStatusStopped, MAC: s.vmMACLocked(id),
		Network: "vmbr0", Description: strings.TrimSpace(req.Description),
		Console:   []string{},
		CreatedAt: now, UpdatedAt: now,
	}
	gpuName := req.GPUID
	if n, ok := s.nodes[req.NodeID]; ok {
		for _, g := range n.GPUs {
			if g.ID == req.GPUID {
				gpuName = g.Name
				break
			}
		}
	}
	s.appendConsoleLocked(vm, now,
		fmt.Sprintf("[gpuvm] VM %s created (stopped) - pinned to GPU %s (%s)", vm.ID, vm.GPUID, gpuName),
		fmt.Sprintf("[gpuvm] max vCPUs for this VM is bounded by the GPU core count"),
	)
	if !s.demoMode {
		vm.Console = []string{}
	}
	s.vms[id] = vm
	s.addEventAtLocked(now, model.EventLevelInfo, "vm.create", model.EventStatusOK,
		fmt.Sprintf("VM %q created on %s / %s (%d vCPUs, %d MB RAM, %d MB VRAM)",
			vm.Name, req.NodeID, vm.GPUID, vm.VCPUs, vm.MemoryMB, vm.VramMB),
		vm.NodeID, vm.GPUID, vm.ID)
	s.recomputeLocked()
	s.persistLocked()
	return cloneVM(vm), nil
}

// UpdateVM edits a VM. Placement fields can only change while the VM is stopped.
func (s *Store) UpdateVM(id string, req model.CreateVMRequest) (model.VM, error) {
	if err := validateVMInput(req); err != nil {
		return model.VM{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	vm, ok := s.vms[id]
	if !ok {
		return model.VM{}, opErr(http.StatusNotFound, CodeNotFound, "VM %q not found", id)
	}
	nodes, vms := s.placementSlicesLocked()
	if err := scheduler.ValidateUpdate(*vm, scheduler.PlacementRequest{
		NodeID:            req.NodeID,
		GPUID:             req.GPUID,
		VCPUs:             req.VCPUs,
		MemoryMB:          req.MemoryMB,
		VramMB:            req.VramMB,
		ExcludeVMID:       vm.ID,
		RequireNodeOnline: false,
	}, nodes, vms); err != nil {
		return model.VM{}, err
	}

	now := time.Now().UTC()
	vm.Name = strings.TrimSpace(req.Name)
	vm.NodeID = req.NodeID
	vm.GPUID = req.GPUID
	vm.VCPUs = req.VCPUs
	vm.MemoryMB = req.MemoryMB
	vm.VramMB = req.VramMB
	if req.DiskGB > 0 {
		vm.DiskGB = req.DiskGB
	}
	if strings.TrimSpace(req.Image) != "" {
		vm.Image = strings.TrimSpace(req.Image)
	}
	vm.Description = strings.TrimSpace(req.Description)
	if vm.Status == model.VMStatusError {
		// A failed start left no running process; after fixing the config the VM
		// is ready to be started again.
		vm.Status = model.VMStatusStopped
		vm.Error = ""
	}
	vm.UpdatedAt = now
	if s.demoMode {
		s.appendConsoleLocked(vm, now,
			fmt.Sprintf("[gpuvm] VM configuration updated (GPU %s, %d vCPUs, %d MB RAM)", vm.GPUID, vm.VCPUs, vm.MemoryMB))
	}
	s.addEventAtLocked(now, model.EventLevelInfo, "vm.update", model.EventStatusOK,
		fmt.Sprintf("VM %q updated (%d vCPUs, GPU %s)", vm.Name, vm.VCPUs, vm.GPUID),
		vm.NodeID, vm.GPUID, vm.ID)
	s.recomputeLocked()
	s.persistLocked()
	return cloneVM(vm), nil
}

// ActionVM performs start, stop, reboot or kill. In real mode the action is
// validated against the placement invariants and queued for the node agent,
// which starts/stops the actual gpuvm process and reports real state back.
func (s *Store) ActionVM(id, action string) (model.VM, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	vm, ok := s.vms[id]
	if !ok {
		return model.VM{}, opErr(http.StatusNotFound, CodeNotFound, "VM %q not found", id)
	}
	if err := scheduler.ValidateAction(*vm, action); err != nil {
		return model.VM{}, err
	}
	now := time.Now().UTC()

	if action == "start" {
		nodes, vms := s.placementSlicesLocked()
		if err := scheduler.ValidatePlacement(scheduler.PlacementRequest{
			NodeID:            vm.NodeID,
			GPUID:             vm.GPUID,
			VCPUs:             vm.VCPUs,
			MemoryMB:          vm.MemoryMB,
			VramMB:            vm.VramMB,
			ExcludeVMID:       vm.ID,
			RequireNodeOnline: true,
		}, nodes, vms); err != nil {
			return model.VM{}, err
		}
	}

	gpuName := vm.GPUID
	nodeName := vm.NodeID
	if n, ok := s.nodes[vm.NodeID]; ok {
		nodeName = n.Name
		for _, g := range n.GPUs {
			if g.ID == vm.GPUID {
				gpuName = g.Name
				break
			}
		}
	}

	if !s.demoMode {
		// Real runtime path: queue the command for the node agent and mark the
		// VM as transitioning. No synthetic metrics/console are written.
		var nextStatus string
		switch action {
		case "start":
			nextStatus = model.VMStatusStarting
		case "stop", "kill":
			nextStatus = model.VMStatusStopping
		case "reboot":
			nextStatus = model.VMStatusStarting
		}
		vm.Status = nextStatus
		vm.Error = ""
		vm.UpdatedAt = now
		cmd := model.VMCommand{ID: s.nextCommandID + 1, VMID: vm.ID, Action: action,
			VCPUs: vm.VCPUs, MemoryMB: vm.MemoryMB, DiskGB: vm.DiskGB,
			Image: vm.Image, MAC: vm.MAC, GPUID: vm.GPUID}
		s.nextCommandID = cmd.ID
		s.commands[vm.NodeID] = append(s.commands[vm.NodeID], cmd)
		s.addEventAtLocked(now, model.EventLevelInfo, "vm."+action, model.EventStatusOK,
			fmt.Sprintf("VM %q %s requested on %s / %s (GPU %s)", vm.Name, action, vm.NodeID, nodeName, gpuName),
			vm.NodeID, vm.GPUID, vm.ID)
		s.recomputeLocked()
		s.persistLocked()
		return cloneVM(vm), nil
	}

	switch action {
	case "start":
		vm.Status = model.VMStatusRunning
		vm.BootCount++
		if vm.IP == "" {
			vm.IP = s.vmIPLocked(vm.ID)
		}
		vm.ThroughputMips = float64(vm.VCPUs) * 1.2
		vm.CPUPercent = 70
		s.appendConsoleLocked(vm, now,
			fmt.Sprintf("[gpuvm] start request - node %s, GPU %s (%s)", nodeName, vm.GPUID, gpuName),
			fmt.Sprintf("[gpuvm] starting %d vCPU thread(s) on one GPU (1 vCPU = 1 CUDA thread)", vm.VCPUs),
			fmt.Sprintf("[gpuvm] guest RAM: %d MB in host RAM (zero-copy mapped)", vm.MemoryMB),
			"[gpuvm] guest running (simulated console - hypervisor core is under construction)",
		)
		s.addEventAtLocked(now, model.EventLevelInfo, "vm.start", model.EventStatusOK,
			fmt.Sprintf("VM %q started on %s / %s (GPU %s, %d vCPUs)", vm.Name, vm.NodeID, gpuName, vm.GPUID, vm.VCPUs),
			vm.NodeID, vm.GPUID, vm.ID)
	case "stop":
		vm.Status = model.VMStatusStopped
		vm.IP = ""
		vm.ThroughputMips = 0
		vm.CPUPercent = 0
		s.appendConsoleLocked(vm, now, "[gpuvm] stop request - guest stopped cleanly (simulated)")
		s.addEventAtLocked(now, model.EventLevelInfo, "vm.stop", model.EventStatusOK,
			fmt.Sprintf("VM %q stopped", vm.Name), vm.NodeID, vm.GPUID, vm.ID)
	case "reboot":
		vm.BootCount++
		vm.ThroughputMips = float64(vm.VCPUs) * 1.2
		vm.CPUPercent = 70
		s.appendConsoleLocked(vm, now, "[gpuvm] reboot request - restarting guest (simulated)")
		s.addEventAtLocked(now, model.EventLevelInfo, "vm.reboot", model.EventStatusOK,
			fmt.Sprintf("VM %q rebooted on %s / %s", vm.Name, vm.NodeID, gpuName),
			vm.NodeID, vm.GPUID, vm.ID)
	case "kill":
		vm.Status = model.VMStatusStopped
		vm.IP = ""
		vm.ThroughputMips = 0
		vm.CPUPercent = 0
		s.appendConsoleLocked(vm, now, "[gpuvm] force kill - vCPU threads terminated (simulated)")
		s.addEventAtLocked(now, model.EventLevelWarn, "vm.kill", model.EventStatusOK,
			fmt.Sprintf("VM %q killed", vm.Name), vm.NodeID, vm.GPUID, vm.ID)
	}
	vm.UpdatedAt = now
	s.recomputeLocked()
	s.persistLocked()
	return cloneVM(vm), nil
}

func (s *Store) DeleteVM(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	vm, ok := s.vms[id]
	if !ok {
		return opErr(http.StatusNotFound, CodeNotFound, "VM %q not found", id)
	}
	if vm.Status == model.VMStatusRunning || vm.Status == model.VMStatusPaused ||
		vm.Status == model.VMStatusStarting || vm.Status == model.VMStatusStopping {
		return opErr(http.StatusConflict, CodeConflict, "VM %q must be stopped before deletion", vm.Name)
	}
	delete(s.vms, id)
	now := time.Now().UTC()
	s.addEventAtLocked(now, model.EventLevelInfo, "vm.delete", model.EventStatusOK,
		fmt.Sprintf("VM %q (%s) deleted", vm.Name, vm.ID), vm.NodeID, vm.GPUID, vm.ID)
	s.recomputeLocked()
	s.persistLocked()
	return nil
}

// ---------- Cluster / node operations ----------

// RegisterNode upserts a node and its GPU inventory (called by node agents).
func (s *Store) RegisterNode(req model.RegisterNodeRequest) (model.Node, error) {
	req.ID = strings.TrimSpace(req.ID)
	req.Name = strings.TrimSpace(req.Name)
	if !nodeIDPattern.MatchString(req.ID) {
		return model.Node{}, opErr(http.StatusUnprocessableEntity, CodeInvalidInput,
			"id must match %s", nodeIDPattern.String())
	}
	if req.Name == "" {
		req.Name = req.ID
	}
	if len(req.GPUs) == 0 {
		return model.Node{}, opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "at least one GPU is required")
	}
	seenIndex := map[int]bool{}
	gpus := make([]model.GPU, 0, len(req.GPUs))
	for _, gr := range req.GPUs {
		if gr.Index < 0 {
			return model.Node{}, opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "gpu index must be >= 0")
		}
		if seenIndex[gr.Index] {
			return model.Node{}, opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "duplicate gpu index %d", gr.Index)
		}
		seenIndex[gr.Index] = true
		if strings.TrimSpace(gr.Name) == "" {
			return model.Node{}, opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "gpu %d: name is required", gr.Index)
		}
		if gr.Cores <= 0 {
			return model.Node{}, opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "gpu %d: cores must be > 0", gr.Index)
		}
		if gr.VramTotalMB <= 0 {
			return model.Node{}, opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "gpu %d: vram_total_mb must be > 0", gr.Index)
		}
		gpus = append(gpus, model.GPU{
			ID:                fmt.Sprintf("%s-gpu%d", req.ID, gr.Index),
			NodeID:            req.ID,
			Index:             gr.Index,
			Name:              strings.TrimSpace(gr.Name),
			PCIBus:            gr.PCIBus,
			ComputeCapability: gr.ComputeCapability,
			SMCount:           gr.SMCount,
			Cores:             gr.Cores,
			VramTotalMB:       gr.VramTotalMB,
			UtilizationPct:    0,
			TempC:             35,
			PowerW:            20,
			Status:            model.GPUStatusReady,
			VMIDs:             []string{},
		})
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	now := time.Now().UTC()
	existing := s.nodes[req.ID]

	// Ensure the new inventory can still host VMs already assigned to this node.
	alloc := map[string]struct{ vcpus, vram int }{}
	for _, vm := range s.vms {
		if vm.NodeID != req.ID {
			continue
		}
		a := alloc[vm.GPUID]
		a.vcpus += vm.VCPUs
		a.vram += vm.VramMB
		alloc[vm.GPUID] = a
	}
	newIDs := map[string]bool{}
	for i := range gpus {
		newIDs[gpus[i].ID] = true
		if a, ok := alloc[gpus[i].ID]; ok {
			if a.vcpus > gpus[i].Cores {
				return model.Node{}, opErr(http.StatusConflict, CodeConflict,
					"GPU %s has %d allocated vCPUs but the agent reports only %d cores", gpus[i].ID, a.vcpus, gpus[i].Cores)
			}
			if a.vram > gpus[i].VramTotalMB {
				return model.Node{}, opErr(http.StatusConflict, CodeConflict,
					"GPU %s has %d MB allocated VRAM but the agent reports only %d MB", gpus[i].ID, a.vram, gpus[i].VramTotalMB)
			}
			if existing != nil {
				for _, old := range existing.GPUs {
					if old.ID == gpus[i].ID && old.Status == model.GPUStatusError {
						gpus[i].Status = old.Status
					}
					if old.ID == gpus[i].ID {
						gpus[i].UtilizationPct = old.UtilizationPct
						gpus[i].TempC = old.TempC
						gpus[i].PowerW = old.PowerW
					}
				}
			}
		}
	}
	for gpuID := range alloc {
		if !newIDs[gpuID] {
			return model.Node{}, opErr(http.StatusConflict, CodeConflict,
				"cannot remove GPU %s while VMs are assigned to it", gpuID)
		}
	}

	memTotal := req.MemTotalMB
	if memTotal <= 0 {
		memTotal = 65536
	}
	n := &model.Node{
		ID:           req.ID,
		Name:         req.Name,
		Address:      req.Address,
		Version:      strings.TrimSpace(req.Version),
		Status:       model.NodeStatusOnline,
		Simulated:    false,
		LastSeen:     now,
		RegisteredAt: now,
		MemTotalMB:   memTotal,
		CPUPercent:   0,
		GPUs:         gpus,
	}
	if existing != nil {
		n.RegisteredAt = existing.RegisteredAt
		n.Simulated = false
		n.UptimeSec = existing.UptimeSec
		n.CPUPercent = existing.CPUPercent
		n.MemUsedMB = existing.MemUsedMB
		n.MemTotalMB = memTotal
		n.LastSeen = now
		n.Status = model.NodeStatusOnline
	}
	s.nodes[n.ID] = n
	s.addEventAtLocked(now, model.EventLevelInfo, "node.register", model.EventStatusOK,
		fmt.Sprintf("Node %s registered with %d GPU(s)", n.Name, len(n.GPUs)), n.ID, "", "")
	s.recomputeLocked()
	s.persistLocked()
	return cloneNode(n), nil
}

// HeartbeatNode refreshes a node's liveness and hardware metrics.
func (s *Store) HeartbeatNode(id string, hb model.HeartbeatRequest) (model.Node, error) {
	node, _, err := s.HeartbeatNodeFull(id, hb)
	return node, err
}

// HeartbeatNodeFull refreshes node liveness/metrics, applies real VM runtime
// reports from the node agent and returns queued VM lifecycle commands.
func (s *Store) HeartbeatNodeFull(id string, hb model.HeartbeatRequest) (model.Node, []model.VMCommand, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	n, ok := s.nodes[id]
	if !ok {
		return model.Node{}, nil, opErr(http.StatusNotFound, CodeNotFound, "node %q not found", id)
	}
	now := time.Now().UTC()
	wasOffline := n.Status == model.NodeStatusOffline
	n.LastSeen = now
	n.Status = model.NodeStatusOnline
	n.CPUPercent = clamp(hb.CPUPercent, 0, 100)
	if hb.MemUsedMB > 0 {
		n.MemUsedMB = hb.MemUsedMB
	}
	if hb.Images != nil {
		n.Images = append([]string{}, hb.Images...)
	}
	for _, gh := range hb.GPUs {
		for i := range n.GPUs {
			if n.GPUs[i].Index == gh.Index {
				n.GPUs[i].UtilizationPct = clamp(gh.UtilizationPct, 0, 100)
				n.GPUs[i].TempC = gh.TempC
				n.GPUs[i].PowerW = gh.PowerW
				break
			}
		}
	}
	if wasOffline {
		s.addEventAtLocked(now, model.EventLevelInfo, "node.online", model.EventStatusOK,
			fmt.Sprintf("Node %s is online again", n.Name), n.ID, "", "")
	}
	// Apply real VM state/telemetry reported by the node agent.
	for _, rep := range hb.VMs {
		vm, ok := s.vms[rep.ID]
		if !ok || vm.NodeID != id {
			continue
		}
		oldStatus := vm.Status
		status := strings.TrimSpace(rep.Status)
		switch status {
		case model.VMStatusRunning, model.VMStatusStopped, model.VMStatusPaused, model.VMStatusError:
		default:
			status = oldStatus
		}
		if status != "" {
			vm.Status = status
		}
		if rep.Mips >= 0 {
			vm.ThroughputMips = rep.Mips
		}
		vm.Steps = rep.Steps
		if rep.PC != "" {
			vm.PC = rep.PC
		}
		if rep.Backend != "" {
			vm.Backend = rep.Backend
		}
		if rep.CPUPercent > 0 {
			vm.CPUPercent = clamp(rep.CPUPercent, 0, 100)
		} else if vm.Status != model.VMStatusRunning {
			vm.CPUPercent = 0
		}
		if vm.Status == model.VMStatusRunning {
			vm.GPUPercent = clamp(rep.GPUPercent, 0, 100)
			vm.GPUMemMB = rep.GPUMemMB
			vm.RAMUsedMB = rep.RAMUsedMB
			vm.DiskReadBytes = rep.DiskReadBytes
			vm.DiskWriteBytes = rep.DiskWriteBytes
			vm.DiskReadBps = rep.DiskReadBps
			vm.DiskWriteBps = rep.DiskWriteBps
		}
		if rep.Error != "" {
			vm.Error = rep.Error
		} else if vm.Status == model.VMStatusRunning {
			vm.Error = ""
		}
		for _, line := range rep.Console {
			vm.Console = append(vm.Console, line)
		}
		if len(vm.Console) > 400 {
			vm.Console = vm.Console[len(vm.Console)-400:]
		}
		vm.UpdatedAt = now
		if vm.Status != oldStatus {
			switch vm.Status {
			case model.VMStatusRunning:
				if oldStatus != model.VMStatusRunning {
					vm.BootCount++
				}
				s.addEventAtLocked(now, model.EventLevelInfo, "vm.running", model.EventStatusOK,
					fmt.Sprintf("VM %q is running on %s (%.2f MIPS)", vm.Name, id, vm.ThroughputMips),
					vm.NodeID, vm.GPUID, vm.ID)
			case model.VMStatusStopped:
				vm.ThroughputMips = 0
				vm.CPUPercent = 0
				vm.GPUPercent = 0
				vm.GPUMemMB = 0
				vm.RAMUsedMB = 0
				vm.DiskReadBps = 0
				vm.DiskWriteBps = 0
				s.addEventAtLocked(now, model.EventLevelInfo, "vm.stopped", model.EventStatusOK,
					fmt.Sprintf("VM %q stopped", vm.Name), vm.NodeID, vm.GPUID, vm.ID)
			case model.VMStatusError:
				vm.ThroughputMips = 0
				vm.CPUPercent = 0
				vm.GPUPercent = 0
				vm.GPUMemMB = 0
				vm.RAMUsedMB = 0
				vm.DiskReadBps = 0
				vm.DiskWriteBps = 0
				s.addEventAtLocked(now, model.EventLevelError, "vm.error", model.EventStatusFailed,
					fmt.Sprintf("VM %q failed on %s: %s", vm.Name, id, vm.Error),
					vm.NodeID, vm.GPUID, vm.ID)
			}
		}
	}
	cmds := s.commands[id]
	delete(s.commands, id)
	s.recomputeLocked()
	s.persistLocked()
	return cloneNode(n), cmds, nil
}

// SimulateNode creates a simulated node with 1..8 GPUs and keeps it alive via simulator.
// It is only available in explicit demo mode; real mode accepts node agents only.
func (s *Store) SimulateNode(req model.SimulateNodeRequest) (model.Node, error) {
	if !s.demoMode {
		return model.Node{}, opErr(http.StatusForbidden, CodeDemoModeDisabled,
			"demo mode is disabled: simulated nodes are only available with PANEL_DEMO_MODE=true")
	}
	name := strings.TrimSpace(req.Name)
	if name == "" {
		return model.Node{}, opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "name is required")
	}
	if req.GPUCount == 0 {
		req.GPUCount = 1
	}
	if req.GPUCount < 1 || req.GPUCount > 8 {
		return model.Node{}, opErr(http.StatusUnprocessableEntity, CodeInvalidInput, "gpu_count must be between 1 and 8")
	}
	modelKey := req.GPUModel
	if modelKey == "" {
		modelKey = "rtx2060"
	}
	gpuName, sms, cores, vram, cc, ok := model.GPUPreset(modelKey)
	if !ok {
		return model.Node{}, opErr(http.StatusUnprocessableEntity, CodeInvalidInput,
			"unknown gpu_model %q (use rtx2060, rtx3060, rtx4090, a5000 or l4)", req.GPUModel)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now().UTC()
	id := fmt.Sprintf("node-sim-%d", s.nextNodeID)
	s.nextNodeID++

	gpus := make([]model.GPU, 0, req.GPUCount)
	for i := 0; i < req.GPUCount; i++ {
		gpus = append(gpus, model.GPU{
			ID:                fmt.Sprintf("%s-gpu%d", id, i),
			NodeID:            id,
			Index:             i,
			Name:              gpuName,
			PCIBus:            fmt.Sprintf("0000:%02x:00.0", i+1),
			ComputeCapability: cc,
			SMCount:           sms,
			Cores:             cores,
			VramTotalMB:       vram,
			UtilizationPct:    4,
			TempC:             36,
			PowerW:            22,
			Status:            model.GPUStatusReady,
			VMIDs:             []string{},
		})
	}
	n := &model.Node{
		ID:           id,
		Name:         name,
		Address:      fmt.Sprintf("10.10.1.%d", s.nextNodeID),
		Version:      "0.1.0-sim",
		Status:       model.NodeStatusOnline,
		Simulated:    true,
		LastSeen:     now,
		RegisteredAt: now,
		CPUPercent:   10,
		MemUsedMB:    2048,
		MemTotalMB:   65536,
		GPUs:         gpus,
	}
	s.nodes[id] = n
	s.addEventAtLocked(now, model.EventLevelInfo, "node.simulate", model.EventStatusOK,
		fmt.Sprintf("Simulated node %s added with %d x %s (%d cores each)", name, len(gpus), gpuName, cores),
		n.ID, "", "")
	s.recomputeLocked()
	s.persistLocked()
	return cloneNode(n), nil
}

func (s *Store) DeleteNode(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	n, ok := s.nodes[id]
	if !ok {
		return opErr(http.StatusNotFound, CodeNotFound, "node %q not found", id)
	}
	for _, vm := range s.vms {
		if vm.NodeID == id {
			return opErr(http.StatusConflict, CodeConflict,
				"node %q still has VM %q assigned; remove its VMs first", n.Name, vm.Name)
		}
	}
	delete(s.nodes, id)
	s.addEventAtLocked(time.Now().UTC(), model.EventLevelInfo, "node.remove", model.EventStatusOK,
		fmt.Sprintf("Node %s removed from cluster", n.Name), n.ID, "", "")
	s.recomputeLocked()
	s.persistLocked()
	return nil
}

// Snapshot methods used by REST API endpoints.
func (s *Store) ListNodes() []model.Node   { return s.State().Nodes }
func (s *Store) ListVMs() []model.VM       { return s.State().VMs }
func (s *Store) ListEvents() []model.Event { return s.State().Events }
