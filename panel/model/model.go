package model

import "time"

const (
	NodeStatusOnline  = "online"
	NodeStatusOffline = "offline"

	GPUStatusReady = "ready"
	GPUStatusError = "error"

	VMStatusStopped  = "stopped"
	VMStatusStarting = "starting"
	VMStatusRunning  = "running"
	VMStatusStopping = "stopping"
	VMStatusPaused   = "paused"
	VMStatusError    = "error"

	EventLevelInfo  = "info"
	EventLevelWarn  = "warn"
	EventLevelError = "error"

	EventStatusOK     = "ok"
	EventStatusFailed = "failed"
)

// GPU is one physical (or simulated) CUDA device on a node.
// Cores is the number of CUDA cores. A VM is pinned to exactly one GPU and
// can never use more vCPUs than that GPU has cores.
type GPU struct {
	ID                string   `json:"id"`
	NodeID            string   `json:"node_id"`
	Index             int      `json:"index"`
	Name              string   `json:"name"`
	PCIBus            string   `json:"pci_bus"`
	ComputeCapability string   `json:"compute_capability"`
	SMCount           int      `json:"sm_count"`
	Cores             int      `json:"cores"`
	VramTotalMB       int      `json:"vram_total_mb"`
	VramUsedMB        int      `json:"vram_used_mb"`
	CoresUsed         int      `json:"cores_used"`
	CoresFree         int      `json:"cores_free"`
	VramFreeMB        int      `json:"vram_free_mb"`
	UtilizationPct    float64  `json:"utilization_percent"`
	TempC             float64  `json:"temp_c"`
	PowerW            float64  `json:"power_w"`
	Status            string   `json:"status"`
	VMIDs             []string `json:"vm_ids"`
	VMCount           int      `json:"vm_count"`
}

// Node is a host that runs GPUVM node agents and exposes 1..N GPUs.
type Node struct {
	ID           string    `json:"id"`
	Name         string    `json:"name"`
	Address      string    `json:"address"`
	Version      string    `json:"version"`
	Status       string    `json:"status"`
	Simulated    bool      `json:"simulated"`
	LastSeen     time.Time `json:"last_seen"`
	RegisteredAt time.Time `json:"registered_at"`
	UptimeSec    uint64    `json:"uptime_sec"`
	CPUPercent   float64   `json:"cpu_percent"`
	MemUsedMB    int       `json:"mem_used_mb"`
	MemTotalMB   int       `json:"mem_total_mb"`
	GPUCount     int       `json:"gpu_count"`
	VMCount      int       `json:"vm_count"`
	RunningVMs   int       `json:"running_vms"`
	Images       []string  `json:"images"`
	GPUs         []GPU     `json:"gpus"`
}

// VM is a single-core-mapped guest VM. NodeID and GPUID pin it to one GPU.
type VM struct {
	ID             string    `json:"id"`
	Name           string    `json:"name"`
	NodeID         string    `json:"node_id"`
	GPUID          string    `json:"gpu_id"`
	VCPUs          int       `json:"vcpus"`
	MemoryMB       int       `json:"memory_mb"`
	VramMB         int       `json:"vram_mb"`
	DiskGB         int       `json:"disk_gb"`
	Image          string    `json:"image"`
	Status         string    `json:"status"`
	IP             string    `json:"ip"`
	MAC            string    `json:"mac"`
	Network        string    `json:"network"`
	Description    string    `json:"description"`
	BootCount      int       `json:"boot_count"`
	ThroughputMips float64   `json:"throughput_mips"`
	CPUPercent     float64   `json:"cpu_percent"`
	GPUPercent     float64   `json:"gpu_percent"`
	GPUMemMB       int       `json:"gpu_mem_mb"`
	RAMUsedMB      int       `json:"ram_used_mb"`
	DiskReadBytes  uint64    `json:"disk_read_bytes"`
	DiskWriteBytes uint64    `json:"disk_write_bytes"`
	DiskReadBps    float64   `json:"disk_read_bps"`
	DiskWriteBps   float64   `json:"disk_write_bps"`
	Steps          uint64    `json:"steps"`
	PC             string    `json:"pc"`
	Backend        string    `json:"backend"`
	Error          string    `json:"error,omitempty"`
	Console        []string  `json:"console"`
	CreatedAt      time.Time `json:"created_at"`
	UpdatedAt      time.Time `json:"updated_at"`
}

// Event is a cluster event / task log entry.
type Event struct {
	ID      uint64    `json:"id"`
	Time    time.Time `json:"time"`
	Level   string    `json:"level"`
	Kind    string    `json:"kind"`
	Message string    `json:"message"`
	NodeID  string    `json:"node_id,omitempty"`
	GPUID   string    `json:"gpu_id,omitempty"`
	VMID    string    `json:"vm_id,omitempty"`
	Status  string    `json:"status"`
}

type ClusterInfo struct {
	Name           string    `json:"name"`
	Version        string    `json:"version"`
	Mode           string    `json:"mode"`
	DemoMode       bool      `json:"demo_mode"`
	Time           time.Time `json:"time"`
	UptimeSec      uint64    `json:"uptime_sec"`
	ThroughputMips float64   `json:"throughput_mips"`
	ExitRate       float64   `json:"exit_rate"`
}

type Overview struct {
	NodesTotal     int     `json:"nodes_total"`
	NodesOnline    int     `json:"nodes_online"`
	GPUsTotal      int     `json:"gpus_total"`
	CoresTotal     int     `json:"cores_total"`
	CoresUsed      int     `json:"cores_used"`
	CoresFree      int     `json:"cores_free"`
	VramTotalMB    int     `json:"vram_total_mb"`
	VramUsedMB     int     `json:"vram_used_mb"`
	VMsTotal       int     `json:"vms_total"`
	VMsRunning     int     `json:"vms_running"`
	VMsStopped     int     `json:"vms_stopped"`
	VMsPaused      int     `json:"vms_paused"`
	ThroughputMips float64 `json:"throughput_mips"`
	ExitRate       float64 `json:"exit_rate"`
}

// State is the full snapshot consumed by the web panel.
type State struct {
	Cluster  ClusterInfo `json:"cluster"`
	Overview Overview    `json:"overview"`
	Nodes    []Node      `json:"nodes"`
	VMs      []VM        `json:"vms"`
	Events   []Event     `json:"events"`
}

// RegisterGPURequest is sent by a node agent when registering a GPU.
type RegisterGPURequest struct {
	Index             int    `json:"index"`
	Name              string `json:"name"`
	PCIBus            string `json:"pci_bus"`
	ComputeCapability string `json:"compute_capability"`
	SMCount           int    `json:"sm_count"`
	Cores             int    `json:"cores"`
	VramTotalMB       int    `json:"vram_total_mb"`
}

type RegisterNodeRequest struct {
	ID         string               `json:"id"`
	Name       string               `json:"name"`
	Address    string               `json:"address"`
	Version    string               `json:"version"`
	MemTotalMB int                  `json:"mem_total_mb"`
	GPUs       []RegisterGPURequest `json:"gpus"`
}

type HeartbeatGPU struct {
	Index          int     `json:"index"`
	UtilizationPct float64 `json:"utilization_percent"`
	TempC          float64 `json:"temp_c"`
	PowerW         float64 `json:"power_w"`
}

type HeartbeatRequest struct {
	CPUPercent float64        `json:"cpu_percent"`
	MemUsedMB  int            `json:"mem_used_mb"`
	GPUs       []HeartbeatGPU `json:"gpus"`
	Images     []string       `json:"images,omitempty"`
	VMs        []HeartbeatVM  `json:"vms,omitempty"`
}

// HeartbeatVM is the real runtime state/telemetry of one VM process on a node.
type HeartbeatVM struct {
	ID             string   `json:"id"`
	Status         string   `json:"status"`
	Mips           float64  `json:"mips"`
	Steps          uint64   `json:"steps"`
	PC             string   `json:"pc,omitempty"`
	CPUPercent     float64  `json:"cpu_percent,omitempty"`
	GPUPercent     float64  `json:"gpu_percent,omitempty"`
	GPUMemMB       int      `json:"gpu_mem_mb,omitempty"`
	RAMUsedMB      int      `json:"ram_used_mb,omitempty"`
	DiskReadBytes  uint64   `json:"disk_read_bytes,omitempty"`
	DiskWriteBytes uint64   `json:"disk_write_bytes,omitempty"`
	DiskReadBps    float64  `json:"disk_read_bps,omitempty"`
	DiskWriteBps   float64  `json:"disk_write_bps,omitempty"`
	Backend        string   `json:"backend,omitempty"`
	Error          string   `json:"error,omitempty"`
	Console        []string `json:"console,omitempty"`
}

// VMConsoleSnapshot is returned by a node agent's local API for one VM.
// Console is a raw incremental chunk beginning at the caller's offset.
type VMConsoleSnapshot struct {
	VM         HeartbeatVM `json:"vm"`
	Console    string      `json:"console"`
	NextOffset uint64      `json:"next_offset"`
	Reset      bool        `json:"reset"`
}

// VMCommand is a lifecycle instruction queued by the coordinator for a node agent.
type VMCommand struct {
	ID       uint64 `json:"id"`
	VMID     string `json:"vm_id"`
	Action   string `json:"action"`
	VCPUs    int    `json:"vcpus,omitempty"`
	MemoryMB int    `json:"memory_mb,omitempty"`
	DiskGB   int    `json:"disk_gb,omitempty"`
	Image    string `json:"image,omitempty"`
	MAC      string `json:"mac,omitempty"`
	GPUID    string `json:"gpu_id,omitempty"`
	Input    string `json:"input,omitempty"`
}

// HeartbeatResponse is returned by the coordinator heartbeat endpoint.
type HeartbeatResponse struct {
	Node     Node        `json:"node"`
	Commands []VMCommand `json:"commands"`
}

type CreateVMRequest struct {
	Name        string `json:"name"`
	NodeID      string `json:"node_id"`
	GPUID       string `json:"gpu_id"`
	VCPUs       int    `json:"vcpus"`
	MemoryMB    int    `json:"memory_mb"`
	VramMB      int    `json:"vram_mb"`
	DiskGB      int    `json:"disk_gb"`
	Image       string `json:"image"`
	Description string `json:"description"`
}

type SimulateNodeRequest struct {
	Name     string `json:"name"`
	GPUModel string `json:"gpu_model"`
	GPUCount int    `json:"gpu_count"`
}

// GPUPreset returns the hardware profile for a known GPU model.
func GPUPreset(model string) (name string, sms, cores, vramMB int, cc string, ok bool) {
	switch model {
	case "rtx2060", "RTX 2060":
		return "NVIDIA GeForce RTX 2060", 30, 1920, 6144, "7.5", true
	case "rtx3060", "RTX 3060":
		return "NVIDIA GeForce RTX 3060", 28, 3584, 12288, "8.6", true
	case "rtx4090", "RTX 4090":
		return "NVIDIA GeForce RTX 4090", 128, 16384, 24576, "8.9", true
	case "a5000", "RTX A5000":
		return "NVIDIA RTX A5000", 64, 8192, 24576, "8.6", true
	case "l4", "L4":
		return "NVIDIA L4", 58, 7424, 24576, "8.9", true
	default:
		return "", 0, 0, 0, "", false
	}
}
