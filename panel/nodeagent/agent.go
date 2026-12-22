// Package nodeagent contains host-side helpers for GPUVM node agents:
// GPU inventory detection via nvidia-smi and a small HTTP client for the
// coordinator's cluster API.
package nodeagent

import (
	"bufio"
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"github.com/gpuvm/gpuvm/panel/model"
)

// DetectedGPU is a GPU discovered on a host.
type DetectedGPU struct {
	Index             int
	Name              string
	PCIBus            string
	ComputeCapability string
	SMCount           int
	Cores             int
	VramTotalMB       int
	UtilizationPct    float64
	TempC             float64
	PowerW            float64
}

// DetectComputeApps returns pid -> used GPU memory (MiB) for compute apps.
func DetectComputeApps(ctx context.Context) (map[int]int, error) {
	cmd := exec.CommandContext(ctx, "nvidia-smi",
		"--query-compute-apps=pid,used_memory",
		"--format=csv,noheader,nounits",
	)
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("run nvidia-smi compute-apps: %w", err)
	}
	return ParseComputeApps(out), nil
}

// ParseComputeApps parses `nvidia-smi --query-compute-apps=pid,used_memory`.
func ParseComputeApps(raw []byte) map[int]int {
	out := map[int]int{}
	scanner := bufio.NewScanner(bytes.NewReader(raw))
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		record, err := csv.NewReader(strings.NewReader(line)).Read()
		if err != nil || len(record) < 2 {
			continue
		}
		pid, err := strconv.Atoi(strings.TrimSpace(record[0]))
		if err != nil || pid <= 0 {
			continue
		}
		memRaw := strings.TrimSpace(record[1])
		if memRaw == "" || strings.HasPrefix(memRaw, "[") {
			continue
		}
		mem, err := parseNumber(memRaw)
		if err != nil {
			continue
		}
		out[pid] = int(mem)
	}
	return out
}

// DetectGPUs queries nvidia-smi for the GPUs installed in this host.
func DetectGPUs(ctx context.Context) ([]DetectedGPU, error) {
	cmd := exec.CommandContext(ctx, "nvidia-smi",
		"--query-gpu=index,name,pci.bus_id,compute_cap,memory.total,utilization.gpu,temperature.gpu,power.draw",
		"--format=csv,noheader,nounits",
	)
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("run nvidia-smi: %w", err)
	}
	return ParseNvidiaSmi(out)
}

// ParseNvidiaSmi parses the CSV output used by DetectGPUs. Exported for tests.
func ParseNvidiaSmi(raw []byte) ([]DetectedGPU, error) {
	var result []DetectedGPU
	scanner := bufio.NewScanner(bytes.NewReader(raw))
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		record, err := csv.NewReader(strings.NewReader(line)).Read()
		if err != nil {
			return nil, fmt.Errorf("parse nvidia-smi line %q: %w", line, err)
		}
		if len(record) < 8 {
			return nil, fmt.Errorf("unexpected nvidia-smi row with %d columns: %q", len(record), line)
		}
		idx, err := strconv.Atoi(strings.TrimSpace(record[0]))
		if err != nil {
			return nil, fmt.Errorf("parse gpu index: %w", err)
		}
		vram, err := parseNumber(record[4])
		if err != nil {
			return nil, fmt.Errorf("parse vram: %w", err)
		}
		util, _ := parseNumber(record[5])
		temp, _ := parseNumber(record[6])
		power, _ := parseNumber(record[7])

		name := strings.TrimSpace(record[1])
		sms, cores, cc, ok := lookupGPUProfile(name)
		if !ok {
			// Unknown model: expose a conservative synthetic core count rather than failing.
			sms, cores = 0, 1024
		}
		if strings.TrimSpace(record[3]) != "[N/A]" && strings.TrimSpace(record[3]) != "" {
			cc = strings.TrimSpace(record[3])
		}
		result = append(result, DetectedGPU{
			Index:             idx,
			Name:              name,
			PCIBus:            strings.TrimSpace(record[2]),
			ComputeCapability: cc,
			SMCount:           sms,
			Cores:             cores,
			VramTotalMB:       int(vram),
			UtilizationPct:    util,
			TempC:             temp,
			PowerW:            power,
		})
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return result, nil
}

func parseNumber(s string) (float64, error) {
	s = strings.TrimSpace(s)
	if s == "" || s == "[N/A]" || s == "[Not Supported]" {
		return 0, nil
	}
	return strconv.ParseFloat(s, 64)
}

func lookupGPUProfile(name string) (sms, cores int, cc string, ok bool) {
	lower := strings.ToLower(name)
	switch {
	case strings.Contains(lower, "rtx 2060"):
		return 30, 1920, "7.5", true
	case strings.Contains(lower, "rtx 3060"):
		return 28, 3584, "8.6", true
	case strings.Contains(lower, "rtx 4090"):
		return 128, 16384, "8.9", true
	case strings.Contains(lower, "a5000"):
		return 64, 8192, "8.6", true
	case strings.Contains(lower, "l4"):
		return 58, 7424, "8.9", true
	default:
		return 0, 0, "", false
	}
}

// ToRegisterGPUs converts detected GPUs into the registration payload format.
func (d DetectedGPU) ToRegisterGPU() model.RegisterGPURequest {
	return model.RegisterGPURequest{
		Index:             d.Index,
		Name:              d.Name,
		PCIBus:            d.PCIBus,
		ComputeCapability: d.ComputeCapability,
		SMCount:           d.SMCount,
		Cores:             d.Cores,
		VramTotalMB:       d.VramTotalMB,
	}
}

// Client talks to a GPUVM coordinator cluster API.
type Client struct {
	BaseURL    string
	Token      string
	HTTPClient *http.Client
}

func NewClient(baseURL, token string) *Client {
	return &Client{
		BaseURL:    strings.TrimRight(baseURL, "/"),
		Token:      token,
		HTTPClient: &http.Client{Timeout: 10 * time.Second},
	}
}

func (c *Client) do(ctx context.Context, method, path string, body any, out any) error {
	var reader io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return err
		}
		reader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.BaseURL+path, reader)
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Cluster-Token", c.Token)
	if c.HTTPClient == nil {
		c.HTTPClient = &http.Client{Timeout: 10 * time.Second}
	}
	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode >= 300 {
		return fmt.Errorf("coordinator returned %s: %s", resp.Status, strings.TrimSpace(string(raw)))
	}
	if out != nil && len(raw) > 0 {
		// Coordinator API responses are wrapped as {"data": ...}; unwrap the
		// envelope before decoding into the caller's type.
		var envelope struct {
			Data json.RawMessage `json:"data"`
		}
		if err := json.Unmarshal(raw, &envelope); err == nil && len(envelope.Data) > 0 {
			raw = envelope.Data
		}
		if err := json.Unmarshal(raw, out); err != nil {
			return err
		}
	}
	return nil
}

// Register registers or updates this node in the coordinator.
func (c *Client) Register(ctx context.Context, req model.RegisterNodeRequest) error {
	return c.do(ctx, http.MethodPost, "/api/nodes/register", req, nil)
}

// Heartbeat sends a liveness/metrics/VM-report heartbeat and returns queued commands.
func (c *Client) Heartbeat(ctx context.Context, nodeID string, hb model.HeartbeatRequest) (model.HeartbeatResponse, error) {
	var resp model.HeartbeatResponse
	err := c.do(ctx, http.MethodPost, "/api/nodes/"+nodeID+"/heartbeat", hb, &resp)
	return resp, err
}
