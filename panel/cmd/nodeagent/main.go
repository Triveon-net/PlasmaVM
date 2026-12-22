// Command nodeagent runs on a GPU host, detects local GPUs via nvidia-smi and
// registers/heartbeats with a GPUVM coordinator.
package main

import (
	"bufio"
	"context"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/gpuvm/gpuvm/panel/model"
	"github.com/gpuvm/gpuvm/panel/nodeagent"
)

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func hostname() string {
	h, err := os.Hostname()
	if err != nil || strings.TrimSpace(h) == "" {
		return "gpu-node"
	}
	return h
}

func main() {
	coordinator := envOr("COORDINATOR_URL", "http://127.0.0.1:3000")
	token := envOr("CLUSTER_TOKEN", "gpuvm-dev-token")
	nodeID := envOr("NODE_ID", hostname())
	nodeName := envOr("NODE_NAME", nodeID)
	listenAddr := envOr("NODE_HTTP_ADDR", "127.0.0.1:7444")
	address := envOr("NODE_ADDRESS", "")
	if address == "" {
		host, port, err := net.SplitHostPort(listenAddr)
		if err == nil {
			if host == "" || host == "0.0.0.0" || host == "::" {
				host = hostname()
			}
			address = "http://" + net.JoinHostPort(host, port)
		}
	}
	version := "0.1.0-agent"

	interval := time.Second
	if raw := strings.TrimSpace(os.Getenv("HEARTBEAT_INTERVAL")); raw != "" {
		if d, err := time.ParseDuration(raw); err == nil && d >= time.Second {
			interval = d
		}
	}

	client := nodeagent.NewClient(coordinator, token)
	runtime := nodeagent.NewRuntime(nodeagent.RuntimeConfigFromEnv())
	defer runtime.Shutdown()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	localAPI := &nodeagent.LocalAPI{Runtime: runtime, Token: token}
	srv := &http.Server{Addr: listenAddr, Handler: localAPI.Handler()}
	go func() {
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Printf("local api listen %s failed: %v", listenAddr, err)
		}
	}()
	defer func() {
		shutdownCtx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()

	log.Printf("nodeagent starting: node=%s coordinator=%s interval=%s backend=%s bin=%s local_api=%s address=%s",
		nodeID, coordinator, interval, nodeagent.RuntimeConfigFromEnv().Backend, nodeagent.RuntimeConfigFromEnv().Bin, listenAddr, address)

	var registered bool
	var lastSignature string

	for {
		detected, err := nodeagent.DetectGPUs(ctx)
		if err != nil {
			log.Printf("detect gpus failed: %v", err)
		} else {
			signature := inventorySignature(detected)
			if !registered || signature != lastSignature {
				req := model.RegisterNodeRequest{
					ID:         nodeID,
					Name:       nodeName,
					Address:    address,
					Version:    version,
					MemTotalMB: readMemTotalMB(),
					GPUs:       make([]model.RegisterGPURequest, 0, len(detected)),
				}
				for _, gpu := range detected {
					req.GPUs = append(req.GPUs, gpu.ToRegisterGPU())
				}
				if err := client.Register(ctx, req); err != nil {
					log.Printf("register failed: %v", err)
				} else {
					registered = true
					lastSignature = signature
					log.Printf("registered %s with %d GPU(s)", nodeID, len(detected))
				}
			}

			if registered {
				if len(runtime.RunningPids()) > 0 {
					if usage, err := nodeagent.DetectComputeApps(ctx); err == nil {
						runtime.SetGPUUsage(usage)
					}
				}
				hb := model.HeartbeatRequest{
					CPUPercent: readCPUPercent(),
					MemUsedMB:  readMemUsedMB(),
					GPUs:       make([]model.HeartbeatGPU, 0, len(detected)),
					Images:     runtime.Images(),
					VMs:        runtime.Reports(),
				}
				for _, gpu := range detected {
					hb.GPUs = append(hb.GPUs, model.HeartbeatGPU{
						Index:          gpu.Index,
						UtilizationPct: gpu.UtilizationPct,
						TempC:          gpu.TempC,
						PowerW:         gpu.PowerW,
					})
				}
				if resp, err := client.Heartbeat(ctx, nodeID, hb); err != nil {
					log.Printf("heartbeat failed: %v", err)
					registered = false
				} else {
					for _, cmd := range resp.Commands {
						log.Printf("vm command: %s %s", cmd.Action, cmd.VMID)
						runtime.Handle(cmd)
					}
				}
			}
		}

		select {
		case <-ctx.Done():
			log.Printf("nodeagent stopping")
			return
		case <-time.After(interval):
		}
	}
}

func inventorySignature(gpus []nodeagent.DetectedGPU) string {
	parts := make([]string, 0, len(gpus))
	for _, gpu := range gpus {
		parts = append(parts, fmt.Sprintf("%d:%s:%d:%d", gpu.Index, gpu.Name, gpu.Cores, gpu.VramTotalMB))
	}
	return strings.Join(parts, "|")
}

func readMemTotalMB() int {
	values := readMemInfo()
	if total, ok := values["MemTotal"]; ok {
		return total / 1024
	}
	return 0
}

func readMemUsedMB() int {
	values := readMemInfo()
	total := values["MemTotal"]
	avail, ok := values["MemAvailable"]
	if !ok {
		avail = values["MemFree"]
	}
	if total <= 0 || avail <= 0 || avail >= total {
		return 0
	}
	return (total - avail) / 1024
}

func readMemInfo() map[string]int {
	out := map[string]int{}
	file, err := os.Open("/proc/meminfo")
	if err != nil {
		return out
	}
	defer file.Close()
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		fields := strings.Fields(scanner.Text())
		if len(fields) < 2 {
			continue
		}
		key := strings.TrimSuffix(fields[0], ":")
		value, err := strconv.Atoi(fields[1])
		if err != nil {
			continue
		}
		out[key] = value // values are in kB
	}
	return out
}

func readCPUPercent() float64 {
	raw, err := os.ReadFile("/proc/loadavg")
	if err != nil {
		return 0
	}
	fields := strings.Fields(string(raw))
	if len(fields) == 0 {
		return 0
	}
	load, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return 0
	}
	percent := (load / float64(runtime.NumCPU())) * 100
	if percent < 0 {
		return 0
	}
	if percent > 100 {
		return 100
	}
	return percent
}
