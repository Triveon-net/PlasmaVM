package nodeagent

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/gpuvm/gpuvm/panel/model"
)

// RuntimeConfig controls how the node agent launches real gpuvm VMs.
type RuntimeConfig struct {
	Backend   string   // "cpu" (hv/hv reference) or "gpu" (gpu/gpuvm-sys CUDA runner)
	Bin       string   // path to the hypervisor binary
	Kernel    string   // arm64 Linux Image
	Initrd    string   // optional initramfs
	ImagesDir string   // directory holding disk image files
	BootArgs  string   // optional kernel cmdline override
	ExtraArgs []string // extra hypervisor flags
	Net       bool     // attach virtio-net + slirp user networking
	Rng       bool     // attach virtio-rng
}

func getEnv(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

// RuntimeConfigFromEnv reads the hypervisor runtime configuration from env.
func RuntimeConfigFromEnv() RuntimeConfig {
	backend := strings.ToLower(getEnv("GPUVM_BACKEND", "cpu"))
	bin := strings.TrimSpace(os.Getenv("GPUVM_BIN"))
	if bin == "" {
		if backend == "gpu" {
			bin = "gpu/gpuvm-sys"
		} else {
			bin = "hv/hv"
		}
	}
	return RuntimeConfig{
		Backend:   backend,
		Bin:       bin,
		Kernel:    strings.TrimSpace(os.Getenv("GPUVM_KERNEL")),
		Initrd:    strings.TrimSpace(os.Getenv("GPUVM_INITRD")),
		ImagesDir: getEnv("GPUVM_IMAGES_DIR", "/var/lib/gpuvm/images"),
		BootArgs:  strings.TrimSpace(os.Getenv("GPUVM_BOOTARGS")),
		ExtraArgs: strings.Fields(os.Getenv("GPUVM_EXTRA_ARGS")),
		Net:       getEnv("GPUVM_NET", "1") != "0",
		Rng:       getEnv("GPUVM_RNG", "1") != "0",
	}
}

type vmProcess struct {
	id            string
	spec          model.VMCommand
	cmd           *exec.Cmd
	running       bool
	restartOnExit bool
	status        string
	errMsg        string
	mips          float64
	steps         uint64
	pc            string
	console       []string
	stderrTail    []string
}

// Runtime supervises real gpuvm VM processes on one node.
type Runtime struct {
	mu    sync.Mutex
	cfg   RuntimeConfig
	procs map[string]*vmProcess
}

func NewRuntime(cfg RuntimeConfig) *Runtime {
	return &Runtime{cfg: cfg, procs: map[string]*vmProcess{}}
}

func (r *Runtime) getOrCreateLocked(id string, spec model.VMCommand) *vmProcess {
	p, ok := r.procs[id]
	if !ok {
		p = &vmProcess{id: id, status: model.VMStatusStopped, spec: spec}
		r.procs[id] = p
	}
	if spec.VCPUs > 0 {
		p.spec.VCPUs = spec.VCPUs
	}
	if spec.MemoryMB > 0 {
		p.spec.MemoryMB = spec.MemoryMB
	}
	if spec.DiskGB > 0 {
		p.spec.DiskGB = spec.DiskGB
	}
	if spec.Image != "" {
		p.spec.Image = spec.Image
	}
	if spec.MAC != "" {
		p.spec.MAC = spec.MAC
	}
	if spec.GPUID != "" {
		p.spec.GPUID = spec.GPUID
	}
	return p
}

func gpuIndexFromID(id string) int {
	if i := strings.LastIndex(id, "gpu"); i >= 0 {
		if n, err := strconv.Atoi(id[i+3:]); err == nil {
			return n
		}
	}
	return 0
}

// Handle executes a lifecycle command from the coordinator.
func (r *Runtime) Handle(cmd model.VMCommand) {
	r.mu.Lock()
	defer r.mu.Unlock()
	p := r.getOrCreateLocked(cmd.VMID, cmd)
	switch cmd.Action {
	case "start":
		if p.running {
			return
		}
		r.startLocked(p)
	case "reboot":
		if p.running && p.cmd != nil {
			p.restartOnExit = true
			p.status = model.VMStatusStarting
			_ = p.cmd.Process.Signal(syscall.SIGTERM)
		} else {
			r.startLocked(p)
		}
	case "stop":
		if p.running && p.cmd != nil {
			p.status = model.VMStatusStopping
			p.restartOnExit = false
			_ = p.cmd.Process.Signal(syscall.SIGTERM)
		} else {
			p.status = model.VMStatusStopped
			p.mips = 0
		}
	case "kill":
		if p.running && p.cmd != nil {
			p.status = model.VMStatusStopping
			p.restartOnExit = false
			_ = p.cmd.Process.Kill()
		} else {
			p.status = model.VMStatusStopped
			p.mips = 0
		}
	default:
		p.status = model.VMStatusError
		p.errMsg = fmt.Sprintf("unknown action %q", cmd.Action)
	}
}

func (r *Runtime) startLocked(p *vmProcess) {
	cfg := r.cfg
	p.errMsg = ""
	if cfg.Kernel == "" {
		p.status = model.VMStatusError
		p.errMsg = "GPUVM_KERNEL is not configured on node agent"
		return
	}
	disk := p.spec.Image
	if disk == "" {
		disk = "ubuntu-22.04-arm64.ext4"
	}
	if !filepath.IsAbs(disk) {
		disk = filepath.Join(cfg.ImagesDir, disk)
	}
	if _, err := os.Stat(cfg.Kernel); err != nil {
		p.status = model.VMStatusError
		p.errMsg = fmt.Sprintf("kernel not readable: %v", err)
		return
	}
	if _, err := os.Stat(disk); err != nil {
		p.status = model.VMStatusError
		p.errMsg = fmt.Sprintf("disk image not readable: %v", err)
		return
	}
	mem := p.spec.MemoryMB
	if mem <= 0 {
		mem = 512
	}
	args := []string{"--kernel", cfg.Kernel, "--disk", disk,
		"--ram-mb", strconv.Itoa(mem),
		"--max-steps", "0"}
	if cfg.Net {
		args = append(args, "--net")
	}
	if cfg.Rng {
		args = append(args, "--rng")
	}
	if cfg.Initrd != "" {
		args = append(args, "--initrd", cfg.Initrd)
	}
	if cfg.BootArgs != "" {
		args = append(args, "--bootargs", cfg.BootArgs)
	}
	args = append(args, cfg.ExtraArgs...)

	c := exec.Command(cfg.Bin, args...)
	env := os.Environ()
	if cfg.Backend == "gpu" {
		env = append(env, "CUDA_VISIBLE_DEVICES="+strconv.Itoa(gpuIndexFromID(p.spec.GPUID)))
	}
	c.Env = env
	stdout, err := c.StdoutPipe()
	if err != nil {
		p.status = model.VMStatusError
		p.errMsg = fmt.Sprintf("stdout pipe: %v", err)
		return
	}
	stderr, err := c.StderrPipe()
	if err != nil {
		p.status = model.VMStatusError
		p.errMsg = fmt.Sprintf("stderr pipe: %v", err)
		return
	}
	if err := c.Start(); err != nil {
		p.status = model.VMStatusError
		p.errMsg = fmt.Sprintf("start %s: %v", cfg.Bin, err)
		return
	}
	p.cmd = c
	p.running = true
	p.status = model.VMStatusRunning
	p.mips = 0
	p.pc = ""
	p.stderrTail = nil
	go r.readConsole(p, stdout)
	go r.readTelemetry(p, stderr)
	go r.waitProcess(p, c)
}

func (r *Runtime) readConsole(p *vmProcess, pipe interface{ Read([]byte) (int, error) }) {
	sc := bufio.NewScanner(pipe)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r")
		if line == "" {
			continue
		}
		r.mu.Lock()
		if len(p.console) < 500 {
			p.console = append(p.console, line)
		}
		r.mu.Unlock()
	}
}

func (r *Runtime) readTelemetry(p *vmProcess, pipe interface{ Read([]byte) (int, error) }) {
	sc := bufio.NewScanner(pipe)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r")
		if line == "" {
			continue
		}
		r.mu.Lock()
		p.stderrTail = append(p.stderrTail, line)
		if len(p.stderrTail) > 20 {
			p.stderrTail = p.stderrTail[len(p.stderrTail)-20:]
		}
		if strings.Contains(line, " telemetry ") {
			kv := parseKeyValues(line)
			if v, ok := kv["steps"]; ok {
				if n, err := strconv.ParseUint(v, 10, 64); err == nil {
					p.steps = n
				}
			}
			if v, ok := kv["mips"]; ok {
				if f, err := strconv.ParseFloat(v, 64); err == nil {
					p.mips = f
				}
			}
			if v, ok := kv["pc"]; ok {
				p.pc = v
			}
		}
		r.mu.Unlock()
	}
}

func (r *Runtime) waitProcess(p *vmProcess, c *exec.Cmd) {
	err := c.Wait()
	r.mu.Lock()
	defer r.mu.Unlock()
	if p.cmd != c {
		return
	}
	p.cmd = nil
	p.running = false
	if p.restartOnExit {
		p.restartOnExit = false
		p.status = model.VMStatusStarting
		r.startLocked(p)
		return
	}
	if p.status == model.VMStatusStopping {
		p.status = model.VMStatusStopped
		p.mips = 0
		return
	}
	if err != nil {
		msg := err.Error()
		if len(p.stderrTail) > 0 {
			msg = p.stderrTail[len(p.stderrTail)-1]
		}
		p.status = model.VMStatusError
		p.errMsg = msg
		p.mips = 0
		return
	}
	p.status = model.VMStatusStopped
	p.mips = 0
}

func parseKeyValues(line string) map[string]string {
	out := map[string]string{}
	for _, f := range strings.Fields(line) {
		if i := strings.IndexByte(f, '='); i > 0 {
			out[f[:i]] = f[i+1:]
		}
	}
	return out
}

// Reports returns the real state/telemetry and new console lines for every VM
// process managed on this node.
func (r *Runtime) Reports() []model.HeartbeatVM {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]model.HeartbeatVM, 0, len(r.procs))
	for _, p := range r.procs {
		status := p.status
		if status == model.VMStatusStopping {
			status = model.VMStatusRunning // still shutting down; report running until exit
		}
		if status == model.VMStatusStarting && p.running {
			status = model.VMStatusRunning
		}
		rep := model.HeartbeatVM{
			ID:      p.id,
			Status:  status,
			Mips:    p.mips,
			Steps:   p.steps,
			PC:      p.pc,
			Backend: r.cfg.Backend,
			Error:   p.errMsg,
		}
		if p.running {
			rep.Console = append(rep.Console, p.console...)
		} else if len(p.console) > 0 {
			rep.Console = append(rep.Console, p.console...)
		}
		p.console = p.console[:0]
		out = append(out, rep)
	}
	return out
}

// Shutdown terminates all local VM processes.
func (r *Runtime) Shutdown() {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, p := range r.procs {
		if p.cmd != nil && p.cmd.Process != nil {
			_ = p.cmd.Process.Kill()
		}
	}
}

// ensure time import used for future telemetry aging (keep compile deterministic)
var _ = time.Second
