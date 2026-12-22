package nodeagent

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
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
	// GPU is the production execution path: guest vCPUs are CUDA threads and
	// guest RAM stays in host RAM. The CPU interpreter is an explicit
	// development/reference fallback only (GPUVM_BACKEND=cpu).
	backend := strings.ToLower(getEnv("GPUVM_BACKEND", "gpu"))
	bin := strings.TrimSpace(os.Getenv("GPUVM_BIN"))
	if bin == "" {
		if backend == "gpu" {
			bin = "gpu/gpuvm-sys"
		} else {
			bin = "hv/hv"
		}
	}
	bootArgs := strings.TrimSpace(os.Getenv("GPUVM_BOOTARGS"))
	if bootArgs == "" {
		// earlycon makes the guest kernel print to the PL011 very early, so the
		// panel console shows boot progress instead of staying empty for minutes.
		bootArgs = "console=ttyAMA0,115200 earlycon=pl011,0x09000000 loglevel=7 root=/dev/vda rw rootwait panic=-1"
	}
	return RuntimeConfig{
		Backend:   backend,
		Bin:       bin,
		Kernel:    strings.TrimSpace(os.Getenv("GPUVM_KERNEL")),
		Initrd:    strings.TrimSpace(os.Getenv("GPUVM_INITRD")),
		ImagesDir: getEnv("GPUVM_IMAGES_DIR", "/var/lib/gpuvm/images"),
		BootArgs:  bootArgs,
		ExtraArgs: strings.Fields(os.Getenv("GPUVM_EXTRA_ARGS")),
		Net:       getEnv("GPUVM_NET", "1") != "0",
		Rng:       getEnv("GPUVM_RNG", "1") != "0",
	}
}

const consoleBufferLimit = 512 * 1024

type vmProcess struct {
	id            string
	spec          model.VMCommand
	cmd           *exec.Cmd
	stdin         io.WriteCloser
	running       bool
	restartOnExit bool
	status        string
	errMsg        string
	mips          float64
	steps         uint64
	pc            string
	stderrTail    []string

	// Raw serial console ring buffer. consoleTotal counts all bytes ever
	// produced since the current process started; the buffer holds the tail so
	// both heartbeat reports and the live WebSocket can read at their own offset.
	consoleBuf     []byte
	consoleTotal   uint64
	reportedOffset uint64

	// Live process metrics sampled from /proc/<pid> and GPU telemetry.
	cpuPercent     float64
	gpuPercent     float64
	gpuMemMB       int
	ramUsedMB      int
	diskReadBytes  uint64
	diskWriteBytes uint64
	diskReadBps    float64
	diskWriteBps   float64
	lastCPUTicks   uint64
	lastCPUSample  time.Time
	haveCPUSample  bool
	lastDiskRead   uint64
	lastDiskWrite  uint64
	lastDiskSample time.Time
	haveDiskSample bool
}

// Images returns the disk images available in the configured images dir.
func (r *Runtime) Images() []string {
	entries, err := os.ReadDir(r.cfg.ImagesDir)
	if err != nil {
		return []string{}
	}
	out := make([]string, 0, len(entries))
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if strings.HasPrefix(name, ".") {
			continue
		}
		ext := strings.ToLower(filepath.Ext(name))
		if ext != ".ext4" && ext != ".img" {
			continue
		}
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

// Runtime supervises real gpuvm VM processes on one node.
type Runtime struct {
	mu     sync.Mutex
	cfg    RuntimeConfig
	procs  map[string]*vmProcess
	gpuMem map[int]int // pid -> GPU memory used (MiB), refreshed by node agent
}

func NewRuntime(cfg RuntimeConfig) *Runtime {
	return &Runtime{cfg: cfg, procs: map[string]*vmProcess{}, gpuMem: map[int]int{}}
}

// SetGPUUsage updates the pid -> GPU memory map from nvidia-smi.
func (r *Runtime) SetGPUUsage(usage map[int]int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.gpuMem = make(map[int]int, len(usage))
	for pid, mb := range usage {
		r.gpuMem[pid] = mb
	}
}

// RunningPids returns the PIDs of currently running VM processes.
func (r *Runtime) RunningPids() []int {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]int, 0, len(r.procs))
	for _, p := range r.procs {
		if p.running && p.cmd != nil && p.cmd.Process != nil {
			out = append(out, p.cmd.Process.Pid)
		}
	}
	return out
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
	if cmd.Action == "console_input" {
		p := r.procs[cmd.VMID]
		if p != nil && p.running && p.stdin != nil && cmd.Input != "" {
			if _, err := io.WriteString(p.stdin, cmd.Input); err != nil {
				p.errMsg = fmt.Sprintf("console input: %v", err)
			}
		}
		return
	}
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

// WriteConsole writes raw serial input to a running VM's PL011 RX path.
func (r *Runtime) WriteConsole(id, data string) error {
	if data == "" {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	p, ok := r.procs[id]
	if !ok {
		return fmt.Errorf("VM %q is not managed on this node", id)
	}
	if !p.running || p.stdin == nil {
		return fmt.Errorf("VM %q is not running", id)
	}
	if _, err := io.WriteString(p.stdin, data); err != nil {
		return fmt.Errorf("write console input: %w", err)
	}
	return nil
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
		avail := r.Images()
		if len(avail) > 0 {
			p.errMsg = fmt.Sprintf("disk image not readable: %v (available: %s)", err, strings.Join(avail, ", "))
		} else {
			p.errMsg = fmt.Sprintf("disk image not readable: %v (no .ext4/.img images in %s)", err, cfg.ImagesDir)
		}
		return
	}
	mem := p.spec.MemoryMB
	if mem <= 0 {
		mem = 512
	}
	args := []string{"--kernel", cfg.Kernel, "--disk", disk,
		"--ram-mb", strconv.Itoa(mem),
		"--max-steps", "0"}
	if p.spec.VCPUs > 0 {
		args = append(args, "--vcpus", strconv.Itoa(p.spec.VCPUs))
	}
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
	stdin, err := c.StdinPipe()
	if err != nil {
		p.status = model.VMStatusError
		p.errMsg = fmt.Sprintf("stdin pipe: %v", err)
		return
	}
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
	p.stdin = stdin
	p.running = true
	p.status = model.VMStatusRunning
	p.mips = 0
	p.steps = 0
	p.pc = ""
	p.stderrTail = nil
	p.consoleBuf = nil
	p.consoleTotal = 0
	p.reportedOffset = 0
	p.cpuPercent = 0
	p.gpuPercent = 0
	p.gpuMemMB = 0
	p.ramUsedMB = 0
	p.diskReadBytes = 0
	p.diskWriteBytes = 0
	p.diskReadBps = 0
	p.diskWriteBps = 0
	p.haveCPUSample = false
	p.haveDiskSample = false
	go r.readConsole(p, stdout)
	go r.readTelemetry(p, stderr)
	go r.waitProcess(p, c)
}

func (r *Runtime) readConsole(p *vmProcess, pipe io.Reader) {
	buf := make([]byte, 4096)
	for {
		n, err := pipe.Read(buf)
		if n > 0 {
			chunk := string(buf[:n])
			r.mu.Lock()
			p.consoleBuf = append(p.consoleBuf, chunk...)
			p.consoleTotal += uint64(len(chunk))
			if len(p.consoleBuf) > consoleBufferLimit {
				trim := len(p.consoleBuf) - consoleBufferLimit/2
				p.consoleBuf = append([]byte(nil), p.consoleBuf[trim:]...)
			}
			r.mu.Unlock()
		}
		if err != nil {
			return
		}
	}
}

func (r *Runtime) readTelemetry(p *vmProcess, pipe io.Reader) {
	buf := make([]byte, 0, 4096)
	tmp := make([]byte, 4096)
	for {
		n, err := pipe.Read(tmp)
		if n > 0 {
			buf = append(buf, tmp[:n]...)
			for {
				idx := bytes.IndexByte(buf, '\n')
				if idx < 0 {
					break
				}
				line := strings.TrimRight(string(buf[:idx]), "\r")
				buf = buf[idx+1:]
				if line != "" {
					r.handleTelemetryLine(p, line)
				}
			}
			if len(buf) > 64*1024 {
				buf = buf[len(buf)-64*1024:]
			}
		}
		if err != nil {
			return
		}
	}
}

func (r *Runtime) handleTelemetryLine(p *vmProcess, line string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	p.stderrTail = append(p.stderrTail, line)
	if len(p.stderrTail) > 20 {
		p.stderrTail = p.stderrTail[len(p.stderrTail)-20:]
	}
	if !strings.Contains(line, " telemetry ") {
		return
	}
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
	if v, ok := kv["gpu_busy"]; ok {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			if f < 0 {
				f = 0
			}
			if f > 100 {
				f = 100
			}
			p.gpuPercent = f
		}
	}
	readBytes, readOK := parseUintField(kv["disk_read"])
	writeBytes, writeOK := parseUintField(kv["disk_write"])
	if readOK || writeOK {
		now := time.Now()
		if p.haveDiskSample {
			dt := now.Sub(p.lastDiskSample).Seconds()
			if dt > 0.05 {
				if readOK && readBytes >= p.lastDiskRead {
					p.diskReadBps = float64(readBytes-p.lastDiskRead) / dt
				}
				if writeOK && writeBytes >= p.lastDiskWrite {
					p.diskWriteBps = float64(writeBytes-p.lastDiskWrite) / dt
				}
			}
		}
		if readOK {
			p.diskReadBytes = readBytes
			p.lastDiskRead = readBytes
		}
		if writeOK {
			p.diskWriteBytes = writeBytes
			p.lastDiskWrite = writeBytes
		}
		p.lastDiskSample = now
		p.haveDiskSample = true
	}
}

func parseUintField(v string) (uint64, bool) {
	if v == "" {
		return 0, false
	}
	n, err := strconv.ParseUint(v, 10, 64)
	return n, err == nil
}

func (r *Runtime) waitProcess(p *vmProcess, c *exec.Cmd) {
	err := c.Wait()
	r.mu.Lock()
	defer r.mu.Unlock()
	if p.cmd != c {
		return
	}
	p.cmd = nil
	p.stdin = nil
	p.running = false
	p.cpuPercent = 0
	p.gpuPercent = 0
	p.gpuMemMB = 0
	p.ramUsedMB = 0
	p.diskReadBps = 0
	p.diskWriteBps = 0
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

// ---------- live process metrics (/proc/<pid>) ----------

func parseProcStatTicks(raw string) (uint64, bool) {
	idx := strings.LastIndexByte(raw, ')')
	if idx < 0 || idx+1 >= len(raw) {
		return 0, false
	}
	fields := strings.Fields(raw[idx+1:])
	if len(fields) < 13 {
		return 0, false
	}
	utime, err1 := strconv.ParseUint(fields[11], 10, 64)
	stime, err2 := strconv.ParseUint(fields[12], 10, 64)
	if err1 != nil || err2 != nil {
		return 0, false
	}
	return utime + stime, true
}

func parseVmRSSMB(status string) (int, bool) {
	for _, line := range strings.Split(status, "\n") {
		if !strings.HasPrefix(line, "VmRSS:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return 0, false
		}
		kb, err := strconv.Atoi(fields[1])
		if err != nil {
			return 0, false
		}
		return kb / 1024, true
	}
	return 0, false
}

func readProcessMetrics(pid int) (ticks uint64, ticksOK bool, rssMB int, rssOK bool) {
	if pid <= 0 {
		return 0, false, 0, false
	}
	if raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid)); err == nil {
		ticks, ticksOK = parseProcStatTicks(string(raw))
	}
	if raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid)); err == nil {
		rssMB, rssOK = parseVmRSSMB(string(raw))
	}
	return ticks, ticksOK, rssMB, rssOK
}

func (r *Runtime) sampleLocked(p *vmProcess, now time.Time) {
	if !p.running || p.cmd == nil || p.cmd.Process == nil {
		p.cpuPercent = 0
		p.gpuPercent = 0
		p.gpuMemMB = 0
		p.ramUsedMB = 0
		return
	}
	pid := p.cmd.Process.Pid
	p.gpuMemMB = r.gpuMem[pid]
	ticks, ticksOK, rssMB, rssOK := readProcessMetrics(pid)
	if rssOK {
		p.ramUsedMB = rssMB
	}
	if ticksOK {
		if p.haveCPUSample {
			dt := now.Sub(p.lastCPUSample).Seconds()
			if dt >= 0.2 && ticks >= p.lastCPUTicks {
				// USER_HZ is 100 on Linux x86_64/arm64: 100% = one full core.
				pct := float64(ticks-p.lastCPUTicks) / 100.0 / dt * 100.0
				if pct < 0 {
					pct = 0
				}
				if pct > 100 {
					pct = 100
				}
				p.cpuPercent = pct
				p.lastCPUTicks = ticks
				p.lastCPUSample = now
			}
		} else {
			p.lastCPUTicks = ticks
			p.lastCPUSample = now
			p.haveCPUSample = true
		}
	}
}

func (p *vmProcess) reportStatus() string {
	status := p.status
	if status == model.VMStatusStopping {
		status = model.VMStatusRunning // still shutting down; report running until exit
	}
	if status == model.VMStatusStarting && p.running {
		status = model.VMStatusRunning
	}
	return status
}

func (r *Runtime) reportLocked(p *vmProcess, now time.Time) model.HeartbeatVM {
	r.sampleLocked(p, now)
	rep := model.HeartbeatVM{
		ID:             p.id,
		Status:         p.reportStatus(),
		Mips:           p.mips,
		Steps:          p.steps,
		PC:             p.pc,
		CPUPercent:     p.cpuPercent,
		GPUPercent:     p.gpuPercent,
		GPUMemMB:       p.gpuMemMB,
		RAMUsedMB:      p.ramUsedMB,
		DiskReadBytes:  p.diskReadBytes,
		DiskWriteBytes: p.diskWriteBytes,
		DiskReadBps:    p.diskReadBps,
		DiskWriteBps:   p.diskWriteBps,
		Backend:        r.cfg.Backend,
		Error:          p.errMsg,
	}
	return rep
}

func (p *vmProcess) consoleSinceLocked(offset uint64) (string, uint64, bool) {
	start := p.consoleTotal - uint64(len(p.consoleBuf))
	if offset < start || offset > p.consoleTotal {
		return string(p.consoleBuf), p.consoleTotal, true
	}
	rel := offset - start
	return string(p.consoleBuf[rel:]), p.consoleTotal, false
}

// Snapshot returns the live state and incremental raw console for one VM,
// without consuming the heartbeat's console offset.
func (r *Runtime) Snapshot(id string, offset uint64) (model.VMConsoleSnapshot, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	p, ok := r.procs[id]
	if !ok {
		return model.VMConsoleSnapshot{}, false
	}
	now := time.Now()
	rep := r.reportLocked(p, now)
	data, next, reset := p.consoleSinceLocked(offset)
	return model.VMConsoleSnapshot{VM: rep, Console: data, NextOffset: next, Reset: reset}, true
}

// Reports returns the real state/telemetry and new console chunks for every VM
// process managed on this node.
func (r *Runtime) Reports() []model.HeartbeatVM {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := time.Now()
	out := make([]model.HeartbeatVM, 0, len(r.procs))
	for _, p := range r.procs {
		rep := r.reportLocked(p, now)
		data, next, _ := p.consoleSinceLocked(p.reportedOffset)
		p.reportedOffset = next
		if data != "" {
			rep.Console = []string{data}
		}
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
