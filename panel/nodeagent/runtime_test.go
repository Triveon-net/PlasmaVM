package nodeagent

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/gpuvm/gpuvm/panel/model"
)

func TestRuntimeReportsMissingKernel(t *testing.T) {
	rt := NewRuntime(RuntimeConfig{Backend: "cpu", Bin: "/bin/false"})
	rt.Handle(model.VMCommand{ID: 1, VMID: "vm-1", Action: "start"})
	reps := rt.Reports()
	if len(reps) != 1 {
		t.Fatalf("expected 1 report, got %d", len(reps))
	}
	if reps[0].Status != model.VMStatusError || reps[0].Error == "" {
		t.Fatalf("expected error report for missing kernel, got %+v", reps[0])
	}
}

func TestRuntimeSpawnsProcessAndParsesTelemetry(t *testing.T) {
	dir := t.TempDir()
	kernel := filepath.Join(dir, "Image")
	disk := filepath.Join(dir, "disk.ext4")
	if err := os.WriteFile(kernel, []byte("kernel"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(disk, []byte("disk"), 0o644); err != nil {
		t.Fatal(err)
	}
	script := filepath.Join(dir, "fake-hv.sh")
	body := "#!/bin/sh\n" +
		"echo '[    0.000000] hello from guest'\n" +
		"echo 'hv: telemetry steps=12345 mips=2.50 pc=0x400000 el=0 exc=0 undef=0 uart=30' >&2\n" +
		"sleep 1\n" +
		"exit 0\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	rt := NewRuntime(RuntimeConfig{Backend: "cpu", Bin: script, Kernel: kernel, ImagesDir: dir})
	rt.Handle(model.VMCommand{ID: 1, VMID: "vm-1", Action: "start", MemoryMB: 512, Image: "disk.ext4", GPUID: "node-gpu0"})
	defer rt.Shutdown()

	var console []string
	var sawRunning, sawTelemetry bool
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		for _, r := range rt.Reports() {
			console = append(console, r.Console...)
			if r.Status == model.VMStatusRunning {
				sawRunning = true
			}
			if r.Steps == 12345 && r.Mips == 2.50 && r.PC == "0x400000" {
				sawTelemetry = true
			}
		}
		if sawRunning && sawTelemetry {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !sawRunning || !sawTelemetry {
		t.Fatalf("process state/telemetry not observed: running=%v telemetry=%v console=%v", sawRunning, sawTelemetry, console)
	}
	found := false
	for _, line := range console {
		if line == "[    0.000000] hello from guest" {
			found = true
		}
	}
	if !found {
		t.Fatalf("guest console line missing: %v", console)
	}
	// Let the process exit; it must be reported as stopped.
	deadline = time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		reps := rt.Reports()
		if len(reps) == 1 && reps[0].Status == model.VMStatusStopped {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("process did not transition to stopped")
}
