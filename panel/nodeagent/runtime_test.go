package nodeagent

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gpuvm/gpuvm/panel/model"
)

func TestRuntimeListsImages(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"b.ext4", "a.img", "vmlinuz.raw", "ignore.txt", ".hidden.ext4"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Mkdir(filepath.Join(dir, "subdir.ext4"), 0o755); err != nil {
		t.Fatal(err)
	}
	rt := NewRuntime(RuntimeConfig{ImagesDir: dir})
	got := rt.Images()
	want := []string{"a.img", "b.ext4"}
	if len(got) != len(want) {
		t.Fatalf("Images() = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("Images() = %v, want %v", got, want)
		}
	}
}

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

func TestParseProcMetricHelpers(t *testing.T) {
	stat := "1234 (hv worker) S 1 2 3 4 5 6 7 8 9 10 123 45 0 0 20 0 1 0 100"
	ticks, ok := parseProcStatTicks(stat)
	if !ok || ticks != 168 {
		t.Fatalf("ticks = %d ok=%v, want 168", ticks, ok)
	}
	status := "Name:\thv\nVmRSS:\t  131072 kB\nThreads:\t1\n"
	rss, ok := parseVmRSSMB(status)
	if !ok || rss != 128 {
		t.Fatalf("rss = %d ok=%v, want 128", rss, ok)
	}
	if _, ok := parseProcStatTicks("garbage"); ok {
		t.Fatalf("garbage stat should not parse")
	}
}

func TestRuntimeConsoleInputAndSnapshot(t *testing.T) {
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
		"printf 'ready\\n'\n" +
		"IFS= read -r line\n" +
		"printf 'echo:%s\\n' \"$line\"\n" +
		"sleep 1\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	rt := NewRuntime(RuntimeConfig{Backend: "cpu", Bin: script, Kernel: kernel, ImagesDir: dir})
	rt.Handle(model.VMCommand{ID: 1, VMID: "vm-1", Action: "start", MemoryMB: 512, Image: "disk.ext4", GPUID: "node-gpu0"})
	defer rt.Shutdown()

	var snap model.VMConsoleSnapshot
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		var ok bool
		snap, ok = rt.Snapshot("vm-1", 0)
		if ok && strings.Contains(snap.Console, "ready") {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !strings.Contains(snap.Console, "ready") {
		t.Fatalf("console did not contain ready: %q", snap.Console)
	}
	if err := rt.WriteConsole("vm-1", "hello\n"); err != nil {
		t.Fatalf("WriteConsole: %v", err)
	}
	// Snapshot again at the previous offset: only new bytes must be returned.
	var next model.VMConsoleSnapshot
	deadline = time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		next, _ = rt.Snapshot("vm-1", snap.NextOffset)
		if strings.Contains(next.Console, "echo:hello") {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !strings.Contains(next.Console, "echo:hello") {
		t.Fatalf("echoed input missing from snapshot delta: %q", next.Console)
	}
	if next.Reset {
		t.Fatalf("unexpected console reset for in-range offset")
	}
	if !strings.Contains(snap.Console+next.Console, "ready") {
		t.Fatalf("console offset bookkeeping lost output")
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
	joined := strings.Join(console, "")
	if !strings.Contains(joined, "[    0.000000] hello from guest") {
		t.Fatalf("guest console output missing: %q", joined)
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
