package nodeagent

import (
	"testing"
)

func TestParseNvidiaSmi(t *testing.T) {
	raw := []byte(`0, NVIDIA GeForce RTX 2060, 00000000:01:00.0, 7.5, 6144, 12, 41, 29.50
1, NVIDIA GeForce RTX 3060, 00000000:02:00.0, 8.6, 12288, 3, 37, [N/A]
`)
	gpus, err := ParseNvidiaSmi(raw)
	if err != nil {
		t.Fatalf("ParseNvidiaSmi: %v", err)
	}
	if len(gpus) != 2 {
		t.Fatalf("expected 2 GPUs, got %d", len(gpus))
	}
	g0 := gpus[0]
	if g0.Index != 0 || g0.Name != "NVIDIA GeForce RTX 2060" || g0.PCIBus != "00000000:01:00.0" {
		t.Fatalf("unexpected gpu0: %+v", g0)
	}
	if g0.SMCount != 30 || g0.Cores != 1920 || g0.VramTotalMB != 6144 || g0.ComputeCapability != "7.5" {
		t.Fatalf("unexpected gpu0 profile: %+v", g0)
	}
	if g0.UtilizationPct != 12 || g0.TempC != 41 || g0.PowerW != 29.5 {
		t.Fatalf("unexpected gpu0 metrics: %+v", g0)
	}
	g1 := gpus[1]
	if g1.Cores != 3584 || g1.SMCount != 28 || g1.VramTotalMB != 12288 || g1.PowerW != 0 {
		t.Fatalf("unexpected gpu1: %+v", g1)
	}
	reg := g1.ToRegisterGPU()
	if reg.Index != 1 || reg.Cores != 3584 || reg.VramTotalMB != 12288 {
		t.Fatalf("unexpected register payload: %+v", reg)
	}
}

func TestParseNvidiaSmiUnknownModel(t *testing.T) {
	gpus, err := ParseNvidiaSmi([]byte("0, Some Future GPU, 00000000:03:00.0, 9.0, 16384, 0, 30, 10\n"))
	if err != nil {
		t.Fatalf("ParseNvidiaSmi: %v", err)
	}
	if len(gpus) != 1 {
		t.Fatalf("expected 1 GPU, got %d", len(gpus))
	}
	if gpus[0].Cores <= 0 {
		t.Fatalf("unknown models need a positive fallback core count, got %d", gpus[0].Cores)
	}
	if gpus[0].ComputeCapability != "9.0" {
		t.Fatalf("compute capability = %q", gpus[0].ComputeCapability)
	}
}
