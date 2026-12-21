# GPUVM

**ARM64 auf der GPU.** GPUVM ist ein Experiment: ein AArch64-Hypervisor, bei dem ein vCPU-Core
als CUDA-Thread auf der GPU läuft, der Guest-RAM aber normaler Host-RAM bleibt. Dazu kommt eine
clusterfähige Control Plane mit Dark-Mode-Webpanel (Go/Goravel + Vanilla HTML/CSS/JS), die
Nodes, mehrere GPUs pro Host und VMs überwacht und steuert.

> Status: Phase 0/1 des Hypervisor-Kerns sind als Prototyp lauffähig: ein gemeinsamer
> AArch64-Interpreter läuft als CPU-Referenz und als CUDA-Kernel auf der GPU, mit
> differential-getesteten Testprogrammen gegen QEMU (ALU, Memory, Branches, Benchmark) —
> siehe [`docs/findings.md`](docs/findings.md). Der volle Ubuntu-Boot (Phasen 2–5: komplettes
> A64 inkl. FP/NEON, Exceptions/MMU/GIC/Timer, virtio, Linux/Ubuntu, Netzwerk) steht noch aus.
> Das Webpanel, die Cluster-API, der Scheduler mit den harten Single-GPU-Regeln und der echte
> Node-Agent (`nvidia-smi`) sind bereits lauffähig; Demo-Daten sind strikt opt-in.

## Harte Regeln

- **1 VM = genau 1 GPU.** Eine VM läuft niemals über mehrere GPUs (kein Cross-GPU/Striping).
- **vCPUs ≤ GPU-Cores.** Eine VM kann nie mehr vCPUs nutzen, als die gewählte GPU Cores hat.
- **Kein Overcommit:** Die Summe der allozierten vCPUs/VRAM auf einer GPU bleibt innerhalb der
  GPU-Kapazität. Durchgesetzt in Scheduler, API und UI.

## Schnellstart (Panel)

Voraussetzungen: Go 1.25+ (Toolchain wird bei Bedarf automatisch geladen), Linux.

```bash
cd panel
cp .env.example .env
go run . artisan key:generate   # falls APP_KEY noch leer ist
# Optional für Demo-Daten: PANEL_DEMO_MODE=true in .env setzen
go run .                        # http://127.0.0.1:3000
```

Login (Dev-Default): `admin` / `admin` (überschreibbar via `PANEL_ADMIN_PASSWORD`).
Optional: `PANEL_OPERATOR_PASSWORD`, `PANEL_VIEWER_PASSWORD` für weitere Rollen.

Wichtige Env-Variablen:

| Variable | Default | Bedeutung |
|---|---|---|
| `PANEL_DEMO_MODE` | `false` | **Nur explizit:** simulierte Demo-Daten/Seeds/Simulator. Default = Echtbetrieb ohne Fake-Werte |
| `PANEL_ADMIN_PASSWORD` | `admin` | Admin-Passwort |
| `CLUSTER_TOKEN` | `gpuvm-dev-token` | Token für Node-Agent-API (`X-Cluster-Token`) |
| `PANEL_STATE_PATH` | `storage/panel_state.json` | Persistenz der Control Plane (Demo nutzt getrenntes `panel_demo_state.json`) |
| `CLUSTER_NAME` | `gpuvm-cluster` | Anzeigename des Clusters |

### Keine Fake-Daten-Regel

Im Echtbetrieb (`PANEL_DEMO_MODE=false`, Default) zeigt das Panel **ausschließlich echte
Werte**: GPU-Inventar und -Metriken kommen vom Node-Agent (`nvidia-smi`/NVML), Heartbeats und
Offline-Erkennung sind real, VM-/Guest-Telemetrie kommt später aus dem Hypervisor-Control-Block.
Solange der Runtime nicht angeschlossen ist, gibt es keine Fake-VMs/Transitions: VM-Lifecycle-
Endpunkte liefern `501 runtime_not_connected`, `/api/nodes/simulate` liefert `403`.
Seeds, Jitter-Metriken, Fake-Konsolen und simulierte Nodes existieren **nur** bei explizitem
`PANEL_DEMO_MODE=true` (eigenes State-File, klar als „Demo-Daten“ gebrandet; Test
`TestRealModeHasNoFakeData` erzwingt die Trennung).

## Hypervisor-Kern (Phase 0/1)

Der gemeinsame AArch64-Kern liegt in `shared/a64_isa.hpp` (host + device).

```bash
# CPU-Referenz + GPU-Runner bauen
make all

# Cross-Tools (aarch64 binutils + qemu-aarch64-static) ohne Root nach .tools/root holen
./scripts/fetch_tools.sh

# Differential-Tests: jedes tests/isa/*.S gegen QEMU-Oracle, CPU-Ref und GPU (VRAM + zero-copy)
./scripts/run_isa_tests.sh

# Einzelnes Programm direkt auf der GPU ausführen (Raw-Image, geladen bei 0x400000)
./gpu/gpuvm-gpu --raw /tmp/alu.bin --base 0x400000 --cache vram
./gpu/gpuvm-gpu --raw /tmp/alu.bin --base 0x400000 --cache zero-copy
```

Gemessen auf der RTX 2060 (Details in [`docs/findings.md`](docs/findings.md)):
CPU-Referenz ~30–33 MIPS, GPU-Interpreter ~2.0 MIPS bei 1 CUDA-Thread = 1 vCPU,
QEMU TCG ~627 MIPS im selben Benchmark. Alle ISA-Tests (ALU, Memory, Branches,
Benchmark) stimmen byte-genau mit QEMU überein — auf CPU und GPU in beiden Cache-Modi.

## Node-Agent (Cluster)

Ein Host mit GPUs betreibt den Node-Agenten. Er erkennt GPUs per `nvidia-smi`, registriert sich
beim Coordinator und sendet Heartbeats inkl. GPU-Metriken:

```bash
cd panel
go build -o /tmp/gpuvm-nodeagent ./cmd/nodeagent

COORDINATOR_URL=http://<coordinator>:3000 \
CLUSTER_TOKEN=$CLUSTER_TOKEN \
NODE_ID=node-4 NODE_NAME=gpu-node-04 \
/tmp/gpuvm-nodeagent
```

Ohne Heartbeat (> 15 s) markiert der Coordinator die Node automatisch als offline. Im Panel
unter **Nodes & Cluster** lassen sich alternativ simulierte Nodes mit 1–8 GPUs hinzufügen.

## Panel-Funktionen (MVP)

- Dark-Mode-UI im Proxmox-Stil: Sidebar-Tree `Datacenter → Nodes → GPUs/VMs`, Breadcrumbs,
  dichte Tabellen, Status-Badges, KPI-Karten.
- **Dashboard:** Cluster-Health, GPU-/VRAM-Auslastung, Guest-Throughput/Exit-Rate (echte
  Hypervisor-Telemetrie; Demo nur im Demo-Modus), GPU-Karten, VM-Tabelle, Live-Sparkline, Event-Feed.
- **Node-Ansicht:** GPU-Inventar (Modell, PCI, SMs, Cores, VRAM, Temp/Power/Util), VMs, Aktionen.
- **VM-Ansicht:** Status, GPU-Pinning, vCPU/RAM/VRAM/Disk, Start/Stop/Reboot/Kill,
  Bearbeiten/Löschen, simulierte serielle Konsole, VM-Events.
- **Cluster-Ansicht:** Node-Liste, Registrierungs-API (curl-Beispiel), Placement-Invarianten.
- **Events & Tasks:** Filterbare Historie aller Aktionen/Scheduler-Entscheidungen.
- **Auth:** signiertes Session-Cookie (HMAC-SHA256, HttpOnly, SameSite=Lax), Rollen
  `admin`/`operator`/`viewer`.
- **Demo-Modus:** nur opt-in, klar gebrandet, getrenntes State-File; keine Vermischung mit Echtbetrieb.

## API (Auszug)

Alle Panel-Endpunkte unter `/api` benötigen ein Session-Cookie (Login: `POST /api/login`).
Node-Agent-Endpunkte nutzen `X-Cluster-Token`.

| Methode | Pfad | Beschreibung |
|---|---|---|
| `POST` | `/api/login` | `{username, password}` → Session-Cookie |
| `GET` | `/api/state` | Kompletter Cluster-Snapshot (Nodes, GPUs, VMs, Events, Overview) |
| `GET` | `/api/nodes`, `/api/nodes/{id}` | Node-Inventar / Node + VMs |
| `GET` | `/api/gpus` | Alle GPUs im Cluster |
| `GET/POST` | `/api/vms` | VMs listen / erstellen (validiert gegen §4.8) |
| `GET/PUT/DELETE` | `/api/vms/{id}` | VM lesen / ändern / löschen |
| `POST` | `/api/vms/{id}/action` | `{action: start\|stop\|reboot\|kill}` |
| `POST` | `/api/nodes/simulate` | Simulierte Node mit 1–8 GPUs anlegen |
| `DELETE` | `/api/nodes/{id}` | Node entfernen (nur ohne VMs) |
| `GET` | `/api/events` | Event-/Task-Log |
| `POST` | `/api/nodes/register` | Node-Agent-Registrierung (`X-Cluster-Token`) |
| `POST` | `/api/nodes/{id}/heartbeat` | Node-Heartbeat inkl. Metriken (`X-Cluster-Token`) |

Fehlerformat: `{"error": "...", "code": "..."}`; Scheduler-Regeln liefern `409`/`422` mit
Codes wie `gpu_cores_exceeded`, `gpu_node_mismatch`, `insufficient_gpu_cores`,
`insufficient_gpu_vram`, `vm_running`, `node_offline`.

## Tests

```bash
cd panel
go test ./scheduler ./nodeagent ./app/services
# API-Smoke-Test gegen laufenden Server:
BASE_URL=http://127.0.0.1:3000 ./scripts/smoke.sh
```

Abgedeckt: Placement-Invarianten (Single-GPU, Cores-Cap, Overcommit, Offline-Nodes),
VM-Lifecycle, Multi-GPU-Hosts, Node-Register/Heartbeat/Offline-Erkennung, Persistenz-Roundtrip,
Auth-Tokens, `nvidia-smi`-Parser sowie `TestRealModeHasNoFakeData` (echter Modus startet leer,
keine synthetischen Metriken, Demo-State wird nie geladen).

## Projektstruktur

```
PLAN.md                  # vollständiger Hypervisor-/Panel-/Cluster-Plan
Makefile                 # CPU-Ref + GPU-Runner bauen, Tests
shared/a64_isa.hpp       # gemeinsamer AArch64-Kern (Host + CUDA Device)
ref/cpu_main.cpp         # CPU-Referenz-Interpreter + Syscall-Emulation
ref/                     # baut ref/a64ref
gpu/vcpu_runner.cu       # CUDA-Kernel + Runner (VRAM-Mirror / Zero-Copy)
tests/isa/               # *.S Differential-Tests (ALU, Memory, Branch, Bench)
scripts/                 # fetch_tools.sh, run_isa_tests.sh
docs/findings.md         # Messergebnisse Phase 0/1
panel/                   # Go + Goravel Control Plane & Webpanel
  app/http/              # Controller, Auth-Middleware
  app/services/          # Store, Simulator, Auth, Persistenz
  model/                 # Node/GPU/VM/Event-Typen, GPU-Presets
  scheduler/             # harte Single-GPU-/Cores-/Kapazitätsregeln
  nodeagent/             # GPU-Erkennung + Coordinator-Client
  cmd/nodeagent/         # Node-Agent-Binary
  public/                # index.html, assets/app.css, assets/app.js, favicon
  scripts/smoke.sh       # API-Smoke-Test
  tests/                 # Goravel-Tests
```

## Roadmap

Der Hypervisor-Kern (AArch64-Interpreter auf CUDA, Host-RAM + VRAM-Cache, MMU/TLB, GIC/Timer,
virtio, Linux/Ubuntu-Boot, Performance-Messung) folgt dem Phasenplan in [`PLAN.md`](PLAN.md).
Die Control Plane ist so gebaut, dass der Node-Agent später die echten `gpuvm`-Prozesse startet
und Telemetrie aus dem GPU-Control-Block liefert.

## Lizenz

MIT — siehe [`LICENSE`](LICENSE).
