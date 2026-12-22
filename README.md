# GPUVM

**ARM64 auf der GPU.** GPUVM ist ein Experiment: ein AArch64-Hypervisor, bei dem ein vCPU-Core
als CUDA-Thread auf der GPU läuft, der Guest-RAM aber normaler Host-RAM bleibt. Dazu kommt eine
clusterfähige Control Plane mit Dark-Mode-Webpanel (Go/Goravel + Vanilla HTML/CSS/JS), die
Nodes, mehrere GPUs pro Host und VMs überwacht und steuert.

> Status: Der Hypervisor-Kern (Phasen 0–5) ist als Prototyp lauffähig. Ein gemeinsamer
> AArch64-Interpreter (`shared/a64_isa.hpp`) läuft standardmäßig als **CUDA-Kernel auf der
> GPU** (`gpu/gpuvm-sys`, Guest-RAM bleibt gepinnter Host-RAM, zero-copy). Der CPU-Runner
> (`hv/hv`) ist nur noch die explizite Entwicklungs-/Debug-Referenz (`GPUVM_BACKEND=cpu`).
> System-Modus (EL0/EL1, Exceptions, MMU/TLB, GICv2, Arch-Timer, PL011, PSCI,
> virtio-blk/rng/net, DTB, libslirp-Netzwerk) bootet eine echte **Ubuntu 22.04.5 arm64**-Rootfs
> auf virtio-blk bis `multi-user.target`: DHCP, DNS, HTTP, SSH-Hostforwarding, `systemd`
> (`networkd`/`resolved`/`timesyncd`/`sshd`) und Python funktionieren; `systemctl --failed`
> ist leer. Dieser komplette Ubuntu-Boot wurde auf dem CPU-Referenz-Runner verifiziert; auf
> der RTX 2060 läuft derselbe Guest als CUDA-Thread (~1,0–1,2 MIPS im Boot, ~1,5 MIPS im
> User-Mode-Benchmark) und der GPU-Prozess ist in
> `nvidia-smi` sichtbar. ISA-Differentialtests (12 Programme inkl. FP/NEON/System) laufen
> byte-genau gegen QEMU auf CPU und GPU — Details/Messwerte in [`docs/findings.md`](docs/findings.md).
> Das Webpanel, die Cluster-API, der Scheduler mit den harten Single-GPU-Regeln und der echte
> Node-Agent (`nvidia-smi` + Hypervisor-Runtime) sind lauffähig; Demo-Daten sind strikt opt-in.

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

### Start/Stop-Skripte

```bash
./scripts/start.sh   # baut Panel + Node-Agent, startet beides, Strg+C stoppt alles
./scripts/stop.sh    # stoppt eine laufende Instanz (auch aus anderem Terminal)
```

`start.sh` nutzt standardmäßig das GPU-Backend (`gpu/gpuvm-sys`), liest `APP_HOST`,
`APP_PORT` und `CLUSTER_TOKEN` aus `panel/.env` und zeigt die Logs mit `[panel]`/`[node]`-Prefix.
Verfügbare Disk-Images werden vom Node-Agent aus `GPUVM_IMAGES_DIR` gemeldet und im VM-Formular
zur Auswahl angeboten.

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
Offline-Erkennung sind real, VM-/Guest-Telemetrie (MIPS, Steps, PC, Disk-I/O, Host-CPU, RSS,
Roh-Konsole) kommen aus dem laufenden Hypervisor-Prozess des Node-Agents. Ohne Node-Agent
bleibt der Cluster leer; `/api/nodes/simulate` liefert `403`. Seeds, Jitter-Metriken,
Fake-Konsolen und simulierte Nodes existieren **nur** bei explizitem `PANEL_DEMO_MODE=true`
(eigenes State-File, klar als „Demo-Daten“ gebrandet; Test `TestRealModeHasNoFakeData`
erzwingt die Trennung).

## Hypervisor-Kern (Phasen 0–5)

Der gemeinsame AArch64-Kern liegt in `shared/a64_isa.hpp` (host + device); Platform
(GIC/Timer/PL011/PSCI/virtio/DTB/slirp) in `hv/machine.hpp`, `hv/hv_platform.*`,
`hv/dtb.hpp`, `hv/net_slirp.hpp`.

```bash
# Cross-Tools (aarch64 binutils + qemu-aarch64-static + libslirp-dev) ohne Root holen
./scripts/fetch_tools.sh

# CPU-Referenz + User-Mode GPU-Runner bauen
make all

# Differential-Tests: jedes tests/isa/*.S gegen QEMU-Oracle, CPU-Ref und GPU (VRAM + zero-copy)
GPUVM_TOOLS_ROOT=.tools/root ./scripts/run_isa_tests.sh

# System-Mode CPU-Referenz bauen (mit libslirp für --net)
make hv

# System-Mode CUDA-Runner bauen (zero-copy Guest-RAM im Host-RAM)
make gpu-sys
```

### Ubuntu ARM64 booten

Der Guest braucht Kernel (`Image`), initramfs und ext4-Rootfs. Die Skripte dokumentieren
den kompletten Bauweg:

```bash
# Ubuntu 22.04 arm64 cloud rootfs + linux-modules-<ver>-generic extrahieren,
# Rootfs konfigurieren (DHCP, SSH, Timeouts, udev/net-Fix, schlanke Services), ext4 bauen:
UBUNTU_ROOT_TAR=/tmp/ubuntu-root.tar.xz \
LINUX_MODULES_DEB=/tmp/linux-modules.deb \
SSH_PUBKEY_FILE=/tmp/gpuvm_sshkey.pub \
ROOT_PASSWORD_HASH="$(openssl passwd -6 gpuvm)" \
OUT=/tmp/gpuvm-root.ext4 ./scripts/build_ubuntu_rootfs.sh

# BusyBox-Initramfs (lädt virtio_blk/net/rng, setzt Wallclock aus bootargs, erzeugt SSH-Hostkey):
ROOTFS_DIR=/tmp/rootfs \
BUSYBOX_BIN=/tmp/busybox-arm64/bin/busybox \
OUT=/tmp/gv-initrd.cpio.gz ./scripts/build_guest_initrd.sh

# Booten auf der GPU (CUDA-Thread, zero-copy Host-RAM, 512 MiB RAM, slirp-Netz):
./gpu/gpuvm-sys --kernel /tmp/vmlinuz.raw --initrd /tmp/gv-initrd.cpio.gz \
  --disk /tmp/gpuvm-root.ext4 \
  --bootargs "console=ttyAMA0,115200 earlycon=pl011,0x09000000 loglevel=7 root=/dev/vda rw rootwait panic=-1" \
  --ram-mb 512 --net --hostfwd tcp:2222:10.0.2.15:22 --rng

# Nur zur schnellen Fehlersuche (CPU-Referenz, explizit):
./hv/hv --kernel /tmp/vmlinuz.raw --initrd /tmp/gv-initrd3.cpio.gz \
  --disk /tmp/gpuvm-root.ext4 \
  --bootargs "console=ttyAMA0,115200 earlycon=pl011,0x09000000 loglevel=7 root=/dev/vda rw rootwait panic=-1" \
  --ram-mb 512 --net --hostfwd tcp:2222:10.0.2.15:22 --rng

ssh -i /tmp/gpuvm_sshkey -p 2222 root@127.0.0.1
```

Hinweis: Der GPU-System-Runner erreicht je nach Boot-Phase ~0,5–1,2 MIPS (einfacher
User-Mode-Loop ~1,5 MIPS) und ist damit rund 10–20× langsamer als die CPU-Referenz
(ein CUDA-Thread = eine Warp-Lane); ein vollständiger Ubuntu-Boot dauert dort entsprechend
lange. Mit `earlycon=pl011,0x09000000` erscheinen die ersten Kernel-Zeilen nach ca. 60–90 Mio.
Guest-Schritten (~1,5–2,5 min auf der GPU), danach zeigt die Konsole laufend Boot-Fortschritt.
Bei 4096 MB RAM kommt zwischen `efi: UEFI not found.` und den nächsten Zeilen eine stille
Kernel-Init-Phase von ~40 Mio. Schritten (auf der CPU-Referenz genauso; 512–1024 MB sind für
GPU-Tests deutlich schneller). Die Panel-Konsole zeigt oberhalb der Ausgabe live Schritte,
MIPS und PC des vCPU-Threads an, damit sichtbar ist, dass der Guest weiterrechnet.
Der GPU-Prozess ist währenddessen in `nvidia-smi` sichtbar und der Host-Prozess selbst
verbraucht nur wenig CPU (Slice-Orchestrierung, Devices/slirp).

Das Beispiel-Image `/tmp/gpuvm-root.ext4` ist ein **Ubuntu 22.04.5 LTS arm64** Cloud-Rootfs
(ext4, Hostname `gpuvm`, Root-Passwort `gpuvm`, SSH-Key `/tmp/gpuvm_sshkey`), gebaut mit
`scripts/build_ubuntu_rootfs.sh`; Kernel `/tmp/vmlinuz.raw` ist `5.15.0-208-generic` arm64,
Initramfs `/tmp/gv-initrd3.cpio.gz`.

Optionen: `--max-steps 0` (unbegrenzt), `--no-uart` (kein Live-UART auf stdout),
`--uart-log FILE`, `--hostfwd tcp|udp:hostport:guestip:guestport`, `--rng`.
Die Host-Stdin wird als PL011-RX in den Guest gespeist.

Der GPU-Runner kann Guest-RAM optional als **VRAM-Page-Cache** spiegeln
(`GPUVM_VRAM_CACHE=1`, Default **aus**): Guest-RAM bleibt kanonisch im Host-RAM, die
GPU liest/schreibt gegen einen VRAM-Spiegel und nur dirty Pages werden an jedem
Slice-Boundary gebatcht zurückgeschrieben/aufgefrischt. Er ist experimentell: der
per-Slice-Dirty-Sync erzeugt bei großen Guests (4096 MB) spürbaren Host-Overhead,
und das Profiling zeigt ohnehin, dass RAM-Latenz nicht der Flaschenhals ist.
Profiling (Clock64-Cycles pro Slice) gibt es als Opt-in-Build:
`nvcc ... -DGPUVM_PROFILE` — dann druckt `gpuvm-sys` `cycles/step` plus die
Aufteilung `fetch/mem/translate/compute`.

Gemessene Werte auf dem Dev-Host (AMD A8-6600K, 31 GB RAM, RTX 2060, Details in
[`docs/findings.md`](docs/findings.md)):

| Backend / Modus | Guest-MIPS | Anmerkung |
|---|---:|---|
| CPU-Referenz, User-Mode-Benchmark | ~30–33 MIPS | 1 Thread |
| CPU-Referenz, System-Mode-Boot | ~11–14 MIPS | Ubuntu-Boot ~7–11 min |
| GPU RTX 2060, User-Mode (`gpuvm-gpu`) | ~1.5 MIPS | 1 CUDA-Thread = 1 vCPU, 1/32 Warp-Lanes, Shared-Memory-State + I-Line-Cache |
| GPU RTX 2060, System-Mode (`gpuvm-sys`) | ~0.5–1.2 MIPS | je nach Boot-Phase; VRAM-Page-Cache + Zero-Copy-Fallback |
| QEMU TCG (User-Mode-Referenz) | ~627 MIPS | Oracle, nicht Teil des Hypervisors |

Der GPU-System-Mode-Runner führt denselben AArch64-Interpreter als CUDA-Thread aus
(Guest-RAM bleibt gepinnter Host-RAM, zero-copy über PCIe). Ein vollständiger Ubuntu-Boot
ist auf der RTX 2060 wegen der Host-Roundtrips pro Trap/Slice unpraktisch langsam; die
ISA- und System-Pfade werden auf CPU vollständig getestet und auf GPU gegengeprüft.

## Node-Agent (Cluster)

Ein Host mit GPUs betreibt den Node-Agenten. Er erkennt GPUs per `nvidia-smi`, registriert sich
beim Coordinator und sendet Heartbeats inkl. GPU-Metriken:

```bash
cd panel
go build -o /tmp/gpuvm-nodeagent ./cmd/nodeagent
cd ..
make gpu-sys   # baut gpu/gpuvm-sys (CUDA, Default-Backend)

GPUVM_KERNEL=/path/to/Image \
GPUVM_INITRD=/path/to/initrd.cpio.gz \
GPUVM_IMAGES_DIR=/var/lib/gpuvm/images \
GPUVM_BOOTARGS="console=ttyAMA0,115200 earlycon=pl011,0x09000000 loglevel=7 root=/dev/vda rw rootwait panic=-1" \
COORDINATOR_URL=http://<coordinator>:3000 \
CLUSTER_TOKEN=$CLUSTER_TOKEN \
NODE_ID=node-4 NODE_NAME=gpu-node-04 \
/tmp/gpuvm-nodeagent
```

`GPUVM_BACKEND` ist standardmäßig `gpu` (guest vCPUs laufen als CUDA-Threads); `cpu` ist nur
für Debug/Referenz gedacht.

Ohne Heartbeat (> 15 s) markiert der Coordinator die Node automatisch als offline.
Im Echtbetrieb startet der Node-Agent echte Hypervisor-Prozesse (`hv/hv` bzw.
`gpu/gpuvm-sys`) für VM-Kommandos aus der Control Plane und meldet deren echte Telemetrie
(Steps/MIPS/PC/Disk-I/O/Console) zurück. Zusätzlich misst er pro VM-Prozess echte
Host-Metriken aus `/proc/<pid>` (CPU-Auslastung eines Cores, RSS-RAM) und betreibt eine
lokale Console-/Metrik-API für das Live-WebSocket des Panels. Relevante Env-Variablen:

| Variable | Bedeutung |
|---|---|
| `GPUVM_BACKEND` | `gpu` (Default, CUDA-Runner) oder `cpu` (nur Entwicklungs-Referenz) |
| `GPUVM_BIN` | Pfad zu `hv/hv` bzw. `gpu/gpuvm-sys` |
| `GPUVM_KERNEL`, `GPUVM_INITRD` | Kernel-`Image` / Initramfs |
| `GPUVM_IMAGES_DIR` | Verzeichnis für Disk-Images (`<vm-id>.img`) |
| `GPUVM_BOOTARGS`, `GPUVM_EXTRA_ARGS`, `GPUVM_NET`, `GPUVM_RNG` | Boot-/Device-Optionen |
| `NODE_HTTP_ADDR` | Lokale Node-Agent-API (Default `127.0.0.1:7444`) |
| `NODE_ADDRESS` | Vom Coordinator erreichbare Adresse der Node-API (Default aus `NODE_HTTP_ADDR` abgeleitet) |
| `HEARTBEAT_INTERVAL` | Heartbeat-Intervall (Default `1s`) |

Im Panel unter **Nodes & Cluster** lassen sich alternativ simulierte Nodes mit 1–8 GPUs
hinzufügen (nur bei `PANEL_DEMO_MODE=true`).

## Panel-Funktionen (MVP)

- Dark-Mode-UI im Proxmox-Stil: Sidebar-Tree `Datacenter → Nodes → GPUs/VMs`, Breadcrumbs,
  dichte Tabellen, Status-Badges, KPI-Karten.
- **Dashboard:** Cluster-Health, GPU-/VRAM-Auslastung, Guest-Throughput/Exit-Rate (echte
  Hypervisor-Telemetrie; Demo nur im Demo-Modus), GPU-Karten, VM-Tabelle, Live-Sparkline, Event-Feed.
- **Node-Ansicht:** GPU-Inventar (Modell, PCI, SMs, Cores, VRAM, Temp/Power/Util), VMs, Aktionen.
- **VM-Ansicht:** Status, GPU-Pinning, vCPU/RAM/VRAM/Disk, Start/Stop/Reboot/Kill,
  Bearbeiten/Löschen, VM-Events, **interaktive Konsole** und **Live-Metriken per WebSocket**.
  - Die Konsole ist die echte serielle Linux-Konsole des Gasts (PL011 `ttyAMA0`, Login-Getty
    im Rootfs aktiviert). Das Panel streamt sie als WebSocket-Terminal mit Tastatureingabe,
    VT100/ANSI-Auswertung, Copy/Paste und Reconnect. Ein pixelbasiertes noVNC würde zusätzlich
    einen Grafik-Stack (`virtio-gpu` + Framebuffer + VNC-Server) im Hypervisor benötigen und
    ist nicht Teil dieses Stands.
  - Live pro WebSocket (250 ms Push): **GPU-Auslastung der VM** (Anteil der Zeit, in der die
    CUDA-Kernel der VM laufen; aus `gpuvm-sys`-Telemetrie), **GPU-Speicher des VM-Prozesses**
    (aus `nvidia-smi --query-compute-apps`), RAM (Host-RSS vs. zugewiesenes Guest-RAM),
    Disk-I/O (virtio-blk Lesen/Schreiben in Bytes/s), Throughput (MIPS), Steps und PC, inkl.
    Live-Chart. Dazu werden die zugewiesenen Ressourcen als Meter angezeigt: GPU-Cores-Kontingent
    (vCPUs / GPU-Cores), RAM und VRAM jeweils genutzt/zugewiesen. Host-CPU des Prozesses steht
    nur als sekundärer Wert daneben. Die Daten kommen direkt aus der Node-Agent-API; fällt sie
    aus, wird auf die Heartbeat-Daten des Coordinators zurückgegriffen.
  - Wichtig zur Einordnung: `nvidia-smi utilization.gpu` zählt, wie lange *irgendein* Kernel
    aktiv ist, nicht wie viele CUDA-Cores belegt sind. Eine VM mit einem aktiven CUDA-Thread
    kann daher 97–100 % „GPU-Util“ zeigen, obwohl effektiv nur 1 CUDA-Thread (1 Lane) rechnet.
    Die v1 führt genau 1 vCPU als 1 CUDA-Thread aus; das vCPU-Feld ist das Kontingent an
    zuweisbaren GPU-Cores (max. = Cores der GPU, nie über mehrere GPUs).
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
| `GET` (WS) | `/api/vms/{id}/ws` | Live-Stream: VM-Metriken + rohe Seriell-Konsole, bidirektional (Tastatureingabe) |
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
# ISA-Differentialtests (QEMU vs. CPU-Referenz vs. GPU, VRAM + zero-copy)
GPUVM_TOOLS_ROOT=.tools/root ./scripts/run_isa_tests.sh

cd panel
go test ./scheduler ./nodeagent ./app/services
# API-Smoke-Test gegen laufenden Server:
BASE_URL=http://127.0.0.1:3000 ./scripts/smoke.sh
```

Abgedeckt: Placement-Invarianten (Single-GPU, Cores-Cap, Overcommit, Offline-Nodes),
VM-Lifecycle, Multi-GPU-Hosts, Node-Register/Heartbeat/Offline-Erkennung, Persistenz-Roundtrip,
Auth-Tokens, `nvidia-smi`-Parser, Prozess-Metriken (`/proc/<pid>`), Console-Input/Snapshot-
Offsets im Node-Agent, Heartbeat-Command-Envelope sowie `TestRealModeHasNoFakeData` (echter
Modus startet leer, keine synthetischen Metriken, Demo-State wird nie geladen).

## Projektstruktur

```
PLAN.md                  # vollständiger Hypervisor-/Panel-/Cluster-Plan
Makefile                 # CPU-Ref + GPU-Runner bauen, Tests
shared/a64_isa.hpp       # gemeinsamer AArch64-Kern (Host + CUDA Device), User + System Mode
ref/cpu_main.cpp         # CPU-Referenz-Interpreter (User-Mode) + Syscall-Emulation
hv/                      # System-Mode-Plattform: machine.hpp, dtb.hpp, net_slirp.hpp,
                         # hv_platform.*, hv_main.cpp (CPU-Runner)
gpu/vcpu_runner.cu       # User-Mode CUDA-Kernel + Runner (VRAM-Mirror / Zero-Copy)
gpu/gpuvm_sys.cu         # System-Mode CUDA-Runner (zero-copy Guest-RAM im Host-RAM)
guest/                   # Initramfs-Init + Rootfs-Postinstall (Ubuntu arm64)
tests/isa/               # *.S Differential-Tests (ALU, Memory, Branch, FP, NEON, System, Bench)
scripts/                 # fetch_tools.sh, run_isa_tests.sh, build_guest_initrd.sh,
                         # build_ubuntu_rootfs.sh
docs/findings.md         # Messergebnisse, Bugs, System-Mode-Status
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
Die Control Plane startet echte `gpuvm`-Prozesse über den Node-Agent und zeigt ausschließlich
deren echte Telemetrie; der persistente GPU-Kernel mit Control-Block/Doorbell sowie
vollständige ISA-Abdeckung über die getesteten Programme hinaus sind nächste Schritte.

## Lizenz

MIT — siehe [`LICENSE`](LICENSE).
