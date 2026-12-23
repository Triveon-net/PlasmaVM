# GPUVM — Plan: ARM64-Hypervisor auf der GPU

## 1. Ziel & Erfolgsdefinition

Wir bauen einen Hypervisor, bei dem **ein vCPU-Core (AArch64) als ein CUDA-Thread auf der GPU läuft**.
Der Guest-RAM bleibt **normaler System-RAM (Host-RAM)**. Alle ARM-Instruktionen (ALU, Loads/Stores,
Branches, FP/SIMD, System-Instruktionen, Exceptions) werden von der GPU interpretiert/übersetzt.
Die GPU hat kein OS, keine CPU-Exceptions und keinen DMA-Zugriff „einfach so“ — das muss der
Hypervisor auf der Host-CPU drumherum emulieren.

**Endziel:** Eine Ubuntu-ARM64-VM bootet, bekommt per DHCP eine IP, kann ins Netz (ping, DNS, HTTP,
`apt update && apt install`), läuft stabil, kann herunterfahren/neu starten — „alles funktioniert“.

**Steuerung & Betrieb:** Dazu gibt es ein modernes Webpanel (Dark-Range, an Proxmox angelehnt) mit
Go/Goravel-Backend und Vanilla HTML/CSS/JS, das das gesamte System überwacht und steuert —
**clusterfähig**, mit **mehreren GPUs pro Host**. Harte Regel: **Eine VM ist immer an genau eine GPU
gebunden und darf nie mehr vCPUs nutzen, als diese GPU Cores hat; eine VM läuft nie über mehrere GPUs.**

### Konkrete Abnahmekriterien für „alles funktioniert“

| Bereich | Test |
|---|---|
| Boot | Ubuntu-Base-Rootfs → systemd `multi-user.target`, Login auf Serieller Konsole |
| Stabilität | `systemctl --failed` leer (bis auf GPU-/HW-spezifisches), keine Kernel-Oops/Panics |
| Zeit/Entropie | Clock läuft korrekt, `getrandom()`/`/dev/urandom` funktioniert |
| Storage | Root auf virtio-blk (ext4), Lesen/Schreiben, `sync`, Reboot überlebt Daten |
| Netzwerk | virtio-net: DHCP-Lease, `ping` Gateway/8.8.8.8, DNS-Auflösung, `curl https://…`, `apt update` + `apt install` |
| Userspace | `gcc hello.c && ./a.out`, `python3`, `bash`, Pipes, Fork/Exec, Signale |
| Power | `shutdown -h now` (PSCI SYSTEM_OFF), `reboot` (PSCI SYSTEM_RESET) |
| Last | `dd`, `tar`, parallele Prozesse, ein kleiner Kernel-Selftest-Lauf |

„Alles funktioniert“ heißt: Standard-Userland/Boot-Pfad funktioniert. Nicht enthalten: GUI, 3D,
GPU-Passthrough in den Guest, ARMv9/SVE, UEFI-SecureBoot.

---

## 2. Realitätscheck (bevor wir Code schreiben)

Das ist der wichtigste Abschnitt. Der Plan soll auch die Frage „ist das eine Idee, die man
weiterverfolgen sollte?“ beantworten — dazu muss er ehrlich sein.

### 2.1 SIMT vs. 1 Core = 1 Thread

Eine GPU ist **SIMT**: Ein Warp hat 32 Lanes, die im Gleichschritt laufen. Ein einzelner
CPU-Core ist eine serielle Dependency-Chain. Bildet man 1 vCPU auf 1 CUDA-Thread ab, ist
**1 von 32 Lanes** aktiv (die anderen sind maskiert, der Warp belegt trotzdem einen Issue-Slot).
Zusätzlich fehlt Branch Prediction, die GPU-Cores sind in-order mit hoher Latenz
(ALU ~4 Cycles, Speicher ~200 Cycles), und ein einzelner Thread kann Latenz nicht verstecken.
=> Single-vCPU-Emulation ist **prinzipbedingt langsam**. Die GPU-Stärke (32+ parallele Lanes)
liegt nur dann auf der Straße, wenn man 32 unabhängige vCPUs in einen Warp packt (SIMT-Batching)
— bei einem 1-Core-Guest nicht der Fall. Das nehmen wir als Messgröße mit, nicht als Blocker.

### 2.2 Speicher: Host-RAM vs. GPU

Die Vorgabe „Guest-RAM ist normaler System-RAM“ kollidiert mit der GPU:

- GPU kann Host-RAM nur über PCIe lesen/schreiben (Zero-Copy / UVA / Pinned Memory).
- Latenz pro Zugriff: ~1–2 µs; Bandbreite für unkoaleszierte Scalar-Loads: deutlich unter
  PCIe-Peak (PCIe 3.0 x16 theoretisch ~15 GB/s, real bei kleinen Zugriffen viel weniger).
- GPU-L2 ist **nicht kohärent** mit der Host-CPU; beide Seiten müssen explizit synchronisieren.

**Lösung (Designentscheidung):** Der **kanonische Guest-RAM bleibt Host-RAM** (gepinnt, in den
GPU-Adressraum gemappt). Die GPU hält sich einen **softwareverwalteten Cache im VRAM**
(page-/blockweise, write-back), damit Instruction-Fetch und Datenzugriffe nicht pro Zugriff
über PCIe gehen. Vor jedem VM-Exit/Device-Zugriff werden Dirty-Lines zurückgeschrieben
(„flush-on-exit“), sodass Host und Geräte-emulation immer den korrekten Stand sehen.
Semantisch ist der RAM also System-RAM; physisch liegt eine Kopie im VRAM.

Alternative wäre Guest-RAM direkt im VRAM (schneller, aber verletzt die Vorgabe) — als
Fallback-Option in den offenen Entscheidungen aufgeführt.

### 2.3 Keine Exceptions/Interrupts/Threads auf der GPU

- GPU-Threads können nicht blockieren, keine dynamischen Syscalls, kein Allokieren, keine
  Host-Calls. Alles, was ein VM-Exit wäre (MMIO, PSCI, Geräte-I/O, ungelöste Sysregs), muss
  als **Flag-Polling in einem persistenten Kernel** + Host-Roundtrip passieren.
- **Wichtig:** Guest-Exceptions (EL0→EL1 SVC, Page Faults, IRQs) bleiben **innerhalb des Guest**
  und werden von der GPU-Emulation selbst abgewickelt (PSTATE/ELR/SPSR/ESR/FAR setzen, auf
  Vector springen). Nur echte Hypervisor-Traps (MMIO, HVC/SMC, WFI, Host-Sysregs) gehen zum Host.
- **Timer** können wir auf der GPU emulieren: PTX `%globaltimer` liefert Nanosekunden. Der
  Generic Timer (CNTVCT/CNTV_CVAL) braucht dann **keinen** Host-Roundtrip pro Tick.
  GIC-Zustand liegt in gemapptem Speicher bzw. GPU-lokal; IRQ-Injektion passiert an
  Basic-Block-Grenzen.

### 2.4 FP/SIMD-Semantik

NEON/FP ist der Teil, wo die GPU eigentlich glänzt — aber GPU-FP und ARM-FP unterscheiden sich:
Roundingsmodi, NaN-Propagation, **Denormals (FTZ/DAZ)**, FPCR/FPSR. Wir nutzen explizite
IEEE-Intrinsics (z. B. `__fadd_rn`, `__fmul_rn`, FMA-Semantik beachten) und testen
differential gegen QEMU/Referenz. GPU-`f16`/Tensor-Cores helfen für ARMv8.0-A64 nicht direkt.

### 2.5 Performance-Erwartung (grob, wird in Phase 1 gemessen)

- Interpreter: ~20–60 GPU-Instruktionen pro Guest-Instruktion, serielle Abhängigkeiten,
  IPC eines einzelnen Threads ~0.1–0.3.
- Grobe Obergrenze: **~1–5 MIPS** pro vCPU (RTX 2060 @ ~1.7 GHz) im optimierten Zustand,
  ohne VRAM-Cache deutlich schlechter wegen PCIe-Latenz.
- Vergleich: QEMU TCG auf diesem Host schafft typischerweise ein Vielfaches davon.
  Linux-Boot (Größenordnung 10⁸–10⁹ Guest-Instruktionen) könnte also **Minuten bis
  (anfangs) Stunden** dauern. Deshalb ist der erste Meilenstein eine **frühe Machbarkeits-
  und Performance-Messung**, nicht erst der Boot.
- **Mögliche sinnvolle Nische** (nur falls Experimente das zeigen): 32 vCPUs pro Warp
  (SIMT-Batching, auch „viele kleine VMs“), nicht Single-Core-Speed.

**Konsequenz:** Wir bauen das Experiment so, dass wir nach Phase 1/2 belastbare Zahlen haben
und die Frage „weiterverfolgen?“ mit Messdaten beantworten können. Kill-Kriterien siehe §8.

---

## 3. Zielhardware & Toolchain

| Sache | Stand |
|---|---|
| Host | Ubuntu 22.04, x86_64, AMD A8-6600K (4 Threads), 31 GB RAM |
| GPU | RTX 2060, 6 GB VRAM, Turing SM 7.5, PCIe x16 |
| CUDA | Toolkit 11.5 (`nvcc`), Treiber 580 / CUDA 13 Runtime |
| Ziel-Guest | AArch64, ARMv8.0-A (Cortex-A72-Profil), **1 vCPU** |

Zu installieren: `qemu-system-arm` (Referenz/Oracle + DTB-Template), `gcc-aarch64-linux-gnu`
(oder Clang-Target), `device-tree-compiler`, `libfdt-dev`, `e2fsprogs`, `debootstrap` (oder
Ubuntu-Base-Tarball), `cmake`, `ninja`. CUDA 11.5 reicht für SM 7.5; kein Upgrade nötig.

---

## 4. Architektur

### 4.1 Überblick

```mermaid
flowchart LR
    subgraph Host["Host-CPU (Linux x86_64) — VMM"]
        H1[VM-Lifecycle / Loader / DTB]
        H2[Device-Model: virtio-net, virtio-blk, PL011-Fallback]
        H3[GIC / Timer-Sync / IRQ-Router]
        H4[Trap-Handler & PSCI]
        H5[Pinned Guest-RAM]
    end
    subgraph GPU["GPU (RTX 2060) — persistenter Kernel"]
        G1[vCPU-Thread: Decode + Execute]
        G2[Software-TLB + Page-Table-Walk]
        G3[VRAM-Cache: Code-Blocks & Dirty Pages]
        G4[GIC/Timer-Fastpath]
    end
    H1 --> G1
    G1 <-->|"mapped Control-Block / Doorbell"| H4
    H3 <-->|"IRQ pending flag"| G1
    H2 <-->|"Guest-RAM + virtqueue"| H5
    G3 <-->|"Page-Sync / Zero-Copy"| H5
    G1 --> G2 --> G3
```

- **Host (C++20, CMake):** VM-Start, Gast-RAM (gepinnt), DTB-Erzeugung, Geräte-Emulation,
  GIC/Timer, Trap-Handling, PSCI, Persistenter Kernel-Start und Watchdog.
- **GPU (CUDA):** persistenter Kernel, ein Block/ein Warp, Lane 0 = vCPU. Später ggf.
  32 Lanes = 32 vCPUs (SMP/Mehr-VM).
- **Machine-Modell:** angelehnt an QEMU `virt` (gleiche Speicherkarte, GIC, PL011, Generic
  Timer, virtio-mmio) — so können wir DTB/Kernel-Erwartungen von QEMU übernehmen und
  differential testen.

### 4.2 vCPU auf der GPU

- **Register-File:** 31×64-bit GPRs + SP/PC/PSTATE + 32×128-bit NEON-Regs + FPCR/FPSR.
  Passt nicht komplett in GPU-Register (255 32-bit-Regs/Thread) → GPRs/Flags in Registern,
  NEON + Shadow-Sysregs in Shared/Local Memory (pro Thread privater Stack ist Local Memory).
- **Execute-Loop:** Decode → Semantik → PC-Update. Erste Version: sauberer Switch/Table-basierter
  Interpreter (C++ mit CUDA-Intrinsics). **Keine** dynamische Speicherallokation im Kernel.
- **Speedup ab Phase 3:** **Decoded-Block-Cache** — ARM-Basic-Block einmal dekodieren in
  kompakte Micro-Ops, im VRAM cachen, per PC+Code-Generation-Key indexiert. Invalidation bei
  Schreibzugriffen auf Code-Seiten (Self-Modifying Code: Linux nutzt das z. B. für Alternatives,
  ftrace, Module, BPF-JIT!). Deshalb bleibt der Interpreter der Fallback; NVRTC/PTX-JIT wäre
  eine spätere Option, nicht Phase 1.
- **Branch-Handling:** direkte/indirekte Branches, Calls/Returns, Bedingungsflags, kein
  Hardware-Predictor → alles Software.

### 4.3 Speichermodell (Host-RAM + GPU-Cache)

- **Kanonischer Gast-RAM:** `cudaHostAlloc(..., cudaHostAllocMapped)` (gepinnt, UVA), in den
  GPU-Adressraum gemappt. Host und Geräte-Emulation greifen direkt darauf zu.
- **GPU-Seite:** physischer Adressraum des Guests wird in Seiten (z. B. 4 KiB) organisiert.
  - **VRAM-Page-Cache** (write-back, LRU): Host-RAM → VRAM on demand; Dirty-Bits pro Seite.
  - **Flush-on-VM-Exit:** vor Device-MMIO, virtio-Queue-Notify, Host-Sysreg-Trap, WFI/PSCI
    werden Dirty-Seiten in den Host-RAM geschrieben und mit `__threadfence_system()` gefencet.
  - **Invalidate:** wenn Host/Gerät Gast-RAM ändert (z. B. virtio-DMA, Disk-Read, ICache-Clean),
    setzt Host ein Generation-/Dirty-Flag; GPU verwirft betroffene Cache-Seiten vor dem
    nächsten Zugriff.
  - **Zero-Copy-Fallback:** Seiten, die selten genutzt werden oder beim ersten Bring-up,
    können direkt über das Mapping gelesen/geschrieben werden (einfachste korrekte Variante
    für Phase 1/2, bevor der Cache kommt).
- **Korrektheit zuerst:** In Phase 1 starten wir mit direktem Zero-Copy (einfach, langsam),
  messen den PCIe-Effekt und schalten dann den VRAM-Cache davor. So ist die Semantik früh
  validierbar.

### 4.4 MMU (Stage-1 im Guest)

Der Guest läuft auf **EL1** (Kernel) / **EL0** (User). Seine Stage-1-Page-Tables liegen im
Guest-RAM; die GPU emuliert die Translation:

- **Software-TLB** im Shared/Local Memory (VA-Page → PA + Rechte).
- TLB-Miss → Page-Table-Walk auf der GPU (4-Level, 4 KiB/2 MiB/1 GiB; 48-bit VA).
- **A/D-Bits** aktualisieren (Guest-Kernel erwartet Access-Flag-Handling; Linux kann HW-AF
  nutzen — wir müssen AF setzen bzw. korrekt melden).
- **Permission Faults/Translation Faults** werden als **Guest-Exception nach EL1** injiziert
  (ESR/FAR/ELR/SPSR), nicht als Host-Exit — Demand Paging/Copy-on-Write laufen komplett im
  Guest auf der GPU.
- **TLB-Maintenance** (`TLBI *`): Single-vCPU → Software-TLB lokal flushen. Später mit SMP:
  IPI-artige Broadcast-Flags.
- **MMIO-Bereiche** (Device-Window) werden vor der MMU-Translation abgefangen: Adresse im
  Device-Range → MMIO-Pfad (inline auf GPU oder Trap zum Host).
- **ASID/VMID:** erstmal ein Guest, ein Adressraum.

### 4.5 Interrupts, Timer, GIC

- **Generic Timer in GPU:** PTX `%globaltimer` (ns) → CNTVCT/CNTPCT-Skalierung, CVAL-Compare,
  IRQ-Auslösung an Block-Grenzen. Host liefert nur Offset/Drift-Korrektur.
- **GIC:** Start mit **GICv2** (einfacher: GICD/GICC MMIO, weniger Sysregs als v3).
  Distributor/Redistributor + CPU-Interface-Zustand kann überwiegend GPU-lokal/in gemapptem
  Shared-Memory emuliert werden; MMIO-Zugriffe auf GIC-Register werden **inline auf der GPU**
  bedient (kein Host-Roundtrip bei ack/eoi!). GICv3 optional später.
- **IRQ-Injektion:** Host/Geräte setzen `irq_pending`-Bits (in gemapptem Speicher); GPU prüft
  an Basic-Block-Grenzen (oder alle N Instruktionen) und liefert die Exception an EL1 aus,
  sofern `PSTATE.I == 0`.
- **WFI/WFE:** Guest idles → GPU-Thread wartet auf IRQ-Flag (spin/poll), Host-Timer oder
  Device-IRQ weckt. Kein Host-Roundtrip nötig, solange die GPU pollt; Watchdog auf Host-Seite.

### 4.6 Geräte & virtio (Host-CPU)

- **PL011 UART** (0x09000000): MMIO inline oder Host; Ausgabe an Host-stdout/Log, Input von stdin.
- **virtio-mmio** ab 0x0a000000: **virtio-blk** (Root-Disk, Host macht `preadv/pwritev` auf
  Image-Datei), **virtio-net** (Host nutzt TAP/Bridge + iptables-NAT oder user-mode-Socket —
  für „Network + DHCP + apt“ reicht ein TAP mit dnsmasq/Systemd-networkd-NAT auf dem Host),
  optional **virtio-rng** (Entropie), **virtio-console** (falls kein PL011).
- **Queue-Notify-Trap:** Guest schreibt Queue-Notify-Register → MMIO-Trap → GPU flusht Dirty-
  Seiten → Host verarbeitet Queue (Descriptor-Ring in Guest-RAM), schreibt Status/Used-Ring,
  setzt IRQ. Host sieht den Guest-RAM direkt (kein DMA-Problem, da RAM kanonisch auf Host liegt).
- **DTB:** Host generiert Device-Tree (per `libfdt` oder Template) mit Memory, 1 CPU, GICv2,
  Timer, PL011, virtio-mmio-Nodes, `/chosen` (bootargs, initrd), PSCI-Methode.
- **PSCI:** HVC/SMC-Traps → Host: `SYSTEM_OFF`, `SYSTEM_RESET`, `CPU_ON` (SMP später),
  `VERSION/FEATURES` inline.

### 4.7 Trap-/Exit-Protokoll

Persistenter CUDA-Kernel wartet auf Arbeit; Host und GPU kommunizieren über einen
**gepinnten, gemappten Control-Block** (Atomics mit System-Scope):

```mermaid
sequenceDiagram
    participant H as Host-CPU
    participant G as GPU vCPU-Thread
    H->>G: run(n_instructions / bis Trap)
    loop Block-Grenzen
        G->>G: IRQ-Pending prüfen (Timer/GIC)
    end
    alt Guest-Exception
        G->>G: EL0/EL1-Exception intern ausliefern
    else Hypervisor-Trap (MMIO/HVC/WFI/Sysreg)
        G->>G: Dirty-Seiten flushen, threadfence_system
        G->>H: exit_reason + PC/Arg in Control-Block, Doorbell
        H->>H: Trap behandeln (Device, PSCI, Sysreg)
        H->>G: Resume(Control-Block aktualisiert)
    end
```

- Exit-Latenz über PCIe: grob 5–20 µs pro Roundtrip. MMIO-Fastpath (GIC/Timer/PL011) und
  GPU-seitige Guest-Exceptions minimieren Exits.
- **Budget/Watchdog:** GPU läuft in Häppchen (z. B. 10⁴–10⁶ Instruktionen oder bis Trap),
  Host kann jederzeit per Flag pausieren/abbrechen (debuggen, Timeout).
- **Debug:** Exit-Grund, PC, Registersnapshot, optional Instruktions-Trace-Ring im VRAM.

### 4.8 Multi-GPU & Scheduling-Invariante (hart)

Ein Host kann **mehrere GPUs** haben (z. B. RTX 2060 + weitere Karten). Der Scheduler und das
API/UI-Modell erzwingen folgende Invarianten, unabhängig von der späteren ISA-Ebene:

1. **Kein Cross-GPU:** Eine VM wird beim Start **genau einer GPU** zugewiesen (Pinning).
   vCPU-Threads einer VM laufen ausschließlich auf dieser GPU. Kein Striping über GPUs.
2. **Cap = GPU-Cores:** `vm.vcpus <= gpu.cores` (CUDA-Cores der gewählten GPU). Die VM kann
   niemals mehr Cores binden als die GPU physisch besitzt. Zusätzlich gilt: die Summe der
   belegten vCPUs auf einer GPU darf `gpu.cores` nicht überschreiten (Slots exklusiv, kein
   Overcommit in v1).
3. **VRAM-Budget:** `vm.vram_mb <= gpu.vram_free_mb` (Guest-RAM-Kopie/Caches im VRAM).
4. **Durchsetzung an drei Stellen:** Scheduler/Placement (vor Start), API-Validierung
   (400/409 bei Verletzung), UI (max. vCPU-Auswahl = Cores der GPU, GPU-Wechsel nur im
   gestoppten Zustand, klare Fehlermeldung).
5. **Datenmodell:** `Gpu{id, node_id, pci_bus, model, sm_count, cores, vram_total_mb,
   vram_used_mb, cores_used}`; `VM{id, node_id, gpu_id, vcpus, vram_mb, ...}`. GPU-Inventar
   wird pro Host erkannt (`nvidia-smi`/NVML; im Dev-Betrieb Mock-Daten).
6. **GPU-Core-Begriff:** 1 vCPU entspricht 1 CUDA-Thread/Core (vgl. §4.2); `cores` = Anzahl
   CUDA-Cores der Karte (RTX 2060: 1920 CUDA-Cores, 30 SMs). Der SIMT-Hinweis aus §2.1 bleibt
   davon unberührt.

### 4.9 Cluster-Architektur

„Clusterfähig“ heißt in v1: mehrere Hosts (Nodes) werden von einer Control Plane verwaltet,
VMs werden auf Nodes/GPUs platziert, Live-Status und Metriken laufen zentral zusammen, und
Befehle (Start/Stop/Reboot/Kill, VM anlegen) werden an die richtige Node geroutet.

- **Rollen:** Ein Panel-Binary kann als **Coordinator** (UI + Cluster-Registry + Placement)
  und/oder **Node-Agent** laufen. Jeder Host mit GPUs betreibt einen Node-Agenten, der das
  lokale GPU-Inventar, VM-Läufe und Telemetrie hält und die Hypervisor-Prozesse kontrolliert.
- **Registrierung/Heartbeat:** Node-Agenten melden sich mit Token beim Coordinator an und
  senden Heartbeats (+ GPU-/VM-Status). Coordinator zeigt Nodes offline/online.
- **Placement:** Beim VM-Anlegen wählt der Coordinator (oder explizit der User) `node_id` +
  `gpu_id`; dabei werden §4.8-Invarianten und freie Kapazität geprüft. Läuft die Node nicht
  oder reicht die GPU-Kapazität nicht, wird abgelehnt. Kein Live-Migration/HA in v1.
- **Transport:** REST/JSON (Goravel), Live-Telemetrie per SSE (oder Polling als Fallback),
  Befehle idempotent mit Request-ID; Token-Auth zwischen Coordinator und Agents.
- **Datenschicht:** Coordinator mit SQLite (Goravel-ORM) für Nodes/GPUs/VMs/Events/Audit;
  Node-Agent hält seinen Zustand lokal und meldet ihn hoch. Cluster-Transport bleibt
  austauschbar (später Postgres/NATS/etc. möglich).
- **Skalierung:** beliebig viele Nodes mit je 1..N GPUs; UI/API adressieren VMs über
  `node_id + vm_id`, GPU-Ressourcen über `node_id + gpu_id`. Testbar mit mehreren
  simulierten Nodes/GPUs ohne echte Hardware.

### 4.10 Webpanel / Control Plane

- **Stack:** Go + **Goravel** (Laravel-artig) als Backend; Frontend **ohne React**: pures
  HTML/CSS/JS (ES-Module), im Goravel-Projekt ausgeliefert. Keine externen CDN-Abhängigkeiten
  (offline-/Selfhost-freundlich, Open Source).
- **Look & Feel:** Dark Mode als Standard (wie Proxmox VE: dunkles Grau/Blau, Sidebar links mit
  Baum `Datacenter → Nodes → VMs / GPUs`, Header mit Node-/Cluster-Status, dichte Tabellen,
  Karten, farbige Status-Badges, Monospace für Technikdaten). Responsive, aufgeräumt,
  dezente Akzente; keine reine „Admin-Bootstrap“-Optik.
- **Funktionen (MVP):**
  - **Dashboard/Übersicht:** Cluster-Health, Nodes online/offline, GPU-Auslastung (Cores,
    VRAM, Temperatur/Power soweit verfügbar), laufende VMs, Event-/Task-Log.
  - **Node-Ansicht:** GPU-Liste mit Modell, Cores gesamt/belegt, VRAM, zugeordnete VMs.
  - **VM-Ansicht:** Status (stopped/running/paused/error), zugewiesene GPU, vCPUs, RAM,
    Netzwerk, Konsolen-Platzhalter (später Seriell-Konsole), Aktionen Start/Stop/Reboot/Kill,
    VM anlegen/bearbeiten/löschen mit GPU-/vCPU-Validierung.
  - **Monitoring:** Live-Metriken pro Node/GPU/VM (Cores belegt, VRAM, Exit-/IRQ-Raten,
    Guest-MIPS sobald Hypervisor existiert) via SSE/Periodic-Refresh; Sparkline-Charts in
    Vanilla JS/Canvas.
  - **Events/Tasks:** laufende und abgeschlossene Aktionen mit Status/Fehlernachricht
    (Proxmox-artige Task-Liste).
  - **Auth:** einfacher Login (Session/Token), Rollen Admin/Operator/Viewer; CSRF-Schutz.
  - **Cluster-Ansicht:** Nodes hinzufügen/entfernen, online/offline, Placement-Vorschau.
- **Umsetzungsreihenfolge:** Zuerst Panel + Control Plane mit Mock-/Sim-Daten (mehrere Nodes,
  mehrere GPUs, Platzhalter-VMs) und funktionierender Scheduler-Invariante; danach andocken an
  den echten Hypervisor (Node-Agent startet/überwacht `gpuvm`-Prozesse, Telemetrie aus dem
  GPU-Control-Block).

### 4.11 Keine Fake-Daten-Regel (verbindlich)

Das fertige/echt betriebene System zeigt im Webpanel **ausschließlich echte Werte**. Es darf
keine einzige erfundene, simulierte oder „hübsch gemachte“ Zahl im Echtbetrieb geben — auch
nicht als Platzhalter, Default, Seed oder UI-Fallback.

- **Echtbetrieb (Default):** `PANEL_DEMO_MODE=false`. Keine Seed-Nodes/VMs, keine simulierten
  Nodes, keine Jitter-/Random-Metriken, keine synthetischen IPs/MACs/Konsolen/Throughput- oder
  Exit-Raten, keine erfundenen Temperaturen/Leistungswerte. Wo (noch) keine Daten vorliegen,
  zeigt die UI leere Zustände bzw. „–“ statt Zahlen. Beispiel: Solange der Hypervisor-Runtime
  nicht angeschlossen ist, liefern VM-Lifecycle-Endpunkte `501 runtime_not_connected` und
  `/api/nodes/simulate` `403 demo_mode_disabled` — statt Fake-Transitions oder Fake-VMs.
- **Demo-Modus (nur explizit):** `PANEL_DEMO_MODE=true` ist strikt opt-in, nutzt ein eigenes
  State-File (`storage/panel_demo_state.json`) und wird in der UI klar als **Demo-Daten**
  gebrandet (Topbar-Badge, Tags an simulierten Ansichten). Seeds, Simulator-Ticker,
  Jitter-Metriken, Fake-Konsolen und `/api/nodes/simulate` existieren ausschließlich hier.
  Demo-State wird niemals in den Echtmodus geladen (und umgekehrt).
- **Datenherkunft im Echtbetrieb:**

  | Anzeige | Einzige zulässige Quelle |
  |---|---|
  | Node-Liste, Status, Heartbeat, Offline-Erkennung | Node-Agent-Registrierung + Heartbeat (`last_seen`), offline nach 15 s |
  | GPU-Inventar (Name, PCI, CC, SMs, Cores, VRAM) | Node-Agent (`nvidia-smi`/NVML) |
  | GPU-Utilisation, Temperatur, Power | Node-Agent-Heartbeat (`nvidia-smi`/NVML) |
  | GPU-Cores belegt / VRAM belegt | Scheduler aus realen VM-Zuweisungen (1 VM = 1 GPU) |
  | VM-Liste, Status, vCPUs, RAM, VRAM, IP, MAC, Konsole | Hypervisor-Runtime / Node-Agent / GPU-Control-Block |
  | Guest-MIPS, Exit-Rate, vCPU-Last | GPU-Control-Block-Telemetrie des Hypervisors |
  | Events/Tasks | reale Aktionen, Scheduler-Entscheidungen, Node-Registrierung/Heartbeat |

- **Tests:** Fixtures/Mocks/Simulatoren dürfen nur im Testprozess und im Demo-Modus existieren,
  nie als Produktions-Seed oder Default-UI-Wert. Ein Test erzwingt den Echtmodus: leerer Start,
  keine synthetischen Metriken durch den Ticker, `501`/`403` für Fake-Operationen, Demo-State
  wird nicht in den Echtmodus geladen.

---

## 5. ISA-Umfang (AArch64, ARMv8.0-A)

Vollständig nötig für „Ubuntu läuft“, in dieser Reihenfolge:

1. **Integer-Basis:** alle Datenverarbeitungsinstruktionen (ADD/SUB/ADC/SBC, logisch, Shifts,
   `*`/`/`/Rem` inkl. 64-bit, MADD/MSUB, CLZ/RBIT/REV, Bitfield UBFM/SBFM/BFM, EXTR, CSEL/CSINC/
   CSINV/CSNEG, CCMP/CCMN, ADR/ADRP, MOVZ/MOVK, PC-rel).
2. **Branches:** B/BL, B.cond, CBZ/CBNZ, TBZ/TBNZ, BR/BLR/RET.
3. **Loads/Stores:** LDR/STR (B/H/W/X, sign/zero-extend), LDRSB/LDRSH, LDRSW, LDP/STP,
   Pre-/Post-Index, LDR (literal), LDUR/STUR, Acquire/Release-Varianten, **Exclusives**
   (LDXR/STXR/LDAXR/STLXR/LDAR/STLR — Linux nutzt LL/SC für Spinlocks/Atomics).
   **LSE-Atomics** (`LDADD` etc.) nur, wenn wir ARMv8.1+ bewerben → erstmal nicht.
4. **FP/SIMD (NEON):** Scalar FP (FMADD, FCVT, FMIN/MAX, FCMP, FCSEL, FMOV, FABS/FNEG, FRINT,
   FPCR/FPSR, Ausnahmen-Masken), Vector-Integer/FP-Operationen, Permute, Load/Store-Strukturen
   (LD1/ST1/LD2/ST2, Interleaved, Replicate), Shift/Extract/Zip/UZP/TRN, Saturating,
   Polymorphic. 32×128-bit Register.
5. **System/Privilege:** MRS/MSR (Guest-Sysregs: SCTLR, TTBR0/1, TCR, MAIR, VBAR, ELR, SPSR,
   ESR, FAR, DAIF, MPIDR, MIDR, CNT*, TPIDR*, SP_EL0/1, ACTLR, ID_AA64*-Feature-Regs),
   SVC/HVC/SMC/BRK/HLT, ERET, WFI/WFE/SEV, DMB/DSB/ISB (inkl. System-Scope),
   TLBI/IC/DC/Cache-Maintenance, `AT` (Address Translate) wo genutzt, CNTP/CNTV.
6. **Interceptor-Prinzip:** Jede Instruktion, die ein Handle braucht, das die GPU nicht kann,
   wird erkannt und als Exit/Trap behandelt (z. B. seltene Sysregs, `DC ZVA` auf MMIO-ähnlich,
   SMC). Unbekannte Instruktion → Undefined-Instruction-Exception in den Guest (wie auf echter
   CPU), nicht Crash des Hypervisors.

**Feature-Wahl:** Cortex-A72-artig (ARMv8.0-A, ohne LSE/CRC/Crypto/SVE als Pflicht — Crypto
braucht Ubuntu nicht zwingend; ID-Regs müssen zur emulierten Feature-Menge passen, sonst
crasht der Guest). AArch32 (32-bit) ist **nicht** geplant; Ubuntu-ARM64-Userland ist rein A64.

**Dekodierung:** Manuell nach ARM ARM Pseudocode, abgesichert durch:
- Differential-Fuzzing gegen **QEMU** (`qemu-system-aarch64`, TCG) und einen **CPU-Referenz-
  Interpreter** derselben Semantik (gleicher C++-Code, ohne CUDA) — jeder Bug in der GPU-Version
  fällt als State-Diff auf.
- **RISU** (oder selbstgebauter Random-Instruction-Stream-Generator) für zufällige Instruktionen
  und Zustände (Flags, Rounding, Denormals).

---

## 6. Boot-Strategie für Ubuntu ARM64

1. **Phase „bare metal“:** eigenes Mini-Init (Assembly/C) → Ausgabe auf PL011 → `hlt`.
   Kein Linux. Testet ISA, MMU, Exceptions.
2. **Linux-Kernel:** eigener/mainline LTS-Kernel (arm64 `Image`, Multi-v8-Defconfig) mit
   unserem DTB, `console=ttyAMA0`, initramfs minimal. Zuerst bis `Start kernel`, dann bis
   `init`.
3. **Ubuntu-Rootfs:** Ubuntu Base 24.04 (oder 22.04) arm64 per `debootstrap` oder Tarball auf
   ext4-Image, Kernel-Module passend, `init=/sbin/init`, `root=/dev/vda`. Paketquelle: Ubuntu
   Ports (arm64). Alternativ Cloud-Image-Rootfs extrahieren — aber direkter Kernel-Boot
   (Image + DTB) ist einfacher als UEFI/GRUB. **UEFI/GRUB** optional später.
4. **Netz:** TAP-Interface auf Host + NAT (nftables) + DHCP/DNS auf Host (dnsmasq) oder
   user-mode Networking im Host-Device-Modell; Guest bekommt `eth0` (virtio-net) per DHCP.
5. **„Alles funktioniert“-Härtung:** siehe Testmatrix §1, inkl. Reboot/Shutdown, Zeit,
   Entropie, `apt`, viele Prozesse.

---

## 7. Repo-Struktur (Vorschlag)

```
GPUVM/
  PLAN.md
  CMakeLists.txt
  panel/                  # Go + Goravel Control Plane & Webpanel
    app/                  # HTTP-Controller, Services, Models (Node, GPU, VM, Event)
    routes/               # Web/API-Routen
    resources/            # Frontend: HTML/CSS/JS (Vanilla, Dark Mode)
    nodeagent/            # Node-Agent: GPU-Inventar, Heartbeat, lokale VM-Steuerung
    scheduler/            # Placement + harte Single-GPU/Cores-Invariante
    tests/                # Scheduler-/API-Invariantentests
  host/
    main.cpp              # CLI, VM-Lifecycle
    memory.{h,cpp}        # pinned RAM, Mapping, Page-Cache-Sync
    dtb.{h,cpp}           # Device-Tree generieren
    trap.{h,cpp}          # Exit-Handling, PSCI, Sysregs
    devices/
      pl011.{h,cpp}
      gic.{h,cpp}
      timer.{h,cpp}
      virtio_mmio.{h,cpp}
      virtio_blk.{h,cpp}
      virtio_net.{h,cpp}
      virtio_rng.{h,cpp}
    control.{h,cpp}       # Control-Block ABI Host<->GPU
  gpu/
    vcpu_kernel.cu        # persistenter Kernel, Execute-Loop
    decode.cuh            # Dekoder (A64)
    alu.cuh / fp.cuh      # Semantik
    mmu.cuh               # Soft-TLB, Walk, Faults
    gic_local.cuh         # IRQ/Timer-Fastpath
    cache.cuh             # VRAM-Page-/Block-Cache
    control.cuh
  ref/
    interpreter_cpu.cpp   # CPU-Referenz (gleiche Semantik, kein CUDA)
    harness.cpp           # Differential-Tests vs. QEMU
  tests/
    isa/                  # generierte/gezielte Instruktionstests
    baremetal/            # Mini-Init, MMU/Exception-Tests
    boot/                 # Linux/Ubuntu-Testskripte
    bench/                # MIPS/PCIe/Boot-Benchmarks
  images/
    build_rootfs.sh       # Ubuntu-Base + ext4-Image
    build_kernel.sh
  scripts/
    run_vm.sh, netns.sh, qemu_oracle.sh
  docs/
    findings.md           # Messergebnisse & Antwort auf „weiterverfolgen?“
```

---

## 8. Phasen, Meilensteine, Kill-Kriterien

| Phase | Inhalt | Akzeptanz | Aufwand (grob) |
|---|---|---|---|
| **0** | Scaffold, Toolchain, CPU-Referenz-Interpreter (A64-Integer-Subset), QEMU-Oracle-Harness | Differenztests grün für Basis-ALU/Branches/Loads | 1–2 Wochen |
| **P** | **Control Plane & Webpanel (Goravel + Vanilla Frontend):** Cluster-Registry, Multi-GPU-Inventar, VM-Lifecycle/Placement, harte Single-GPU-/Cores-Invariante, Events/Tasks, Auth, Dark-Mode-UI; Mock-/Sim-Node-Agent nur hinter `PANEL_DEMO_MODE` (Default aus), Echtbetrieb nur echte Agent-/Hypervisor-Daten (§4.11) | Panel läuft auf §4.10, mehrere simulierte Nodes/GPUs im Demo-Modus sichtbar, VM-Start mit `vcpus > gpu.cores` oder GPU-Wechsel wird abgelehnt, Invariantentests grün, Echtmodus-Test „keine Fake-Daten“ grün | 2–3 Wochen (früh, parallel zu Phase 1) |
| **1** | GPU-Kernel: 1 Thread, Registerfile, Basis-ALU/Branches/Loads direkt über Zero-Copy-Host-RAM; persistentes Kernel + Control-Block; **Benchmark** | Bare-metal-Programm auf GPU reproduziert erwartetes Ergebnis; **gemessene MIPS/PCIe-Latenz** vorliegen | 2–3 Wochen |
| **2** | Vollständiges A64-Integer-Set + Exclusives + FP/NEON; Decoded-Block-Cache + VRAM-Page-Cache; Differential-Fuzzing (QEMU + CPU-Ref + RISU) | Hohe Instruktionsabdeckung, Fuzz über Nacht ohne Diff; Performance-Zahlen mit Cache | 3–5 Wochen |
| **3** | Guest-Exceptions, MMU/Soft-TLB, GIC/Timer, PL011, PSCI; bare-metal-Test-OS; Linux-Kernel bis `init` | Linux bootet bis Userspace (initramfs) auf GPU | 3–5 Wochen |
| **4** | virtio-blk/net/rng/console, DTB, Ubuntu-Base-Rootfs, TAP/NAT/DHCP | Ubuntu bootet bis Login, `apt update` läuft | 2–4 Wochen |
| **5** | Härtung „alles funktioniert“, Testmatrix, Stabilität, Reboot/Shutdown, Zeit/Entropie, Benchmarks | §1-Checkliste komplett grün; `docs/findings.md` mit Zahlen | 2–3 Wochen |
| **6 (optional)** | NVRTC-JIT/Block-Specialization, GICv3, SMP (32 vCPUs/Warp), UEFI-Boot, Snapshot/Debug; echte Node-Agent-Anbindung an Hypervisor-Prozesse, Cluster-Härtung | nach Phase 1–5 entscheiden | offen |

**Kill-/Pivot-Kriterien (früh und ehrlich):**

- **Nach Phase 1:** Wenn selbst ein reiner ALU-Loop ohne Speicherzugriffe < ~0.5 MIPS auf der
  GPU liefert (oder die Zero-Copy-Semantik nicht stabil wird), ist ein Single-vCPU-Ubuntu-Boot
  praktisch nicht sinnvoll → wir dokumentieren die Zahlen und entscheiden über Pivot
  (32-vCPU-Warp-Batching / Mehr-VM-Durchsatz) oder Abbruch.
- **Nach Phase 2:** Wenn der Decoded-Block-/Page-Cache keinen großen Sprung bringt und die
  prognostizierte Boot-Zeit in Stunden geht, stoppen wir vor dem Linux-Boot und schreiben die
  Evaluation statt monatelang zu debuggen.
- **Speicher-Fallback:** Falls die Host-RAM+VRAM-Cache-Kohärenz zu invasiv wird, testen wir
  als Vergleich VRAM-residenten RAM (schnellere Variante) — **nur als Messvergleich**, die
  Vorgabe „Host-RAM“ bleibt Standard.

---

## 9. Teststrategie

1. **Unit/ISA-Tests** pro Instruktionsgruppe (Ergebnisse + Flags + FPCR/FPSR/NaN-Bits).
2. **Differential-Fuzzing:** zufällige Instruktionsströme/Startzustände auf (a) QEMU TCG,
   (b) CPU-Referenz, (c) GPU-Emulator; Vergleich von Regs/Speicher/Flags. RISU als Generator.
3. **Bare-metal-Integrationstests:** Exceptions (SVC, Data Abort, Undefined, IRQ), MMU
   (4 KiB/2 MiB, Permissions, AF/Dirty, TLBI), Timer-Ticks, PSCI.
4. **Linux-Boot-Tests** stufenweise (Early Printk → initramfs → rootfs → systemd).
5. **VM-Testmatrix** aus §1, skriptbar (`tests/boot/run_acceptance.sh`), inkl.
   Netzwerk-Namespace auf Host für sauberes TAP/NAT.
6. **Regression:** Jeder gefundene Bug wird ein Test; Fuzz-Runs laufen reproduzierbar mit Seed.
7. **Control-Plane-/Scheduler-Tests:** API- und Unit-Tests für die harten Regeln aus §4.8:
   `vcpus > gpu.cores` → Ablehnung (409/422), `gpu_id` gehört nicht zu `node_id` → Ablehnung,
   GPU-Wechsel bei laufender VM → Ablehnung, Summe belegter Cores > `gpu.cores` → Ablehnung,
   keine VM über zwei GPUs. Zusätzlich Cluster-Tests mit mehreren Mock-Nodes/GPUs (nur
   Demo-Modus/Testprozess) sowie Echtmodus-Tests für §4.11 (keine Fake-Daten, keine
   synthetischen Metriken, keine Demo-Seeds, 501/403 für nicht angeschlossene Runtime).

---

## 10. Performance-Evaluation (die eigentliche Frage)

Wir messen und dokumentieren:

| Metrik | Wie |
|---|---|
| Guest-MIPS | Bare-metal-Loop, Dhrystone/CoreMark-artig, Load/Store-Mix |
| Exits/s & Exit-Latenz | Zähler im Control-Block + Host-Zeitmessung |
| PCIe-Traffic / Cache-Hit-Rate | GPU-Cache-Zähler (Hits/Misses/Flush-Bytes) |
| Boot-Zeit | bis Kernel-`init`, bis Login, bis `apt update` fertig |
| Syscall-/IRQ-Last | Zähler pro Exit-Grund |
| Vergleich | QEMU TCG single-thread auf demselben Host (Referenz); optional native ARM (Cloud/Pi) |
| GPU-Auslastung | SM-Active-Warps/Utilization (erwartet: ~1 Lane aktiv → miserabel) |

**Erwartete Antwort auf „weiterverfolgen?“:** Für Single-Core-Serien-Code vermutlich nein
(QEMU/native ist deutlich schneller; SIMT passt nicht). Interessant wäre nur
SIMT-Batching (viele vCPUs/VMs pro Warp) oder als Forschungsspielwiese. Die Entscheidung
fällen wir nach Phase 1/2 anhand der gemessenen Zahlen, nicht aus dem Bauch.

---

## 11. Risiken & Gegenmaßnahmen

| Risiko | Auswirkung | Gegenmaßnahme |
|---|---|---|
| GPU-Speicherkohärenz mit Host (PCIe, L2) | stille Datenkorruption | Flush/Fence-Protokoll, mappendes Zero-Copy erst validieren, Stress-Tests, `__threadfence_system` |
| ISA-Umfang/Subtilitäten (Flags, FP, Exclusives, Sysregs) | schwierige, sporadische Boot-Fehler | Differential-Fuzzing gegen QEMU, CPU-Referenz, RISU; Feature-IDs konservativ |
| MMU/Page-Fault/Exception-Semantik | Kernel-Panics | Guest-Exceptions vollständig intern, gezielte MMU-Tests, ESR/FAR exakt |
| GPU-Treiber/Watchdog/Timeout bei langen Kernels | Hänger/Reset | Häppchen-Betrieb, Host-Watchdog, Debug-Pause per Flag |
| PCIe-Latenz bei jedem Speicherzugriff | unbrauchbare Performance | VRAM-Page-Cache, Decoded-Block-Cache, MMIO/GIC/Timer-Fastpath auf GPU |
| CUDA-Toolkit 11.5 vs. Treiber 13.0 | Build-/Runtime-Probleme | SM 7.5 mit 11.5 bauen; bei Problemen Toolkit-Version prüfen/upgraden |
| Zeitaufwand explodiert (Boot-Debug) | Projekt zieht sich | Phasen-Gates + Kill-Kriterien, früh messen statt spät |
| Selbstmodifizierender Code im Linux-Kernel | stale Decoded Blocks | Code-Page-Generation-Counter, Invalidation bei Writes, Interpreter-Fallback |

---

## 12. Nicht-Ziele (v1)

- x86-Emulation, AArch32, ARMv9/SVE/SME, LSE/Crypto als Pflicht.
- **VM über mehrere GPUs** (verbal verboten, siehe §4.8) und **Overcommit von GPU-Cores** in v1.
- Cluster-HA/Auto-Failover, Live-Migration, verteilter Konsens (Raft o. ä.) — nicht in v1;
  Cluster v1 = zentrale Registry + Node-Agents + Placement.
- SMP im Guest (1 vCPU laut Vorgabe; 32-vCPU-Warp-Packing ist Option Phase 6).
- UEFI/SecureBoot/GRUB (direkter Kernel-Boot zuerst), GUI, GPU-Passthrough in den Guest.
- Snapshots, Live-Migration, verschachtelte Virtualisierung.
- Performance-Parität mit QEMU/KVM — das ist ein Experiment, kein Produkt.

---

## 13. Offene Entscheidungen vor dem „Go“

1. **Speicherdesign bestätigen:** Host-RAM kanonisch + VRAM-Page-/Block-Cache + Flush-on-Exit
   (wie gewünscht), mit Zero-Copy als erste einfache Stufe? Oder soll ich von Anfang an
   VRAM-resident testen (schneller, aber Guest-RAM wäre dann VRAM)?
2. **Ubuntu-Version/Rootfs:** Ubuntu Base 24.04 arm64 vs. 22.04? (Vorschlag: 24.04, Kernel
   mainline LTS bzw. Ubuntu-Kernel — endgültige Wahl in Phase 3/4).
3. **Boot-Weg:** Direkter Kernel-Boot (`Image` + DTB) zuerst, UEFI/GRUB optional später?
4. **Netzwerk:** TAP + NAT + dnsmasq auf dem Host (empfohlen, reales Bridging-Gefühl) oder
   user-mode Networking im Host-Device-Modell (einfacher, kein Root/TAP)?
5. **GIC:** GICv2 zuerst (einfacher) und GICv3 später? (Vorschlag: ja.)
6. **SMP/Multi-vCPU:** nur als optionales Phase-6-Experiment oder gar nicht?
7. **Abbruch-/Pivot-Regeln** aus §8 akzeptiert? (Dann stoppen wir früh mit Messdaten,
   falls die Zahlen gegen die Idee sprechen.)

---

*Status: Plan steht (inkl. Webpanel, Cluster, Multi-GPU-Invariante, §4.11 Keine-Fake-Daten-Regel).
Phase P ist als MVP umgesetzt: Goravel-Control-Plane, Dark-Mode-Panel, Cluster-API, Scheduler-Invarianten,
Node-Agent (`nvidia-smi`-Detektion + Heartbeat), Persistenz, Auth, Tests und API-Smoke-Test.
Demo-/Sim-Daten sind strikt opt-in (`PANEL_DEMO_MODE`, Default aus); Echtbetrieb zeigt nur echte
Agent-/Hypervisor-Daten.

Phasen 0–5 sind als Prototyp umgesetzt: gemeinsamer AArch64-Kern (`shared/a64_isa.hpp`) für
CPU-Referenz (`ref/cpu_main.cpp`), User-Mode-GPU-Runner (`gpu/vcpu_runner.cu`) und
System-Mode-Plattform (`hv/`, `gpu/gpuvm_sys.cu`); QEMU-Differential-Tests (`tests/isa/*.S`,
12 Suites inkl. FP/NEON/Misc/System/Benchmark, CPU + GPU in VRAM- und Zero-Copy-Modus).
Die Ubuntu-22.04.5-arm64-Rootfs bootet auf virtio-blk bis systemd `multi-user.target`
(DHCP/DNS/HTTP/SSH/resolved/networkd/timesyncd; `systemctl --failed` leer); Details und
Messwerte stehen in `docs/findings.md` (CPU-System-Mode ~11–14 MIPS, Ubuntu-Boot ~7,5 min;
GPU-System-Mode zero-copy ~0.9–1.2 MIPS (optimiert: hierarchisches Decode-Dispatch,
I-Line-Cache im Shared Memory, ausgelagertes SIMD/FP); GPU-User-Mode ~1.5 MIPS).
Die Control Plane ist an den echten Node-Agent/VM-Runtime angedockt (keine Fake-Werte im
Echtbetrieb).

Der Node-Agent startet standardmäßig das GPU-Backend (`GPUVM_BACKEND=gpu`, `gpu/gpuvm-sys`):
Guest-vCPUs laufen als CUDA-Thread, Guest-RAM bleibt gepinnter Host-RAM (zero-copy); die
CPU-Referenz (`hv/hv`) ist nur expliziter Debug-Fallback. Der GPU-Runner wartet mit
`cudaStreamSynchronize` unter `cudaDeviceScheduleBlockingSync`, damit der Host-Prozess nicht
spinnt (gemessen: GPU-Kernel aktiv ~98 %, Host-CPU ~4–13 %, `nvidia-smi` listet
`gpuvm-sys`, ~0,9–1,2 MIPS im Boot).

Panel-Live-Zugriff ist umgesetzt: Die VM-Konsole ist ein interaktives WebSocket-Terminal
(echte PL011-/UART-Ausgabe und Tastatureingabe über `stdin` → `uart_inject`, VT100/ANSI-Auswertung,
serial-getty auf `ttyAMA0` im Rootfs aktiviert). Der Boot setzt `earlycon=pl011,0x09000000`,
damit die Konsole schon nach ~60–90 Mio. Guest-Schritten erste Kernel-Zeilen zeigt (auf der GPU
~1,5–2,5 min statt vorher ~12 min bis zur ersten Ausgabe). Pro VM wird per WebSocket (250 ms) live
GPU-Auslastung der VM (Kernel-Busy-Anteil aus `gpuvm-sys`), GPU-Speicher des Prozesses, RAM
(Host-RSS), Disk-I/O (virtio-blk-Zähler + `/proc/<pid>`/Telemetrie), MIPS, Steps und PC gestreamt;
zugewiesene Ressourcen (GPU-Core-Kontingent, RAM, VRAM) werden als Meter genutzt/zugewiesen
angezeigt, Host-CPU nur sekundär. Quelle ist die lokale Node-Agent-API mit Fallback auf die
Heartbeat-Daten. `nvidia-smi utilization` ist Kernel-Aktivitätszeit, nicht die Anzahl belegter
CUDA-Cores; v1 führt 1 vCPU als 1 CUDA-Thread aus, das vCPU-Feld ist das GPU-Core-Kontingent.
Ein pixelbasiertes noVNC (Grafik-Framebuffer statt Textkonsole) würde einen separaten
`virtio-gpu`-/Framebuffer-/VNC-Stack erfordern und bleibt optionaler späterer Ausbau.

Nächste Schritte: persistent CUDA-Kernel + Control-Block/Doorbell, Page-Cache/Decoded-Block-Cache,
Restliche ISA-Abdeckung/RISU-Fuzzing, Hardware-nahe Beschleunigung der MMU/Traps und breitere
Distro-/Lasttests auf der GPU.*

## Stand: 4096-CPU-Kernel, GICv3 und massive SMP-Fähigkeit

- Neuer Guest-Kernel `5.15.225-gpuvm` mit `CONFIG_NR_CPUS=4096`, `CONFIG_ARM_GIC_V3=y`, `HZ=100`,
virtio-blk/net/rng built-in; Config + Build-Skript im Repo (`guest/kernel.config`,
`scripts/build_kernel.sh`). Nachweis: `rcu: restricting CPUs from NR_CPUS=4096 to nr_cpu_ids=N`,
`smp: Brought up 1 node, N CPUs` (getestet bis 64 vCPUs, alle online, inkl. Aff1-Redistributoren).
- GICv3 vollständig emuliert (Distributor, Redistributor, ICC-Systemregister, SGI1R-Routing für
MPIDR Aff0/Aff1/Aff2). `sysreg_key`-Kollision behoben, die `ICC_AP0R0_EL1` auf `TPIDR_EL1` gemappt
hatte (zerstörte das per-CPU-Offset beim IRQ-Descriptor-Alloc).
- Hot-ICC-Register (`PMR`, `CTLR`, `SRE`, `IGRPEN`, `IAR1`, `EOIR1`, `DIR`, `HPPIR1`, `AP*`) werden
im vCPU direkt emuliert; Host synchronisiert Pending/Ack/EOI nur an Slice-Grenzen. Das entfernt
tausende Host-Roundtrips/s bei vielen vCPUs (64 vCPUs: ~14.8 MIPS aggregiert beim SMP-Bringup).
- MMU-Fix: Datenzugriffe über eine 4-KiB-Seitengrenze werden in zwei Translationen gespalten.
Vorher las der zweite Teil physisch zusammenhängend statt virtuell korrekt; das hat EL0-Dynamic-Linker
(z. B. `getmntent` an der Seitengrenze) korrumpiert. Damit bootet das Ubuntu-Rootfs wieder korrekt
bis systemd (`Welcome to Ubuntu 22.04.5 LTS!`, `systemd 249`).
- Fast-Path-Optimierungen: Instruction-Page-Translation ohne Slow-Step, Flag-Berechnung für
non-S ADD/SUB übersprungen, Raw-Page-TLB-Cache; Single-vCPU-Boot ~1.7 MIPS (ALU-Bench ~3.4 MIPS),
mehrere vCPUs skalieren parallel auf der GPU (32 vCPUs ~8.3 MIPS, 64 vCPUs ~14.8 MIPS aggregiert).
- 1 vCPU = 1 CUDA-Thread bleibt die Abbildung; `--vcpus N` aus dem Panel/Node-Agent resultiert in
N vCPUs im DTB und N gestarteten GICv3-Redistributoren. Maximalwert ist 4096.

## Stand: Fast-Path-LDP/STP-Fix + verlustfreie Local-VGIC-Eventqueue (GPU-Boot durch)

- **LDP/STP-Berechtigungsbug im Fast-Path behoben:** Der Fast-Path reichte das `L`-Bit
  (1 = Load) direkt als `write`-Flag an die MMU-Permission-Prüfung weiter. Dadurch wurden
  Stores als Reads geprüft (Schreibzugriffe auf EL0-Read-Only-/COW-Seiten liefen ohne Fault
  durch) und Loads als Writes (unnötige Slow-Path-Fallbacks). Das hat bei PIE/COW-Prozessen
  (Dynamic Linker, systemd) sporadische Speicherkorruption und Segfaults verursacht.
  Fix: `write = !L`. Reproduktion war mit `HV_FAST=1` + `HV_LOCAL_VGIC=1` auf dem CPU-Referenz-
  runner möglich (Der Checker `HV_LOCAL_VGIC` war nicht die Ursache; der Fehler lag im
  gemeinsamen Fast-Path von CPU- und GPU-Backend). Nach dem Fix bootet der CPU-Fast-Path
  `systemd --version` und `strtest` stabil.
- **Local-VGIC-Ereignisse verlustfrei:** ACK/EOI/DIR wurden pro vCPU nur in einzelnen Slots
  gespeichert und gingen verloren, wenn mehrere Side-Effects zwischen zwei Host-Syncs lagen
  (z. B. spurious EOI überschreibt das echte EOI). Ein verlorenes EOI ließ die IRQ im Host-GIC
  dauerhaft `active`, wodurch z. B. der virtio-blk-IRQ (SPI 48) bei Level-high nie wieder
  zugestellt wurde und der Guest-Boot bei `LDTEST`/Disk-I/O hängen blieb. Jetzt werden
  ACK/EOI/DIR in einer geordneten 32-Einträge-Eventqueue (`A64State::vgic_evq`) gesammelt und
  vom Host am Slice-Ende in Reihenfolge an `Gic::ack_irq/eoi/deactivate` angewandt.
- **GPU-Boot verifiziert:** `gpuvm-sys` (1 vCPU, fast path) bootet mit `initrd_dyn` durch
  `/init` → `mount /dev/vda` → `ld-linux systemd --version` (`systemd 249`, kein Segfault) →
  `strtest` → `DONE` → `reboot: Power down`. GPU bleibt dabei durchgehend bei ~97% Busy
  (Kernel-Auslastung), ~1,2–1,7 MIPS Single-vCPU.
- **`hv --vcpus`-Limit von 256 auf 4096 angehoben** (passend zu `CONFIG_NR_CPUS=4096`,
  DTB/GICv3-Redistributoren und GPU-Runner). Debug-Hooks `HV_SLICE`, `GPUVM_CPUDBG`,
  `GPUVM_IRQDBG` sind env-guarded dokumentiert/enthalten.
- **Tests:** `scripts/run_isa_tests.sh`: 13/13 passed (inkl. Bench: GPU ~2,5 MIPS VRAM,
  ~1,7 MIPS zero-copy im reinen ALU-Bench).

## Stand: SMP-Kohärenz auf der GPU + aufgeräumtes Guest-Image

- **GPU-L1-Kohärenz für Multi-vCPU:** Jede vCPU läuft als eigener CUDA-Block auf einem
  eigenen SM. Plain Global-Loads werden im per-SM-L1 gecacht, der nicht SM-übergreifend
  kohärent ist; bei >1 vCPU lasen Geschwister-vCPUs stale Locks/Page-Tables/Stackdaten
  (EL0-Segfaults, RCU-Stalls). Guest-RAM-Zugriffe laufen bei `smp_active` jetzt über
  `ld.global.cg`/`st.global.cg` (L2-kohärent, cachebar; `__ldcg`/`__stcg`), Single-vCPU
  behält den L1-Fast-Path. (Ein `volatile`-Versuch war korrekt, aber über PCIe viel zu langsam.)
- **Rootfs/Initrd aufgeräumt:** ungültige `DefaultDeviceTimeoutSec`-Zeile entfernt,
  Snap-Mounts/-Services und LVM/Multipath/Cloud-Reste gemaskt, Udev-Poke für
  `ttyAMA0`/`vda`/Netz (damit `dev-ttyAMA0.device` und `serial-getty` nicht 10 min hängen),
  `/lib/modules`-Mismatch entfernt; Initrd lädt keine veralteten `.ko`-Module mehr
  (virtio/ext4/devtmpfs sind built-in). `guest/initrd.cpio.gz` wird per Skript gebaut.
