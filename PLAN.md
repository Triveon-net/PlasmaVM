# GPUVM — Plan: ARM64-Hypervisor auf der GPU

## 1. Ziel & Erfolgsdefinition

Wir bauen einen Hypervisor, bei dem **ein vCPU-Core (AArch64) als ein CUDA-Thread auf der GPU läuft**.
Der Guest-RAM bleibt **normaler System-RAM (Host-RAM)**. Alle ARM-Instruktionen (ALU, Loads/Stores,
Branches, FP/SIMD, System-Instruktionen, Exceptions) werden von der GPU interpretiert/übersetzt.
Die GPU hat kein OS, keine CPU-Exceptions und keinen DMA-Zugriff „einfach so“ — das muss der
Hypervisor auf der Host-CPU drumherum emulieren.

**Endziel:** Eine Ubuntu-ARM64-VM bootet, bekommt per DHCP eine IP, kann ins Netz (ping, DNS, HTTP,
`apt update && apt install`), läuft stabil, kann herunterfahren/neu starten — „alles funktioniert“.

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
| **1** | GPU-Kernel: 1 Thread, Registerfile, Basis-ALU/Branches/Loads direkt über Zero-Copy-Host-RAM; persistentes Kernel + Control-Block; **Benchmark** | Bare-metal-Programm auf GPU reproduziert erwartetes Ergebnis; **gemessene MIPS/PCIe-Latenz** vorliegen | 2–3 Wochen |
| **2** | Vollständiges A64-Integer-Set + Exclusives + FP/NEON; Decoded-Block-Cache + VRAM-Page-Cache; Differential-Fuzzing (QEMU + CPU-Ref + RISU) | Hohe Instruktionsabdeckung, Fuzz über Nacht ohne Diff; Performance-Zahlen mit Cache | 3–5 Wochen |
| **3** | Guest-Exceptions, MMU/Soft-TLB, GIC/Timer, PL011, PSCI; bare-metal-Test-OS; Linux-Kernel bis `init` | Linux bootet bis Userspace (initramfs) auf GPU | 3–5 Wochen |
| **4** | virtio-blk/net/rng/console, DTB, Ubuntu-Base-Rootfs, TAP/NAT/DHCP | Ubuntu bootet bis Login, `apt update` läuft | 2–4 Wochen |
| **5** | Härtung „alles funktioniert“, Testmatrix, Stabilität, Reboot/Shutdown, Zeit/Entropie, Benchmarks | §1-Checkliste komplett grün; `docs/findings.md` mit Zahlen | 2–3 Wochen |
| **6 (optional)** | NVRTC-JIT/Block-Specialization, GICv3, SMP (32 vCPUs/Warp), UEFI-Boot, Snapshot/Debug | nach Phase 1–5 entscheiden | offen |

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

*Status: Plan steht, kein Code geschrieben. Nach Freigabe starten wir mit Phase 0
(Scaffold + CPU-Referenz-Interpreter + QEMU-Differential-Harness) und Phase 1 (GPU-Basis-
Interpreter + erste Performance-Messung).*
