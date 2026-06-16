# chargen

High-throughput random lowercase ASCII character generator.
Targets Windows 11 on low-end / HDD hardware; scales to 100B+ characters.

---

## Quick start

```
cargo build --release
.\target\release\chargen.exe
```

For maximum throughput on your CPU, build with native tuning:

```powershell
$env:RUSTFLAGS="-C target-cpu=native"
cargo build --release
```

`target-cpu=native` enables AVX2 on Haswell+ CPUs.  The `to_alpha()` remap
loop auto-vectorises to `VPMULLW`, processing 16 bytes per cycle instead of 1.

---

## Architecture

```
SmallRng (xoshiro256++)
    │  fill_bytes() — raw u64s, ~3-5 GB/s
    ▼
8 MiB work buffer  ←── lives in L3 cache
    │  to_alpha() — IMUL+SHR, AVX2 auto-vectorised
    ▼
BufWriter (64 MiB) ◄── accumulates writes in-process
    │  WriteFile() — one syscall per 64 MiB
    ▼
NTFS / disk
```

Single-threaded.  On HDDs (≤150 MB/s) the disk is the bottleneck by 20-30×;
adding a producer thread saves nothing and costs synchronisation overhead.

---

## RNG selection rationale

| RNG          | Speed     | Notes                                |
|--------------|-----------|--------------------------------------|
| SmallRng ✓   | 3-5 GB/s  | xoshiro256++, excellent quality      |
| Pcg64        | 2-3 GB/s  | good, slightly slower                |
| ChaCha8      | 1-2 GB/s  | crypto-grade, overkill here          |
| ChaCha20     | ~500 MB/s | standard crypto, 6× overhead         |
| OsRng        | ~50 MB/s  | syscall per call, never use in loop  |

No security requirement → SmallRng is the right choice.

---

## Buffer sizing

| Buffer      | Size   | Why                                              |
|-------------|--------|--------------------------------------------------|
| RNG buffer  | 8 MiB  | Fits in L3; balances RNG and write-call overhead |
| BufWriter   | 64 MiB | Minimises WriteFile() syscalls; NTFS-aligned      |

Both constants are at the top of `main.rs` and trivially adjustable.

---

## Windows-specific notes

- `OpenOptions::create + truncate` maps to `CreateFile(CREATE_ALWAYS)`.
- `FILE_FLAG_NO_BUFFERING` deliberately **not** used: requires 512-byte-aligned
  buffers *and* file sizes; complicates last-chunk logic for no real gain since
  the page cache on write uses free RAM, not allocated RAM.
- `FILE_FLAG_WRITE_THROUGH` is off (default): lets NTFS batch journal entries,
  reducing metadata I/O.
- `FILE_FLAG_SEQUENTIAL_SCAN` is implied by the kernel for large sequential
  writes; no explicit flag needed.

---

## Expected throughput

| Storage        | Expected    | Bottleneck       |
|----------------|-------------|------------------|
| 7200 RPM HDD   | 100-150 MB/s| Disk             |
| SATA SSD       | 400-550 MB/s| Disk             |
| NVMe (PCIe 3)  | 1-3 GB/s    | Disk or RNG      |
| NVMe (PCIe 4)  | 3-6 GB/s    | RNG (SIMD helps) |

---

## Benchmarking

Quick throughput check (PowerShell):

```powershell
# Generate 1 billion chars, time it
Measure-Command { .\chargen.exe }
# then enter: 1b + your path

# Or pipe output of hyperfine for multi-run stats:
winget install sharkdp.hyperfine
hyperfine --runs 3 "echo '1b\nC:\test.txt' | .\chargen.exe"
```

Check file integrity:

```powershell
# Count non-alpha bytes (should be 0)
$bytes = [System.IO.File]::ReadAllBytes("C:\test.txt")
($bytes | Where-Object { $_ -lt [byte][char]'a' -or $_ -gt [byte][char]'z' }).Count
```

---

## Cargo.toml profile

```toml
[profile.release]
opt-level      = 3      # max scalar + vectorisation
lto            = "fat"  # whole-program IR to linker
codegen-units  = 1      # single unit so LTO fires
panic          = "abort" # no unwinding machinery
strip          = true   # smaller binary
```

