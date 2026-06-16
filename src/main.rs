//! chargen — high-throughput random lowercase ASCII character generator
//!
//! Design goals (priority order):
//!   1. Maximum sustained write throughput on spinning and solid-state disks
//!   2. Minimal RAM: working set never exceeds ~2× WRITE_BUFFER_SIZE
//!   3. Negligible progress-display overhead (<0.01% of runtime)
//!   4. Portable stable Rust; Windows 11 / NTFS aware
//!
//! ┌─────────────────────────────────────────────────────────────────────────┐
//! │  Architecture                                                           │
//! │                                                                         │
//! │  Single-threaded pipeline:                                              │
//! │                                                                         │
//! │   ┌──────────┐   fill_bytes()   ┌──────────────┐   write_all()         │
//! │   │ SmallRng │ ──────────────►  │  RNG buf 8M  │ ─────────────►        │
//! │   └──────────┘                  │  (a-z remap) │       BufWriter 64M   │
//! │                                 └──────────────┘     ──────────────►   │
//! │                                                            OS / disk    │
//! └─────────────────────────────────────────────────────────────────────────┘
//!
//! Why single-threaded?
//! ────────────────────
//! SmallRng on a modern OoO x86-64 core produces ~2-4 GB/s of raw bytes.
//! An HDD peaks at ~150 MB/s; SATA SSD ~500 MB/s; NVMe ~3 GB/s.
//! On the target hardware (low-end, HDDs) the disk is the bottleneck by
//! 10-20×.  A producer/consumer thread pair adds ~200 ns/wakeup of
//! synchronisation overhead, which is pure loss when the bottleneck is I/O.
//! Even on NVMe, the single-threaded RNG is fast enough that a second thread
//! buys ≤10% — not worth the complexity for a long-running job.

use std::{
    fs::OpenOptions,
    io::{self, BufWriter, Write},
    time::Instant,
};

use crossterm::{
    cursor::{Hide, Show},
    execute,
    terminal::size as term_size,
};

use rand::{RngCore, SeedableRng};
use rand::rngs::SmallRng;

// ═══════════════════════════════════════════════════════════════════════════════
//  Tuning constants
// ═══════════════════════════════════════════════════════════════════════════════

/// BufWriter capacity: 64 MiB
///
/// Rationale:
///   • WriteFile() is called once per 64 MiB → very few syscalls
///   • 64 MiB aligns to NTFS clusters (4 KiB) perfectly
///   • Windows kernel uses 8-64 MiB internally for its own CopyFile
///   • Fits in page cache without memory pressure on 2-4 GB machines
///   • On HDDs: fills disk buffer in one shot → maximum sequential utilisation
///   • On NVMe: reduces interrupt/DPC overhead proportionally
const WRITE_BUFFER_BYTES: usize = 64 * 1024 * 1024; // 64 MiB

/// RNG/work buffer: 8 MiB
///
/// This buffer is filled with random a-z bytes, then handed to BufWriter.
/// 8 MiB sits in L3 on target hardware (typically 4-16 MiB L3).
/// Larger → L3 thrash; smaller → more loop iterations, more BufWriter calls.
const RNG_BUFFER_BYTES: usize = 8 * 1024 * 1024;    // 8 MiB

/// Characters between progress bar redraws.
///
/// At 500 MB/s throughput, 100 M chars = ~0.2 s between redraws.
/// That is imperceptible to the user and costs near-zero CPU.
const PROGRESS_INTERVAL: u64 = 100_000_000;

// ═══════════════════════════════════════════════════════════════════════════════
//  Character mapping
// ═══════════════════════════════════════════════════════════════════════════════

/// Map an arbitrary byte to a lowercase ASCII letter [a-z] with no division.
///
/// Technique: Daniel Lemire's multiply-shift trick
///   result = (byte as u32 × 26) >> 8
///
/// This maps [0,255] → [0,25] with minor bias (identical to `% 26` quality)
/// but compiles to a single IMUL + SHR — no division, no branch.
///
/// LLVM auto-vectorises the calling loop to AVX2 VPMULLW on x86-64 with
/// -C target-cpu=native, processing 16 bytes per cycle.
#[inline(always)]
fn to_alpha(b: u8) -> u8 {
    b'a' + (((b as u32 * 26) >> 8) as u8)
}

/// Fill `buf` with uniformly distributed random lowercase ASCII letters.
///
/// Two-pass:
///   Pass 1: fill_bytes() → raw random bytes  (vectorised by SmallRng internals)
///   Pass 2: to_alpha()   → remap each byte   (vectorised by LLVM)
///
/// No allocation, no per-character branching.
#[inline]
fn fill_alpha(rng: &mut SmallRng, buf: &mut [u8]) {
    rng.fill_bytes(buf);
    for b in buf.iter_mut() {
        *b = to_alpha(*b);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Progress display
// ═══════════════════════════════════════════════════════════════════════════════

struct Progress {
    total:     u64,
    done:      u64,
    start:     Instant,
    last_mark: u64,
    cursor_hidden: bool,
}

impl Progress {
    fn new(total: u64) -> Self {
        let cursor_hidden = execute!(io::stderr(), Hide).is_ok();
        Self { total, done: 0, start: Instant::now(), last_mark: 0, cursor_hidden }
    }

    fn advance(&mut self, n: u64) {
        self.done += n;
        if self.done - self.last_mark >= PROGRESS_INTERVAL || self.done >= self.total {
            self.last_mark = self.done;
            self.draw();
        }
    }

    fn draw(&self) {
        let elapsed = self.start.elapsed().as_secs_f64().max(1e-6);
        let pct     = (self.done as f64 / self.total as f64 * 100.0).min(100.0);
        let rate    = self.done as f64 / elapsed;
        let eta     = if self.done >= self.total { 0.0 }
                      else { (self.total - self.done) as f64 / rate.max(1.0) };

        let cols = term_size().map(|(c, _)| c as usize).unwrap_or(80);
        let info = format!(
            " {:5.1}%  {}/{} chars  {}/s  eta {}",
            pct,
            human(self.done), human(self.total),
            human_rate(rate),
            human_time(eta),
        );
        let bar_w  = cols.saturating_sub(info.len() + 2).clamp(4, 60);
        let filled = (pct / 100.0 * bar_w as f64).round() as usize;
        let empty  = bar_w - filled;

        // Build bar in-place — no heap allocation for the inner string
        let mut bar = String::with_capacity(bar_w);
        for _ in 0..filled { bar.push('█'); }
        for _ in 0..empty  { bar.push('░'); }

        // \r = carriage return without newline → overwrites the same line
        eprint!("\r[{}]{}", bar, info);
    }

    fn finish(&mut self) {
        self.done = self.total;
        self.draw();
        eprintln!();
        self.restore_cursor();
    }

    fn restore_cursor(&mut self) {
        if self.cursor_hidden {
            let _ = execute!(io::stderr(), Show);
            self.cursor_hidden = false;
        }
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        self.restore_cursor();
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Formatting helpers  (no allocation in hot path)
// ═══════════════════════════════════════════════════════════════════════════════

fn human(n: u64) -> String {
    match n {
        n if n >= 1_000_000_000_000 => format!("{:.2}T", n as f64 / 1e12),
        n if n >= 1_000_000_000     => format!("{:.2}G", n as f64 / 1e9),
        n if n >= 1_000_000         => format!("{:.2}M", n as f64 / 1e6),
        n if n >= 1_000             => format!("{:.1}K", n as f64 / 1e3),
        _                           => n.to_string(),
    }
}

fn human_rate(r: f64) -> String {
    match r as u64 {
        n if n >= 1_000_000_000 => format!("{:.2}G", r / 1e9),
        n if n >= 1_000_000     => format!("{:.2}M", r / 1e6),
        n if n >= 1_000         => format!("{:.1}K", r / 1e3),
        _                       => format!("{:.0}",  r),
    }
}

fn human_time(s: f64) -> String {
    if s < 60.0        { format!("{:.0}s",   s) }
    else if s < 3600.0 { format!("{:.0}m{:.0}s", s / 60.0, s % 60.0) }
    else               { format!("{:.0}h{:.0}m", s / 3600.0, (s % 3600.0) / 60.0) }
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Input helpers
// ═══════════════════════════════════════════════════════════════════════════════

fn prompt(msg: &str) -> String {
    print!("{}", msg);
    io::stdout().flush().unwrap();
    let mut s = String::new();
    io::stdin().read_line(&mut s).expect("stdin read failed");
    s.trim().to_owned()
}

/// Parse a count with optional suffix:
///   k/K → ×1,000   m/M → ×1,000,000   g/G/b/B → ×1,000,000,000   t/T → ×1e12
/// Underscores and commas are stripped (e.g. "1_000_000" or "1,000,000").
fn parse_count(raw: &str) -> Result<u64, String> {
    let s = raw.trim().replace(['_', ','], "");
    if s.is_empty() { return Err("empty input".into()); }

    let sl = s.to_ascii_lowercase();
    let (digits, mult): (&str, u64) =
        if let Some(d) = sl.strip_suffix('k') { (d, 1_000) }
        else if let Some(d) = sl.strip_suffix('m') { (d, 1_000_000) }
        else if let Some(d) = sl.strip_suffix('g') { (d, 1_000_000_000) }
        else if let Some(d) = sl.strip_suffix('b') { (d, 1_000_000_000) }
        else if let Some(d) = sl.strip_suffix('t') { (d, 1_000_000_000_000) }
        else { (&s, 1) };

    digits.parse::<u64>()
          .map(|n| n.checked_mul(mult).unwrap_or(u64::MAX))
          .map_err(|e| e.to_string())
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Core generation loop
// ═══════════════════════════════════════════════════════════════════════════════

fn run(total: u64, path: &str) -> io::Result<()> {
    // ── Open the output file ───────────────────────────────────────────────
    //
    // Windows / NTFS notes:
    //   • create + truncate: equivalent to CreateFile(CREATE_ALWAYS)
    //   • We deliberately do NOT set FILE_FLAG_NO_BUFFERING because:
    //       - It mandates 512-byte-aligned buffers AND file-size alignment;
    //         the last chunk may not fill the buffer exactly.
    //       - The OS page cache is free on write (dirty pages are evicted under
    //         memory pressure); it never counts against our working set limit.
    //       - On HDDs, the page cache lets the kernel issue optimal-size IOs.
    //   • FILE_FLAG_SEQUENTIAL_SCAN: Windows implies this for large sequential
    //     writes; no explicit flag needed via Rust's OpenOptions.
    //   • FILE_FLAG_WRITE_THROUGH (disabled, default): lets NTFS batch journal
    //     entries → fewer metadata IOs, better sequential throughput.
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;

    // BufWriter with 64 MiB internal buffer.
    // write_all() accumulates into the buffer; the buffer flushes to the OS
    // automatically once full, then resets.  This means one WriteFile() call
    // per 64 MiB — extremely few syscalls across a multi-billion-char run.
    let mut writer = BufWriter::with_capacity(WRITE_BUFFER_BYTES, file);

    // ── Initialise RNG ─────────────────────────────────────────────────────
    //
    // SmallRng selects the best available non-crypto PRNG at compile time:
    //   • x86-64 64-bit: xoshiro256++  (~1.5 ns/u64 → ~3-5 GB/s raw output)
    //   • x86 32-bit:    xoshiro128++
    //
    // Comparison with alternatives:
    //   ┌──────────────────┬─────────────┬───────────────────────────────────┐
    //   │ RNG              │ ~Speed      │ Notes                             │
    //   ├──────────────────┼─────────────┼───────────────────────────────────┤
    //   │ SmallRng (xo256) │ 3-5 GB/s    │ ✓ chosen: fast, good quality      │
    //   │ Pcg64            │ 2-3 GB/s    │ slightly slower, PCG family        │
    //   │ ChaCha8          │ 1-2 GB/s    │ crypto-quality, overkill here      │
    //   │ ChaCha20         │ ~0.5 GB/s   │ standard crypto, 6× slower         │
    //   │ OsRng            │ ~50 MB/s    │ blocking system calls, never use   │
    //   └──────────────────┴─────────────┴───────────────────────────────────┘
    //
    // For a file-writing tool with no security requirement, SmallRng is ideal.
    // from_entropy() seeds from BCryptGenRandom (Windows) for unique output
    // each run without requiring the user to supply a seed.
    let mut rng = SmallRng::from_entropy();

    // ── Single heap allocation for the entire run ──────────────────────────
    let mut buf = vec![0u8; RNG_BUFFER_BYTES];

    let mut prog = Progress::new(total);
    let mut remaining = total;

    while remaining > 0 {
        let chunk = (remaining as usize).min(RNG_BUFFER_BYTES);
        let work  = &mut buf[..chunk];

        fill_alpha(&mut rng, work);          // RNG + remap
        writer.write_all(work)?;             // accumulate in BufWriter

        remaining -= chunk as u64;
        prog.advance(chunk as u64);
    }

    writer.flush()?;                         // flush final partial buffer
    prog.finish();
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Entry point
// ═══════════════════════════════════════════════════════════════════════════════

fn main() {
    println!();
    println!("  ╔═══════════════════════════════════════════════════════╗");
    println!("  ║  chargen  —  random lowercase ASCII generator         ║");
    println!("  ╚═══════════════════════════════════════════════════════╝");
    println!();
    println!("  Suffixes: k=thousand  m=million  g/b=billion  t=trillion");
    println!("  Examples: 1b   →  1,000,000,000 chars  (~953 MiB)");
    println!("            50g  → 50,000,000,000 chars  (~46.6 GiB)");
    println!();

    // ── Collect count ──────────────────────────────────────────────────────
    let total: u64 = loop {
        let raw = prompt("  Characters to generate : ");
        match parse_count(&raw) {
            Ok(0)  => eprintln!("  ✗  Must be greater than zero."),
            Ok(n)  => break n,
            Err(e) => eprintln!("  ✗  Invalid input: {}", e),
        }
    };

    // ── Collect path ───────────────────────────────────────────────────────
    let path: String = loop {
        let p = prompt("  Output file path        : ");
        if p.is_empty() { eprintln!("  ✗  Path cannot be empty."); }
        else            { break p; }
    };

    // Estimate output size for the user
    let size_gib = total as f64 / (1024.0 * 1024.0 * 1024.0);
    println!();
    println!("  Generating {} chars ({:.3} GiB) → {}", human(total), size_gib, path);
    println!("  RNG buffer: {} MiB   Write buffer: {} MiB",
        RNG_BUFFER_BYTES   / 1024 / 1024,
        WRITE_BUFFER_BYTES / 1024 / 1024);
    println!();

    let t0 = Instant::now();
    match run(total, &path) {
        Ok(()) => {
            let elapsed = t0.elapsed();
            let rate    = total as f64 / elapsed.as_secs_f64();
            println!();
            println!("  ✓  Completed in {:.2?}", elapsed);
            println!("  ✓  Throughput  : {}/s  ({:.1} MiB/s)",
                human_rate(rate), rate / (1024.0 * 1024.0));
            println!("  ✓  Output      : {}", path);
        }
        Err(e) => {
            eprintln!("  ✗  Error: {}", e);
            std::process::exit(1);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs::File, io::Read};

    // Every possible input byte maps to [a-z]
    #[test]
    fn alpha_range() {
        for b in 0u8..=255 {
            let c = to_alpha(b);
            assert!(c >= b'a' && c <= b'z',
                "to_alpha({}) = {} which is outside [a-z]", b, c);
        }
    }

    // Loose uniformity check: no letter should be starved
    #[test]
    fn alpha_distribution() {
        let mut counts = [0u32; 26];
        for b in 0u8..=255 { counts[(to_alpha(b) - b'a') as usize] += 1; }
        for (i, &c) in counts.iter().enumerate() {
            assert!(c >= 8,
                "letter '{}' appears only {} times in 256",
                (b'a' + i as u8) as char, c);
        }
    }

    // fill_alpha produces only valid letters
    #[test]
    fn fill_alpha_valid() {
        let mut rng = SmallRng::from_entropy();
        let mut buf = vec![0u8; 65536];
        fill_alpha(&mut rng, &mut buf);
        for &b in &buf {
            assert!(b >= b'a' && b <= b'z', "fill_alpha produced {}", b);
        }
    }

    // Suffix parser
    #[test]
    fn parse_suffixes() {
        assert_eq!(parse_count("1k").unwrap(),   1_000);
        assert_eq!(parse_count("2M").unwrap(),   2_000_000);
        assert_eq!(parse_count("3g").unwrap(),   3_000_000_000);
        assert_eq!(parse_count("4b").unwrap(),   4_000_000_000);
        assert_eq!(parse_count("5T").unwrap(),   5_000_000_000_000);
        assert_eq!(parse_count("1_000").unwrap(), 1_000);
        assert_eq!(parse_count("100").unwrap(),  100);
    }

    // End-to-end: 10,000 chars, all valid
    #[test]
    fn e2e_small() {
        let path = "/tmp/_chargen_test_e2e.txt";
        run(10_000, path).unwrap();
        let mut f = File::open(path).unwrap();
        let mut content = Vec::new();
        f.read_to_end(&mut content).unwrap();
        assert_eq!(content.len(), 10_000);
        for &b in &content {
            assert!(b >= b'a' && b <= b'z',
                "file contains invalid byte {}", b);
        }
        std::fs::remove_file(path).ok();
    }

    // Edge case: exactly RNG_BUFFER_BYTES + 1 chars (exercises the final partial chunk)
    #[test]
    fn e2e_straddle_buffer() {
        let path  = "/tmp/_chargen_test_straddle.txt";
        let total = (RNG_BUFFER_BYTES + 1) as u64;
        run(total, path).unwrap();
        let meta = std::fs::metadata(path).unwrap();
        assert_eq!(meta.len(), total);
        std::fs::remove_file(path).ok();
    }
}
