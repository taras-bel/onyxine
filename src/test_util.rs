//! Test-support utilities (T7-07). Compiled into the library so both unit
//! tests inside `src/` and integration tests in `tests/` share one
//! serialization discipline — this module is never used by the engine
//! runtime itself.
//!
//! Two independent problems are solved here:
//!
//! 1. **Inter-process GPU test serialization.** Cargo runs every test
//!    binary as its own process, and binaries of one target directory race
//!    each other on the single 24 GB card: each engine instance computes
//!    its expert-cache budget from the free VRAM it observes, so parallel
//!    instances collectively oversubscribe the card and fall back into
//!    dtype-unsupported host paths — the red-suite artifact documented in
//!    WORKLOG (~line 10438). An in-process mutex cannot see other
//!    processes; a lock file in the shared target directory can.
//! 2. **Honest failure on contention.** Instead of a CUDA OOM at a random
//!    downstream site, the guard fails loudly with the holder's pid and
//!    acquisition time, and stale locks of dead processes are reclaimed.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

/// In-process half of the serialization: tests inside one binary still run
/// in parallel threads, so the file lock alone is not enough.
static IN_PROC: Mutex<()> = Mutex::new(());

/// RAII guard: while held, no other test thread in this process and no
/// other cooperating test process in this target directory is inside a
/// GPU-allocating section.
pub struct GpuTestGuard {
    _thread: MutexGuard<'static, ()>,
    _file: Option<std::fs::File>,
    lock_path: PathBuf,
}

impl Drop for GpuTestGuard {
    fn drop(&mut self) {
        // Order matters: release the file first so another process can
        // enter while we still hold the in-process mutex — the mutex only
        // serializes threads of this process, never cross-process work.
        self._file = None;
        let _ = std::fs::remove_file(&self.lock_path);
    }
}

/// Locate the cargo target dir from the running test binary:
/// `<target>/<profile>/deps/<name>-<hash>` — walk up three levels. Falls
/// back to `./target` when the layout is foreign (never fails: worst case
/// each foreign layout gets its own lock domain, which degrades to the
/// pre-T7-07 behavior rather than breaking tests).
fn target_dir() -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .or_else(|| {
            std::env::current_exe().ok().and_then(|exe| {
                exe.parent()
                    .and_then(Path::parent)
                    .and_then(Path::parent)
                    .map(Path::to_path_buf)
                    .filter(|p| p.is_dir())
            })
        })
        .unwrap_or_else(|| PathBuf::from("target"))
}

fn lock_file_path() -> PathBuf {
    target_dir().join("gpu-test.lock")
}

fn pid_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        // PROCESS_QUERY_LIMITED_INFORMATION (0x1000) succeeds for processes
        // owned by other users too — the honest liveness test.
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::OpenProcess;
        unsafe {
            let h = OpenProcess(0x1000, 0, pid);
            if h.is_null() {
                false
            } else {
                let _ = CloseHandle(h);
                true
            }
        }
    }
    #[cfg(unix)]
    {
        // kill(pid, 0): 0 = alive and ours, EPERM = alive but foreign.
        // last_os_error is the portable errno read — __errno_location is
        // linux-only, macOS uses __error.
        let r = unsafe { libc::kill(pid as libc::pid_t, 0) };
        r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(not(any(windows, unix)))]
    {
        // Unknown platform: treat the pid as alive — worst case is waiting
        // until the deadline, never stealing a live holder's lock.
        true
    }
}

struct Holder {
    pid: u32,
    note: String,
}

fn read_holder(path: &Path) -> Option<Holder> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    let pid = lines.next()?.trim().parse().ok()?;
    Some(Holder {
        pid,
        note: lines.next().unwrap_or("").to_string(),
    })
}

fn process_exists_error(path: &Path) -> String {
    match read_holder(path) {
        Some(h) => format!(
            "gpu-test.lock held by pid {} ({}) — if that process is dead, delete {}",
            h.pid,
            h.note,
            path.display()
        ),
        None => format!("gpu-test.lock held by unknown process — delete {}", path.display()),
    }
}

/// Try to create the lock file once. `Ok(true)` = acquired, `Ok(false)` =
/// someone holds it (and it is not provably stale), `Err` = io failure.
/// A lock whose recorded pid is dead is reclaimed: the file predates its
/// owner's exit, so removing it cannot race a live holder.
fn try_acquire(path: &Path) -> std::io::Result<bool> {
    let note = format!("{}\n{} {}", std::process::id(), "test-binary", timestamp());
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
    {
        Ok(mut f) => {
            use std::io::Write;
            let _ = f.write_all(note.as_bytes());
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            if let Some(h) = read_holder(path) {
                if !pid_alive(h.pid) {
                    // Stale lock from a dead process. There is a theoretical
                    // pid-reuse race; the window is seconds against a
                    // minutes-scale deadline, and the consequence is one
                    // extra collision — acceptable for test infrastructure.
                    let _ = std::fs::remove_file(path);
                    return Ok(false); // retry on next spin iteration
                }
            }
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

fn timestamp() -> String {
    // Human-readable enough for diagnostics without chrono: unix seconds.
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix:{secs}")
}

/// Acquire the full GPU test guard, spinning with a deadline instead of
/// parking forever: a holder that forgot to release (or a deadlock
/// elsewhere) must produce a diagnosable test failure, not a hung CI job.
///
/// Deliberately NO implicit cache-cap side effect here: expert residency
/// changes which engine code paths execute (batched vs sequential GEMV,
/// dtype coverage), so an automatic small cap silently alters the very
/// numerics-critical behavior the tests pin — measured fact, a 2 GiB cap
/// reproducibly breaks `continuous_batch_matches_sequential` while the
/// production-size budget passes. The inter-process serialization IS the
/// oversubscription defense; `ONYXINE_TEST_EXPERT_CACHE_MB` remains an
/// explicit operator opt-in for running the suite alongside other VRAM
/// workloads, never a hidden default.
pub fn acquire_gpu_test_guard() -> GpuTestGuard {
    let lock_path = lock_file_path();
    let guard = acquire_at(&lock_path, std::time::Duration::from_secs(15 * 60));
    // T7-07 loud preflight: with the lock held the card is ours alone, so
    // a shortage here means something OUTSIDE the test suite is holding
    // VRAM — fail now with a diagnosis instead of deep inside the engine
    // with a dtype/GEMV error that looks like a regression. Floor covers
    // the dense test model plus slab and overhead (measured ~6.5 GiB for
    // one qwen2.5-coder-7b-q4_k_m engine); overridable for bigger rigs.
    // Probe failure (no nvidia-smi — CPU-only CI runners) skips silently
    // because those machines never execute GPU paths at all.
    let floor_mb: u64 = crate::envcfg::var("ONYXINE_TEST_MIN_FREE_VRAM_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7168);
    if let Some(free) = free_vram_mb() {
        if free < floor_mb {
            panic!(
                "insufficient free VRAM at GPU-test section entry: {free} MiB free, floor {floor_mb} MiB \
                 (override ONYXINE_TEST_MIN_FREE_VRAM_MB) — something outside the test suite holds the card; \
                 engine allocation failures downstream would masquerade as regressions"
            );
        }
    }
    guard
}

/// Bounded acquisition factored out so unit tests exercise the real logic
/// on private lock files with short deadlines.
fn acquire_at(lock_path: &Path, deadline: std::time::Duration) -> GpuTestGuard {
    let thread = IN_PROC.lock().unwrap_or_else(|e| e.into_inner());
    let start = std::time::Instant::now();
    loop {
        match try_acquire(lock_path) {
            Ok(true) => {
                let file = std::fs::OpenOptions::new().read(true).open(lock_path).ok();
                return GpuTestGuard {
                    _thread: thread,
                    _file: file,
                    lock_path: lock_path.to_path_buf(),
                };
            }
            Ok(false) => {
                if start.elapsed() > deadline {
                    panic!("gpu test guard deadline exceeded: {}", process_exists_error(lock_path));
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            Err(e) => panic!("gpu test lock io error at {}: {e}", lock_path.display()),
        }
    }
}

/// Explicit expert-cache cap for tests, in MiB (T7-07): the production
/// budget derives from free VRAM, which is exactly what parallel test
/// processes collectively oversubscribe. `ONYXINE_TEST_EXPERT_CACHE_MB`
/// (legacy `TENSORHIVE_TEST_EXPERT_CACHE_MB` accepted) clamps the computed
/// budget; engine constructors use the smaller value. Returns None when
/// unset or malformed.
pub fn test_expert_cache_cap_mb() -> Option<u64> {
    crate::envcfg::var("ONYXINE_TEST_EXPERT_CACHE_MB")
        .ok()
        .and_then(|v| v.parse().ok())
}

/// Free VRAM in MiB, queried the way the rest of the project does — NVML
/// is not in the dependency tree, so shell out to nvidia-smi (present on
/// every machine that runs these tests at all).
pub fn free_vram_mb() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

/// Loud preflight for the GPU window (T7-07): a test that knows it needs
/// `required_mb` of cache must fail HERE — with a diagnosis in the test
/// output — rather than at a random CUDA allocation deep inside the engine.
pub fn assert_vram_available(required_mb: u64) {
    match free_vram_mb() {
        Some(free) if free < required_mb => panic!(
            "insufficient free VRAM for this test: need {required_mb} MiB, have {free} MiB — \
             another process holds the card (see measure.lock protocol)"
        ),
        None => eprintln!("[test-util] nvidia-smi unavailable — skipping VRAM precheck"),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn in_proc_sections_never_overlap() {
        // Machine-independent invariant from the spec: 8 threads pass
        // through `inc → check peak → dec` inside a private lock domain;
        // the peak concurrency inside the section must be exactly 1.
        let lock_path = std::env::temp_dir().join(format!("t77-inproc-{}", std::process::id()));
        let _ = std::fs::remove_file(&lock_path);
        let inside = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..3 {
                        let g = acquire_at(&lock_path, std::time::Duration::from_secs(30));
                        let n = inside.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(n, Ordering::SeqCst);
                        // Burn a little time so threads genuinely compete.
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        inside.fetch_sub(1, Ordering::SeqCst);
                        drop(g);
                    }
                });
            }
        });
        assert_eq!(peak.load(Ordering::SeqCst), 1, "critical section overlapped");
        let _ = std::fs::remove_file(&lock_path);
    }

    #[test]
    fn stale_lock_of_dead_pid_is_reclaimed() {
        let lock_path = std::env::temp_dir().join(format!("t77-stale-{}", std::process::id()));
        let _ = std::fs::remove_file(&lock_path);
        // A pid that does not exist on any system (2^22+ — beyond Windows
        // and Linux pid ranges in practice, and certainly not running here).
        std::fs::write(&lock_path, "4194300\ndead-process-marker unix:0").unwrap();
        // First call reclaims the stale file and reports busy (the caller
        // re-spins); the acquisition must succeed on a subsequent attempt.
        let first = try_acquire(&lock_path).unwrap();
        let acquired = first || try_acquire(&lock_path).unwrap();
        assert!(acquired, "stale lock must be reclaimable");
        let _ = std::fs::remove_file(&lock_path);
    }

    #[test]
    fn live_holder_blocks_acquisition() {
        let lock_path = std::env::temp_dir().join(format!("t77-live-{}", std::process::id()));
        let _ = std::fs::remove_file(&lock_path);
        // Record OUR OWN pid as holder — alive by construction.
        std::fs::write(&lock_path, format!("{}\ntest unix:0", std::process::id())).unwrap();
        assert!(!try_acquire(&lock_path).unwrap(), "live holder must block");
        let _ = std::fs::remove_file(&lock_path);
    }
}
