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

// ---------------------------------------------------------------------------
// Tiny synthetic model fixture
//
// The continuous-batching scheduler is queue/state-machine logic, but its
// regression tests used to require a multi-GB external model. This is the
// proven byte-level GGUF fixture originally built for tests/moe.rs: small
// enough for CPU CI, real enough that Model/Engine construction exercises
// the production parser and KV-pool code instead of a mock with divergent
// semantics.

struct W {
    buf: Vec<u8>,
}

impl W {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn bool(&mut self, v: bool) {
        self.buf.push(v as u8);
    }
    fn string(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
    }
    fn key(&mut self, k: &str, ty: u32) {
        self.string(k);
        self.u32(ty);
    }
    fn kv_u32(&mut self, k: &str, v: u32) {
        self.key(k, 4);
        self.u32(v);
    }
    fn kv_f32(&mut self, k: &str, v: f32) {
        self.key(k, 6);
        self.f32(v);
    }
    fn kv_str(&mut self, k: &str, v: &str) {
        self.key(k, 8);
        self.string(v);
    }
    fn kv_bool(&mut self, k: &str, v: bool) {
        self.key(k, 7);
        self.bool(v);
    }
    fn kv_str_array(&mut self, k: &str, vals: &[&str]) {
        self.key(k, 9);
        self.u32(8);
        self.u64(vals.len() as u64);
        for s in vals {
            self.string(s);
        }
    }
    fn kv_f32_array(&mut self, k: &str, vals: &[f32]) {
        self.key(k, 9);
        self.u32(6);
        self.u64(vals.len() as u64);
        for v in vals {
            self.f32(*v);
        }
    }
}

struct T {
    name: &'static str,
    dims: Vec<u64>,
}

fn tensor_bytes(ty: u32, n: u64) -> usize {
    if ty == 0 {
        return (n * 4) as usize;
    }
    // Q2_K: 256 values per 84 bytes.
    ((n / 256) * 84) as usize
}

/// Fill a Q2_K tensor with deterministic, finite-scale blocks.
fn write_quant(w: &mut W, _ty: u32, n: u64) {
    let one = half::f16::from_f32(0.02).to_le_bytes();
    let mut s = 0xABCD_1234u32;
    for _blk in 0..(n / 256) {
        let start = w.buf.len();
        w.buf.resize(start + 84, 0);
        for i in 0..64 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            w.buf[start + 16 + i] = (s >> 8) as u8;
        }
        for i in 0..16 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            w.buf[start + i] = ((s >> 12) as u8) & 0x33; // small scales and mins
        }
        w.buf[start + 80..start + 82].copy_from_slice(&one);
        w.buf[start + 82..start + 84].copy_from_slice(&one);
    }
}

pub fn tiny_moe_gguf() -> Vec<u8> {
    tiny_moe_gguf_typed(8, 16, 0)
}

/// `expert_type` 0 keeps experts f32; otherwise the ggml type id (e.g. 10 for
/// Q2_K). Quantized experts require 256-wide dims.
pub fn tiny_moe_gguf_typed(embd: usize, ffn: usize, expert_type: u32) -> Vec<u8> {
    tiny_moe_gguf_typed_chat(embd, ffn, expert_type, None)
}

/// Full tiny engine fixture with embedded `tokenizer.chat_template`. The
/// model tensors/tokenizer are the same as tiny_moe_gguf; only one metadata
/// entry is added, so serve-path tests can exercise the real GGUF→server
/// resolution path rather than a hand-constructed Renderer object.
pub fn tiny_moe_gguf_with_chat_template(template: &str) -> Vec<u8> {
    tiny_moe_gguf_typed_chat(8, 16, 0, Some(template))
}

/// Tiny fixture variant whose highest-logit generated id is the control
/// string `<|im_end|>` instead of plain text `e`. Tensor shapes and vocab
/// width are identical, while deterministic zero/one weights make that id the
/// greedy argmax, so server tests prove end-of-turn handling without relying
/// on a real model download.
pub fn tiny_moe_gguf_with_im_end() -> Vec<u8> {
    tiny_moe_gguf_typed_chat_stop(8, 16, 0, None, true)
}

fn tiny_moe_gguf_typed_chat(embd: usize, ffn: usize, expert_type: u32, chat_template: Option<&str>) -> Vec<u8> {
    tiny_moe_gguf_typed_chat_stop(embd, ffn, expert_type, chat_template, false)
}

fn tiny_moe_gguf_typed_chat_stop(embd: usize, ffn: usize, expert_type: u32, chat_template: Option<&str>, im_end_token: bool) -> Vec<u8> {
    let vocab = 8usize;
    let token_strings = if im_end_token {
        ["<unk>", "<s>", "</s>", "a", "b", "c", "d", "<|im_end|>"]
    } else {
        ["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"]
    };
    let experts = 4usize;
    let tensors = vec![
        T { name: "token_embd.weight", dims: vec![embd as u64, vocab as u64] },
        T { name: "output_norm.weight", dims: vec![embd as u64] },
        T { name: "output.weight", dims: vec![embd as u64, vocab as u64] },
        T { name: "blk.0.attn_norm.weight", dims: vec![embd as u64] },
        T { name: "blk.0.attn_q.weight", dims: vec![embd as u64, embd as u64] },
        T { name: "blk.0.attn_k.weight", dims: vec![embd as u64, embd as u64] },
        T { name: "blk.0.attn_v.weight", dims: vec![embd as u64, embd as u64] },
        T { name: "blk.0.attn_output.weight", dims: vec![embd as u64, embd as u64] },
        T { name: "blk.0.ffn_norm.weight", dims: vec![embd as u64] },
        T { name: "blk.0.ffn_gate_inp.weight", dims: vec![embd as u64, experts as u64] },
        T { name: "blk.0.ffn_gate_exps.weight", dims: vec![embd as u64, ffn as u64, experts as u64] },
        T { name: "blk.0.ffn_up_exps.weight", dims: vec![embd as u64, ffn as u64, experts as u64] },
        T { name: "blk.0.ffn_down_exps.weight", dims: vec![ffn as u64, embd as u64, experts as u64] },
    ];
    let mut w = W::new();
    w.u32(0x4655_4747);
    w.u32(3);
    w.u64(tensors.len() as u64);
    w.u64(if chat_template.is_some() { 18 } else { 17 });
    w.kv_str("general.architecture", "llama");
    w.kv_u32("llama.block_count", 1);
    w.kv_u32("llama.embedding_length", embd as u32);
    w.kv_u32("llama.attention.head_count", 2);
    w.kv_u32("llama.attention.head_count_kv", 2);
    w.kv_u32("llama.feed_forward_length", ffn as u32);
    w.kv_u32("llama.expert_count", experts as u32);
    w.kv_u32("llama.expert_used_count", 2);
    w.kv_u32("llama.expert_feed_forward_length", ffn as u32);
    w.kv_f32("llama.rope.freq_base", 10_000.0);
    w.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
    w.kv_str("tokenizer.ggml.model", "llama");
    w.kv_str_array("tokenizer.ggml.tokens", &token_strings);
    w.kv_f32_array("tokenizer.ggml.scores", &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    w.kv_bool("tokenizer.ggml.add_space_prefix", false);
    w.kv_u32("tokenizer.ggml.bos_token_id", 1);
    w.kv_u32("tokenizer.ggml.eos_token_id", 2);
    if let Some(template) = chat_template {
        w.kv_str("tokenizer.chat_template", template);
    }

    for t in &tensors {
        w.string(t.name);
        w.u32(t.dims.len() as u32);
        for d in &t.dims {
            w.u64(*d);
        }
        w.u32(0); // F32
        w.u64(0); // offset patched later? We'll recompute below.
    }
    // The tensor table is already written with zero offsets; rewrite is easier:
    // rebuild the whole file with real offsets.
    let meta_end = w.buf.len();
    let align = 32usize;
    let data_start = (meta_end + align - 1) / align * align;

    // Compute offsets and sizes.
    let ttype0 = |name: &str| -> u32 {
        if expert_type != 0 && name.contains("_exps.weight") {
            expert_type
        } else {
            0
        }
    };
    let mut offs = Vec::new();
    let mut off = 0u64;
    for t in &tensors {
        offs.push(off);
        let n: u64 = t.dims.iter().product();
        off += tensor_bytes(ttype0(t.name), n) as u64;
        // GGUF aligns every tensor start to general.alignment (32).
        off = (off + 31) & !31;
    }
    // Patch the offsets in the table (they are the last u64 of each record).
    // Reconstruct instead: find each "offset" by scanning is fragile, so we
    // rebuild the table with a second writer.
    let mut w2 = W::new();
    w2.buf.extend_from_slice(&w.buf[..0]);
    // header
    w2.u32(0x4655_4747);
    w2.u32(3);
    w2.u64(tensors.len() as u64);
    w2.u64(if chat_template.is_some() { 18 } else { 17 });
    w2.kv_str("general.architecture", "llama");
    w2.kv_u32("llama.block_count", 1);
    w2.kv_u32("llama.embedding_length", embd as u32);
    w2.kv_u32("llama.attention.head_count", 2);
    w2.kv_u32("llama.attention.head_count_kv", 2);
    w2.kv_u32("llama.feed_forward_length", ffn as u32);
    w2.kv_u32("llama.expert_count", experts as u32);
    w2.kv_u32("llama.expert_used_count", 2);
    w2.kv_u32("llama.expert_feed_forward_length", ffn as u32);
    w2.kv_f32("llama.rope.freq_base", 10_000.0);
    w2.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
    w2.kv_str("tokenizer.ggml.model", "llama");
    w2.kv_str_array("tokenizer.ggml.tokens", &token_strings);
    w2.kv_f32_array("tokenizer.ggml.scores", &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    w2.kv_bool("tokenizer.ggml.add_space_prefix", false);
    w2.kv_u32("tokenizer.ggml.bos_token_id", 1);
    w2.kv_u32("tokenizer.ggml.eos_token_id", 2);
    if let Some(template) = chat_template {
        w2.kv_str("tokenizer.chat_template", template);
    }
    let ttype = |name: &str| -> u32 {
        if expert_type != 0 && name.contains("_exps.weight") {
            expert_type
        } else {
            0
        }
    };
    for (i, t) in tensors.iter().enumerate() {
        w2.string(t.name);
        w2.u32(t.dims.len() as u32);
        for d in &t.dims {
            w2.u64(*d);
        }
        w2.u32(ttype(t.name));
        w2.u64(offs[i]);
    }
    while w2.buf.len() < data_start {
        w2.buf.push(0);
    }
    // Deterministic small weights.
    let mut seed = 0x1234_5678u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 8) as f32 / 65536.0) - 0.5
    };
    for (i, t) in tensors.iter().enumerate() {
        while (w2.buf.len() as u64) < data_start as u64 + offs[i] {
            w2.buf.push(0);
        }
        let n: u64 = t.dims.iter().product();
        let is_norm = t.name.ends_with("norm.weight");
        let qt = ttype0(t.name);
        if qt != 0 {
            write_quant(&mut w2, qt, n);
            continue;
        }
        for i in 0..n {
            let v = if is_norm {
                1.0
            } else if t.name == "blk.0.ffn_gate_inp.weight" {
                // Router: expert 0/1 clearly preferred.
                match i % 4 {
                    0 => 2.0,
                    1 => 1.5,
                    _ => -1.0,
                }
            } else if im_end_token {
                match t.name {
                    // Positive identical embeddings make the residual stream
                    // deterministic. Zero attention/FFN outputs preserve it,
                    // and the LM head then makes id 7 (`<|im_end|>`) the
                    // argmax for every position and prompt.
                    "token_embd.weight" => 0.5,
                    "blk.0.attn_q.weight" | "blk.0.attn_k.weight" | "blk.0.attn_v.weight" => 0.0,
                    "blk.0.ffn_down_exps.weight" => 0.0,
                    "output.weight" => {
                        if i / embd as u64 == 7 { 1.0 } else { 0.0 }
                    }
                    _ => next(),
                }
            } else {
                next()
            };
            w2.f32(v);
        }
    }
    w2.buf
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

/// Minimal metadata-only GGUF whose tokenizer/family fields can be varied.
/// Server fallback-resolution tests use this to exercise `auto` without
/// multi-GB model fixtures.
pub fn tiny_tokenizer_gguf_with_family(
    arch: &str,
    tokenizer_model: &str,
    pre: Option<&str>,
    chat_template: Option<&str>,
) -> Vec<u8> {
    tiny_tokenizer_gguf_with_family_bos(arch, tokenizer_model, pre, chat_template, None)
}

/// Variant with explicit add_bos metadata for CLI/template ownership tests.
pub fn tiny_tokenizer_gguf_with_family_add_bos(
    arch: &str,
    tokenizer_model: &str,
    pre: Option<&str>,
    chat_template: Option<&str>,
    add_bos: bool,
) -> Vec<u8> {
    tiny_tokenizer_gguf_with_family_bos(arch, tokenizer_model, pre, chat_template, Some(add_bos))
}

fn tiny_tokenizer_gguf_with_family_bos(
    arch: &str,
    tokenizer_model: &str,
    pre: Option<&str>,
    chat_template: Option<&str>,
    add_bos: Option<bool>,
) -> Vec<u8> {
    let mut count = 7u64;
    if pre.is_some() {
        count += 1;
    }
    if chat_template.is_some() {
        count += 1;
    }
    if add_bos.is_some() {
        count += 1;
    }
    let mut w = W::new();
    w.u32(0x4655_4747);
    w.u32(3);
    w.u64(0); // tensors
    w.u64(count);
    w.kv_str("general.architecture", arch);
    w.kv_str("tokenizer.ggml.model", tokenizer_model);
    if let Some(pre) = pre {
        w.kv_str("tokenizer.ggml.pre", pre);
    }
    w.kv_str_array("tokenizer.ggml.tokens", &["<unk>", "<|bos|>", "</s>", "<|im_start|>", "<|im_end|>", "a", "b", "c", "<|endoftext|>"]);
    w.kv_f32_array("tokenizer.ggml.scores", &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
    w.kv_bool("tokenizer.ggml.add_space_prefix", false);
    w.kv_u32("tokenizer.ggml.bos_token_id", 1);
    w.kv_u32("tokenizer.ggml.eos_token_id", 2);
    if let Some(add_bos) = add_bos {
        w.kv_bool("tokenizer.ggml.add_bos_token", add_bos);
    }
    if let Some(template) = chat_template {
        w.kv_str("tokenizer.chat_template", template);
    }
    let data_start = (w.buf.len() + 31) / 32 * 32;
    w.buf.resize(data_start, 0);
    w.buf
}

/// Minimal metadata-only GGUF with a tokenizer and one Jinja chat template.
/// Server template-resolution tests use this instead of a multi-GB fixture;
/// zero tensors are valid for metadata/tokenizer-only parsing.
pub fn tiny_tokenizer_gguf_with_chat_template(template: &str) -> Vec<u8> {
    tiny_tokenizer_gguf_with_family("llama", "llama", None, Some(template))
}
/// Synthetic qwen4-native tokenizer: control tokens of the XML tool-call
/// protocol as type-3 atoms plus every printable ASCII char as single tokens,
/// so test scripts encode arbitrary JSON/markup text without a multi-GB
/// model file. llama spm mechanics mean space encodes as U+2581 — tests
/// must encode through this tokenizer rather than hand-picking ids,
/// exactly like production code does.
pub fn tiny_qwen4_native_tokenizer_gguf() -> Vec<u8> {
    let specials = [
        "<unk>",
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];
    let mut tokens: Vec<String> = specials.iter().map(|s| s.to_string()).collect();
    tokens.push("\u{2581}".to_string());
    tokens.push("\n".to_string());
    for c in 32u8..=126u8 {
        tokens.push((c as char).to_string());
    }
    let types: Vec<u32> = tokens
        .iter()
        .enumerate()
        .map(|(i, _)| if i < specials.len() { 3u32 } else { 1u32 })
        .collect();

    let mut w = W::new();
    w.u32(0x4655_4747);
    w.u32(3);
    w.u64(0); // tensors
    w.u64(7); // kv count
    w.kv_str("general.architecture", "qwen3");
    w.kv_str("tokenizer.ggml.model", "llama");
    let refs: Vec<&str> = tokens.iter().map(|s| s.as_str()).collect();
    w.kv_str_array("tokenizer.ggml.tokens", &refs);
    w.key("tokenizer.ggml.token_type", 9);
    w.u32(4); // int32 elements
    w.u64(types.len() as u64);
    for t in &types {
        w.u32(*t);
    }
    w.kv_bool("tokenizer.ggml.add_space_prefix", false);
    w.kv_u32("tokenizer.ggml.bos_token_id", 1);
    w.kv_u32("tokenizer.ggml.eos_token_id", 3);
    let data_start = (w.buf.len() + 31) / 32 * 32;
    w.buf.resize(data_start, 0);
    w.buf
}
