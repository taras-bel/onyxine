//! Engine lifecycle management: spawns `onyxine serve` as a child
//! process, watches its stdout/stderr, polls /health until the model is
//! loaded, and reports status transitions through a callback. Same design
//! as the Tauri shell's engine.rs minus the framework handle — the app
//! supplies a `wake` closure that repaints on every transition.

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

pub const SERVE_PORT_BASE: u16 = 8489;

/// First port in [8489, 8509] nobody is listening on. Orphaned serve
/// children of crashed app instances keep their port — scanning lets later
/// instances start cleanly regardless.
pub fn free_port() -> u16 {
    for p in SERVE_PORT_BASE..SERVE_PORT_BASE + 20 {
        if std::net::TcpListener::bind(("127.0.0.1", p)).is_ok() {
            return p;
        }
    }
    SERVE_PORT_BASE
}

#[derive(Clone, Debug)]
pub struct EngineStatus {
    /// idle | loading | ready | error
    pub state: String,
    pub model: Option<String>,
    pub arch: Option<String>,
    pub port: u16,
    pub detail: String,
}

impl Default for EngineStatus {
    fn default() -> Self {
        EngineStatus {
            state: "idle".into(),
            model: None,
            arch: None,
            port: SERVE_PORT_BASE,
            detail: String::new(),
        }
    }
}

type Emit = Arc<dyn Fn(&EngineStatus) + Send + Sync>;

pub struct EngineState {
    child: Mutex<Option<Child>>,
    status: Mutex<EngineStatus>,
    emit: Emit,
}

impl EngineState {
    pub fn new(emit: Emit) -> Arc<Self> {
        Arc::new(EngineState {
            child: Mutex::new(None),
            status: Mutex::new(EngineStatus::default()),
            emit,
        })
    }

    /// T5-16: graceful drain before the kill hammer. POSTs /shutdown on
    /// loopback — the engine then stops admitting new work, finishes or
    /// cancels in-flight generation and exits on its own with CUDA teardown
    /// intact. We poll try_wait through the grace window and only fall back
    /// to kill() when the process outlives it. Returns true when the child
    /// exited by itself.
    fn drain_child(c: &mut Child, port: u16) -> bool {
        let url = format!("http://127.0.0.1:{port}/shutdown");
        // best-effort POST: failure means the engine is already dead or too
        // old to know the endpoint — either way the kill fallback covers it
        let _ = ureq::post(&url)
            .timeout(std::time::Duration::from_millis(1500))
            .send_bytes(b"");
        // grace is 15s server-side by default; 16s here covers it with slack
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(16);
        loop {
            match c.try_wait() {
                Ok(Some(_)) => return true,
                Ok(None) => {}
                Err(_) => return false,
            }
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(80));
        }
    }

    /// Kill the engine child without touching status — app-exit cleanup.
    /// T5-16: even here the graceful path runs first — CUDA teardown on a
    /// drained process is measurably cleaner than TerminateProcess, and the
    /// common case (idle engine) exits within milliseconds.
    pub fn kill_child(&self) {
        let port = self.status.lock().map(|s| s.port).unwrap_or(0);
        if let Ok(mut slot) = self.child.lock() {
            if let Some(mut c) = slot.take() {
                if !Self::drain_child(&mut c, port) {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }
    }

    pub fn current(&self) -> EngineStatus {
        self.status.lock().map(|s| s.clone()).unwrap_or_else(|_| EngineStatus {
            state: "error".into(),
            detail: "state lock poisoned".into(),
            ..EngineStatus::default()
        })
    }

    fn set(&self, state: &str, detail: String) {
        let snap = if let Ok(mut s) = self.status.lock() {
            s.state = state.to_string();
            s.detail = detail;
            Some(s.clone())
        } else {
            None
        };
        if let Some(s) = snap {
            (self.emit)(&s);
        }
    }

    fn set_model(&self, model: Option<String>, arch: Option<String>) {
        if let Ok(mut s) = self.status.lock() {
            s.model = model;
            s.arch = arch;
        }
    }

    pub fn stop(&self) {
        let port = self.status.lock().map(|s| s.port).unwrap_or(0);
        if let Ok(mut slot) = self.child.lock() {
            if let Some(mut c) = slot.take() {
                if !Self::drain_child(&mut c, port) {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }
        self.set_model(None, None);
        self.set("idle", String::new());
    }
}

/// Resolve the engine binary (T7-09 transition contract):
///   1. `ONYXINE_BIN` env override, then legacy `TENSORHIVE_BIN`;
///   2. sibling `onyxine.exe`/`onyxine` beside this executable (and in
///      `resources/`);
///   3. `onyxine` on PATH;
///   4. legacy sibling `tensorhive.exe` — running from an old install dir
///      must keep working until the user upgrades the engine explicitly.
pub fn engine_bin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ONYXINE_BIN").or_else(|_| std::env::var("TENSORHIVE_BIN")) {
        return Some(PathBuf::from(p));
    }
    let exe_name = if cfg!(windows) { "onyxine.exe" } else { "onyxine" };
    let legacy_name = if cfg!(windows) { "tensorhive.exe" } else { "tensorhive" };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for cand in [dir.join(exe_name), dir.join("resources").join(exe_name)] {
                if cand.exists() {
                    return Some(cand);
                }
            }
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(exe_name);
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    // legacy fallback: old install layout beside this executable
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for cand in [dir.join(legacy_name), dir.join("resources").join(legacy_name)] {
                if cand.exists() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

/// Spawn the engine and drive the loading lifecycle in a background thread.
pub fn load(
    state: Arc<EngineState>,
    bin: PathBuf,
    model: String,
    arch: String,
) -> Result<(), String> {
    // Replace any running engine first.
    state.stop();
    state.set_model(Some(model.clone()), Some(arch.clone()));
    let port = free_port();
    if let Ok(mut s) = state.status.lock() {
        s.port = port;
    }
    state.set("loading", "starting engine…".into());

    let mut child = Command::new(&bin)
        .args([
            "serve",
            "--model",
            &model,
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--ctx",
            "4096",
            // The GUI itself talks to /v1/completions with client-rendered
            // prompts, so this flag never affects the GUI's own rendering —
            // but external OpenAI clients (IDE integrations) hit
            // /v1/chat/completions where the server renders. Auto lets the
            // server use the GGUF's real Jinja template (with family fallback)
            // instead of destroying turn structure through plain concatenation.
            "--chat-template",
            "auto",
            // T5-02: the server no longer ships permissive CORS — the Tauri
            // webview is a cross-origin client and must be named explicitly.
            // Windows WebView2 uses http://tauri.localhost; the custom
            // scheme variant covers other platforms' webviews.
            "--cors-origin",
            "http://tauri.localhost",
            "--cors-origin",
            "tauri://localhost",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start {}: {e}", bin.display()))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    if let Ok(mut slot) = state.child.lock() {
        *slot = Some(child);
    }

    // stderr ring — surfaces engine errors in the UI.
    let err_lines = Arc::new(Mutex::new(Vec::<String>::new()));
    if let Some(err) = stderr {
        let ring = err_lines.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                if let Ok(mut r) = ring.lock() {
                    r.push(line);
                    if r.len() > 40 {
                        r.remove(0);
                    }
                }
            }
        });
    }
    if let Some(out) = stdout {
        // stdout carries progress; keep it drained so the pipe never stalls.
        std::thread::spawn(move || {
            for _ in BufReader::new(out).lines().map_while(Result::ok) {}
        });
    }

    // Lifecycle thread: health-poll until ready, detect early death.
    let state2 = state.clone();
    std::thread::spawn(move || {
        let agent = ureq::AgentBuilder::new()
            .timeout(std::time::Duration::from_millis(500))
            .build();
        let url = format!("http://127.0.0.1:{port}/health");
        let started = std::time::Instant::now();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(400));
            // Process died?
            let dead = {
                let mut slot = match state2.child.lock() {
                    Ok(s) => s,
                    Err(_) => return,
                };
                match slot.as_mut() {
                    Some(c) => match c.try_wait() {
                        Ok(Some(_)) => {
                            *slot = None;
                            true
                        }
                        _ => false,
                    },
                    None => return, // replaced or unloaded — stop watching
                }
            };
            if dead {
                let tail = err_lines
                    .lock()
                    .map(|r| r.join("\n"))
                    .unwrap_or_default();
                state2.set_model(None, None);
                state2.set(
                    "error",
                    if tail.is_empty() {
                        "engine exited during load".into()
                    } else {
                        tail
                    },
                );
                return;
            }
            // Healthy?
            if agent.get(&url).call().is_ok() {
                state2.set("ready", String::new());
                return;
            }
            let el = started.elapsed().as_secs();
            if el % 5 == 0 {
                state2.set("loading", format!("loading model… {el}s"));
            }
            if el > 600 {
                state2.set("error", "load timed out after 10 minutes".into());
                return;
            }
        }
    });
    Ok(())
}
