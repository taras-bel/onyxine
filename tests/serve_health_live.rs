//! T5-01 final closeout evidence, repository-resident: spawn the real
//! binary serving the tiny MoE fixture on CPU and prove the health-state
//! contract end to end — /live vs /ready semantics, real /v1/models id,
//! an actual generation round-trip, and a second generation after an idle
//! gap (the driver loop must survive quiet periods instead of wedging or
//! going stale, the exact defect class the idle-tick fix addressed).

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

struct Server {
    child: std::process::Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_tiny_server(dir: &tempfile::TempDir) -> Server {
    let model = dir.path().join("tiny.gguf");
    std::fs::write(&model, onyxine::test_util::tiny_moe_gguf()).unwrap();
    let port_file = dir.path().join("port");
    let mut child = Command::new(env!("CARGO_BIN_EXE_onyxine"))
        .arg("serve")
        .arg("--model")
        .arg(&model)
        .arg("--port")
        .arg("0")
        .arg("--port-file")
        .arg(&port_file)
        .arg("--device")
        .arg("cpu")
        .env("ONYXINE_TUNER_OFF", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    let port = loop {
        if let Ok(s) = std::fs::read_to_string(&port_file) {
            if let Ok(p) = s.trim().parse::<u16>() {
                break p;
            }
        }
        assert!(
            child.try_wait().unwrap().is_none(),
            "server exited before writing the port file"
        );
        assert!(Instant::now() < deadline, "port file never appeared");
        std::thread::sleep(Duration::from_millis(100));
    };
    Server { child, port }
}

fn agent() -> ureq::Agent {
    // Every request must be individually bounded: the defect class this
    // test exists to catch is a wedged driver behind a live port, which is
    // exactly a server that accepts connections but never answers — an
    // unbounded request would hang the test instead of failing it.
    ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(10))
        .build()
}

fn get(port: u16, path: &str) -> (u16, String) {
    let url = format!("http://127.0.0.1:{port}{path}");
    match agent().get(&url).call() {
        Ok(r) => {
            let code = r.status();
            let body = r.into_string().unwrap_or_default();
            (code, body)
        }
        Err(ureq::Error::Status(code, r)) => {
            let body = r.into_string().unwrap_or_default();
            (code, body)
        }
        Err(e) => panic!("GET {url} transport failure: {e}"),
    }
}

fn wait_ready(port: u16) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (code, _) = get(port, "/ready");
        if code == 200 {
            return;
        }
        // While the engine is still loading the honest answer is 503 —
        // anything else is a contract violation worth failing fast on.
        assert_eq!(code, 503, "/ready must be 200 or 503, never a lie");
        assert!(Instant::now() < deadline, "server never became ready");
        std::thread::sleep(Duration::from_millis(150));
    }
}

fn chat_once(port: u16, tag: &str) {
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
        "stream": false
    });
    let resp = agent().post(&url)
        .send_json(&body)
        .unwrap_or_else(|e| panic!("chat completion ({tag}) failed: {e}"));
    assert_eq!(resp.status(), 200, "chat completion ({tag}) status");
    let text = resp.into_string().unwrap_or_default();
    let v: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("chat completion ({tag}) not json: {e}: {text}"));
    assert!(
        v["choices"][0]["message"]["content"].is_string(),
        "chat completion ({tag}) must carry assistant content: {text}"
    );
}

#[test]
fn live_generation_and_idle_health_contract() {
    let dir = tempfile::tempdir().unwrap();
    let srv = spawn_tiny_server(&dir);

    // /live answers while the process is up regardless of engine state.
    let (code, _) = get(srv.port, "/live");
    assert_eq!(code, 200, "/live must be 200 once the port is bound");

    wait_ready(srv.port);

    // /v1/models carries the real model id, not a hardcoded placeholder.
    let (code, body) = get(srv.port, "/v1/models");
    assert_eq!(code, 200, "/v1/models status");
    assert!(
        body.contains("tiny.gguf") || body.contains("tiny"),
        "/v1/models must expose the real model id, got: {body}"
    );

    // First generation round-trip proves Ready means actually-serving.
    chat_once(srv.port, "initial");

    // Idle gap, then /ready must still be 200 (heartbeat freshness) and —
    // the user-visible property — the driver must still process work.
    std::thread::sleep(Duration::from_secs(5));
    let (code, _) = get(srv.port, "/ready");
    assert_eq!(code, 200, "/ready must stay 200 across idle (heartbeat freshness)");
    chat_once(srv.port, "post-idle");
}
