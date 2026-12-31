//! T5-01 `--exit-on-fatal` end-to-end contract, proven against the real
//! binary rather than a reimplementation: a fatal driver-thread failure
//! (model load error surfacing long after the HTTP port is bound) must
//! terminate the process with exit code 1 when the flag is set, so an
//! external supervisor (systemd/Opaline/kern) restarts a clean process.
//! Without the flag the same failure leaves the honest-503 corpse alive —
//! the GUI reads the error from /ready there, by design.

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn write_qwen4exp_shell(dir: &tempfile::TempDir) -> std::path::PathBuf {
    // Metadata-valid GGUF: arch detection and tokenizer construction
    // succeed synchronously, but Q4Exp::load on the driver thread fails
    // on the missing tensors — exactly the post-bind fatal shape T5-01
    // was written for.
    let path = dir.path().join("shell.gguf");
    std::fs::write(
        &path,
        onyxine::test_util::tiny_tokenizer_gguf_with_family("qwen4exp", "qwen2", Some("qwen4"), None),
    )
    .unwrap();
    path
}

fn spawn_serve(model: &std::path::Path, exit_on_fatal: bool) -> std::process::Child {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_onyxine"));
    cmd.arg("serve")
        .arg("--model")
        .arg(model)
        .arg("--port")
        .arg("0")
        .env("ONYXINE_TUNER_OFF", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if exit_on_fatal {
        cmd.arg("--exit-on-fatal");
    }
    cmd.spawn().unwrap()
}

#[test]
fn exit_on_fatal_flag_reaps_process_with_code_1() {
    let dir = tempfile::tempdir().unwrap();
    let model = write_qwen4exp_shell(&dir);
    let mut child = spawn_serve(&model, true);
    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        assert!(
            Instant::now() < deadline,
            "server with --exit-on-fatal must exit promptly after the fatal driver failure"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(
        status.code(),
        Some(1),
        "fatal driver failure under --exit-on-fatal must exit with code 1 for the supervisor, got {status}"
    );
}

#[test]
fn without_flag_corpse_stays_alive_for_gui_error_readout() {
    let dir = tempfile::tempdir().unwrap();
    let model = write_qwen4exp_shell(&dir);
    let mut child = spawn_serve(&model, false);
    // The fatal load error is near-instant; giving the process a few
    // seconds and still finding it alive proves the corpse behavior the
    // flag is meant to replace. Anything shorter would be a timing test
    // of the failure itself rather than of the survival contract.
    std::thread::sleep(Duration::from_secs(5));
    let alive = child.try_wait().unwrap().is_none();
    if alive {
        child.kill().unwrap();
        child.wait().unwrap();
    }
    assert!(
        alive,
        "without --exit-on-fatal the server must stay up as an honest-503 corpse (GUI reads /ready)"
    );
}
