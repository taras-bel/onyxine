//! Cross-validation of the native Qwen4 protocol encoder against the official
//! Python reference (`encoding_qwen4.py`). The fixture is generated offline by
//! `render_oracle.json`'s generator script (see WORKLOG T5-12 notes) running
//! the vendored Apache-2.0 reference encoder — every expected string here is
//! oracle output, never self-consistent Rust output.

use onyxine::qwen4proto::{render_qwen4_string, Qwen4RenderOptions};
use serde_json::Value;

fn load_cases() -> Vec<Value> {
    let text = std::fs::read_to_string("tests/fixtures/qwen4/render_oracle.json")
        .expect("oracle fixture missing — regenerate with the python generator");
    serde_json::from_str(&text).expect("oracle fixture parses")
}

fn options_from_kw(kw: &Value) -> Qwen4RenderOptions {
    Qwen4RenderOptions {
        add_generation_prompt: kw
            .get("add_generation_prompt")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        enable_thinking: kw.get("enable_thinking").and_then(|v| v.as_bool()),
        reasoning_effort: kw
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        preserve_thinking: kw.get("preserve_thinking").and_then(|v| v.as_bool()),
    }
}

#[test]
fn render_matches_python_oracle_byte_exactly() {
    let cases = load_cases();
    assert!(cases.len() >= 50, "fixture too small: {}", cases.len());
    let mut compared = 0usize;
    let mut error_cases = 0usize;
    let mut mismatches = Vec::new();
    for case in &cases {
        let name = case.get("name").and_then(|v| v.as_str()).unwrap_or("?");
        let messages = case
            .get("messages")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let tools = case.get("tools").and_then(|v| v.as_array()).cloned();
        let kw = case.get("kw").cloned().unwrap_or(Value::Null);
        let opts = options_from_kw(&kw);
        let result = render_qwen4_string(&messages, tools.as_deref(), &opts);
        if let Some(expected) = case.get("expected").and_then(|v| v.as_str()) {
            match result {
                Ok(rendered) => {
                    if rendered != expected {
                        // Locate the first differing byte for a compact report.
                        let rb = rendered.as_bytes();
                        let eb = expected.as_bytes();
                        let diverge = rb
                            .iter()
                            .zip(eb.iter())
                            .position(|(a, b)| a != b)
                            .unwrap_or(rb.len().min(eb.len()));
                        mismatches.push(format!(
                            "{name}: first divergence at byte {diverge}\n  rust  : {:?}\n  oracle: {:?}",
                            &rendered[diverge.saturating_sub(40)..(diverge + 60).min(rendered.len())],
                            &expected[diverge.saturating_sub(40)..(diverge + 60).min(expected.len())],
                        ));
                    } else {
                        compared += 1;
                    }
                }
                Err(e) => mismatches.push(format!("{name}: rust errored where oracle rendered: {e}")),
            }
        } else if case.get("error").is_some() {
            error_cases += 1;
            if result.is_ok() {
                mismatches.push(format!("{name}: rust rendered where oracle errored"));
            }
        }
    }
    assert!(compared > 40, "too few successful comparisons: {compared}");
    assert!(error_cases >= 5, "expected error cases present: {error_cases}");
    assert!(
        mismatches.is_empty(),
        "{} oracle mismatches:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}
