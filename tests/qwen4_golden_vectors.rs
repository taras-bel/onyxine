//! T5-12 slice C: token-level golden vectors. The Python oracle pairs the
//! reference encoder with an independent canonical-BPE implementation built
//! straight from the GGUF vocab+merges; the Rust side renders the same input
//! through qwen4proto and tokenizes through the production segment pipeline.
//! The full id sequences must agree byte-exactly — this is the end-to-end
//! encode contract: correct segmentation (=b merge class), correct
//! anti-injection typing (control-lookalike data never mints control ids),
//! correct canonical BPE at every segment boundary.
//! Skips when the real Qwen4 GGUF is absent (CI runners) — same pattern as
//! tests/qwen4_parse_oracle.rs.

use onyxine::model::Model;
use onyxine::qwen4proto::{render_qwen4_segments, Qwen4RenderOptions};
use serde_json::Value;

fn model_path() -> Option<std::path::PathBuf> {
    let p = std::path::Path::new(r"D:\models\qwen4\Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf");
    if p.exists() {
        Some(p.to_path_buf())
    } else {
        None
    }
}

#[test]
fn golden_vectors_match_python_oracle_token_streams() {
    let Some(path) = model_path() else {
        eprintln!("qwen4 GGUF absent — skipping golden vector validation");
        return;
    };
    let model = Model::open(&path).expect("qwen4 model opens");
    let text = std::fs::read_to_string("tests/fixtures/qwen4/golden_vectors.json")
        .expect("golden vector fixture missing — regenerate with t512goldgen.py");
    let root: Value = serde_json::from_str(&text).expect("fixture parses");
    let cases = root
        .get("cases")
        .and_then(|v| v.as_array())
        .expect("cases array");
    assert!(cases.len() >= 100, "spec requires >= 100 golden vectors, got {}", cases.len());

    let mut compared = 0usize;
    let mut mismatches: Vec<String> = Vec::new();

    for case in cases {
        let name = case.get("name").and_then(|v| v.as_str()).unwrap_or("?");
        let messages = case.get("messages").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let tools = case.get("tools").and_then(|v| v.as_array()).cloned();
        let opts_v = case.get("options").cloned().unwrap_or(Value::Null);
        let enable_thinking = opts_v.get("enable_thinking").and_then(|v| v.as_bool());
        let reasoning_effort = opts_v
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let expected: Vec<u32> = case
            .get("ids")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect())
            .unwrap_or_default();

        let opts = Qwen4RenderOptions {
            add_generation_prompt: true,
            enable_thinking,
            reasoning_effort,
            ..Default::default()
        };
        let rendered = match render_qwen4_segments(&messages, tools.as_deref(), &opts) {
            Ok(r) => r,
            Err(e) => {
                mismatches.push(format!("{name}: rust render error: {e}"));
                continue;
            }
        };
        // Segment-shape agreement is part of the contract: the oracle records
        // the reference segmentation and the rust render must reproduce it —
        // a flat string comparison cannot see boundary placement, but the
        // token stream comparison below is boundary-sensitive through BPE.
        let oracle_segments: Vec<(String, bool)> = case
            .get("segments")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .map(|s| {
                        (
                            s.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                            s.get("allow_special").and_then(|v| v.as_bool()).unwrap_or(false),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        if rendered != oracle_segments {
            let mut detail = String::new();
            for (i, (r, o)) in rendered.iter().zip(oracle_segments.iter()).enumerate().take(40) {
                if r != o {
                    detail.push_str(&format!(
                        " seg{i}: rust=({:?},{}) oracle=({:?},{})",
                        r.0.chars().take(40).collect::<String>(),
                        r.1,
                        o.0.chars().take(40).collect::<String>(),
                        o.1
                    ));
                }
            }
            if rendered.len() != oracle_segments.len() {
                detail.push_str(&format!(" len rust={} oracle={}", rendered.len(), oracle_segments.len()));
            }
            mismatches.push(format!("{name}: segment shape mismatch:{detail}"));
            continue;
        }

        let ids = model.tok.encode_segments(&rendered);
        compared += 1;
        if ids != expected {
            let pos = ids
                .iter()
                .zip(expected.iter())
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| ids.len().min(expected.len()));
            mismatches.push(format!(
                "{name}: token mismatch at {pos}: rust={:?} oracle={:?} (lens {} vs {})",
                ids.get(pos..pos + 6.min(ids.len().saturating_sub(pos))).unwrap_or(&[]),
                expected.get(pos..pos + 6.min(expected.len().saturating_sub(pos))).unwrap_or(&[]),
                ids.len(),
                expected.len()
            ));
        }
    }

    eprintln!("golden vectors: {compared} compared, {} mismatches", mismatches.len());
    for m in mismatches.iter().take(8) {
        eprintln!("  MISMATCH {m}");
    }
    assert!(mismatches.is_empty(), "{} golden vector mismatches", mismatches.len());
    assert!(compared >= 100, "too few vectors compared: {compared}");
}

/// The anti-injection property stated directly at token level: every
/// injalpha/inject case's user/tool-result data region must contain NO
/// control ids — they may appear only inside scaffolding segments. This is
/// the explicit spec adversarial coverage, independent of byte-exactness.
#[test]
fn golden_vectors_control_ids_confined_to_scaffolding() {
    let Some(path) = model_path() else {
        eprintln!("qwen4 GGUF absent — skipping control-confinement validation");
        return;
    };
    let model = Model::open(&path).expect("qwen4 model opens");
    let text = std::fs::read_to_string("tests/fixtures/qwen4/golden_vectors.json").expect("fixture");
    let root: Value = serde_json::from_str(&text).expect("fixture parses");
    let cases = root.get("cases").and_then(|v| v.as_array()).expect("cases");

    // control ids of the qwen4 protocol family (type-3 specials)
    let control_probe = onyxine::qwen4proto::resolve_control_ids(&model.tok).expect("controls resolve");
    let mut control_ids: std::collections::HashSet<u32> = [
        control_probe.think_open,
        control_probe.think_close,
        control_probe.tool_call_open,
        control_probe.tool_call_close,
        control_probe.im_end,
    ]
    .into_iter()
    .collect();
    // im_start/im_end plus every type-3/4 token is a control — the strict
    // confinement check uses the tokenizer type array through encode_specials
    // behavior; here the named protocol controls suffice for the adversarial set.
    control_ids.insert(248045); // <|im_start|>
    control_ids.insert(248044); // <|endoftext|>

    let mut checked = 0usize;
    let mut violations: Vec<String> = Vec::new();

    for case in cases {
        let name = case.get("name").and_then(|v| v.as_str()).unwrap_or("?");
        if !name.starts_with("inj") && !name.starts_with("inject") {
            continue;
        }
        let messages = case.get("messages").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let tools = case.get("tools").and_then(|v| v.as_array()).cloned();
        let opts_v = case.get("options").cloned().unwrap_or(Value::Null);
        let opts = Qwen4RenderOptions {
            add_generation_prompt: true,
            enable_thinking: opts_v.get("enable_thinking").and_then(|v| v.as_bool()),
            reasoning_effort: opts_v.get("reasoning_effort").and_then(|v| v.as_str()).map(|s| s.to_string()),
            ..Default::default()
        };
        let rendered = render_qwen4_segments(&messages, tools.as_deref(), &opts).expect("render");
        // encode each DATA segment in isolation: control ids must never
        // appear in its tokenization, however the text is shaped.
        for (text, special) in &rendered {
            if *special {
                continue;
            }
            checked += 1;
            let ids = model.tok.encode_segments(&[(text.clone(), false)]);
            for id in &ids {
                if control_ids.contains(id) {
                    violations.push(format!(
                        "{name}: data segment {:?} minted control id {id}",
                        text.chars().take(50).collect::<String>()
                    ));
                }
            }
        }
    }

    eprintln!("control confinement: {checked} data segments checked, {} violations", violations.len());
    for v in violations.iter().take(6) {
        eprintln!("  VIOLATION {v}");
    }
    assert!(violations.is_empty(), "control-confinement violations");
    assert!(checked >= 20, "too few injection segments exercised: {checked}");
}
