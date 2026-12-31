// Byte-exact goldens for real embedded GGUF chat templates. The fixture
// outputs were generated from transformers' official Jinja environment and
// pinned here so CI does not need Python/transformers. Dates are passed as
// server-controlled options; otherwise llama/muse templates would be
// inherently time-dependent.

use onyxine::chattpl::{render_jinja_segments, JinjaRenderOptions};

#[test]
fn official_template_goldens_are_byte_exact_and_provenance_segmented() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("chat_templates");
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("MANIFEST.json")).unwrap())
            .unwrap();

    for case in manifest.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let template_name = case["template"].as_str().unwrap();
        let template =
            std::fs::read_to_string(root.join(format!("{template_name}.jinja"))).unwrap();
        let body: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join(format!("{name}.body.json"))).unwrap(),
        )
        .unwrap();
        let expected_path = root.join(format!("{name}.expected.txt"));
        let expected_bytes = std::fs::read(&expected_path).unwrap();
        assert_eq!(
            expected_bytes.len(),
            case["expected_bytes"].as_u64().unwrap() as usize,
            "{name}: manifest byte length mismatch"
        );
        let expected = String::from_utf8(expected_bytes).unwrap();
        assert_eq!(
            expected.chars().count(),
            case["expected_chars"].as_u64().unwrap() as usize,
            "{name}: manifest character length mismatch"
        );
        let opts = JinjaRenderOptions {
            bos_token: Some("<s>"),
            eos_token: Some("</s>"),
            enable_thinking: true,
            reasoning_effort: None,
            date_string: case["date_string"].as_str(),
            current_date: case["current_date"].as_str(),
        };
        let segments = render_jinja_segments(&template, &body, &opts)
            .unwrap_or_else(|e| panic!("{name}: render failed: {e}"));
        let joined: String = segments.iter().map(|(s, _)| s.as_str()).collect();
        assert_eq!(joined, expected, "{name}: byte golden mismatch");
        assert!(
            segments.iter().any(|(_, markup)| *markup),
            "{name}: template markup segment missing"
        );
        assert!(
            segments.iter().any(|(_, markup)| !*markup),
            "{name}: untrusted data segment missing"
        );
        if name == "gemma3-unicode" {
            let control_hits: Vec<bool> = segments
                .iter()
                .filter(|(text, _)| text.contains("<|im_end|>"))
                .map(|(_, markup)| *markup)
                .collect();
            assert!(
                control_hits.iter().all(|markup| !markup) && !control_hits.is_empty(),
                "{name}: request-controlled control-token-shaped text lost untrusted provenance: {segments:?}"
            );
        }
    }
}
