//! Grammar token-env validation (T2-07 slice A): the byte representation
//! every token gets inside the llguidance trie must be exactly the byte
//! sequence the runtime decoder produces for it, control tokens must be
//! registered as 0xff-prefixed specials, and ordinary text spelling a control
//! token's name must never collide with the special id. Skips when the real
//! Qwen4 GGUF is absent — same pattern as tests/qwen4_parse_oracle.rs.

use onyxine::grammar::GrammarEnv;
use onyxine::model::Model;

fn model_path() -> Option<std::path::PathBuf> {
    let p = std::path::Path::new(r"D:\models\qwen4\Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf");
    if p.exists() {
        Some(p.to_path_buf())
    } else {
        None
    }
}

#[test]
fn trie_bytes_match_decode_semantics() {
    let Some(path) = model_path() else {
        eprintln!("qwen4 GGUF absent — skipping grammar env validation");
        return;
    };
    let model = Model::open(&path).expect("qwen4 model opens");
    let env = GrammarEnv::new(&model.tok).expect("grammar env builds");
    let trie = env.trie();

    assert_eq!(
        trie.vocab_size(),
        model.tok.tokens.len(),
        "trie vocab covers the whole GGUF vocabulary"
    );

    // Full-vocabulary roundtrip: every token the decoder renders as visible
    // bytes must carry exactly those bytes in the trie; everything the
    // decoder drops (control/user-defined/unknown/unused) must be a
    // 0xff-prefixed special.
    let mut normal_checked = 0usize;
    let mut special_checked = 0usize;
    let mut mismatches: Vec<String> = Vec::new();
    for id in 0..model.tok.tokens.len() as u32 {
        let decoded = model.tok.decode_bytes(&[id]);
        let trie_bytes = trie.token(id);
        // Classify by the GGUF token type, not the trie's byte-pattern
        // is_special_token: the legitimate single-byte token for raw byte
        // 0xff (vocab string "ÿ" in byte-level mapping) has trie bytes
        // exactly [0xff], which is byte-identical to the special marker
        // prefix — an inherent collision in every byte-level tokenizer,
        // harmless because the UTF-8-aware lexer never matches a bare 0xff
        // in grammar content positions.
        let intended_special = matches!(model.tok.token_type(id), 2 | 3 | 4 | 5);
        if intended_special {
            special_checked += 1;
            if trie_bytes.first() != Some(&0xff) {
                mismatches.push(format!("special id {id} missing 0xff prefix"));
                continue;
            }
            let literal = &model.tok.tokens[id as usize];
            if trie_bytes[1..] != *literal.as_bytes() {
                mismatches.push(format!(
                    "special id {id}: trie payload {:?} != literal {:?}",
                    String::from_utf8_lossy(&trie_bytes[1..]),
                    literal
                ));
            }
        } else {
            normal_checked += 1;
            if decoded.as_slice() != trie_bytes {
                mismatches.push(format!(
                    "normal id {id} ({}): decode {} bytes != trie {} bytes",
                    model.tok.tokens[id as usize],
                    decoded.len(),
                    trie_bytes.len()
                ));
            }
        }
    }
    assert!(
        normal_checked > 100_000,
        "expected to validate the bulk of the 248k vocabulary, got {normal_checked}"
    );
    assert!(
        special_checked > 10,
        "expected a meaningful set of control tokens, got {special_checked}"
    );
    assert!(
        mismatches.is_empty(),
        "{} byte mismatches, first: {}",
        mismatches.len(),
        mismatches.first().map(|s| s.as_str()).unwrap_or("")
    );

    // Control tokens resolve by literal name to the production ids.
    assert_eq!(env.special_token_id("<tool_call>"), Some(248058));
    assert_eq!(env.special_token_id("</tool_call>"), Some(248059));
    assert_eq!(env.special_token_id("<|im_end|>"), Some(248046));

    // Ordinary text spelling `<tool_call>` never touches the special id:
    // text-encoding the string must produce regular tokens, none of which is
    // the control id, and none of which is special in the trie.
    let text_ids = model.tok.encode("<tool_call>");
    assert!(
        !text_ids.is_empty() && !text_ids.contains(&248058),
        "plain text must not produce the control id: {text_ids:?}"
    );
    for &id in &text_ids {
        assert!(
            !trie.is_special_token(id),
            "text token {id} for `<tool_call>` must not be special"
        );
    }

    // End-of-turn ids registered for grammar termination.
    let eos = trie.eos_tokens();
    assert!(
        eos.contains(&248046),
        "im_end must be an eos token for grammar termination: {eos:?}"
    );
    println!(
        "trie validation: {normal_checked} normal + {special_checked} special tokens byte-exact, eos set {} ids",
        eos.len()
    );
}

/// Slice B: the JSON-dialect lark grammar must compile against the real
/// tokenizer env — this exercises the numeric `<[id]>` special-token
/// references, the lazy free-text head, and %json anyOf embedding end to end.
#[test]
fn json_dialect_grammar_compiles() {
    let Some(path) = model_path() else {
        eprintln!("qwen4 GGUF absent — skipping grammar compile validation");
        return;
    };
    let model = Model::open(&path).expect("qwen4 model opens");
    let env = GrammarEnv::new(&model.tok).expect("grammar env builds");

    let weather_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "units": {"type": "string", "enum": ["c", "f"]}
        },
        "required": ["city"]
    });
    let calc_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "expr": {"type": "string"}
        },
        "required": ["expr"]
    });
    let tools = [
        onyxine::grammar::ToolSpec { name: "get_weather", parameters: &weather_schema },
        onyxine::grammar::ToolSpec { name: "calc", parameters: &calc_schema },
    ];
    for mode in [
        onyxine::grammar::GrammarMode::Auto,
        onyxine::grammar::GrammarMode::Required,
    ] {
        let lark = onyxine::grammar::build_json_dialect_lark(&tools, mode, 248058, 248059)
            .expect("grammar builds");
        println!("--- generated lark ({mode:?}) ---\n{lark}");
        match env.compile_lark(&lark) {
            Ok(_c) => {}
            Err(e) => panic!("grammar must compile ({mode:?}): {e}\n{lark}"),
        }
    }

    // Named mode restricted to one tool.
    let one = [onyxine::grammar::ToolSpec { name: "calc", parameters: &calc_schema }];
    let lark = onyxine::grammar::build_json_dialect_lark(
        &one,
        onyxine::grammar::GrammarMode::Named("calc"),
        248058,
        248059,
    )
    .expect("named grammar builds");
    env.compile_lark(&lark).expect("named grammar compiles");

    // Named mode mismatch is an honest error, not a silently wider grammar.
    assert!(onyxine::grammar::build_json_dialect_lark(
        &one,
        onyxine::grammar::GrammarMode::Named("get_weather"),
        248058,
        248059,
    )
    .is_err());
    println!("grammar compile validation: all modes compile");
}

/// Slice C: behavioral validation of the mask loop. Drives a GrammarSession
/// token by token over scripted responses, checking at every step that the
/// needed token survives the mask — and that tokens violating the schema
/// correlation, the JSON structure, or the termination contract do not.
#[test]
fn mask_loop_constrains_generation() {
    let Some(path) = model_path() else {
        eprintln!("qwen4 GGUF absent - skipping mask loop validation");
        return;
    };
    let model = Model::open(&path).expect("qwen4 model opens");
    let env = GrammarEnv::new(&model.tok).expect("grammar env builds");
    let vocab = env.trie().vocab_size();

    let weather_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "units": {"type": "string", "enum": ["c", "f"]}
        },
        "required": ["city"]
    });
    let calc_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "expr": {"type": "string"}
        },
        "required": ["expr"]
    });
    let tools = [
        onyxine::grammar::ToolSpec { name: "get_weather", parameters: &weather_schema },
        onyxine::grammar::ToolSpec { name: "calc", parameters: &calc_schema },
    ];

    const TC_OPEN: u32 = 248058;
    const TC_CLOSE: u32 = 248059;
    const IM_END: u32 = 248046;

    // A probe drives one constraint session: each step computes the mask over
    // a zeroed logit vector, exposing allowed/disallowed per token id, then
    // commits exactly one token (mirroring the decode loop contract).
    struct Probe {
        session: onyxine::grammar::GrammarSession,
        logits: Vec<f32>,
        stopped: bool,
    }
    impl Probe {
        fn new(env: &GrammarEnv, lark: &str) -> Self {
            let c = env.compile_lark(lark).expect("grammar compiles");
            Probe {
                session: onyxine::grammar::GrammarSession::new(c),
                logits: vec![0.0f32; env.trie().vocab_size()],
                stopped: false,
            }
        }
        fn mask(&mut self) -> onyxine::grammar::GrammarStep {
            for v in self.logits.iter_mut() {
                *v = 0.0;
            }
            let step = self
                .session
                .constrain_logits(&mut self.logits)
                .expect("mask computes");
            if step == onyxine::grammar::GrammarStep::Stop {
                self.stopped = true;
            }
            step
        }
        fn allowed(&self, id: u32) -> bool {
            self.logits[id as usize] != f32::NEG_INFINITY
        }
        fn num_allowed(&self) -> usize {
            self.logits
                .iter()
                .filter(|&&v| v != f32::NEG_INFINITY)
                .count()
        }
        fn commit(&mut self, id: u32) {
            self.session.commit(id).expect("commit succeeds");
        }
        // Commit one token that must be mask-legal at this step.
        fn feed(&mut self, id: u32, what: &str) {
            let step = self.mask();
            assert_ne!(
                step,
                onyxine::grammar::GrammarStep::Stop,
                "grammar stopped before {what}"
            );
            assert!(
                self.allowed(id),
                "{what}: token {id} must be mask-legal"
            );
            self.commit(id);
        }
    }

    let lark = onyxine::grammar::build_json_dialect_lark(
        &tools,
        onyxine::grammar::GrammarMode::Auto,
        TC_OPEN,
        TC_CLOSE,
    )
    .expect("grammar builds");

    // --- invariant: auto mode starts with a wide-open free-text mask ---
    {
        let mut p = Probe::new(&env, &lark);
        p.mask();
        let n = p.num_allowed();
        assert!(
            n > 10_000,
            "auto free-text mask must admit thousands of ordinary tokens, got {n}"
        );
        assert!(p.allowed(TC_OPEN), "tool trigger must be available in free text");
        assert!(p.allowed(IM_END), "end-of-turn must be legal immediately in auto");
    }

    // --- happy path: text, one weather call, trailing text, im_end ---
    {
        let mut p = Probe::new(&env, &lark);
        let body_text = "\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n";
        // tokenize the free-text prefix and the JSON body with the real
        // tokenizer - representative of what the model would emit.
        let mut ids: Vec<u32> = Vec::new();
        ids.extend(model.tok.encode("Sure, checking the weather. "));
        ids.push(TC_OPEN);
        ids.extend(model.tok.encode(body_text));
        ids.push(TC_CLOSE);
        ids.extend(model.tok.encode(" Done."));
        for (i, &id) in ids.iter().enumerate() {
            p.feed(id, &format!("happy-path token {i}/{id}"));
        }
        // after the close tag: im_end must be legal (termination contract)
        p.feed(IM_END, "im_end after close");
        // and the grammar must report completion on the next step
        let step = p.mask();
        assert_eq!(
            step,
            onyxine::grammar::GrammarStep::Stop,
            "grammar must stop after end-of-turn in accepting state"
        );
        println!("happy path: {} tokens all mask-legal, clean stop", ids.len() + 1);
    }

    // --- correlation: inside get_weather arguments, calc's key is illegal ---
    {
        let mut p = Probe::new(&env, &lark);
        let prefix = "\n{\"name\": \"get_weather\", \"arguments\": {";
        let mut ids: Vec<u32> = Vec::new();
        ids.push(TC_OPEN);
        ids.extend(model.tok.encode(prefix));
        for &id in &ids {
            p.feed(id, "correlation prefix");
        }
        // now inside the arguments object of get_weather: keys are offered
        // as soon as the opening quote is written. Commit the quote token
        // itself (must be legal — keys start with it), then discriminate on
        // the key-body tokens: calc's expr must be impossible here, weather's
        // city must survive, and the object cannot close with city missing.
        p.mask();
        let quote_ids = model.tok.encode("\"");
        assert_eq!(quote_ids.len(), 1, "probe assumes a single quote token");
        let quote = quote_ids[0];
        assert!(p.allowed(quote), "key-opening quote must be legal");
        p.commit(quote);
        p.mask();
        let expr_body = model.tok.encode("expr");
        let city_body = model.tok.encode("city");
        assert_eq!(expr_body.len(), 1, "probe assumes compact expr: {expr_body:?}");
        assert_eq!(city_body.len(), 1, "probe assumes compact city: {city_body:?}");
        assert!(
            !p.allowed(expr_body[0]),
            "calc's expr key token must be illegal inside get_weather arguments"
        );
        assert!(
            p.allowed(city_body[0]),
            "city key token must be legal inside get_weather arguments"
        );
        // structural: closing the object now would violate required city.
        let close_tok = model.tok.encode("}");
        for &t in &close_tok {
            assert!(
                !p.allowed(t),
                "object close token {t} must be illegal while required key missing"
            );
        }
        println!("correlation: expr rejected, city admitted, premature close rejected");
    }

    // --- required mode: no immediate end-of-turn, at least one call needed ---
    {
        let lark_req = onyxine::grammar::build_json_dialect_lark(
            &tools,
            onyxine::grammar::GrammarMode::Required,
            TC_OPEN,
            TC_CLOSE,
        )
        .expect("required grammar builds");
        let mut p = Probe::new(&env, &lark_req);
        p.mask();
        assert!(
            !p.allowed(IM_END),
            "required mode must not allow ending the turn before any tool call"
        );
        assert!(
            p.allowed(TC_OPEN),
            "required mode must keep the tool trigger available"
        );
        println!("required: im_end blocked at start, trigger open");
    }

    // --- junk rejection: prose cannot appear inside the JSON body ---
    {
        let mut p = Probe::new(&env, &lark);
        let prefix = "\n{\"name\": \"get_weather\"";
        let mut ids: Vec<u32> = Vec::new();
        ids.push(TC_OPEN);
        ids.extend(model.tok.encode(prefix));
        for &id in &ids {
            p.feed(id, "junk-rejection prefix");
        }
        // after the name string the only legal continuations are `,`/`}` and
        // whitespace - a plain word token must be impossible.
        p.mask();
        let word_tok = model.tok.encode("banana");
        for &t in &word_tok {
            assert!(
                !p.allowed(t),
                "prose token {t} must be illegal inside the JSON body"
            );
        }
        let comma_tok = model.tok.encode(",");
        assert!(
            comma_tok.iter().any(|&t| p.allowed(t)),
            "comma continuation must remain legal inside the JSON body"
        );
        println!("junk rejection: prose blocked, structural continuations open");
    }
}
