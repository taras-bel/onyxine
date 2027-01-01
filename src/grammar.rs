//! Constrained decoding for tool calling via llguidance (T2-07).
//!
//! The grammar makes invalid tool-call JSON ungenerable instead of parsing
//! mistakes post-factum: every sampled token passes through the Earley mask.
//! v1 is deliberately mask-only — InferenceCapabilities with ff_tokens,
//! backtrack, conditional splices and fork all disabled — so the parser can
//! never ask us to un-emit or force tokens; forced boilerplate collapses to
//! singleton masks instead. ff_tokens are a documented v2 optimization.
//!
//! Design notes and crate facts are in WORKLOG (T2-07 design entry).

use anyhow::{anyhow, bail, Result};
use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use llguidance::toktrie::{
    InferenceCapabilities, TokEnv, TokTrie, TokRxInfo, TokenId, TokenizerEnv,
};
use llguidance::{CommitResult, Constraint, ParserFactory};
use std::sync::Arc;

use crate::tokenizer::Tokenizer;

/// TokenizerEnv over the GGUF vocabulary. Tokenization inside the parser is
/// only used for token-healing paths we never enter (mask-only mode, no
/// process_prompt), so greedy trie tokenization with honest non-canonical
/// labelling is sufficient — the documented fallback for non-canonical
/// tokenizers.
struct GgufTokenEnv {
    trie: TokTrie,
}

impl TokenizerEnv for GgufTokenEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.trie.greedy_tokenize(s)
    }

    fn tokenize_is_canonical(&self) -> bool {
        false
    }
}

/// Per-model grammar environment: the compiled trie plus the parser factory.
/// Built once at model load; creating the 248k-token trie costs a fraction of
/// a second and must not happen per request.
pub struct GrammarEnv {
    factory: ParserFactory,
    #[allow(dead_code)]
    tok_env: TokEnv,
}

impl GrammarEnv {
    pub fn new(tok: &Tokenizer) -> Result<Self> {
        let words = tok.trie_token_bytes();
        let vocab = words.len() as u32;
        let mut stops: Vec<u32> = tok
            .stop_ids()
            .iter()
            .copied()
            .filter(|&s| (s as u64) < vocab as u64)
            .collect();
        if stops.is_empty() {
            if let Some(eos) = tok.eos {
                stops.push(eos);
            } else {
                bail!("tokenizer has no eos/stop tokens — grammar termination impossible");
            }
        }
        let primary = tok.eos.unwrap_or(stops[0]);
        let mut info = TokRxInfo::new(vocab, primary);
        info.tok_end_of_turn = stops.first().copied();
        let trie = TokTrie::from(&info, &words).with_eos_tokens(&stops);
        let env: TokEnv = Arc::new(GgufTokenEnv { trie });
        // InferenceCapabilities::default() is all-false: no ff_tokens, no
        // backtracking, no fork — the mask-only contract documented above.
        let factory = ParserFactory::new(
            &env,
            InferenceCapabilities::default(),
            &llguidance::earley::SlicedBiasComputer::general_slices(),
        )?;
        Ok(Self {
            factory,
            tok_env: env,
        })
    }

    /// Compile a lark grammar into a fresh per-request constraint.
    pub fn compile_lark(&self, lark: &str) -> Result<Constraint> {
        let top = TopLevelGrammar {
            grammars: vec![GrammarWithLexer {
                lark_grammar: Some(lark.to_string()),
                ..Default::default()
            }],
            max_tokens: None,
        };
        let parser = self.factory.create_parser(top)?;
        Ok(Constraint::new(parser))
    }

    /// Resolve a control/special token id by its literal vocabulary string
    /// (e.g. `<tool_call>`) — the same lookup the lark compiler performs for
    /// `<...>` references, exposed so grammar generation can use unambiguous
    /// numeric `<[id]>` references instead.
    pub fn special_token_id(&self, name: &str) -> Option<u32> {
        self.factory
            .tok_env()
            .tok_trie()
            .get_special_token(name)
    }

    /// The underlying trie — exposed for validation tests and for grammar
    /// diagnostics (token byte inspection, eos registration).
    pub fn trie(&self) -> &TokTrie {
        self.factory.tok_env().tok_trie()
    }
}

/// Which tool-call surface syntax the model was trained on. T2-07 implements
/// the JSON-body dialect shared by qwen2.5/qwen3-style templates; the Qwen4
/// native XML dialect (`<function=...>`) is T5-13 and plugs in as a second
/// variant of the grammar builder.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ToolDialect {
    QwenJson,
}

/// The slice of tool-choice semantics the grammar builder needs. `none` and
/// absent tools never reach here — the caller simply does not constrain.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GrammarMode<'a> {
    /// tool_choice = "auto": free text allowed, tool calls optional.
    Auto,
    /// tool_choice = "required": at least one tool call is mandatory.
    Required,
    /// tool_choice naming one function: mandatory, restricted to that tool.
    Named(&'a str),
}

/// One tool declaration as needed for grammar construction: the function
/// name plus its JSON Schema for parameters (already validated upstream).
pub struct ToolSpec<'a> {
    pub name: &'a str,
    pub parameters: &'a serde_json::Value,
}

fn lark_escape_lit(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

/// Build the lark grammar for the JSON-body tool dialect:
/// `<tool_call>` (special token) + `\n` + JSON object + `\n` + `</tool_call>`.
///
/// Structure follows the documented tool-interspersion pattern: free text is
/// a lexeme that physically cannot cross a special token (the 0xff marker is
/// invalid UTF-8, so `/(.|\n)*/` starves at any control token), the lazy head
/// matches the minimal text before each trigger, and the trailing TEXT rule
/// closes the response. Because the empty string matches TEXT, the grammar is
/// accepting throughout free text — the end-of-turn token is always legal
/// there, never inside an unclosed call.
///
/// `tc_open`/`tc_close` are the control token ids for `<tool_call>` and
/// `</tool_call>` in the model's vocabulary, referenced numerically (`<[id]>`)
/// so the grammar does not depend on lark name-resolution subtleties.
pub fn build_json_dialect_lark(
    tools: &[ToolSpec],
    mode: GrammarMode,
    tc_open: u32,
    tc_close: u32,
) -> Result<String> {
    if tools.is_empty() {
        bail!("build_json_dialect_lark with no tools — caller must not constrain");
    }

    // One variant per tool: object pinned to that tool's name via const,
    // with the arguments object governed by the tool's own parameter schema.
    // JSON Schema anyOf in the %json compiler correlates name and arguments,
    // so a call cannot mix one tool's name with another's parameters.
    let mut variants = Vec::with_capacity(tools.len());
    for t in tools {
        if t.name.is_empty() || t.name.contains('\\') || t.name.contains('"') {
            bail!("tool name not representable in JSON grammar: {:?}", t.name);
        }
        variants.push(serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"const": t.name},
                "arguments": t.parameters,
            },
            "required": ["name", "arguments"],
        }));
    }
    let schema = if variants.len() == 1 {
        variants.pop().unwrap()
    } else {
        serde_json::json!({ "anyOf": variants })
    };
    // Named tool-choice restricts the variant set to exactly that tool; the
    // caller passes a tool slice already filtered, so this is just a check.
    if let GrammarMode::Named(want) = mode {
        if !tools.iter().any(|t| t.name == want) {
            bail!("tool_choice names '{want}' which is not in the declared tools");
        }
        // Defensive: the caller is expected to filter, but enforce it here so
        // the grammar can never widen a named choice back to all tools.
        if tools.len() != 1 {
            bail!("named tool_choice must pass exactly the named tool");
        }
    }

    let schema_str = serde_json::to_string(&schema)?;
    // %json embeds a raw JSON schema inside the lark source; the schema text
    // itself must not contain the closing brace imbalance that would end the
    // embedded block early — serde output is balanced by construction.
    let mut g = String::with_capacity(schema_str.len() + 512);
    let at_least_one = matches!(mode, GrammarMode::Required | GrammarMode::Named(_));
    // No lazy-head trickery: the documented lazy pattern exists because a
    // TEXTUAL trigger ("<function") can be swallowed by the greedy TEXT
    // lexeme. Our trigger is a special token — an atomic unit the TEXT
    // lexeme physically cannot contain (the 0xff marker is invalid UTF-8,
    // so the regex starves at any control token). Earley therefore keeps
    // both continuations live in free text — extend TEXT, or close it and
    // expect the open token — which is exactly the interspersion semantics,
    // with plain context-free rules and no lexeme options. (Special tokens
    // are also forbidden inside terminals, so the lazy form does not even
    // compile.) Every f_call re-opens with TEXT, so text between and around
    // calls is absorbed structurally; the trailing TEXT closes the response.
    if at_least_one {
        g.push_str("start: (f_call)+ TEXT\n");
    } else {
        g.push_str("start: (f_call)* TEXT\n");
    }
    g.push_str("TEXT: /(.|\\n)*/\n");
    // The close tag is a special token reference of its own - it cannot be
    // glued into a string literal (literals are ordinary text bytes).
    g.push_str(&format!(
        "f_call: TEXT <[{}]> \"\\n\" json_body \"\\n\" <[{}]>\n",
        tc_open, tc_close
    ));
    // The body is a single embedded JSON schema lexeme; the compiler expands
    // it into the JSON whitespace-aware subgrammar.
    g.push_str(&format!("json_body: %json {}\n", schema_str));
    let _ = lark_escape_lit; // reserved for future literal-heavy dialects
    Ok(g)
}

// ---------------------------------------------------------------------------
// T5-13: Qwen4 native XML dialect `<function=NAME>` / `<parameter=KEY>`.
// ---------------------------------------------------------------------------

/// Lark string literal quoting for the dialect generator: the markup is full
/// of `=`, `<`, `>` and newlines, so every literal piece goes through one
/// quoting function. Lark literals use JSON-ish escapes.
fn lark_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Regex escaping for enum alternatives — the values become regex literals
/// inside a larger pattern.
fn regex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if "\\^$.|?*+()[]{}".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// One parameter's value lexeme plus its emission shape. Typed JSON values
/// (number/integer/boolean/object/array) are self-delimiting — they cannot
/// contain the newline that starts the terminator, so the literal
/// `"\n</parameter>"` in the outer rule is unambiguous. Strings are the hard
/// case: free text can contain anything, so they use the `suffix` lexeme
/// option — the terminator is consumed inside the lexeme WITHOUT backtracking
/// (the documented `stop=` alternative backtracks and is banned), and the
/// outer rule must not repeat it.
enum ParamValue {
    /// suffix-consuming free string; outer rule adds only the separator.
    FreeString,
    /// enum of string literals; rendered as one regex alternation lexeme
    /// with suffix — exact-match enforced by suffix adjacency.
    StringEnum(Vec<String>),
    /// self-delimiting typed lexeme; outer rule writes the full terminator.
    Typed(String),
}

/// Where the parameter value lexeme ends and how the closing bytes appear in
/// the stream. Keeps emission consistent per value kind.
struct ParamBlock {
    key: String,
    value: ParamValue,
}

/// Build the `<parameter=KEY>\n VALUE \n</parameter>\n` block for one schema
/// property. Returns the lark fragment for the block, plus any lexeme
/// definitions the block depends on (emitted once at grammar level).
fn xml_param_block(
    key: &str,
    prop: &serde_json::Value,
    uniq: &str,
    defs: &mut Vec<String>,
) -> Result<ParamBlock> {
    if key.is_empty()
        || key.contains('\\')
        || key.contains('"')
        || key.contains('\n')
        || key.contains('>')
    {
        bail!("parameter key not representable in XML grammar: {key:?}");
    }
    let ty = prop.get("type").and_then(|v| v.as_str()).unwrap_or("");
    // enum takes precedence over plain typing — the value is one of the
    // literals, and for string enums the raw text is the bare word.
    if let Some(variants) = prop.get("enum").and_then(|v| v.as_array()) {
        let mut lits = Vec::new();
        for v in variants {
            match v {
                serde_json::Value::String(s) => lits.push(regex_escape(s)),
                serde_json::Value::Bool(b) => lits.push(b.to_string()),
                serde_json::Value::Number(n) => lits.push(n.to_string()),
                serde_json::Value::Null => lits.push("null".to_string()),
                _ => bail!("enum values of compound types unsupported in v1: {v}"),
            }
        }
        if lits.is_empty() {
            bail!("empty enum for parameter {key}");
        }
        return Ok(ParamBlock {
            key: key.to_string(),
            value: ParamValue::StringEnum(lits),
        });
    }
    let _ = uniq;
    let _ = defs;
    let value = match ty {
        "integer" => ParamValue::Typed("/-?[0-9]+/".to_string()),
        "number" => ParamValue::Typed(
            "/-?([0-9]+(\\.[0-9]+)?|\\.[0-9]+)([eE][+-]?[0-9]+)?/".to_string(),
        ),
        "boolean" => ParamValue::Typed("/(true|false)/".to_string()),
        "object" | "array" => {
            // Self-delimiting by bracket balance inside the JSON subgrammar.
            // %json embeds the property's own schema, so nested structure is
            // constrained as deeply as the schema describes.
            return Ok(ParamBlock {
                key: key.to_string(),
                value: ParamValue::Typed(format!("%json {}", serde_json::to_string(prop)?)),
            })
        }
        // strings and everything unrecognized degrade to free strings — the
        // documented safe default: the grammar never becomes stricter than
        // the protocol itself.
        _ => ParamValue::FreeString,
    };
    Ok(ParamBlock {
        key: key.to_string(),
        value,
    })
}

/// Build the lark grammar for the Qwen4 native XML tool dialect (T5-13):
///
/// ```text
/// <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>
/// ```
///
/// tool/name correlation is structural: the CFG alternates one chain per
/// tool, so a parameter key can never appear under the wrong function — no
/// anyOf needed. Parameters follow schema declaration order; optional ones
/// are independent `(...)?` groups (the documented fixed-order simplification:
/// `_parse_parameters` collects pairs into a dict, so emission order is
/// semantically irrelevant and fixing it simplifies the grammar and raises
/// acceptance). `additionalProperties` is not emitted in v1 — extra keys the
/// model might invent are constrained away, which is the safe direction.
pub fn build_xml_dialect_lark(
    tools: &[ToolSpec],
    mode: GrammarMode,
    tc_open: u32,
    tc_close: u32,
    think_close: Option<u32>,
) -> Result<String> {
    if tools.is_empty() {
        bail!("build_xml_dialect_lark with no tools — caller must not constrain");
    }
    if let GrammarMode::Named(want) = mode {
        if !tools.iter().any(|t| t.name == want) {
            bail!("tool_choice names '{want}' which is not in the declared tools");
        }
        if tools.len() != 1 {
            bail!("named tool_choice must pass exactly the named tool");
        }
    }

    let mut defs: Vec<String> = Vec::new();
    let mut chains: Vec<String> = Vec::new();
    let mut value_lexemes: Vec<String> = Vec::new();

    for (ti, t) in tools.iter().enumerate() {
        if t.name.is_empty()
            || t.name.contains('\\')
            || t.name.contains('"')
            || t.name.contains('\n')
            || t.name.contains('>')
        {
            bail!("tool name not representable in XML grammar: {:?}", t.name);
        }
        let mut body = String::new();
        body.push_str(&lark_quote(&format!("<function={}>\n", t.name)));

        let props = t
            .parameters
            .get("properties")
            .and_then(|v| v.as_object());
        let required: Vec<&str> = t
            .parameters
            .get("required")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();
        if let Some(props) = props {
            for (key, prop) in props.iter() {
                let is_req = required.contains(&key.as_str());
                let block = xml_param_block(key, prop, &format!("t{ti}"), &mut defs)?;
                let lex_name = format!("v_{}_{}", ti, value_lexemes.len());
                let value_ref = match &block.value {
                    ParamValue::FreeString => {
                        value_lexemes.push(format!(
                            "{lex_name}[suffix=\"\\n</parameter>\"]: /(.|\\n)*/"
                        ));
                        lex_name
                    }
                    ParamValue::StringEnum(lits) => {
                        value_lexemes.push(format!(
                            "{lex_name}[suffix=\"\\n</parameter>\"]: /({})/",
                            lits.join("|")
                        ));
                        lex_name
                    }
                    ParamValue::Typed(rx) => {
                        if rx.starts_with("%json") {
                            value_lexemes.push(format!("{lex_name}: {rx}"));
                        } else {
                            value_lexemes.push(format!("{lex_name}: {rx}"));
                        }
                        lex_name
                    }
                };
                let mut piece = String::new();
                piece.push_str(&lark_quote(&format!("<parameter={}>\n", block.key)));
                piece.push(' ');
                piece.push_str(&value_ref);
                match &block.value {
                    ParamValue::FreeString | ParamValue::StringEnum(_) => {
                        // suffix variants consume `\n</parameter>` inside the
                        // lexeme; the block adds only the trailing separator.
                        piece.push_str(" \"\\n\"");
                    }
                    ParamValue::Typed(_) => {
                        piece.push_str(" \"\\n</parameter>\\n\"");
                    }
                }
                if is_req {
                    body.push_str(&format!(" ({piece})"));
                } else {
                    body.push_str(&format!(" ({piece})?"));
                }
            }
        }
        body.push_str(" \"</function>\"");
        chains.push(body);
    }

    let mut g = String::with_capacity(1024);
    let at_least_one = matches!(mode, GrammarMode::Required | GrammarMode::Named(_));
    if at_least_one {
        // Strict required semantics: mask-based constraint can only forbid,
        // never prefer. With a free-text prefix legal before the first call,
        // a reluctant model rambles inside it until max_tokens and the
        // client receives no call at all — the exact semantic `required`
        // exists to prevent. The first call therefore starts IMMEDIATELY:
        // the control token is the only legal opening. When generation
        // starts inside an open think block, think content is free text
        // closed by the think-close control token; skipping that structure
        // would force the call into the think position and corrupt the
        // protocol stream the parser then cannot read.
        match think_close {
            Some(tc) => g.push_str(&format!("start: TEXT <[{}]> f_req (f_call)* TEXT\n", tc)),
            None => g.push_str("start: f_req (f_call)* TEXT\n"),
        }
        g.push_str(&format!(
            "f_req: <[{}]> \"\\n\" f_chain \"\\n\" <[{}]>\n",
            tc_open, tc_close
        ));
    } else {
        g.push_str("start: (f_call)* TEXT\n");
    }
    g.push_str("TEXT: /(.|\\n)*/\n");
    g.push_str(&format!(
        "f_call: TEXT <[{}]> \"\\n\" f_chain \"\\n\" <[{}]>\n",
        tc_open, tc_close
    ));
    if chains.len() == 1 {
        g.push_str(&format!("f_chain:{}\n", chains[0]));
    } else {
        g.push_str(&format!("f_chain:{}\n", chains.join(" | ")));
    }
    for v in &value_lexemes {
        g.push_str(v);
        g.push('\n');
    }
    for d in &defs {
        g.push_str(d);
        g.push('\n');
    }
    Ok(g)
}


/// Outcome of one mask step: how the decode loop should proceed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarStep {
    /// Mask applied, sample normally from the surviving tokens.
    Sample,
    /// The grammar is finished (accepting and complete): end the turn. The
    /// decode loop translates this into the same stop handling an end-of-turn
    /// token would cause, without emitting a phantom token.
    Stop,
}

/// Per-request constraint driver. Owns the constraint and the cancellation
/// handle; the decode loop calls `constrain_logits` before sampling and
/// `commit` after.
pub struct GrammarSession {
    constraint: Constraint,
    finished: bool,
}

impl GrammarSession {
    pub fn new(constraint: Constraint) -> Self {
        Self {
            constraint,
            finished: false,
        }
    }

    /// Cancellation handle — wire to the HTTP disconnect hook. Deterministic:
    /// once cancelled, the next compute_mask errors with Cancelled, which we
    /// surface as a stop rather than a panic or a hang.
    pub fn cancellation_handle(&mut self) -> llguidance::CancellationHandle {
        self.constraint.parser.enable_cancellation()
    }

    /// Compute the allowed-token mask and apply it to the logit vector in
    /// place: disallowed positions become -inf, so neither greedy nor
    /// temperature sampling can select them, and a fully-masked vector can
    /// never silently produce token 0 or NaN — an empty/impossible mask
    /// surfaces as GrammarStep::Stop instead (the honest termination required
    /// by the spec's no-token-0 rule).
    pub fn constrain_logits(&mut self, logits: &mut [f32]) -> Result<GrammarStep> {
        if self.finished {
            return Ok(GrammarStep::Stop);
        }
        let res = match self.constraint.compute_mask() {
            Ok(r) => r,
            Err(e) => {
                // Cancellation and terminal grammar errors both end the turn;
                // sampling through a broken constraint is strictly worse.
                self.finished = true;
                let msg = e.to_string();
                if msg.contains("ancell") {
                    return Err(e);
                }
                return Ok(GrammarStep::Stop);
            }
        };
        if res.is_stop() {
            self.finished = true;
            return Ok(GrammarStep::Stop);
        }
        let Some(mask) = res.sample_mask.as_ref() else {
            // With all capabilities disabled the parser can only ever answer
            // sample-or-stop; anything else is an internal invariant breach.
            self.finished = true;
            return Err(anyhow!(
                "llguidance produced a splice/backtrack result with all inference capabilities disabled"
            ));
        };
        let words = mask.as_slice();
        let vocab = logits.len();
        // Positions beyond the mask's bit range are not vouched for — mask
        // them too, so a size mismatch can never silently widen the vocabulary.
        for idx in words.len() * 32..vocab {
            logits[idx] = f32::NEG_INFINITY;
        }
        let mut any_allowed = false;
        for (wi, &w) in words.iter().enumerate() {
            if w == u32::MAX {
                // whole word allowed: positions stay, just record non-emptiness
                let base = wi * 32;
                if base < vocab {
                    any_allowed = true;
                }
                continue;
            }
            if w == 0 {
                for bit in 0..32usize {
                    let idx = wi * 32 + bit;
                    if idx >= vocab {
                        break;
                    }
                    logits[idx] = f32::NEG_INFINITY;
                }
                continue;
            }
            for bit in 0..32usize {
                let idx = wi * 32 + bit;
                if idx >= vocab {
                    break;
                }
                if w & (1u32 << bit) == 0 {
                    logits[idx] = f32::NEG_INFINITY;
                } else {
                    any_allowed = true;
                }
            }
        }
        if !any_allowed {
            // Empty mask: never select index 0, never softmax over all -inf.
            self.finished = true;
            return Ok(GrammarStep::Stop);
        }
        Ok(GrammarStep::Sample)
    }

    /// Commit the sampled token. Returns true when the grammar considers the
    /// response complete after it (e.g. the token was the end-of-turn in an
    /// accepting state).
    pub fn commit(&mut self, token: u32) -> Result<bool> {
        if self.finished {
            return Ok(true);
        }
        let r: CommitResult = self.constraint.commit_token(Some(token))?;
        if r.stop {
            self.finished = true;
        }
        // CommitResult.ff_tokens is the append list and ALWAYS starts with
        // the sampled token itself; with capabilities disabled there can be
        // nothing beyond it, and backtrack must be zero. Anything else is an
        // invariant breach - enforce loudly rather than silently dropping
        // parser output.
        if r.backtrack != 0 || r.ff_tokens.as_slice() != [token] {
            self.finished = true;
            bail!("llguidance emitted backtrack/extra ff_tokens with all capabilities disabled");
        }
        Ok(r.stop)
    }
}
