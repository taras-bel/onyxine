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
