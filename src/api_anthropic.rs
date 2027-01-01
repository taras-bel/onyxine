//! Anthropic Messages API surface (T5-14): request translation into the
//! internal OpenAI-shaped body the whole qwen4 pipeline already understands,
//! plus response shaping back into Anthropic wire types.
//!
//! Design rule: translation happens ONCE at the boundary, so render, grammar
//! activation, parameter validation and cancellation never learn that the
//! client spoke Anthropic. Only the response serializer knows. Everything in
//! this module is pure JSON-in/JSON-out logic — no engine, no tokio — which
//! is what makes it cheaply unit-testable.

use serde_json::{json, Map, Value};

/// Validation failures are client errors (400 invalid_request_error) — the
/// message must name the offending field the way Anthropic clients expect.
#[derive(Debug)]
pub struct AnthropicInvalid(pub String);

impl std::fmt::Display for AnthropicInvalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

fn invalid(msg: impl Into<String>) -> AnthropicInvalid {
    AnthropicInvalid(msg.into())
}

/// Anthropic `system` parameter: either a plain string or an array of text
/// blocks. Returns the concatenated system text, or None when absent.
fn translate_system(body: &Value) -> Result<Option<String>, AnthropicInvalid> {
    match body.get("system") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Array(blocks)) => {
            let mut out = String::new();
            for b in blocks {
                let ty = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if ty != "text" {
                    return Err(invalid(format!(
                        "system blocks of type '{ty}' are not supported; use text blocks"
                    )));
                }
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(b.get("text").and_then(|v| v.as_str()).unwrap_or(""));
            }
            Ok(Some(out))
        }
        Some(_) => Err(invalid("system must be a string or an array of text blocks")),
    }
}

/// Concatenate text-like content blocks into OpenAI parts form when there
/// are several, or a bare string when there is exactly one — the internal
/// renderer accepts both, and the parts form loses no block boundaries.
fn text_parts(texts: Vec<String>) -> Value {
    if texts.len() == 1 {
        return Value::String(texts.into_iter().next().unwrap());
    }
    Value::Array(
        texts
            .into_iter()
            .map(|t| json!({"type": "text", "text": t}))
            .collect(),
    )
}

/// Translate one Anthropic message into zero or more internal messages: a
/// user turn carrying tool_result blocks explodes into one `tool` message
/// per result (the qwen4 renderer reorders them into call order anyway),
/// plus the user text when present. Assistant turns merge text, thinking
/// (→ reasoning_content) and tool_use (→ OpenAI tool_calls).
fn translate_message(msg: &Value, out: &mut Vec<Value>) -> Result<(), AnthropicInvalid> {
    let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
    if role != "user" && role != "assistant" {
        return Err(invalid(format!(
            "messages roles must be user or assistant, got '{role}'"
        )));
    }
    let content = msg.get("content").cloned().unwrap_or(Value::Null);
    // Shorthand string content is a single text block.
    if let Value::String(_) = content {
        out.push(json!({"role": role, "content": content}));
        return Ok(());
    }
    let Value::Array(blocks) = content else {
        return Err(invalid("message content must be a string or an array of blocks"));
    };
    let mut texts: Vec<String> = Vec::new();
    let mut thinking = String::new();
    let mut calls: Vec<Value> = Vec::new();
    let mut results: Vec<Value> = Vec::new();
    for b in &blocks {
        let ty = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match ty {
            "text" => {
                texts.push(b.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string());
            }
            "thinking" | "redacted_thinking" => {
                if !thinking.is_empty() {
                    thinking.push('\n');
                }
                thinking.push_str(
                    b.get("thinking")
                        .or_else(|| b.get("data"))
                        .and_then(|v| v.as_str())
                        .unwrap_or(""),
                );
            }
            "tool_use" => {
                let id = b.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("");
                if id.is_empty() || name.is_empty() {
                    return Err(invalid("tool_use blocks must carry id and name"));
                }
                let input = b.get("input").cloned().unwrap_or(json!({}));
                let args = serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                }));
            }
            "tool_result" => {
                let tool_use_id = b.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("");
                if tool_use_id.is_empty() {
                    return Err(invalid("tool_result blocks must carry tool_use_id"));
                }
                // content may be a string or an array of text blocks; both
                // flatten to the plain string the internal tool role carries.
                let text = match b.get("content") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(parts)) => parts
                        .iter()
                        .filter_map(|p| {
                            if p.get("type").and_then(|v| v.as_str()) == Some("text") {
                                p.get("text").and_then(|v| v.as_str()).map(str::to_string)
                            } else {
                                None
                            }
                        })
                        .collect::<Vec<_>>()
                        .join("\n"),
                    _ => String::new(),
                };
                results.push(json!({
                    "role": "tool",
                    "tool_call_id": tool_use_id,
                    "content": text,
                }));
            }
            other => {
                return Err(invalid(format!(
                    "content block type '{other}' is not supported (text, thinking, tool_use, tool_result are)"
                )));
            }
        }
    }
    if role == "user" {
        // Tool results become their own messages first — chronologically they
        // answer the assistant's calls; the text payload (rare in the same
        // turn) follows as the actual user utterance.
        out.extend(results);
        if !texts.is_empty() || blocks.is_empty() {
            out.push(json!({"role": "user", "content": text_parts(texts)}));
        }
    } else {
        if !results.is_empty() {
            return Err(invalid("tool_result blocks belong in user messages, not assistant"));
        }
        let mut m = Map::new();
        m.insert("role".into(), Value::String("assistant".into()));
        if !texts.is_empty() {
            m.insert("content".into(), text_parts(texts));
        } else {
            m.insert("content".into(), Value::String(String::new()));
        }
        if !thinking.is_empty() {
            m.insert("reasoning_content".into(), Value::String(thinking));
        }
        if !calls.is_empty() {
            m.insert("tool_calls".into(), Value::Array(calls));
        }
        out.push(Value::Object(m));
    }
    Ok(())
}

/// Translate an Anthropic Messages request body into the internal
/// OpenAI-shaped body. Unknown optional fields pass through harmlessly;
/// structurally unsupported content rejects honestly instead of degrading
/// into a silently different prompt.
pub fn translate_request(body: &Value) -> Result<Value, AnthropicInvalid> {
    let mut out = Map::new();

    // max_tokens is REQUIRED in the Anthropic contract — absence is a client
    // bug, and defaulting it silently would produce unbounded generations.
    match body.get("max_tokens").and_then(|v| v.as_u64()) {
        Some(n) if n > 0 => {
            out.insert("max_tokens".into(), json!(n));
        }
        _ => return Err(invalid("max_tokens is required and must be positive")),
    }

    for key in ["model", "stream", "temperature", "top_p", "top_k"] {
        if let Some(v) = body.get(key) {
            out.insert(key.into(), v.clone());
        }
    }
    if let Some(ss) = body.get("stop_sequences") {
        out.insert("stop".into(), ss.clone());
    }

    // system → leading system message
    let mut messages: Vec<Value> = Vec::new();
    if let Some(sys) = translate_system(body)? {
        if !sys.is_empty() {
            messages.push(json!({"role": "system", "content": sys}));
        }
    }

    let Some(msgs_val) = body.get("messages") else {
        return Err(invalid("messages is required"));
    };
    let Value::Array(msgs) = msgs_val else {
        return Err(invalid("messages must be an array"));
    };
    if msgs.is_empty() {
        return Err(invalid("messages must not be empty"));
    }
    for m in msgs {
        translate_message(m, &mut messages)?;
    }

    // tools: input_schema → OpenAI function.parameters wrapper
    if let Some(tools) = body.get("tools") {
        let Value::Array(tools) = tools else {
            return Err(invalid("tools must be an array"));
        };
        let mut out_tools = Vec::new();
        for t in tools {
            let name = t.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if name.is_empty() {
                return Err(invalid("every tool must carry a name"));
            }
            let mut func = Map::new();
            func.insert("name".into(), json!(name));
            if let Some(d) = t.get("description") {
                func.insert("description".into(), d.clone());
            }
            let schema = t.get("input_schema").cloned().unwrap_or(json!({"type": "object", "properties": {}}));
            func.insert("parameters".into(), schema);
            out_tools.push(json!({"type": "function", "function": func}));
        }
        if !out_tools.is_empty() {
            out.insert("tools".into(), Value::Array(out_tools));
        }
    }

    // tool_choice: anthropic object types → the internal strings/objects.
    if let Some(tc) = body.get("tool_choice") {
        let ty = tc.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let mapped = match ty {
            "auto" => json!("auto"),
            "none" => json!("none"),
            "any" => json!("required"),
            "tool" => {
                let name = tc.get("name").and_then(|v| v.as_str()).unwrap_or("");
                if name.is_empty() {
                    return Err(invalid("tool_choice type 'tool' must name the tool"));
                }
                json!({"type": "function", "function": {"name": name}})
            }
            "" => return Err(invalid("tool_choice must carry a type")),
            other => return Err(invalid(format!("tool_choice type '{other}' unknown"))),
        };
        out.insert("tool_choice".into(), mapped);
    }

    // thinking: budget is advisory even at Anthropic — v1 maps the binary
    // switch and documents the numeric budget as accepted-but-unmapped.
    if let Some(th) = body.get("thinking") {
        let ty = th.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match ty {
            "enabled" => {
                out.insert("chat_template_kwargs".into(), json!({"enable_thinking": true}));
            }
            "disabled" => {
                out.insert("chat_template_kwargs".into(), json!({"enable_thinking": false}));
            }
            other => return Err(invalid(format!("thinking type '{other}' unknown"))),
        }
    }

    out.insert("messages".into(), Value::Array(messages));
    Ok(Value::Object(out))
}

/// What the driver-normalized response carries after the qwen4 parser fold —
/// the exact same shape the OpenAI non-stream path produces, re-expressed
/// here so the Anthropic serializer has a typed input.
pub struct NormalizedResponse {
    pub content: String,
    pub reasoning: Option<String>,
    /// (name, arguments-json) pairs in emission order. Wire ids are
    /// minted per response by the serializer — the internal parsed-call type
    /// deliberately carries no id, so there is nothing to reuse.
    pub calls: Vec<(String, String)>,
    pub finish: String,
    pub input_tokens: usize,
    pub output_tokens: usize,
    /// Prefix-cache reuse — real data from the engine usage event, exposed
    /// on wire formats that carry it (Responses input_tokens_details).
    pub cached_tokens: usize,
}

/// Map internal finish vocabulary into Anthropic stop_reason. tool_calls
/// dominates: a response that ended after calls is `tool_use` even though
/// the emission also technically stopped.
pub fn stop_reason(finish: &str, has_calls: bool) -> &'static str {
    if has_calls || finish == "tool_calls" {
        "tool_use"
    } else if finish == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

/// Anthropic thinking blocks demand a `signature` string in the SDK types.
/// The signature is opaque server state at real Anthropic (tamper evidence
/// for echoed reasoning); local reasoning has nothing to prove, but the
/// field must exist and validate. The streaming block-start frame cannot
/// carry the real signature yet (the thinking text does not exist at that
/// point), so it uses this empty placeholder — the SDK types accept it, and
/// the true content-derived signature arrives in the closing signature_delta.
pub const THINKING_SIGNATURE: &str = "";

/// Deterministic non-empty opaque signature for locally generated thinking,
/// exactly the spec-documented scheme: standard base64 of SHA-256 over
/// `b"onyxine-local-thinking-v1 " + thinking_utf8` — 32 bytes encode to 44
/// chars with padding. The client is told not to interpret it; it echoes the
/// string back verbatim on multi-turn, and ingestion never validates it.
pub fn thinking_signature(thinking: &str) -> String {
    use base64::Engine;
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(b"onyxine-local-thinking-v1 ");
    h.update(thinking.as_bytes());
    base64::engine::general_purpose::STANDARD.encode(h.finalize())
}

/// Shape the non-stream `/v1/messages` response. Content block order mirrors
/// emission order: thinking first when present, then text, then tool uses.
pub fn shape_message_response(resp: &NormalizedResponse, model: &str) -> Value {
    let mut content: Vec<Value> = Vec::new();
    if let Some(r) = &resp.reasoning {
        if !r.is_empty() {
            content.push(json!({
                "type": "thinking",
                "thinking": r,
                "signature": thinking_signature(r),
            }));
        }
    }
    if !resp.content.is_empty() {
        content.push(json!({"type": "text", "text": resp.content}));
    }
    for (name, args) in &resp.calls {
        let input: Value = serde_json::from_str(args).unwrap_or(json!({}));
        content.push(json!({
            "type": "tool_use",
            "id": api_anthropic_ids::toolu_id(),
            "name": name,
            "input": input,
        }));
    }
    json!({
        "id": api_anthropic_ids::message_id(),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason(&resp.finish, !resp.calls.is_empty()),
        "stop_sequence": null,
        "usage": {
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
        }
    })
}

/// Separated for testability of the id format in isolation.
pub mod api_anthropic_ids {
    /// `msg_` + 24 hex chars — mirrors the Anthropic id shape so client-side
    /// logging parsers that pattern-match the prefix behave normally.
    pub fn message_id() -> String {
        format!("msg_{}", super::hex24())
    }
    pub fn toolu_id() -> String {
        format!("toolu_{}", super::hex24())
    }
}

fn hex24() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    // The counter dominates the time bits in the mixing: two ids minted in
    // the same clock tick still differ, which coarse Windows timer granularity
    // alone cannot guarantee.
    let mut x = (nanos as u64).wrapping_add(SEQ.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9e3779b97f4a7c15)) ^ 0x2545f4914f6cdd1d;
    // xorshift64 — ids need uniqueness, not cryptography; the serve layer
    // already relies on the same non-secret uniqueness class for call ids.
    let mut out = String::with_capacity(24);
    for _ in 0..3 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push_str(&format!("{x:08x}"));
    }
    out.truncate(24);
    out
}

// ---- SSE streaming (slice C) ----------------------------------------------
//
// A pure state machine turning the normalized generation events into the
// Anthropic Messages SSE frame sequence. The ordering contract is strict —
// message_start first, blocks indexed in emission order, signature_delta
// immediately before a thinking block's stop, message_delta carrying
// stop_reason + output_tokens after the last block, message_stop last — so
// the logic lives here, unit-testable without any HTTP machinery.

/// Wire-format-neutral input events, mirroring the serve layer's normalized
/// vocabulary. Keeping this enum lib-side means the serve glue is a trivial
/// one-way mapping and the shaper never sees transport types.
pub enum AnthropicIn {
    Reasoning(String),
    Text(String),
    /// A validated tool invocation begins; arguments follow as complete-json
    /// fragments (the buffered parser emits exactly one).
    ToolStart { name: String },
    ToolArgs(String),
    Finish(String),
    Usage { output_tokens: usize },
    Error(String),
    End,
}

/// One SSE frame: the `event:` name and the JSON payload object.
pub type SseFrame = (&'static str, Value);

pub struct AnthropicSseShaper {
    message_id: String,
    model: String,
    input_tokens: usize,
    started: bool,
    open_block: Option<OpenBlock>,
    next_index: usize,
    pending_args: String,
    pending_thinking: String,
    pending_stop: Option<String>,
    saw_calls: bool,
    errored: bool,
    terminated: bool,
}

#[derive(PartialEq)]
enum OpenBlock {
    Thinking,
    Text,
    ToolUse,
}

impl AnthropicSseShaper {
    pub fn new(model: &str, input_tokens: usize) -> Self {
        Self {
            message_id: api_anthropic_ids::message_id(),
            model: model.to_string(),
            input_tokens,
            started: false,
            open_block: None,
            next_index: 0,
            pending_args: String::new(),
            pending_thinking: String::new(),
            pending_stop: None,
            saw_calls: false,
            errored: false,
            terminated: false,
        }
    }

    fn message_start(&self) -> SseFrame {
        (
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {"input_tokens": self.input_tokens, "output_tokens": 1},
                }
            }),
        )
    }

    /// Close whatever block is open, emitting its stop frame — and the
    /// signature delta first when the closing block is thinking, which the
    /// SDK's aggregator requires in exactly that order.
    fn close_block(&mut self, out: &mut Vec<SseFrame>) {
        let Some(block) = self.open_block.take() else { return };
        let index = self.next_index - 1;
        // Buffered tool arguments flush as exactly one input_json_delta
        // carrying the complete validated object — the spec's safe v1: the
        // underlying parser may fragment arbitrarily (multi-byte boundaries,
        // trailing braces), and no client should have to reassemble that.
        if block == OpenBlock::ToolUse && !self.pending_args.is_empty() {
            let args = std::mem::take(&mut self.pending_args);
            out.push((
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "input_json_delta", "partial_json": args},
                }),
            ));
        }
        if block == OpenBlock::Thinking {
            let thinking = std::mem::take(&mut self.pending_thinking);
            out.push((
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "signature_delta", "signature": thinking_signature(&thinking)},
                }),
            ));
        }
        out.push((
            "content_block_stop",
            json!({"type": "content_block_stop", "index": index}),
        ));
    }

    fn open(&mut self, block: OpenBlock, content_block: Value, out: &mut Vec<SseFrame>) {
        self.close_block(out);
        let index = self.next_index;
        self.next_index += 1;
        self.open_block = Some(block);
        out.push((
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": index,
                "content_block": content_block,
            }),
        ));
    }

    fn delta(&self, delta: Value, out: &mut Vec<SseFrame>) {
        let index = self.next_index - 1;
        out.push((
            "content_block_delta",
            json!({"type": "content_block_delta", "index": index, "delta": delta}),
        ));
    }

    /// Feed one normalized event, receive the frames to write. Ordering
    /// invariants:
    /// - the first feed of any kind yields message_start before everything
    /// - Finish is buffered until Usage arrives, because message_delta must
    ///   carry stop_reason and output_tokens TOGETHER
    /// - Error yields the error event and nothing ever follows it — a
    ///   crashed stream must not end in a fake message_stop
    pub fn feed(&mut self, ev: AnthropicIn) -> Vec<SseFrame> {
        let mut out = Vec::new();
        if self.terminated {
            return out;
        }
        if !self.started {
            self.started = true;
            out.push(self.message_start());
        }
        match ev {
            AnthropicIn::Reasoning(t) => {
                if self.open_block != Some(OpenBlock::Thinking) {
                    self.open(
                        OpenBlock::Thinking,
                        json!({"type": "thinking", "thinking": "", "signature": THINKING_SIGNATURE}),
                        &mut out,
                    );
                }
                if !t.is_empty() {
                    self.pending_thinking.push_str(&t);
                    self.delta(json!({"type": "thinking_delta", "thinking": t}), &mut out);
                }
            }
            AnthropicIn::Text(t) => {
                if self.open_block != Some(OpenBlock::Text) {
                    self.open(OpenBlock::Text, json!({"type": "text", "text": ""}), &mut out);
                }
                if !t.is_empty() {
                    self.delta(json!({"type": "text_delta", "text": t}), &mut out);
                }
            }
            AnthropicIn::ToolStart { name } => {
                self.saw_calls = true;
                self.open(
                    OpenBlock::ToolUse,
                    json!({
                        "type": "tool_use",
                        "id": api_anthropic_ids::toolu_id(),
                        "name": name,
                        "input": {},
                    }),
                    &mut out,
                );
            }
            AnthropicIn::ToolArgs(args) => {
                if self.open_block == Some(OpenBlock::ToolUse) {
                    self.pending_args.push_str(&args);
                }
            }
            AnthropicIn::Finish(reason) => {
                self.pending_stop = Some(reason);
            }
            AnthropicIn::Usage { output_tokens } => {
                self.close_block(&mut out);
                let reason = self.pending_stop.take().unwrap_or_else(|| "stop".to_string());
                out.push((
                    "message_delta",
                    json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": stop_reason(&reason, self.saw_calls),
                            "stop_sequence": null,
                        },
                        "usage": {"output_tokens": output_tokens},
                    }),
                ));
            }
            AnthropicIn::Error(message) => {
                self.errored = true;
                self.terminated = true;
                out.push((
                    "error",
                    json!({
                        "type": "error",
                        "error": {"type": "api_error", "message": message},
                    }),
                ));
            }
            AnthropicIn::End => {
                if !self.errored {
                    // Defensive: a stream ending without Usage still closes
                    // its block and delta rather than leaving the aggregator
                    // hanging — production always sends Usage, so this path
                    // is unreachable unless the driver contract breaks.
                    if self.open_block.is_some() || self.pending_stop.is_some() {
                        self.close_block(&mut out);
                        let reason = self.pending_stop.take().unwrap_or_else(|| "stop".to_string());
                        out.push((
                            "message_delta",
                            json!({
                                "type": "message_delta",
                                "delta": {"stop_reason": stop_reason(&reason, self.saw_calls), "stop_sequence": null},
                                "usage": {"output_tokens": 0},
                            }),
                        ));
                    }
                    out.push(("message_stop", json!({"type": "message_stop"})));
                }
                self.terminated = true;
            }
        }
        out
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn weather_request() -> Value {
        json!({
            "model": "claude-local",
            "max_tokens": 100,
            "system": "You are precise.",
            "messages": [
                {"role": "user", "content": "Weather in Paris?"}
            ],
            "tools": [{
                "name": "get_weather",
                "description": "weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            }],
            "tool_choice": {"type": "auto"}
        })
    }

    #[test]
    fn translates_system_tools_and_choice() {
        let out = translate_request(&weather_request()).expect("translates");
        let msgs = out["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "You are precise.");
        assert_eq!(msgs[1]["role"], "user");
        let tools = out["tools"].as_array().unwrap();
        assert_eq!(tools[0]["function"]["name"], "get_weather");
        assert!(tools[0]["function"]["parameters"]["properties"]["city"].is_object());
        assert_eq!(out["tool_choice"], json!("auto"));
        assert_eq!(out["max_tokens"], json!(100));
    }

    #[test]
    fn max_tokens_is_required() {
        let mut body = weather_request();
        body.as_object_mut().unwrap().remove("max_tokens");
        let err = translate_request(&body).unwrap_err();
        assert!(err.0.contains("max_tokens"), "{err}");
    }

    #[test]
    fn tool_result_explodes_into_tool_messages() {
        let body = json!({
            "model": "m", "max_tokens": 10,
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "checking"},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}
                ]}
            ]
        });
        let out = translate_request(&body).expect("translates");
        let msgs = out["messages"].as_array().unwrap();
        let assistant = &msgs[1];
        assert_eq!(assistant["role"], "assistant");
        assert_eq!(assistant["content"], "checking");
        let calls = assistant["tool_calls"].as_array().unwrap();
        assert_eq!(calls[0]["id"], "toolu_1");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        // arguments is the serialized JSON string the internal shape carries
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["city"], "Paris");
        let tool_msg = &msgs[2];
        assert_eq!(tool_msg["role"], "tool");
        assert_eq!(tool_msg["tool_call_id"], "toolu_1");
        assert_eq!(tool_msg["content"], "sunny");
    }

    #[test]
    fn thinking_blocks_and_choice_modes_map() {
        let body = json!({
            "model": "m", "max_tokens": 10,
            "thinking": {"type": "enabled", "budget_tokens": 2000},
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "deep", "signature": "sig"},
                    {"type": "text", "text": "answer"}
                ]},
                {"role": "user", "content": "next"}
            ],
            "tool_choice": {"type": "any"}
        });
        let out = translate_request(&body).expect("translates");
        assert_eq!(out["tool_choice"], json!("required"));
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], json!(true));
        let assistant = &out["messages"][1];
        assert_eq!(assistant["reasoning_content"], "deep");
        assert_eq!(assistant["content"], "answer");
    }

    #[test]
    fn named_tool_choice_maps_to_object_form() {
        let body = json!({
            "model": "m", "max_tokens": 10,
            "messages": [{"role": "user", "content": "x"}],
            "tool_choice": {"type": "tool", "name": "get_weather"}
        });
        let out = translate_request(&body).expect("translates");
        assert_eq!(
            out["tool_choice"],
            json!({"type": "function", "function": {"name": "get_weather"}})
        );
    }

    #[test]
    fn response_shape_includes_signature_and_order() {
        let resp = NormalizedResponse {
            content: "answer".into(),
            reasoning: Some("deep thought".into()),
            calls: vec![("get_weather".into(), "{\"city\":\"Paris\"}".into())],
            finish: "tool_calls".into(),
            input_tokens: 10,
            output_tokens: 20,
            cached_tokens: 0,
        };
        let out = shape_message_response(&resp, "qwen4");
        assert!(out["id"].as_str().unwrap().starts_with("msg_"));
        let content = out["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "thinking");
        let sig = content[0]["signature"].as_str().expect("signature field mandatory for SDK validation");
        assert!(!sig.is_empty(), "spec requires a deterministic NON-EMPTY opaque signature");
        assert_eq!(sig, thinking_signature("deep thought"), "signature derives from the thinking content");
        assert_eq!(sig.len(), 44, "base64 of a 32-byte sha256 digest");
        assert_ne!(sig, thinking_signature("other thought"), "content-dependent, not a constant");
        assert_eq!(content[1]["type"], "text");
        assert_eq!(content[2]["type"], "tool_use");
        assert!(content[2]["id"].as_str().unwrap().starts_with("toolu_"));
        assert_eq!(content[2]["input"]["city"], "Paris");
        assert_eq!(out["stop_reason"], "tool_use");
        assert_eq!(out["usage"]["input_tokens"], 10);
    }

    #[test]
    fn stop_reason_mapping() {
        assert_eq!(stop_reason("stop", false), "end_turn");
        assert_eq!(stop_reason("length", false), "max_tokens");
        assert_eq!(stop_reason("stop", true), "tool_use");
        assert_eq!(stop_reason("tool_calls", true), "tool_use");
    }

    #[test]
    fn malformed_roles_reject_honestly() {
        let body = json!({
            "model": "m", "max_tokens": 10,
            "messages": [{"role": "system", "content": "x"}]
        });
        assert!(translate_request(&body).is_err());
    }

    fn drain(shaper: &mut AnthropicSseShaper, evs: Vec<AnthropicIn>) -> Vec<(String, Value)> {
        let mut all = Vec::new();
        for ev in evs {
            for (name, json) in shaper.feed(ev) {
                all.push((name.to_string(), json));
            }
        }
        all
    }

    #[test]
    fn sse_simple_text_exact_sequence() {
        let mut sh = AnthropicSseShaper::new("qwen4", 42);
        let frames = drain(&mut sh, vec![
            AnthropicIn::Text("hello ".into()),
            AnthropicIn::Text("there".into()),
            AnthropicIn::Finish("stop".into()),
            AnthropicIn::Usage { output_tokens: 7 },
            AnthropicIn::End,
        ]);
        let names: Vec<&str> = frames.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(frames[0].1["message"]["usage"]["input_tokens"], 42);
        assert_eq!(frames[1].1["content_block"]["type"], "text");
        assert_eq!(frames[1].1["index"], 0);
        assert_eq!(frames[2].1["delta"]["text"], "hello ");
        assert_eq!(frames[3].1["delta"]["text"], "there");
        assert_eq!(frames[5].1["delta"]["stop_reason"], "end_turn");
        assert_eq!(frames[5].1["usage"]["output_tokens"], 7);
    }

    #[test]
    fn sse_thinking_signature_precedes_block_stop() {
        let mut sh = AnthropicSseShaper::new("m", 1);
        let frames = drain(&mut sh, vec![
            AnthropicIn::Reasoning("deep".into()),
            AnthropicIn::Text("answer".into()),
            AnthropicIn::Finish("stop".into()),
            AnthropicIn::Usage { output_tokens: 3 },
            AnthropicIn::End,
        ]);
        let names: Vec<&str> = frames.iter().map(|(n, _)| n.as_str()).collect();
        // thinking block: start, delta, then signature delta + stop on transition
        // text block: start, delta, stop; then message_delta + stop
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",   // thinking idx 0
                "content_block_delta",   // thinking_delta
                "content_block_delta",   // signature_delta
                "content_block_stop",    // idx 0
                "content_block_start",   // text idx 1
                "content_block_delta",   // text_delta
                "content_block_stop",    // idx 1
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(frames[1].1["content_block"]["type"], "thinking");
        assert_eq!(frames[3].1["delta"]["type"], "signature_delta", "signature delta must immediately precede the thinking block stop");
        let sig = frames[3].1["delta"]["signature"].as_str().unwrap();
        assert_eq!(sig, thinking_signature("deep"), "streamed signature covers the accumulated thinking text");
        assert_eq!(frames[3].1["index"], 0);
        assert_eq!(frames[4].1["index"], 0);
        assert_eq!(frames[5].1["content_block"]["type"], "text");
        assert_eq!(frames[5].1["index"], 1);
    }

    #[test]
    fn sse_tool_use_block_shape_and_stop_reason() {
        let mut sh = AnthropicSseShaper::new("m", 1);
        let frames = drain(&mut sh, vec![
            AnthropicIn::ToolStart { name: "get_weather".into() },
            AnthropicIn::ToolArgs("{\"city\":\"paris\"}".into()),
            AnthropicIn::Finish("stop".into()),
            AnthropicIn::Usage { output_tokens: 20 },
            AnthropicIn::End,
        ]);
        let names: Vec<&str> = frames.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec!["message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"]
        );
        let start_block = &frames[1].1["content_block"];
        assert_eq!(start_block["type"], "tool_use");
        assert!(start_block["id"].as_str().unwrap().starts_with("toolu_"));
        assert_eq!(start_block["name"], "get_weather");
        assert_eq!(start_block["input"], json!({}));
        assert_eq!(frames[2].1["delta"]["type"], "input_json_delta");
        assert_eq!(frames[2].1["delta"]["partial_json"], "{\"city\":\"paris\"}");
        assert_eq!(frames[4].1["delta"]["stop_reason"], "tool_use", "a stream with calls must end tool_use even when the driver says stop");
    }

    #[test]
    fn sse_error_frames_end_stream_without_fake_stop() {
        let mut sh = AnthropicSseShaper::new("m", 1);
        let frames = drain(&mut sh, vec![
            AnthropicIn::Text("partial".into()),
            AnthropicIn::Error("driver died".into()),
            AnthropicIn::End,
        ]);
        let names: Vec<&str> = frames.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"error"), "{names:?}");
        assert!(!names.contains(&"message_stop"), "a crashed stream must never end in a fake message_stop: {names:?}");
        assert_eq!(frames.iter().find(|(n, _)| n == "error").unwrap().1["error"]["type"], "api_error");
    }

    #[test]
    fn sse_mixed_block_indices_increment() {
        let mut sh = AnthropicSseShaper::new("m", 1);
        let frames = drain(&mut sh, vec![
            AnthropicIn::Reasoning("think".into()),
            AnthropicIn::Text("text".into()),
            AnthropicIn::ToolStart { name: "f".into() },
            AnthropicIn::ToolArgs("{}".into()),
            AnthropicIn::Finish("tool_calls".into()),
            AnthropicIn::Usage { output_tokens: 9 },
            AnthropicIn::End,
        ]);
        let starts: Vec<u64> = frames
            .iter()
            .filter(|(n, _)| n == "content_block_start")
            .map(|(_, j)| j["index"].as_u64().unwrap())
            .collect();
        assert_eq!(starts, vec![0, 1, 2], "thinking/text/tool_use indices strictly increment");
        assert_eq!(frames.iter().find(|(n, _)| n == "message_delta").unwrap().1["delta"]["stop_reason"], "tool_use");
    }

    #[test]
    fn thinking_signature_is_valid_base64_and_deterministic() {
        use base64::Engine;
        let a = thinking_signature("hello");
        let b = thinking_signature("hello");
        assert_eq!(a, b, "deterministic per content");
        let raw = base64::engine::general_purpose::STANDARD.decode(&a).expect("valid standard base64");
        assert_eq!(raw.len(), 32, "sha256 digest width");
    }

    #[test]
    fn cache_control_blocks_are_accepted_and_ignored() {
        // Claude Code annotates system and content blocks with cache_control
        // ephemeral hints; they are prompt-shaping metadata, not content, and
        // must neither reject the request nor leak into the render.
        let body = json!({
            "model": "m", "max_tokens": 10,
            "system": [
                {"type": "text", "text": "first", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "second"}
            ],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}
                ]}
            ]
        });
        let out = translate_request(&body).expect("cache_control must not reject");
        let sys = out["messages"][0]["content"].as_str().unwrap();
        assert!(sys.contains("first"), "system text survives");
        assert!(!serde_json::to_string(&out).unwrap().contains("cache_control"),
            "cache_control never enters the internal request");
    }
}
