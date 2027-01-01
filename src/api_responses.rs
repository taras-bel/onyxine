//! OpenAI Responses API (`POST /v1/responses`) — request translation and
//! response shaping. The wire contract is verified against the installed
//! `openai` Python package types, never from memory: every required field
//! here is required in `openai.types.responses` 1.109.x.
//!
//! Design mirrors the Anthropic surface: translate the Responses request
//! into the internal chat-completions-shaped JSON once, reuse the entire
//! render/grammar/params/session pipeline downstream, and shape the
//! normalized generation events back into Responses wire types. Only the
//! serialization is protocol-specific.

use serde_json::{json, Value};

/// Errors are user-input problems: they become 400 invalid_request_error.
#[derive(Debug)]
pub struct ResponsesError(pub String);

impl std::fmt::Display for ResponsesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T, ResponsesError> {
    Err(ResponsesError(msg.into()))
}

/// Content of a message item: a plain string, or typed parts. input_text and
/// output_text both flatten to text; refusals are content the model said,
/// so they join the text. Anything else is an honest rejection.
fn flatten_message_content(content: &Value) -> Result<String, ResponsesError> {
    match content {
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                let ty = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match ty {
                    "input_text" | "output_text" | "text" => {
                        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                            text.push_str(t);
                        }
                    }
                    "refusal" => {
                        if let Some(t) = part.get("refusal").and_then(|v| v.as_str()) {
                            text.push_str(t);
                        }
                    }
                    "input_image" | "input_file" | "input_audio" => {
                        return err(format!(
                            "content part type '{ty}' is not supported on /v1/responses yet — the content was NOT processed"
                        ));
                    }
                    other => return err(format!("unsupported content part type '{other}'")),
                }
            }
            Ok(text)
        }
        Value::Null => Ok(String::new()),
        _ => err("message content must be a string or an array of typed parts"),
    }
}

/// Translate one input item of the array form. Items carry explicit `type`
/// discriminators in the Responses API, except bare messages which may
/// omit it (the SDK's "easy input" shape).
fn translate_input_item(item: &Value, out_messages: &mut Vec<Value>) -> Result<(), ResponsesError> {
    let obj = item
        .as_object()
        .ok_or_else(|| ResponsesError("input items must be objects".into()))?;
    let ty = obj.get("type").and_then(|v| v.as_str());
    match ty {
        // Bare or explicit message: role + content (string or typed parts).
        None | Some("message") => {
            let role = obj.get("role").and_then(|v| v.as_str());
            if ty.is_none() && role.is_none() {
                return err("input item without a type discriminator must carry a role (bare message form)");
            }
            let role = role.ok_or_else(|| ResponsesError("message item missing role".into()))?;
            let content = obj.get("content").cloned().unwrap_or(Value::Null);
            let text = flatten_message_content(&content)?;
            out_messages.push(json!({"role": role, "content": text}));
            Ok(())
        }
        Some("function_call") => {
            // Prior assistant tool invocation: arguments are a JSON STRING on
            // the wire (unlike Anthropic's object form) and pass through
            // verbatim; the roundtrip encoder re-parses them for the model.
            let name = obj
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| ResponsesError("function_call item missing name".into()))?;
            let call_id = obj
                .get("call_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| ResponsesError("function_call item missing call_id".into()))?;
            let arguments = obj
                .get("arguments")
                .and_then(|v| v.as_str())
                .ok_or_else(|| ResponsesError("function_call item missing arguments string".into()))?;
            out_messages.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }],
            }));
            Ok(())
        }
        Some("function_call_output") => {
            let call_id = obj
                .get("call_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| ResponsesError("function_call_output item missing call_id".into()))?;
            let output = obj
                .get("output")
                .map(|v| if v.is_string() { v.as_str().unwrap().to_string() } else { v.to_string() })
                .ok_or_else(|| ResponsesError("function_call_output item missing output".into()))?;
            out_messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": output,
            }));
            Ok(())
        }
        Some("item_reference") => {
            err("item_reference requires server-side state, which the local engine does not keep: send the full input history")
        }
        Some(other) => {
            // Never silently drop content the user can see — images and files
            // name the honest gap explicitly.
            match other {
                "input_image" | "input_file" | "input_audio" => err(format!(
                    "input item type '{other}' is not supported on /v1/responses yet — the content was NOT processed"
                )),
                _ => err(format!("unsupported input item type '{other}'")),
            }
        }
    }
}

/// Translate a Responses API request body into the internal
/// chat-completions-shaped request JSON. Same trick as the Anthropic surface:
/// everything downstream (render, grammar, params, sessions) stays untouched.
pub fn translate_request(body: &Value) -> Result<Value, ResponsesError> {
    let obj = body
        .as_object()
        .ok_or_else(|| ResponsesError("request body must be a JSON object".into()))?;

    // Stateful fields the stateless local engine cannot honour — reject with
    // a message that tells the client exactly what to do instead.
    if obj.get("previous_response_id").map(|v| !v.is_null()).unwrap_or(false) {
        return err("previous_response_id unsupported: send full input history — the local engine keeps no server-side conversation state");
    }
    if obj.get("conversation").map(|v| !v.is_null()).unwrap_or(false) {
        return err("conversation unsupported: send full input history — the local engine keeps no server-side conversation state");
    }
    if obj.get("background").and_then(|v| v.as_bool()).unwrap_or(false) {
        return err("background mode unsupported: the engine has no server-side response storage — run the request in the foreground");
    }
    // `store` is accepted either way and ignored: nothing is persisted
    // regardless, which is exactly what store=false asks for. `include` is
    // accepted and ignored: the extras it names (encrypted reasoning blobs,
    // hosted-tool outputs) are artifacts this engine never produces, so the
    // output honestly omits them — the same answer a conforming server gives
    // when the extras do not exist.

    let mut messages: Vec<Value> = Vec::new();

    // instructions prepend as the system segment, exactly like a system message.
    if let Some(instr) = obj.get("instructions") {
        if let Some(s) = instr.as_str() {
            if !s.is_empty() {
                messages.push(json!({"role": "system", "content": s}));
            }
        } else if !instr.is_null() {
            return err("instructions must be a string");
        }
    }

    match obj.get("input") {
        Some(Value::String(s)) => {
            messages.push(json!({"role": "user", "content": s}));
        }
        Some(Value::Array(items)) => {
            for item in items {
                translate_input_item(item, &mut messages)?;
            }
        }
        Some(_) => return err("input must be a string or an array of items"),
        None => return err("input is required"),
    }
    if messages.is_empty() {
        return err("input produced no messages");
    }

    let mut out = json!({"messages": Value::Array(messages)});

    // max_output_tokens wins over a stray max_tokens — documented precedence,
    // mirroring the spec's max_completion_tokens rule in chat completions.
    let max_tokens = obj.get("max_output_tokens").or_else(|| obj.get("max_tokens"));
    if let Some(mt) = max_tokens {
        out["max_tokens"] = mt.clone();
    }

    // Flat Responses tools -> nested chat-completions shape. Built-in hosted
    // tools (web_search, code_interpreter, ...) cannot execute locally and
    // pretending otherwise would be a lie, so they reject by name.
    if let Some(tools) = obj.get("tools") {
        let arr = tools
            .as_array()
            .ok_or_else(|| ResponsesError("tools must be an array".into()))?;
        let mut out_tools = Vec::new();
        for tool in arr {
            let ty = tool.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match ty {
                "function" => {
                    let name = tool
                        .get("name")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| ResponsesError("function tool missing name".into()))?;
                    let mut f = json!({"name": name});
                    if let Some(d) = tool.get("description") {
                        f["description"] = d.clone();
                    }
                    if let Some(p) = tool.get("parameters") {
                        f["parameters"] = p.clone();
                    }
                    out_tools.push(json!({"type": "function", "function": f}));
                }
                "" => return err("tool object missing type"),
                other => {
                    return err(format!(
                        "built-in tool type '{other}' is not supported by the local engine — only type \"function\" tools execute here"
                    ));
                }
            }
        }
        if !out_tools.is_empty() {
            out["tools"] = Value::Array(out_tools);
        }
    }

    // tool_choice: bare string modes pass through; the object form names a function.
    if let Some(tc) = obj.get("tool_choice") {
        match tc {
            Value::String(s) => {
                out["tool_choice"] = json!(s);
            }
            Value::Object(_) => {
                let ty = tc.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if ty == "function" {
                    let name = tc
                        .get("name")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| ResponsesError("tool_choice function object missing name".into()))?;
                    out["tool_choice"] = json!({"type": "function", "function": {"name": name}});
                } else if ty == "auto" || ty == "none" || ty == "required" {
                    out["tool_choice"] = json!(ty);
                } else {
                    return err(format!("unsupported tool_choice type '{ty}'"));
                }
            }
            _ => return err("tool_choice must be a string or an object"),
        }
    }

    // reasoning effort maps onto the same thinking controls as chat completions.
    if let Some(reasoning) = obj.get("reasoning") {
        if let Some(effort) = reasoning.get("effort").and_then(|v| v.as_str()) {
            match effort {
                "none" | "minimal" => {
                    out["chat_template_kwargs"] = json!({"enable_thinking": false});
                }
                "low" | "medium" | "high" | "xhigh" | "max" => {
                    out["chat_template_kwargs"] = json!({"enable_thinking": true, "reasoning_effort": effort});
                }
                other => return err(format!("unsupported reasoning effort '{other}'")),
            }
        }
    }

    // text.format: the engine has no response_format grammar wiring yet, so
    // structured-output requests reject honestly rather than promise JSON the
    // decode never constrains.
    if let Some(text) = obj.get("text") {
        if let Some(format) = text.get("format") {
            let ty = format.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match ty {
                "" | "text" => {}
                other => {
                    return err(format!(
                        "text.format type '{other}' is not supported by the local engine yet — no constrained decoding for output formats exists on this path"
                    ));
                }
            }
        }
    }

    // pass-through scalar knobs shared with chat completions.
    for key in ["model", "stream", "temperature", "top_p", "metadata"] {
        if let Some(v) = obj.get(key) {
            out[key] = v.clone();
        }
    }
    if let Some(s) = obj.get("truncation") {
        // Documented v1: only the default is meaningful locally — a client
        // asking for "auto" truncation gets honest behaviour because the
        // engine never truncates silently; context overflow is a hard 400.
        if s.as_str().map(|v| v != "disabled").unwrap_or(false) {
            return err("truncation other than \"disabled\" is not supported: the engine never truncates input silently — oversized requests fail with context_length_exceeded");
        }
    }

    Ok(out)
}

// ---- ids ------------------------------------------------------------------

/// Wire id formats mirror the official prefixes so client-side logging and
/// pattern matchers behave normally. Uniqueness comes from nanos + a
/// process-wide sequence mixed through a splitmix-style finalizer.
pub mod ids {
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn hex24() -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut x = (nanos as u64)
            .wrapping_add(SEQ.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9e3779b97f4a7c15))
            ^ 0x2545f4914f6cdd1d;
        let mut out = String::with_capacity(24);
        for _ in 0..3 {
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58476d1ce4e5b9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94d049bb133111eb);
            x ^= x >> 31;
            out.push_str(&format!("{x:08x}"));
        }
        out.truncate(24);
        out
    }

    pub fn response_id() -> String {
        format!("resp_{}", hex24())
    }
    pub fn message_id() -> String {
        format!("msg_{}", hex24())
    }
    pub fn function_call_id() -> String {
        format!("fc_{}", hex24())
    }
    pub fn reasoning_id() -> String {
        format!("rs_{}", hex24())
    }
    /// `call_` prefix matching what Codex and the OpenAI clients echo back in
    /// function_call_output — keeping the prefix consistent avoids tripping
    /// client-side validators that expect the shape.
    pub fn call_id() -> String {
        format!("call_{}", hex24())
    }
}

// ---- non-stream response shaping ------------------------------------------

/// Wire-ready decomposition of one finished generation — shared vocabulary
/// with the Anthropic surface by deliberate reuse.
pub use crate::api_anthropic::NormalizedResponse;

/// Shape the non-stream `/v1/responses` response object. Field presence is
/// driven by the SDK type requirements: `Response` requires created_at, id,
/// model, object, output, parallel_tool_calls, tool_choice and tools — the
/// rest is optional and emitted only when meaningful.
pub fn shape_response(resp: &NormalizedResponse, model: &str) -> Value {
    let mut output: Vec<Value> = Vec::new();

    // Reasoning first, mirroring emission order. The reasoning text rides in
    // the summary as one summary_text part — the SDK accepts an empty summary
    // too, but dropping the reasoning would silently lose user-visible content.
    if let Some(r) = &resp.reasoning {
        if !r.is_empty() {
            output.push(json!({
                "type": "reasoning",
                "id": ids::reasoning_id(),
                "summary": [{"type": "summary_text", "text": r}],
            }));
        }
    }

    if !resp.content.is_empty() {
        output.push(json!({
            "type": "message",
            "id": ids::message_id(),
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": resp.content, "annotations": []}],
        }));
    }

    for (name, args) in &resp.calls {
        output.push(json!({
            "type": "function_call",
            "id": ids::function_call_id(),
            "call_id": ids::call_id(),
            "name": name,
            "arguments": args,
            "status": "completed",
        }));
    }

    let length_stopped = resp.finish == "length";
    let reasoning_tokens = if resp.reasoning.as_deref().map(|r| !r.is_empty()).unwrap_or(false) {
        // Token-level reasoning accounting is not split in the engine's usage
        // events; the honest approximation is zero rather than a guess.
        0
    } else {
        0
    };

    let mut out = json!({
        "id": ids::response_id(),
        "object": "response",
        "created_at": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as f64)
            .unwrap_or(0.0),
        "status": if length_stopped { "incomplete" } else { "completed" },
        "error": null,
        "incomplete_details": if length_stopped {
            json!({"reason": "max_output_tokens"})
        } else {
            Value::Null
        },
        "model": model,
        "output": output,
        "parallel_tool_calls": true,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": resp.input_tokens,
            "input_tokens_details": {"cached_tokens": resp.cached_tokens},
            "output_tokens": resp.output_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "total_tokens": resp.input_tokens + resp.output_tokens,
        },
    });
    if !length_stopped {
        // Present-but-null is the documented shape for a completed response;
        // as_object_mut keeps the key rather than dropping it.
        out.as_object_mut().unwrap().insert("incomplete_details".into(), Value::Null);
    }
    out
}

// ---- SSE streaming shaper --------------------------------------------------

/// Protocol-neutral input events for the Responses SSE shaper — same
/// vocabulary the Anthropic shaper consumes, because both sit on the
/// identical normalized stream.
#[derive(Debug)]
pub enum ResponsesIn {
    Text(String),
    Reasoning(String),
    ToolStart { name: String },
    ToolArgs(String),
    Finish(String),
    Usage { output_tokens: usize },
    Error(String),
    End,
}

/// Which output item currently receives deltas.
#[derive(Debug, Clone, Copy, PartialEq)]
enum ItemKind {
    Reasoning,
    Message,
    FunctionCall,
}

/// State of the item currently open. Closing renders the final item JSON
/// once and moves it into `closed_items`, so interleaved sequences
/// (text → call → text) keep every piece in emission order.
enum OpenItem {
    Reasoning { id: String, text: String },
    Message { id: String, text: String },
    FunctionCall { item_id: String, call_id: String, name: String, args: String },
}

/// Stateful serializer: normalized generation events in, exact Responses API
/// SSE frames out. Every frame carries a monotonic `sequence_number` and the
/// precise `type` literal the openai SDK's pydantic models validate against —
/// the shapes here are checked offline against the installed package, never
/// written from memory.
pub struct ResponsesSseShaper {
    model: String,
    response_id: String,
    created_at: f64,
    seq: u64,
    prompt_tokens: usize,
    output_tokens: usize,
    cached_tokens: usize,

    started: bool,
    open: Option<OpenItem>,
    closed_items: Vec<Value>,
    output_index: usize,

    finish: String,
    errored: Option<String>,
    terminal_emitted: bool,
}

impl ResponsesSseShaper {
    pub fn new(model: &str, prompt_tokens: usize) -> Self {
        Self {
            model: model.to_string(),
            response_id: ids::response_id(),
            created_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as f64)
                .unwrap_or(0.0),
            seq: 0,
            prompt_tokens,
            output_tokens: 0,
            cached_tokens: 0,
            started: false,
            open: None,
            closed_items: Vec::new(),
            output_index: 0,
            finish: "stop".into(),
            errored: None,
            terminal_emitted: false,
        }
    }

    fn frame(&mut self, ty: &str, mut body: Value) -> (String, Value) {
        let seq = self.seq;
        self.seq += 1;
        body["type"] = json!(ty);
        body["sequence_number"] = json!(seq);
        (ty.to_string(), body)
    }

    /// The in-flight Response object snapshot. Output reflects CLOSED items
    /// in emission order; at terminal status the caller has already closed
    /// everything, so the array is complete.
    fn response_snapshot(&self, status: &str, include_usage: bool) -> Value {
        let incomplete = status == "incomplete";
        let mut resp = json!({
            "id": self.response_id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "error": self.errored.as_ref().map(|e| json!({"code": "generation_failed", "message": e})),
            "incomplete_details": if incomplete { json!({"reason": "max_output_tokens"}) } else { Value::Null },
            "model": self.model,
            "output": self.closed_items,
            "parallel_tool_calls": true,
            "tool_choice": "auto",
            "tools": [],
        });
        if include_usage {
            resp["usage"] = json!({
                "input_tokens": self.prompt_tokens,
                "input_tokens_details": {"cached_tokens": self.cached_tokens},
                "output_tokens": self.output_tokens,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": self.prompt_tokens + self.output_tokens,
            });
        }
        resp
    }

    fn start_frames(&mut self) -> Vec<(String, Value)> {
        vec![
            self.frame("response.created", json!({"response": self.response_snapshot("in_progress", false)})),
            self.frame("response.in_progress", json!({"response": self.response_snapshot("in_progress", false)})),
        ]
    }

    /// Close whichever item is open, emitting its done-frames in order and
    /// moving the rendered item into closed_items. Returns the frames.
    fn close_open_item(&mut self) -> Vec<(String, Value)> {
        let Some(open) = self.open.take() else { return Vec::new() };
        let idx = self.output_index;
        self.output_index += 1;
        match open {
            OpenItem::Reasoning { id, text } => {
                let item = json!({
                    "type": "reasoning",
                    "id": id,
                    "summary": [{"type": "summary_text", "text": text}],
                });
                let frames = vec![
                    self.frame("response.reasoning_summary_text.done", json!({
                        "item_id": id,
                        "output_index": idx,
                        "summary_index": 0,
                        "text": text,
                    })),
                    self.frame("response.reasoning_summary_part.done", json!({
                        "item_id": id,
                        "output_index": idx,
                        "summary_index": 0,
                        "part": {"type": "summary_text", "text": text},
                    })),
                    self.frame("response.output_item.done", json!({
                        "output_index": idx,
                        "item": item.clone(),
                    })),
                ];
                self.closed_items.push(item);
                frames
            }
            OpenItem::Message { id, text } => {
                let item = json!({
                    "type": "message",
                    "id": id,
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                });
                let frames = vec![
                    self.frame("response.output_text.done", json!({
                        "item_id": id,
                        "output_index": idx,
                        "content_index": 0,
                        "text": text,
                        "logprobs": [],
                    })),
                    self.frame("response.content_part.done", json!({
                        "item_id": id,
                        "output_index": idx,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": text, "annotations": []},
                    })),
                    self.frame("response.output_item.done", json!({
                        "output_index": idx,
                        "item": item.clone(),
                    })),
                ];
                self.closed_items.push(item);
                frames
            }
            OpenItem::FunctionCall { item_id, call_id, name, args } => {
                let item = json!({
                    "type": "function_call",
                    "id": item_id,
                    "call_id": call_id,
                    "name": name,
                    "arguments": args,
                    "status": "completed",
                });
                let frames = vec![
                    self.frame("response.function_call_arguments.done", json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "arguments": args,
                    })),
                    self.frame("response.output_item.done", json!({
                        "output_index": idx,
                        "item": item.clone(),
                    })),
                ];
                self.closed_items.push(item);
                frames
            }
        }
    }

    /// Feed one normalized event; receive the SSE frames it produces.
    /// Frame order inside one feed is significant — callers must preserve it.
    pub fn feed(&mut self, ev: ResponsesIn) -> Vec<(String, Value)> {
        let mut out: Vec<(String, Value)> = Vec::new();
        if self.terminal_emitted {
            return out;
        }
        if !self.started {
            self.started = true;
            out.extend(self.start_frames());
        }
        match ev {
            ResponsesIn::Reasoning(t) => {
                let is_open_reasoning = matches!(self.open, Some(OpenItem::Reasoning { .. }));
                if !is_open_reasoning {
                    out.extend(self.close_open_item());
                    let id = ids::reasoning_id();
                    self.open = Some(OpenItem::Reasoning { id: id.clone(), text: String::new() });
                    out.push(self.frame("response.output_item.added", json!({
                        "output_index": self.output_index,
                        "item": {"type": "reasoning", "id": id, "summary": []},
                    })));
                    out.push(self.frame("response.reasoning_summary_part.added", json!({
                        "item_id": id,
                        "output_index": self.output_index,
                        "summary_index": 0,
                        "part": {"type": "summary_text", "text": ""},
                    })));
                }
                let mut delta_id = None;
                if let Some(OpenItem::Reasoning { id, text }) = self.open.as_mut() {
                    text.push_str(&t);
                    delta_id = Some(id.clone());
                }
                if let Some(id) = delta_id {
                    out.push(self.frame("response.reasoning_summary_text.delta", json!({
                        "item_id": id,
                        "output_index": self.output_index,
                        "summary_index": 0,
                        "delta": t,
                    })));
                }
            }
            ResponsesIn::Text(t) => {
                let is_open_message = matches!(self.open, Some(OpenItem::Message { .. }));
                if !is_open_message {
                    out.extend(self.close_open_item());
                    let id = ids::message_id();
                    self.open = Some(OpenItem::Message { id: id.clone(), text: String::new() });
                    out.push(self.frame("response.output_item.added", json!({
                        "output_index": self.output_index,
                        "item": {"type": "message", "id": id, "role": "assistant", "status": "in_progress", "content": []},
                    })));
                    out.push(self.frame("response.content_part.added", json!({
                        "item_id": id,
                        "output_index": self.output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    })));
                }
                let mut delta_id = None;
                if let Some(OpenItem::Message { id, text }) = self.open.as_mut() {
                    text.push_str(&t);
                    delta_id = Some(id.clone());
                }
                if let Some(id) = delta_id {
                    out.push(self.frame("response.output_text.delta", json!({
                        "item_id": id,
                        "output_index": self.output_index,
                        "content_index": 0,
                        "delta": t,
                        "logprobs": [],
                    })));
                }
            }
            ResponsesIn::ToolStart { name } => {
                out.extend(self.close_open_item());
                let item_id = ids::function_call_id();
                let call_id = ids::call_id();
                self.open = Some(OpenItem::FunctionCall {
                    item_id: item_id.clone(),
                    call_id: call_id.clone(),
                    name: name.clone(),
                    args: String::new(),
                });
                out.push(self.frame("response.output_item.added", json!({
                    "output_index": self.output_index,
                    "item": {
                        "type": "function_call",
                        "id": item_id,
                        "call_id": call_id,
                        "name": name,
                        "arguments": "",
                        "status": "in_progress",
                    },
                })));
            }
            ResponsesIn::ToolArgs(args) => {
                let mut delta_id = None;
                if let Some(OpenItem::FunctionCall { item_id, args: acc, .. }) = self.open.as_mut() {
                    acc.push_str(&args);
                    delta_id = Some(item_id.clone());
                }
                if let Some(id) = delta_id {
                    out.push(self.frame("response.function_call_arguments.delta", json!({
                        "item_id": id,
                        "output_index": self.output_index,
                        "delta": args,
                    })));
                }
            }
            ResponsesIn::Finish(f) => {
                self.finish = f;
            }
            ResponsesIn::Usage { output_tokens } => {
                self.output_tokens = output_tokens;
            }
            ResponsesIn::Error(e) => {
                out.extend(self.close_open_item());
                self.errored = Some(e);
                let snap = self.response_snapshot("failed", true);
                out.push(self.frame("response.failed", json!({"response": snap})));
                self.terminal_emitted = true;
            }
            ResponsesIn::End => {
                out.extend(self.close_open_item());
                let status = if self.errored.is_some() {
                    "failed"
                } else if self.finish == "length" {
                    "incomplete"
                } else {
                    "completed"
                };
                let ty = match status {
                    "failed" => "response.failed",
                    "incomplete" => "response.incomplete",
                    _ => "response.completed",
                };
                let snap = self.response_snapshot(status, true);
                out.push(self.frame(ty, json!({"response": snap})));
                self.terminal_emitted = true;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normresp() -> NormalizedResponse {
        NormalizedResponse {
            content: "The weather is fine.".into(),
            reasoning: Some("thinking about weather".into()),
            calls: vec![("get_weather".into(), "{\"city\":\"Paris\"}".into())],
            finish: "tool_calls".into(),
            input_tokens: 42,
            output_tokens: 17,
            cached_tokens: 10,
        }
    }

    #[test]
    fn translates_string_input_and_instructions() {
        let body = json!({
            "model": "m",
            "instructions": "be terse",
            "input": "hello",
            "max_output_tokens": 64,
        });
        let out = translate_request(&body).expect("translates");
        let msgs = out["messages"].as_array().unwrap();
        assert_eq!(msgs[0], json!({"role": "system", "content": "be terse"}));
        assert_eq!(msgs[1], json!({"role": "user", "content": "hello"}));
        assert_eq!(out["max_tokens"], 64);
    }

    #[test]
    fn translates_typed_items_and_function_roundtrip() {
        let body = json!({
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
            ],
        });
        let out = translate_request(&body).expect("translates");
        let msgs = out["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[0]["content"], "weather?");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["tool_calls"][0]["id"], "call_1", "call_id roundtrips as the tool call id");
        assert_eq!(msgs[1]["tool_calls"][0]["function"]["arguments"], "{\"city\":\"Paris\"}");
        assert_eq!(msgs[2]["role"], "tool");
        assert_eq!(msgs[2]["tool_call_id"], "call_id".replace("call_id", "call_1"));
    }

    #[test]
    fn bare_message_items_without_type_accepted() {
        let body = json!({
            "input": [{"role": "user", "content": "hi"}],
        });
        let out = translate_request(&body).expect("bare easy-input messages are legitimate");
        assert_eq!(out["messages"][0]["content"], "hi");
    }

    #[test]
    fn flat_tools_become_nested_and_builtin_tools_reject() {
        let body = json!({
            "input": "x",
            "tools": [
                {"type": "function", "name": "calc", "description": "d", "parameters": {"type": "object"}},
            ],
        });
        let out = translate_request(&body).expect("function tools translate");
        assert_eq!(out["tools"][0]["function"]["name"], "calc");
        assert_eq!(out["tools"][0]["function"]["parameters"]["type"], "object");

        for builtin in ["web_search", "code_interpreter", "file_search", "image_generation"] {
            let body = json!({"input": "x", "tools": [{"type": builtin}]});
            let e = translate_request(&body).unwrap_err();
            assert!(e.0.contains(builtin), "names the rejected type: {}", e.0);
            assert!(e.0.contains("not supported"), "honest about the gap");
        }
    }

    #[test]
    fn tool_choice_object_and_string_forms() {
        let body = json!({"input": "x", "tool_choice": {"type": "function", "name": "calc"}});
        let out = translate_request(&body).expect("translates");
        assert_eq!(out["tool_choice"], json!({"type": "function", "function": {"name": "calc"}}));

        let body = json!({"input": "x", "tool_choice": "required"});
        let out = translate_request(&body).expect("translates");
        assert_eq!(out["tool_choice"], "required");
    }

    #[test]
    fn previous_response_id_rejects_with_guidance() {
        let body = json!({"input": "x", "previous_response_id": "resp_123"});
        let e = translate_request(&body).unwrap_err();
        assert!(e.0.contains("previous_response_id unsupported"));
        assert!(e.0.contains("full input history"), "tells the client what to do instead");
    }

    #[test]
    fn input_image_rejects_without_silent_drop() {
        let body = json!({
            "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "what is this?"},
                {"type": "input_image", "image_url": "data:image/png;base64,xx"},
            ]}],
        });
        let e = translate_request(&body).unwrap_err();
        assert!(e.0.contains("input_image"));
        assert!(e.0.contains("NOT processed"), "the user must know the image never reached the model");
    }

    #[test]
    fn text_format_json_rejects_honestly() {
        let body = json!({"input": "x", "text": {"format": {"type": "json_object"}}});
        let e = translate_request(&body).unwrap_err();
        assert!(e.0.contains("json_object"));
        let body = json!({"input": "x", "text": {"format": {"type": "text"}}});
        assert!(translate_request(&body).is_ok(), "plain text format passes");
    }

    #[test]
    fn reasoning_effort_maps_to_thinking_controls() {
        let body = json!({"input": "x", "reasoning": {"effort": "high"}});
        let out = translate_request(&body).expect("translates");
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(out["chat_template_kwargs"]["reasoning_effort"], "high");

        let body = json!({"input": "x", "reasoning": {"effort": "none"}});
        let out = translate_request(&body).expect("translates");
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn response_shape_matches_sdk_requirements() {
        let out = shape_response(&normresp(), "qwen4");
        // Response required: created_at, id, model, object, output,
        // parallel_tool_calls, tool_choice, tools
        for key in ["created_at", "id", "model", "object", "output", "parallel_tool_calls", "tool_choice", "tools"] {
            assert!(out.get(key).is_some(), "required Response field {key} present");
        }
        assert!(out["id"].as_str().unwrap().starts_with("resp_"));
        assert_eq!(out["object"], "response");
        let output = out["output"].as_array().unwrap();
        assert_eq!(output[0]["type"], "reasoning");
        assert!(output[0]["id"].as_str().unwrap().starts_with("rs_"));
        assert_eq!(output[0]["summary"][0]["type"], "summary_text");
        assert_eq!(output[1]["type"], "message");
        assert_eq!(output[1]["content"][0]["type"], "output_text");
        assert_eq!(output[1]["content"][0]["annotations"], json!([]));
        assert_eq!(output[2]["type"], "function_call");
        assert!(output[2]["call_id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(output[2]["arguments"], "{\"city\":\"Paris\"}", "arguments stay a JSON string");
        // usage details objects are required by the SDK types
        assert!(out["usage"]["input_tokens_details"]["cached_tokens"].is_number());
        assert!(out["usage"]["output_tokens_details"]["reasoning_tokens"].is_number());
        assert_eq!(out["usage"]["total_tokens"], 42 + 17);
        assert_eq!(out["status"], "completed");
    }

    #[test]
    fn length_finish_yields_incomplete_with_reason() {
        let mut r = normresp();
        r.finish = "length".into();
        let out = shape_response(&r, "qwen4");
        assert_eq!(out["status"], "incomplete");
        assert_eq!(out["incomplete_details"]["reason"], "max_output_tokens");
    }

    #[test]
    fn reasoning_free_response_omits_reasoning_item() {
        let mut r = normresp();
        r.reasoning = None;
        let out = shape_response(&r, "qwen4");
        let output = out["output"].as_array().unwrap();
        assert!(output.iter().all(|i| i["type"] != "reasoning"));
    }

    // ---- SSE shaper: exact frame order and indexing ------------------------

    fn collect(shaper: &mut ResponsesSseShaper, events: Vec<ResponsesIn>) -> Vec<(String, Value)> {
        let mut all = Vec::new();
        for ev in events {
            all.extend(shaper.feed(ev));
        }
        all
    }

    fn types(frames: &[(String, Value)]) -> Vec<&str> {
        frames.iter().map(|(_, v)| v["type"].as_str().unwrap()).collect()
    }

    #[test]
    fn sse_simple_text_exact_frame_order() {
        let mut s = ResponsesSseShaper::new("qwen4", 30);
        let frames = collect(&mut s, vec![
            ResponsesIn::Text("hel".into()),
            ResponsesIn::Text("lo".into()),
            ResponsesIn::Finish("stop".into()),
            ResponsesIn::Usage { output_tokens: 2 },
            ResponsesIn::End,
        ]);
        assert_eq!(types(&frames), vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]);
        // sequence_number strictly monotonic from 0
        for (i, (_, v)) in frames.iter().enumerate() {
            assert_eq!(v["sequence_number"].as_u64().unwrap(), i as u64, "frame {i}");
        }
        // deltas concatenate to the done text
        let deltas: String = frames.iter()
            .filter(|(_, v)| v["type"] == "response.output_text.delta")
            .map(|(_, v)| v["delta"].as_str().unwrap())
            .collect();
        assert_eq!(deltas, "hello");
        let done = frames.iter().find(|(_, v)| v["type"] == "response.output_text.done").unwrap();
        assert_eq!(done.1["text"], "hello");
        // terminal frame carries usage and the completed output item
        let completed = frames.iter().find(|(_, v)| v["type"] == "response.completed").unwrap();
        assert_eq!(completed.1["response"]["usage"]["output_tokens"], 2);
        assert_eq!(completed.1["response"]["usage"]["input_tokens"], 30);
        assert_eq!(completed.1["response"]["output"][0]["type"], "message");
        assert_eq!(completed.1["response"]["output"][0]["content"][0]["text"], "hello");
        assert_eq!(completed.1["response"]["status"], "completed");
    }

    #[test]
    fn sse_reasoning_then_text_lifecycle() {
        let mut s = ResponsesSseShaper::new("qwen4", 10);
        let frames = collect(&mut s, vec![
            ResponsesIn::Reasoning("think".into()),
            ResponsesIn::Text("answer".into()),
            ResponsesIn::Finish("stop".into()),
            ResponsesIn::Usage { output_tokens: 5 },
            ResponsesIn::End,
        ]);
        let t = types(&frames);
        // reasoning lifecycle completes before the message item opens
        let pos = |name: &str| t.iter().position(|x| x == &name).unwrap();
        assert!(pos("response.output_item.added") < pos("response.reasoning_summary_part.added"));
        assert!(pos("response.reasoning_summary_text.delta") < pos("response.reasoning_summary_text.done"));
        assert!(pos("response.reasoning_summary_text.done") < pos("response.reasoning_summary_part.done"));
        assert!(pos("response.reasoning_summary_part.done") < pos("response.output_item.done"));
        // first output_item.done is the reasoning close; message open follows
        let first_done = pos("response.output_item.done");
        let summary_delta = pos("response.reasoning_summary_text.delta");
        assert!(summary_delta < first_done);
        // reasoning output_index 0, message output_index 1
        let msg_added = frames.iter().filter(|(_, v)| v["type"] == "response.output_item.added").nth(1).unwrap();
        assert_eq!(msg_added.1["output_index"], 1);
        assert_eq!(msg_added.1["item"]["type"], "message");
        // final snapshot: reasoning item then message item
        let completed = frames.iter().find(|(_, v)| v["type"] == "response.completed").unwrap();
        let out = completed.1["response"]["output"].as_array().unwrap();
        assert_eq!(out[0]["type"], "reasoning");
        assert_eq!(out[0]["summary"][0]["text"], "think");
        assert_eq!(out[1]["type"], "message");
    }

    #[test]
    fn sse_two_function_calls_nested_cyrillic_args() {
        let mut s = ResponsesSseShaper::new("qwen4", 10);
        let args1 = "{\"city\":\"Париж\",\"nested\":{\"a\":[1,2]}}";
        let args2 = "{\"expr\":\"2+2\"}";
        let frames = collect(&mut s, vec![
            ResponsesIn::ToolStart { name: "get_weather".into() },
            ResponsesIn::ToolArgs(args1[..20].into()),
            ResponsesIn::ToolArgs(args1[20..].into()),
            ResponsesIn::ToolStart { name: "calc".into() },
            ResponsesIn::ToolArgs(args2.into()),
            ResponsesIn::Finish("tool_calls".into()),
            ResponsesIn::Usage { output_tokens: 9 },
            ResponsesIn::End,
        ]);
        let t = types(&frames);
        // first call fully closes before the second opens
        let done1 = t.iter().position(|x| x == &"response.function_call_arguments.done").unwrap();
        let added_positions: Vec<usize> = t.iter().enumerate()
            .filter_map(|(i, x)| if *x == "response.output_item.added" { Some(i) } else { None })
            .collect();
        assert_eq!(added_positions.len(), 2);
        assert!(done1 < added_positions[1], "call 1 closes before call 2 opens");
        // argument deltas concatenate exactly — cyrillic survives fragmentation
        let deltas: String = frames.iter()
            .filter(|(_, v)| v["type"] == "response.function_call_arguments.delta")
            .filter(|(_, v)| v["output_index"] == 0)
            .map(|(_, v)| v["delta"].as_str().unwrap())
            .collect();
        assert_eq!(deltas, args1);
        // each call has distinct item_id AND call_id
        let items: Vec<&Value> = frames.iter()
            .filter(|(_, v)| v["type"] == "response.output_item.added")
            .map(|(_, v)| &v["item"])
            .collect();
        assert_ne!(items[0]["id"], items[1]["id"]);
        assert_ne!(items[0]["call_id"], items[1]["call_id"]);
        assert!(items[0]["call_id"].as_str().unwrap().starts_with("call_"));
        // final output has both calls in order, args as strings
        let completed = frames.iter().find(|(_, v)| v["type"] == "response.completed").unwrap();
        let out = completed.1["response"]["output"].as_array().unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0]["name"], "get_weather");
        assert_eq!(out[0]["arguments"], args1);
        assert_eq!(out[1]["name"], "calc");
        // output_index monotonic across the whole stream
        let indices: Vec<u64> = frames.iter()
            .filter(|(_, v)| v.get("output_index").is_some())
            .map(|(_, v)| v["output_index"].as_u64().unwrap())
            .collect();
        for w in indices.windows(2) {
            assert!(w[1] >= w[0], "output_index never decreases: {indices:?}");
        }
    }

    #[test]
    fn sse_length_finish_yields_incomplete() {
        let mut s = ResponsesSseShaper::new("qwen4", 10);
        let frames = collect(&mut s, vec![
            ResponsesIn::Text("trunc".into()),
            ResponsesIn::Finish("length".into()),
            ResponsesIn::Usage { output_tokens: 3 },
            ResponsesIn::End,
        ]);
        let t = types(&frames);
        assert!(t.contains(&"response.incomplete"));
        assert!(!t.contains(&"response.completed"));
        let inc = frames.iter().find(|(_, v)| v["type"] == "response.incomplete").unwrap();
        assert_eq!(inc.1["response"]["status"], "incomplete");
        assert_eq!(inc.1["response"]["incomplete_details"]["reason"], "max_output_tokens");
    }

    #[test]
    fn sse_driver_error_mid_message_no_completed() {
        let mut s = ResponsesSseShaper::new("qwen4", 10);
        let frames = collect(&mut s, vec![
            ResponsesIn::Text("partial".into()),
            ResponsesIn::Error("driver wedged".into()),
        ]);
        let t = types(&frames);
        assert!(t.contains(&"response.failed"), "{t:?}");
        assert!(!t.contains(&"response.completed"), "no completed after failure");
        let failed = frames.iter().find(|(_, v)| v["type"] == "response.failed").unwrap();
        assert_eq!(failed.1["response"]["error"]["message"], "driver wedged");
        // the partial message is still closed honestly before the failure frame
        assert!(t.contains(&"response.output_item.done"));
    }

    #[test]
    fn sse_interleaved_text_call_text_keeps_emission_order() {
        let mut s = ResponsesSseShaper::new("qwen4", 10);
        let frames = collect(&mut s, vec![
            ResponsesIn::Text("let me check".into()),
            ResponsesIn::ToolStart { name: "calc".into() },
            ResponsesIn::ToolArgs("{\"e\":1}".into()),
            ResponsesIn::Text("and the result".into()),
            ResponsesIn::Finish("stop".into()),
            ResponsesIn::Usage { output_tokens: 7 },
            ResponsesIn::End,
        ]);
        let completed = frames.iter().find(|(_, v)| v["type"] == "response.completed").unwrap();
        let out = completed.1["response"]["output"].as_array().unwrap();
        assert_eq!(out.len(), 3, "message, call, message in order: {out:?}");
        assert_eq!(out[0]["type"], "message");
        assert_eq!(out[0]["content"][0]["text"], "let me check");
        assert_eq!(out[1]["type"], "function_call");
        assert_eq!(out[2]["type"], "message");
        assert_eq!(out[2]["content"][0]["text"], "and the result");
        // second message is a NEW item with a fresh id
        assert_ne!(out[0]["id"], out[2]["id"]);
    }

    #[test]
    fn sse_no_deltas_after_item_done() {
        // structural invariant: once output_item.done fires for an index, no
        // further frame carries that output_index — verified on a mixed stream
        let mut s = ResponsesSseShaper::new("qwen4", 10);
        let frames = collect(&mut s, vec![
            ResponsesIn::Reasoning("r".into()),
            ResponsesIn::Text("t".into()),
            ResponsesIn::ToolStart { name: "f".into() },
            ResponsesIn::ToolArgs("{}".into()),
            ResponsesIn::Finish("stop".into()),
            ResponsesIn::End,
        ]);
        let mut done_indices: Vec<u64> = Vec::new();
        for (_, v) in &frames {
            if v["type"] == "response.output_item.done" {
                done_indices.push(v["output_index"].as_u64().unwrap());
            } else if v.get("output_index").is_some() && v["type"] != "response.output_item.added" {
                let idx = v["output_index"].as_u64().unwrap();
                assert!(!done_indices.contains(&idx),
                    "{} frame arrived for already-closed output_index {idx}", v["type"]);
            }
        }
    }
}
