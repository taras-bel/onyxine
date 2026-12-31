//! Native Qwen4 chat protocol encoder/decoder (T5-12).
//!
//! Faithful Rust port of the official Qwen `encoding_qwen4.py` reference
//! (Apache-2.0, vendored copies exist in the research repos). The reference
//! is a clean-room behavioral specification: this implementation is written
//! from the documented protocol behavior, not copied code.
//!
//! Why a native encoder instead of the embedded Jinja template: the template
//! header itself states that a flat string cannot express `allow_special`
//! anti-injection boundaries, and re-tokenizing a rendered string does not
//! reproduce the exact training token ids. This module renders the same
//! segments the official encoder produces — control-token scaffolding as
//! `allow_special=true` markup, all conversation data as literal text — so
//! `encode_segments` yields byte-exact training ids.
//!
//! Output segment convention matches the rest of the codebase:
//! `(text, allow_special)` tuples. Empty-text segments are omitted (they
//! encode to zero tokens either way), except where noted.

use serde_json::Value;

use crate::chattpl::{format_python_float, write_python_json_string};

// Canonical control-token strings (resolved to ids dynamically by the caller;
// in the Qwen4 vocab these are single control tokens: 248044..248069 range).
pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

const SUPPORTED_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];
const SUPPORTED_EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];

#[derive(Debug, Clone, PartialEq)]
pub enum Qwen4ProtoError {
    UnsupportedRole(String),
    UnsupportedThinkingValue(String),
    UnsupportedEffort(String),
    ThinkingConflict {
        enable_thinking: Option<bool>,
        reasoning_effort: Option<String>,
    },
    InvalidToolArguments(String),
    UnsupportedToolSpec(String),
    UnsupportedContentPart(String),
    InvalidToolCall(String),
}

impl std::fmt::Display for Qwen4ProtoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedRole(r) => write!(
                f,
                "unsupported message role: {r:?}, expected {SUPPORTED_ROLES:?}"
            ),
            Self::UnsupportedThinkingValue(v) => write!(
                f,
                "unsupported enable_thinking value: {v}, expected true, false, or null"
            ),
            Self::UnsupportedEffort(e) => write!(
                f,
                "unsupported reasoning_effort value: {e:?}, expected one of {SUPPORTED_EFFORTS:?}"
            ),
            Self::ThinkingConflict {
                enable_thinking,
                reasoning_effort,
            } => write!(
                f,
                "conflict thinking settings: enable_thinking={enable_thinking:?} reasoning_effort={reasoning_effort:?}"
            ),
            Self::InvalidToolArguments(msg) => write!(f, "{msg}"),
            Self::UnsupportedToolSpec(msg) => write!(f, "{msg}"),
            Self::UnsupportedContentPart(t) => {
                write!(f, "unsupported content part type: {t:?}")
            }
            Self::InvalidToolCall(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for Qwen4ProtoError {}

pub type Result<T> = std::result::Result<T, Qwen4ProtoError>;

#[derive(Debug, Clone, Default)]
pub struct Qwen4RenderOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    /// Raw reasoning_effort as the client passed it. Canonical values are
    /// `xhigh|high|low|off`; the serve layer is responsible for mapping
    /// synonyms before calling (documented in the T5-12 spec).
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
}

/// `(enable_thinking, reasoning_effort)` -> effective effort, mirroring the
/// official THINKING_MAPPING exactly. `reasoning_effort: None` in the input
/// means "key absent"; the official default parameter value is `"high"` when
/// the caller passes nothing — but the mapping table is keyed on the actual
/// pair, and the official `encode` passes `reasoning_effort=None` through
/// unchanged, so we key on the raw pair like the reference does.
pub fn normalize_thinking_controls(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<&'static str> {
    if let Some(e) = reasoning_effort {
        if !SUPPORTED_EFFORTS.contains(&e) {
            return Err(Qwen4ProtoError::UnsupportedEffort(e.to_string()));
        }
    }
    let effort = match (enable_thinking, reasoning_effort) {
        (None, None) => "high",
        (None, Some("off")) => "off",
        (None, Some("low")) => "low",
        (None, Some("high")) => "high",
        (None, Some("xhigh")) => "xhigh",
        (Some(false), None) => "off",
        (Some(false), Some("off")) => "off",
        (Some(true), None) => "high",
        (Some(true), Some("low")) => "low",
        (Some(true), Some("high")) => "high",
        (Some(true), Some("xhigh")) => "xhigh",
        // Conflicts: (false, low/high/xhigh) and (true, off).
        _ => {
            return Err(Qwen4ProtoError::ThinkingConflict {
                enable_thinking,
                reasoning_effort: reasoning_effort.map(str::to_string),
            })
        }
    };
    Ok(effort)
}

/// Python `json.dumps(value, ensure_ascii=False)` with default separators
/// `(", ", ": ")` — note the spaces, which differ from serde_json's compact
/// form. Byte-exactness matters: tool schemas and non-string parameter values
/// render inside the prompt and must match the training-time encoding.
pub fn python_dumps(value: &Value) -> String {
    let mut out = String::new();
    write_python_value(&mut out, value);
    out
}

fn write_python_value(out: &mut String, value: &Value) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                out.push_str(&format_python_float(f));
            }
        }
        Value::String(s) => write_python_json_string(out, s, false),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_value(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json_string(out, k, false);
                out.push_str(": ");
                write_python_value(out, v);
            }
            out.push('}');
        }
    }
}

/// `_as_text` from the reference: strings verbatim, anything else as
/// `json.dumps(v, ensure_ascii=False)`.
fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => python_dumps(other),
    }
}

fn reasoning_to_text(reasoning: Option<&Value>) -> String {
    match reasoning {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::String(s) => out.push_str(s),
                    Value::Object(map) => {
                        let ptype = map.get("type");
                        if ptype.is_none() || ptype == Some(&Value::Null) || ptype.map(|v| v.as_str()) == Some(Some("text")) {
                            if let Some(Value::String(t)) = map.get("text") {
                                out.push_str(t);
                            }
                        } else {
                            out.push_str(&as_text(part));
                        }
                    }
                    other => out.push_str(&as_text(other)),
                }
            }
            out
        }
        Some(other) => as_text(other),
    }
}

/// Map opaque call ids to rendered position and function name, mirroring
/// `_tool_call_id_index`: 1-based positions, malformed/id-less entries
/// skipped, duplicate ids retain first occurrence.
fn tool_call_id_index(tool_calls: Option<&Value>) -> Vec<(String, usize, Option<String>)> {
    let mut index: Vec<(String, usize, Option<String>)> = Vec::new();
    let Some(Value::Array(calls)) = tool_calls else {
        return index;
    };
    for (position, tc) in calls.iter().enumerate() {
        let position = position + 1;
        let Some(obj) = tc.as_object() else { continue };
        let Some(id) = obj.get("id") else { continue };
        if id.is_null() {
            continue;
        }
        let key = match id {
            Value::String(s) => s.clone(),
            other => as_text(other),
        };
        if index.iter().any(|(k, _, _)| *k == key) {
            continue;
        }
        let name = obj
            .get("function")
            .and_then(|f| f.as_object())
            .and_then(|f| f.get("name"))
            .or_else(|| obj.get("name"))
            .and_then(|n| n.as_str())
            .map(str::to_string);
        index.push((key, position, name));
    }
    index
}

/// Reorder each run of consecutive `tool` messages to match the preceding
/// assistant's `tool_calls` order (`_reorder_tool_results`). A run that can't
/// be fully matched is left in input order. Side-effect free, idempotent.
fn reorder_tool_results(messages: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(messages.len());
    let mut id_index: Vec<(String, usize, Option<String>)> = Vec::new();
    let mut i = 0;
    let n = messages.len();
    while i < n {
        let m = &messages[i];
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        if role == "assistant" {
            id_index = tool_call_id_index(m.get("tool_calls"));
            out.push(m.clone());
            i += 1;
            continue;
        }
        if role != "tool" {
            out.push(m.clone());
            i += 1;
            continue;
        }
        // Collect the consecutive tool run.
        let mut run: Vec<(Option<usize>, usize, Value, Option<String>)> = Vec::new();
        let mut off = 0usize;
        let mut unresolved = false;
        while i < n {
            let tm = &messages[i];
            if tm.get("role").and_then(|r| r.as_str()) != Some("tool") {
                break;
            }
            let cid = tm
                .get("tool_call_id")
                .or_else(|| tm.get("id"));
            let matched = cid.and_then(|c| {
                let key = match c {
                    Value::String(s) => s.clone(),
                    other => as_text(other),
                };
                id_index.iter().find(|(k, _, _)| *k == key)
            });
            match matched {
                None => {
                    unresolved = true;
                    run.push((None, off, tm.clone(), None));
                }
                Some((_, pos, name)) => {
                    run.push((Some(*pos), off, tm.clone(), name.clone()));
                }
            }
            off += 1;
            i += 1;
        }
        if unresolved {
            out.extend(run.into_iter().map(|(_, _, tm, _)| tm));
        } else {
            run.sort_by_key(|(pos, off, _, _)| (pos.unwrap_or(usize::MAX), *off));
            for (_, _, tm, name) in run {
                let mut resolved = tm;
                if let Some(name) = name {
                    if let Some(obj) = resolved.as_object_mut() {
                        obj.insert("tool".to_string(), Value::String(name.clone()));
                        if obj.contains_key("name") {
                            obj.insert("name".to_string(), Value::String(name));
                        }
                    }
                }
                out.push(resolved);
            }
        }
    }
    out
}

/// `normalize_messages`: developer -> system, role validation, reasoning
/// aliasing, preserve_thinking drop, tool-result reordering. Input untouched.
fn normalize_messages(messages: &[Value], preserve_thinking: bool) -> Result<Vec<Value>> {
    let mut msgs: Vec<Value> = messages.to_vec();
    for m in &mut msgs {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("").to_string();
        let role = if role == "developer" { "system".to_string() } else { role };
        if !SUPPORTED_ROLES.contains(&role.as_str()) {
            return Err(Qwen4ProtoError::UnsupportedRole(role));
        }
        if let Some(obj) = m.as_object_mut() {
            obj.insert("role".to_string(), Value::String(role));
            if !obj.contains_key("reasoning_content") {
                if let Some(r) = obj.get("reasoning").cloned() {
                    obj.insert("reasoning_content".to_string(), r);
                    obj.remove("reasoning");
                }
            }
        }
    }
    if !preserve_thinking {
        let last_user = msgs
            .iter()
            .rposition(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
            .map(|i| i as i64)
            .unwrap_or(-1);
        for (i, m) in msgs.iter_mut().enumerate() {
            if (i as i64) < last_user
                && m.get("role").and_then(|r| r.as_str()) == Some("assistant")
            {
                if let Some(obj) = m.as_object_mut() {
                    obj.insert("reasoning_content".to_string(), Value::Array(vec![]));
                }
            }
        }
    }
    Ok(reorder_tool_results(&msgs))
}

fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    let Some(tools) = tools else { return Ok(out) };
    for t in tools {
        let Some(obj) = t.as_object() else {
            return Err(Qwen4ProtoError::UnsupportedToolSpec(format!(
                "unsupported tool spec: {t}"
            )));
        };
        if obj.get("type").and_then(|v| v.as_str()) == Some("function") && obj.contains_key("function") {
            out.push(t.clone());
        } else if obj.contains_key("function") {
            out.push(serde_json::json!({
                "type": "function",
                "function": obj.get("function").cloned().unwrap_or(Value::Null),
            }));
        } else {
            out.push(serde_json::json!({
                "type": "function",
                "function": t.clone(),
            }));
        }
    }
    Ok(out)
}

/// `_normalize_arguments` strict mode: JSON string parsed (invalid -> error),
/// object -> ordered pairs, list-of-dict expanded, anything else -> error.
fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, Value)>> {
    let Some(arguments) = arguments else { return Ok(vec![]) };
    if arguments.is_null() {
        return Ok(vec![]);
    }
    let parsed: Value = match arguments {
        Value::String(s) => {
            let s = s.trim();
            if s.is_empty() {
                return Ok(vec![]);
            }
            serde_json::from_str(s).map_err(|_| {
                Qwen4ProtoError::InvalidToolArguments(format!(
                    "tool arguments not valid JSON: {arguments}"
                ))
            })?
        }
        other => other.clone(),
    };
    match &parsed {
        Value::Object(map) => Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                match item {
                    Value::Object(map) => {
                        pairs.extend(map.iter().map(|(k, v)| (k.clone(), v.clone())));
                    }
                    other => {
                        return Err(Qwen4ProtoError::InvalidToolArguments(format!(
                            "list argument element must be dict, got {other}"
                        )))
                    }
                }
            }
            Ok(pairs)
        }
        other => Err(Qwen4ProtoError::InvalidToolArguments(format!(
            "unsupported arguments type: {}",
            match other {
                Value::Bool(_) => "bool",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Null => "null",
                _ => "unknown",
            }
        ))),
    }
}

fn tc_fields(tc: &Value) -> (String, Option<Value>) {
    let obj = tc.as_object();
    let function = obj
        .and_then(|o| o.get("function"))
        .and_then(|f| f.as_object());
    if let Some(f) = function {
        let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
        return (name, f.get("arguments").cloned());
    }
    let name = obj
        .and_then(|o| o.get("name"))
        .and_then(|n| n.as_str())
        .unwrap_or("")
        .to_string();
    (name, obj.and_then(|o| o.get("arguments")).cloned())
}

struct Segments {
    out: Vec<(String, bool)>,
}

impl Segments {
    fn new() -> Self {
        Self { out: Vec::new() }
    }
    /// Scaffolding: control tokens recognized.
    fn sp(&mut self, text: impl Into<String>) {
        let text = text.into();
        if text.is_empty() {
            return;
        }
        self.out.push((text, true));
    }
    /// Data: control-looking strings never become control tokens.
    fn dt(&mut self, text: impl Into<String>) {
        let text = text.into();
        if text.is_empty() {
            return;
        }
        self.out.push((text, false));
    }
    fn extend(&mut self, segs: Vec<(String, bool)>) {
        self.out.extend(segs);
    }
}

fn render_content(segs: &mut Segments, content: Option<&Value>) -> Result<()> {
    let Some(content) = content else { return Ok(()) };
    if content.is_null() {
        return Ok(());
    }
    match content {
        Value::String(s) => {
            segs.dt(s.clone());
        }
        Value::Array(parts) => {
            for part in parts {
                match part {
                    Value::String(s) => segs.dt(s.clone()),
                    Value::Object(map) => {
                        let ptype = map.get("type").and_then(|t| t.as_str()).unwrap_or("");
                        match ptype {
                            "text" => {
                                let text = map
                                    .get("text")
                                    .and_then(|t| t.as_str())
                                    .unwrap_or("");
                                segs.dt(text.to_string());
                            }
                            "image" | "image_url" => {
                                segs.sp(format!("{VISION_START}{IMAGE_PAD}{VISION_END}"));
                            }
                            "video" | "video_url" => {
                                segs.sp(format!("{VISION_START}{VIDEO_PAD}{VISION_END}"));
                            }
                            "audio" | "audio_url" => {
                                segs.sp(format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}"));
                            }
                            other => {
                                return Err(Qwen4ProtoError::UnsupportedContentPart(
                                    other.to_string(),
                                ))
                            }
                        }
                    }
                    other => {
                        return Err(Qwen4ProtoError::UnsupportedContentPart(format!(
                            "non-object part: {other}"
                        )))
                    }
                }
            }
        }
        other => segs.dt(as_text(other)),
    }
    Ok(())
}

fn render_tools_block(segs: &mut Segments, tools_norm: &[Value]) {
    segs.sp(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools_norm {
        segs.dt(python_dumps(t));
        segs.sp("\n");
    }
    segs.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    segs.sp(format!("{TOOL_CALL_O}\n"));
    segs.dt(
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
    );
    segs.sp(TOOL_CALL_C);
}

fn tool_call_segments(tc: &Value) -> Result<Vec<(String, bool)>> {
    let (name, arguments) = tc_fields(tc);
    let pairs = normalize_arguments(arguments.as_ref())?;
    let mut body = String::from("<function=");
    body.push_str(&name);
    body.push_str(">\n");
    for (k, v) in &pairs {
        body.push_str("<parameter=");
        body.push_str(k);
        body.push_str(">\n");
        body.push_str(&as_text(v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    Ok(vec![
        (format!("{TOOL_CALL_O}\n"), true),
        (body, false),
        (TOOL_CALL_C.to_string(), true),
    ])
}

fn render_system(segs: &mut Segments, m: &Value, tools_norm: Option<&[Value]>) -> Result<()> {
    segs.sp(format!("{IM_START}system\n"));
    let content = m.get("content");
    let mut content_segs = Segments::new();
    render_content(&mut content_segs, content)?;
    let has_text = content_segs.out.iter().any(|(t, _)| !t.is_empty());
    segs.extend(content_segs.out);
    if let Some(tools) = tools_norm {
        if !tools.is_empty() {
            if has_text {
                segs.sp("\n\n");
            }
            render_tools_block(segs, tools);
        }
    }
    segs.sp(format!("{IM_END}\n"));
    Ok(())
}

fn render_user(segs: &mut Segments, m: &Value) -> Result<()> {
    segs.sp(format!("{IM_START}user\n"));
    render_content(segs, m.get("content"))?;
    segs.sp(format!("{IM_END}\n"));
    Ok(())
}

fn render_tool(segs: &mut Segments, m: &Value) -> Result<()> {
    segs.sp(format!("{IM_START}tool\n"));
    render_content(segs, m.get("content"))?;
    // Association ids and legacy <tool_response> wrappers are not rendered.
    segs.sp(format!("\n{IM_END}\n"));
    Ok(())
}

fn trim_outer_whitespace(content_block: &mut Vec<(String, bool)>) {
    // Canonicalize only the outer data-text boundaries, stopping at the first
    // markup segment — mirroring the reference lstrip/rstrip loop.
    for seg in content_block.iter_mut() {
        if seg.0.is_empty() {
            continue;
        }
        if seg.1 {
            break;
        }
        let trimmed = seg.0.trim_start().to_string();
        seg.0 = trimmed;
        if !seg.0.is_empty() {
            break;
        }
    }
    for seg in content_block.iter_mut().rev() {
        if seg.0.is_empty() {
            continue;
        }
        if seg.1 {
            break;
        }
        let trimmed = seg.0.trim_end().to_string();
        seg.0 = trimmed;
        if !seg.0.is_empty() {
            break;
        }
    }
}

fn render_assistant(segs: &mut Segments, m: &Value, thinking_off: bool) -> Result<()> {
    let _ = thinking_off; // trainable flags are training-only; inference ignores them
    segs.sp(format!("{IM_START}assistant\n"));
    let content = m.get("content");
    let reasoning = m.get("reasoning_content");
    let empty = Value::Array(vec![]);
    let tool_calls = m.get("tool_calls").unwrap_or(&empty);

    let mut content_block = Segments::new();
    render_content(&mut content_block, content)?;
    trim_outer_whitespace(&mut content_block.out);

    let reasoning_text = reasoning_to_text(reasoning).trim().to_string();
    // Every historical assistant turn has exactly one tight think block.
    segs.sp(THINK_O);
    segs.dt(reasoning_text);
    segs.sp(THINK_C);

    segs.extend(content_block.out);
    if let Value::Array(calls) = tool_calls {
        for tc in calls {
            segs.extend(tool_call_segments(tc)?);
        }
    }
    segs.sp(IM_END);
    segs.sp("\n");
    Ok(())
}

/// Render OpenAI-compatible messages (+ optional tools) into the native Qwen4
/// protocol segment list. Mirrors `Qwen4ChatEncoder.encode` exactly, minus
/// training labels (inference never needs them).
pub fn render_qwen4_segments(
    messages: &[Value],
    tools: Option<&[Value]>,
    opts: &Qwen4RenderOptions,
) -> Result<Vec<(String, bool)>> {
    let reasoning_effort = normalize_thinking_controls(
        opts.enable_thinking,
        opts.reasoning_effort.as_deref(),
    )?;
    let preserve_thinking = opts.preserve_thinking.unwrap_or(true);
    let mut msgs = normalize_messages(messages, preserve_thinking)?;
    let tools_norm = normalize_tools(tools)?;

    // Reasoning effort instruction is ALWAYS the first system turn (every
    // effort level has an instruction string in the reference).
    let effort_instruction = format!("Reasoning effort is set to {reasoning_effort}.");
    msgs.insert(
        0,
        serde_json::json!({"role": "system", "content": effort_instruction}),
    );

    // Tools attach to the first system turn — which is the effort instruction
    // turn after the insert above; if somehow absent, an empty system turn is
    // synthesised (reference behavior).
    let tools_target = if !tools_norm.is_empty() {
        if msgs.first().and_then(|m| m.get("role")).and_then(|r| r.as_str()) == Some("system") {
            Some(0usize)
        } else {
            msgs.insert(0, serde_json::json!({"role": "system", "content": ""}));
            Some(0usize)
        }
    } else {
        None
    };

    let mut segs = Segments::new();
    for (i, m) in msgs.iter().enumerate() {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        match role {
            "system" => {
                let tools_here = if tools_target == Some(i) {
                    Some(tools_norm.as_slice())
                } else {
                    None
                };
                render_system(&mut segs, m, tools_here)?;
            }
            "user" => render_user(&mut segs, m)?,
            "assistant" => render_assistant(&mut segs, m, reasoning_effort == "off")?,
            "tool" => render_tool(&mut segs, m)?,
            other => return Err(Qwen4ProtoError::UnsupportedRole(other.to_string())),
        }
    }

    if opts.add_generation_prompt {
        segs.sp(format!("{IM_START}assistant\n"));
        segs.sp(THINK_O);
        if reasoning_effort == "off" {
            segs.sp(THINK_C);
        }
    }
    Ok(segs.out)
}

/// Convenience: concatenated rendered string (debug/comparison only — never
/// tokenize this flat form in production).
pub fn render_qwen4_string(
    messages: &[Value],
    tools: Option<&[Value]>,
    opts: &Qwen4RenderOptions,
) -> Result<String> {
    Ok(render_qwen4_segments(messages, tools, opts)?
        .into_iter()
        .map(|(t, _)| t)
        .collect())
}


// ---------------------------------------------------------------------------
// Parse side: assistant response parsing strictly by control-token IDs
// (mirrors `parse_assistant_response_ids`). Never re-encode text; boundaries
// are control token ids resolved dynamically through the tokenizer.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Qwen4ParseError {
    /// A control tag did not resolve to exactly one token id, or ids collide.
    ControlResolution(String),
    /// A think or tool block never closed.
    IncompleteBlock(String),
    /// Tool-call body does not match the function/parameter markup shape.
    InvalidMarkup(String),
}

impl std::fmt::Display for Qwen4ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ControlResolution(m) | Self::IncompleteBlock(m) | Self::InvalidMarkup(m) => {
                write!(f, "{m}")
            }
        }
    }
}

impl std::error::Error for Qwen4ParseError {}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedQwen4ToolCall {
    pub name: String,
    /// Ordered argument map (preserve_order). Values are typed JSON where the
    /// parameter text was strict-valid JSON, strings otherwise.
    pub arguments: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParsedQwen4Response {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedQwen4ToolCall>,
}

/// Resolved control token ids for the model's tokenizer.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4ControlIds {
    pub think_open: u32,
    pub think_close: u32,
    pub tool_call_open: u32,
    pub tool_call_close: u32,
    pub im_end: u32,
}

/// Resolve the five protocol control ids dynamically — the reference requires
/// each tag to encode to exactly one token and all five to be distinct.
pub fn resolve_control_ids(
    tok: &crate::tokenizer::Tokenizer,
) -> std::result::Result<Qwen4ControlIds, Qwen4ParseError> {
    let resolve = |tag: &str| -> std::result::Result<u32, Qwen4ParseError> {
        let ids = tok.encode_specials(tag);
        if ids.len() != 1 {
            return Err(Qwen4ParseError::ControlResolution(format!(
                "{tag:?} must encode to one control token id, got {}",
                ids.len()
            )));
        }
        Ok(ids[0])
    };
    let ids = Qwen4ControlIds {
        think_open: resolve(THINK_O)?,
        think_close: resolve(THINK_C)?,
        tool_call_open: resolve(TOOL_CALL_O)?,
        tool_call_close: resolve(TOOL_CALL_C)?,
        im_end: resolve(IM_END)?,
    };
    let all = [
        ids.think_open,
        ids.think_close,
        ids.tool_call_open,
        ids.tool_call_close,
        ids.im_end,
    ];
    let distinct: std::collections::HashSet<u32> = all.iter().copied().collect();
    if distinct.len() != all.len() {
        return Err(Qwen4ParseError::ControlResolution(
            "protocol control token ids must be distinct".to_string(),
        ));
    }
    Ok(ids)
}

fn decode_slice(tok: &crate::tokenizer::Tokenizer, ids: &[u32]) -> String {
    // Lossless byte concatenation first, UTF-8 validation after — token
    // boundaries can split multibyte sequences; never decode token-by-token.
    String::from_utf8_lossy(&tok.decode_bytes(ids)).into_owned()
}

fn toolcall_re() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(
            "(?s)\\A<tool_call>\\r?\\n<function=(.*?)>\\r?\\n(.*?)</function>\\r?\\n</tool_call>\\z",
        )
        .expect("toolcall regex compiles")
    })
}

fn parameter_re() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new("(?s)(?:^|\\r?\\n)<parameter=(.*?)>\\r?\\n(.*?)\\r?\\n</parameter>")
            .expect("parameter regex compiles")
    })
}

/// Parse one decoded tool-call body (the text between the control tokens,
/// including the canonical `<function=...>` markup) into name + ordered
/// arguments. Exposed for the T5-08 serve-layer dialect dispatch.
pub fn parse_qwen4_tool_body(
    open_close_wrapped: &str,
) -> std::result::Result<ParsedQwen4ToolCall, Qwen4ParseError> {
    let caps = toolcall_re()
        .captures(open_close_wrapped)
        .ok_or_else(|| {
            Qwen4ParseError::InvalidMarkup(
                "invalid tool-call function/parameter markup".to_string(),
            )
        })?;
    let name = caps.get(1).map(|m| m.as_str()).unwrap_or("").to_string();
    let body = caps.get(2).map(|m| m.as_str()).unwrap_or("");
    let mut arguments = serde_json::Map::new();
    for p in parameter_re().captures_iter(body) {
        let key = p.get(1).map(|m| m.as_str()).unwrap_or("").to_string();
        let value = p.get(2).map(|m| m.as_str()).unwrap_or("");
        // Strict JSON first (serde_json rejects NaN/Infinity — by design this
        // keeps the OpenAI wire output valid); raw string fallback otherwise.
        let parsed = serde_json::from_str::<Value>(value)
            .unwrap_or(Value::String(value.to_string()));
        arguments.insert(key, parsed);
    }
    Ok(ParsedQwen4ToolCall { name, arguments })
}

/// Parse assistant response token ids strictly by control-token boundaries.
/// `ids` must include the assistant prefill (`<think>` or `<think></think>`)
/// from the generation prompt tail, exactly like the reference function.
/// Text between tool calls and after the last one is discarded — reference
/// behavior, not a bug (see T5-12 spec revision 1).
pub fn parse_qwen4_response_tokens(
    token_ids: &[u32],
    tok: &crate::tokenizer::Tokenizer,
) -> std::result::Result<ParsedQwen4Response, Qwen4ParseError> {
    let controls = resolve_control_ids(tok)?;
    let mut ids: &[u32] = token_ids;
    if let Some(pos) = ids.iter().position(|&t| t == controls.im_end) {
        ids = &ids[..pos];
    }

    let close_after = |tag_id: u32,
                       start: usize,
                       tag: &str|
     -> std::result::Result<usize, Qwen4ParseError> {
        ids[start..]
            .iter()
            .position(|&t| t == tag_id)
            .map(|p| start + p)
            .ok_or_else(|| {
                Qwen4ParseError::IncompleteBlock(format!(
                    "incomplete assistant block: missing {tag} control id"
                ))
            })
    };

    let mut result = ParsedQwen4Response::default();
    let mut start = 0usize;
    if !ids.is_empty() && ids[0] == controls.think_open {
        let close = close_after(controls.think_close, 1, "</think>")?;
        result.reasoning_content = Some(decode_slice(tok, &ids[1..close]));
        start = close + 1;
    }

    let first = ids[start..]
        .iter()
        .position(|&t| t == controls.tool_call_open)
        .map(|p| start + p)
        .unwrap_or(ids.len());
    let prefix = decode_slice(tok, &ids[start..first]);
    result.content = if prefix.is_empty() { None } else { Some(prefix) };
    if first == ids.len() {
        return Ok(result);
    }

    let mut pos = first;
    while pos < ids.len() {
        let close = close_after(controls.tool_call_close, pos + 1, "</tool_call>")?;
        let inner = decode_slice(tok, &ids[pos + 1..close]);
        let wrapped = format!("{TOOL_CALL_O}{inner}{TOOL_CALL_C}");
        let call = parse_qwen4_tool_body(&wrapped)?;
        result.tool_calls.push(call);
        // Jump to the next opening token, discarding any interstitial text —
        // this is exact reference behavior.
        pos = ids[close + 1..]
            .iter()
            .position(|&t| t == controls.tool_call_open)
            .map(|p| close + 1 + p)
            .unwrap_or(ids.len());
    }
    Ok(result)
}


// ---------------------------------------------------------------------------
// Streaming wrapper: incremental events over the same control-id boundaries.
// Tool blocks buffer until close (arguments then emit as a burst of
// per-parameter fragments); reasoning/content text streams incrementally with
// UTF-8 tail holdback. Because bytes are appended per-token and parsing is
// id-driven, chunk-invariance holds by construction — the random-split tests
// prove it rather than assume it.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Qwen4StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCallStart { index: usize, name: String },
    /// One fragment of the OpenAI-wire JSON arguments string. Concatenating
    /// all fragments of a call in order yields the complete JSON object text.
    ToolCallArgs { index: usize, fragment: String },
    ToolCallEnd { index: usize },
    /// The block closed but failed markup validation — the serve layer owns
    /// the degradation decision (surface as content or error frame).
    ToolCallError { index: usize, message: String },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum StreamState {
    Start,
    Think,
    Content,
    ToolCall,
    Done,
}

pub struct Qwen4StreamParser {
    controls: Qwen4ControlIds,
    state: StreamState,
    /// Raw bytes of the current text region; the valid UTF-8 prefix emits
    /// incrementally, the incomplete tail waits for more bytes.
    text_bytes: Vec<u8>,
    /// Ids collected inside the current tool block (between the control tags).
    tool_buf_ids: Vec<u32>,
    call_index: usize,
    extract_tools: bool,
}

impl Qwen4StreamParser {
    pub fn new(controls: Qwen4ControlIds) -> Self {
        Self::with_extraction(controls, true)
    }

    /// `extract_tools == false` implements the spec gate for requests without
    /// tool declarations (or `tool_choice: none`): the model's control tokens
    /// are still control tokens, but `<tool_call>` does not open extraction —
    /// the whole block decodes as ordinary text content, exactly the Basalt
    /// Chat rule the T5-12 spec mandates. Reasoning separation is unaffected:
    /// thinking is not a tool feature.
    pub fn with_extraction(controls: Qwen4ControlIds, extract_tools: bool) -> Self {
        Self {
            controls,
            state: StreamState::Start,
            text_bytes: Vec::new(),
            tool_buf_ids: Vec::new(),
            call_index: 0,
            extract_tools,
        }
    }

    /// Push generated ids (any batching). The assistant-prefill ids from the
    /// generation prompt tail (`<think>` or `<think></think>`) must be pushed
    /// first, exactly like the one-shot parser expects them in the input.
    pub fn push(&mut self, ids: &[u32], tok: &crate::tokenizer::Tokenizer) -> Vec<Qwen4StreamEvent> {
        let mut out = Vec::new();
        for &id in ids {
            self.push_one(id, tok, &mut out);
        }
        out
    }

    fn push_one(&mut self, id: u32, tok: &crate::tokenizer::Tokenizer, out: &mut Vec<Qwen4StreamEvent>) {
        if id == self.controls.im_end {
            self.flush_text(tok, out);
            self.state = StreamState::Done;
            return;
        }
        if self.state == StreamState::Done {
            return;
        }
        match self.state {
            StreamState::Start => {
                if id == self.controls.think_open {
                    self.state = StreamState::Think;
                } else if id == self.controls.tool_call_open && self.extract_tools {
                    self.begin_call();
                } else if id == self.controls.think_close {
                    // Stray close with no open: ignore defensively.
                } else {
                    self.state = StreamState::Content;
                    self.text_bytes.extend_from_slice(&tok.decode_bytes(&[id]));
                    self.emit_text_prefix(false, out);
                }
            }
            StreamState::Think => {
                if id == self.controls.think_close {
                    self.flush_text_reasoning(out);
                    self.state = StreamState::Content;
                } else {
                    self.text_bytes.extend_from_slice(&tok.decode_bytes(&[id]));
                    self.emit_text_prefix(true, out);
                }
            }
            StreamState::Content => {
                if id == self.controls.tool_call_open && self.extract_tools {
                    self.flush_text_content(out);
                    self.begin_call();
                } else {
                    self.text_bytes.extend_from_slice(&tok.decode_bytes(&[id]));
                    self.emit_text_prefix(false, out);
                }
            }
            StreamState::ToolCall => {
                if id == self.controls.tool_call_close {
                    self.close_call(tok, out);
                } else {
                    self.tool_buf_ids.push(id);
                }
            }
            StreamState::Done => {}
        }
    }

    fn begin_call(&mut self) {
        self.state = StreamState::ToolCall;
        self.tool_buf_ids.clear();
    }

    fn close_call(&mut self, tok: &crate::tokenizer::Tokenizer, out: &mut Vec<Qwen4StreamEvent>) {
        let index = self.call_index;
        self.call_index += 1;
        self.state = StreamState::Content;
        let inner = decode_slice(tok, &self.tool_buf_ids);
        self.tool_buf_ids.clear();
        let wrapped = format!("{TOOL_CALL_O}{inner}{TOOL_CALL_C}");
        match parse_qwen4_tool_body(&wrapped) {
            Ok(call) => {
                out.push(Qwen4StreamEvent::ToolCallStart {
                    index,
                    name: call.name,
                });
                let mut first = true;
                for (k, v) in &call.arguments {
                    let mut fragment = String::new();
                    fragment.push_str(if first { "{" } else { "," });
                    first = false;
                    write_python_json_string(&mut fragment, k, false);
                    fragment.push(':');
                    // Values already typed: strict-JSON text stays verbatim
                    // through the Value round-trip; strings escape canonically.
                    fragment.push_str(&serde_json::to_string(v).unwrap_or_else(|_| "null".into()));
                    out.push(Qwen4StreamEvent::ToolCallArgs { index, fragment });
                }
                out.push(Qwen4StreamEvent::ToolCallArgs {
                    index,
                    fragment: if first { "{}".to_string() } else { "}".to_string() },
                });
                out.push(Qwen4StreamEvent::ToolCallEnd { index });
            }
            Err(e) => {
                out.push(Qwen4StreamEvent::ToolCallError {
                    index,
                    message: e.to_string(),
                });
            }
        }
    }

    /// Emit the longest valid UTF-8 prefix of the pending text bytes, keeping
    /// the incomplete tail (a multibyte sequence can straddle token edges).
    fn emit_text_prefix(&mut self, reasoning: bool, out: &mut Vec<Qwen4StreamEvent>) {
        if self.text_bytes.is_empty() {
            return;
        }
        let (valid, invalid_len) = match std::str::from_utf8(&self.text_bytes) {
            Ok(_) => (self.text_bytes.len(), 0),
            Err(e) => (e.valid_up_to(), e.error_len().unwrap_or(0)),
        };
        // error_len Some means the bytes are truly invalid (never completing)
        // — emit through them lossily instead of blocking the stream forever;
        // None means an incomplete tail that more bytes may complete — hold.
        let emit_len = valid + invalid_len;
        if emit_len == 0 {
            return;
        }
        let text = String::from_utf8_lossy(&self.text_bytes[..emit_len]).into_owned();
        self.text_bytes.drain(..emit_len);
        if text.is_empty() {
            return;
        }
        if reasoning {
            out.push(Qwen4StreamEvent::Reasoning(text));
        } else {
            out.push(Qwen4StreamEvent::Content(text));
        }
    }

    fn flush_text_reasoning(&mut self, out: &mut Vec<Qwen4StreamEvent>) {
        if !self.text_bytes.is_empty() {
            let text = String::from_utf8_lossy(&self.text_bytes).into_owned();
            self.text_bytes.clear();
            if !text.is_empty() {
                out.push(Qwen4StreamEvent::Reasoning(text));
            }
        }
    }

    fn flush_text_content(&mut self, out: &mut Vec<Qwen4StreamEvent>) {
        if !self.text_bytes.is_empty() {
            let text = String::from_utf8_lossy(&self.text_bytes).into_owned();
            self.text_bytes.clear();
            if !text.is_empty() {
                out.push(Qwen4StreamEvent::Content(text));
            }
        }
    }

    fn flush_text(&mut self, tok: &crate::tokenizer::Tokenizer, out: &mut Vec<Qwen4StreamEvent>) {
        let _ = tok;
        match self.state {
            StreamState::Think => self.flush_text_reasoning(out),
            _ => self.flush_text_content(out),
        }
    }

    /// Terminal flush when the stream ends without `<|im_end|>` (truncation,
    /// error paths). Returns the remaining events.
    pub fn finish(&mut self, tok: &crate::tokenizer::Tokenizer) -> Vec<Qwen4StreamEvent> {
        let mut out = Vec::new();
        self.flush_text(tok, &mut out);
        self.state = StreamState::Done;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn opts() -> Qwen4RenderOptions {
        Qwen4RenderOptions {
            add_generation_prompt: true,
            ..Default::default()
        }
    }

    fn render_str(msgs: &[Value], tools: Option<&[Value]>, o: &Qwen4RenderOptions) -> String {
        render_qwen4_string(msgs, tools, o).expect("render")
    }

    #[test]
    fn effort_instruction_always_first_system_turn() {
        let msgs = vec![json!({"role": "user", "content": "hi"})];
        let out = render_str(&msgs, None, &opts());
        assert!(
            out.starts_with("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"),
            "unexpected prefix: {out:?}"
        );
    }

    #[test]
    fn generation_prompt_tail_default() {
        let msgs = vec![json!({"role": "user", "content": "hi"})];
        let out = render_str(&msgs, None, &opts());
        assert!(
            out.ends_with("<|im_start|>assistant\n<think>"),
            "tail: {out:?}"
        );
    }

    #[test]
    fn generation_prompt_tail_thinking_off_prefills_empty_think() {
        let o = Qwen4RenderOptions {
            enable_thinking: Some(false),
            ..opts()
        };
        let msgs = vec![json!({"role": "user", "content": "hi"})];
        let out = render_str(&msgs, None, &o);
        assert!(out.ends_with("<|im_start|>assistant\n<think></think>"), "tail: {out:?}");
        assert!(out.contains("Reasoning effort is set to off."));
    }

    #[test]
    fn thinking_conflicts_rejected() {
        for (en, eff) in [
            (Some(false), Some("low")),
            (Some(false), Some("high")),
            (Some(false), Some("xhigh")),
            (Some(true), Some("off")),
        ] {
            let r = normalize_thinking_controls(en, eff);
            assert!(
                matches!(r, Err(Qwen4ProtoError::ThinkingConflict { .. })),
                "({en:?},{eff:?}) -> {r:?}"
            );
        }
        for (en, eff, want) in [
            (None, None, "high"),
            (Some(false), None, "off"),
            (Some(true), Some("xhigh"), "xhigh"),
            (None, Some("low"), "low"),
        ] {
            assert_eq!(normalize_thinking_controls(en, eff).unwrap(), want);
        }
        assert!(matches!(
            normalize_thinking_controls(None, Some("medium")),
            Err(Qwen4ProtoError::UnsupportedEffort(_))
        ));
    }

    #[test]
    fn user_system_roundtrip_shape() {
        let msgs = vec![
            json!({"role": "system", "content": "Be terse."}),
            json!({"role": "user", "content": "hello"}),
        ];
        let out = render_str(&msgs, None, &opts());
        let want = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
                    <|im_start|>system\nBe terse.<|im_end|>\n\
                    <|im_start|>user\nhello<|im_end|>\n\
                    <|im_start|>assistant\n<think>";
        assert_eq!(out, want);
    }

    #[test]
    fn developer_maps_to_system() {
        let msgs = vec![json!({"role": "developer", "content": "dev rules"})];
        let out = render_str(&msgs, None, &opts());
        assert!(out.contains("<|im_start|>system\ndev rules<|im_end|>"), "{out:?}");
    }

    #[test]
    fn unknown_role_rejected() {
        let msgs = vec![json!({"role": "narrator", "content": "x"})];
        let r = render_qwen4_segments(&msgs, None, &opts());
        assert!(matches!(r, Err(Qwen4ProtoError::UnsupportedRole(_))));
    }

    #[test]
    fn tools_block_in_first_system_with_separator_rules() {
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        })];
        // No user system content: effort turn has text, so separator applies.
        let msgs = vec![json!({"role": "user", "content": "weather?"})];
        let out = render_str(&msgs, Some(&tools), &opts());
        assert!(out.contains("Reasoning effort is set to high.\n\n# Tools\n\n"), "{out:?}");
        assert!(out.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\"}}}\n</tools>"), "python-spacing serialization missing: {out:?}");
        assert!(out.contains("<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"));
    }

    #[test]
    fn assistant_history_shape_with_think_and_trim() {
        let msgs = vec![
            json!({"role": "user", "content": "hi"}),
            json!({"role": "assistant", "content": "  answer  ", "reasoning_content": "  thought  "}),
        ];
        let out = render_str(&msgs, None, &opts());
        assert!(
            out.contains("<|im_start|>assistant\n<think>thought</think>answer<|im_end|>\n"),
            "{out:?}"
        );
    }

    #[test]
    fn reasoning_alias_and_parts_form() {
        let msgs = vec![
            json!({"role": "user", "content": "hi"}),
            json!({"role": "assistant", "content": "x", "reasoning": "legacy"}),
            json!({"role": "user", "content": "again"}),
            json!({"role": "assistant", "content": "y", "reasoning_content": [{"type": "text", "text": "parted"}]}),
        ];
        let out = render_str(&msgs, None, &opts());
        assert!(out.contains("<think>legacy</think>x"), "{out:?}");
        assert!(out.contains("<think>parted</think>y"), "{out:?}");
    }

    #[test]
    fn tool_result_renders_with_leading_newline_no_wrapper() {
        let msgs = vec![
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "result text"}),
        ];
        let out = render_str(&msgs, None, &opts());
        assert!(out.contains("<|im_start|>tool\nresult text\n<|im_end|>\n"), "{out:?}");
        assert!(!out.contains("<tool_response>"));
        // tool call body shape
        assert!(out.contains("<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"), "{out:?}");
    }

    #[test]
    fn tool_results_reordered_to_call_order() {
        let msgs = vec![
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f1", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "f2", "arguments": "{}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "b", "content": "SECOND-BY-ID"}),
            json!({"role": "tool", "tool_call_id": "a", "content": "FIRST-BY-ID"}),
        ];
        let out = render_str(&msgs, None, &opts());
        let pos_a = out.find("FIRST-BY-ID").unwrap();
        let pos_b = out.find("SECOND-BY-ID").unwrap();
        assert!(pos_a < pos_b, "not reordered: {out:?}");
    }

    #[test]
    fn tool_results_unmatched_run_left_untouched() {
        let msgs = vec![
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f1", "arguments": "{}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "zzz-unknown", "content": "UNKNOWN"}),
            json!({"role": "tool", "tool_call_id": "a", "content": "KNOWN"}),
        ];
        let out = render_str(&msgs, None, &opts());
        let pos_unknown = out.find("UNKNOWN").unwrap();
        let pos_known = out.find("KNOWN").unwrap();
        assert!(pos_unknown < pos_known, "run should keep input order: {out:?}");
    }

    #[test]
    fn invalid_arguments_json_rejected() {
        let msgs = vec![json!({"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{not json"}}
        ]})];
        let r = render_qwen4_segments(&msgs, None, &opts());
        assert!(matches!(r, Err(Qwen4ProtoError::InvalidToolArguments(_))), "{r:?}");
    }

    #[test]
    fn non_object_arguments_rejected() {
        let msgs = vec![json!({"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "[1, 2]"}}
        ]})];
        // List of non-dicts must error in strict mode.
        let r = render_qwen4_segments(&msgs, None, &opts());
        assert!(matches!(r, Err(Qwen4ProtoError::InvalidToolArguments(_))), "{r:?}");
    }

    #[test]
    fn arguments_string_values_verbatim_nonstring_json() {
        let msgs = vec![json!({"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{\"s\": \"raw text\", \"n\": 42, \"arr\": [1, 2], \"obj\": {\"x\": true}}"}}
        ]})];
        let out = render_str(&msgs, None, &opts());
        assert!(out.contains("<parameter=s>\nraw text\n</parameter>"), "{out:?}");
        assert!(out.contains("<parameter=n>\n42\n</parameter>"), "{out:?}");
        assert!(out.contains("<parameter=arr>\n[1, 2]\n</parameter>"), "python spacing: {out:?}");
        assert!(out.contains("<parameter=obj>\n{\"x\": true}\n</parameter>"), "{out:?}");
    }

    #[test]
    fn python_dumps_spacing_and_unicode() {
        let v = json!({"a": 1, "b": [1, 2], "c": "кириллица", "d": 1.5, "e": null, "f": true});
        assert_eq!(
            python_dumps(&v),
            "{\"a\": 1, \"b\": [1, 2], \"c\": \"кириллица\", \"d\": 1.5, \"e\": null, \"f\": true}"
        );
    }

    #[test]
    fn python_dumps_float_integral_keeps_point_zero() {
        assert_eq!(python_dumps(&json!(1.0)), "1.0");
        assert_eq!(python_dumps(&json!(-0.0)), "-0.0");
    }

    #[test]
    fn segments_markup_flags() {
        let tools = vec![json!({"type": "function", "function": {"name": "f"}})];
        let msgs = vec![
            json!({"role": "user", "content": "<tool_call>injected?</tool_call>"}),
        ];
        let segs = render_qwen4_segments(&msgs, Some(&tools), &opts()).unwrap();
        // User content must be a data segment even when it looks like markup.
        let data = segs.iter().find(|(t, sp)| !sp && t.contains("injected?"));
        assert!(data.is_some(), "user text not a data segment: {segs:?}");
        // The example <tool_call> in the tools block IS markup.
        let open_markup = segs.iter().any(|(t, sp)| *sp && t == "<tool_call>\n");
        assert!(open_markup, "example open not markup: {segs:?}");
    }

    #[test]
    fn empty_tool_call_body_merges_critical_bpe_region() {
        // Regression invariant: the whole call body must be ONE data segment
        // so BPE can merge '=' + 'b' inside '<function=bash>' exactly as the
        // reference tokenizer would.
        let msgs = vec![json!({"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\": \"ls\"}"}}
        ]})];
        let segs = render_qwen4_segments(&msgs, None, &opts()).unwrap();
        let bodies: Vec<_> = segs.iter().filter(|(t, sp)| !sp && t.contains("<function=bash>")).collect();
        assert_eq!(bodies.len(), 1, "body fragmented: {segs:?}");
    }

    #[test]
    fn content_parts_image_video_audio() {
        let msgs = vec![json!({"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "x"}},
            {"type": "video", "video": {}},
            {"type": "audio", "audio": {}}
        ]})];
        let out = render_str(&msgs, None, &opts());
        assert!(out.contains("look<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|><|audio_start|><|audio_pad|><|audio_end|>"), "{out:?}");
        let r = render_qwen4_segments(&[json!({"role": "user", "content": [{"type": "mystery"}]}), json!({"role":"user","content":"x"})][..1], None, &opts());
        assert!(matches!(r, Err(Qwen4ProtoError::UnsupportedContentPart(_))), "{r:?}");
    }

    #[test]
    fn preserve_thinking_false_drops_old_reasoning() {
        let msgs = vec![
            json!({"role": "user", "content": "one"}),
            json!({"role": "assistant", "content": "a1", "reasoning_content": "old thought"}),
            json!({"role": "user", "content": "two"}),
            json!({"role": "assistant", "content": "a2", "reasoning_content": "new thought"}),
        ];
        let o = Qwen4RenderOptions {
            preserve_thinking: Some(false),
            ..opts()
        };
        let out = render_str(&msgs, None, &o);
        assert!(!out.contains("old thought"), "{out:?}");
        assert!(out.contains("<think></think>a1"), "{out:?}");
        assert!(out.contains("new thought"), "{out:?}");
    }
}
