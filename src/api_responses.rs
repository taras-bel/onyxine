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
}
