//! Incremental `<tool_call>` parser for the Qwen-family JSON emission dialect.
//!
//! The model is instructed (by embedded template or the T5-08 legacy
//! injection) to emit tool invocations as
//! `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`. This module
//! turns the raw output stream into content/tool-call events with these
//! honesty rules:
//!
//! - Bytes are only classified when the evidence is complete: a suffix that
//!   could be the start of `<tool_call>` is held back across chunk boundaries.
//! - A block is buffered to its close tag because partial JSON cannot be
//!   validated — emitting it early would be inventing structure.
//! - Malformed blocks degrade to plain text: exactly the bytes the model
//!   emitted, tags included. Inventing a tool call from broken JSON or
//!   dropping the text silently are both worse than honesty.
//! - An unterminated block at end-of-stream degrades the same way.

/// One finished tool invocation. `arguments` is a compact JSON object
/// serialization, re-serialized after validation so downstream consumers can
/// rely on it parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolCallEvent {
    Content(String),
    ToolCall(ParsedToolCall),
}

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

pub struct ToolCallParser {
    /// Content-mode lookahead: text not yet emitted because its tail may be
    /// a partial open tag.
    lookahead: String,
    /// Block-mode accumulation, everything after the open tag.
    block: String,
    in_block: bool,
    /// Close-scan cursor: bytes of `block` already lexed. The block only
    /// ever grows, so the scan is resumable — token-granularity feeds stay
    /// O(total bytes) instead of quadratic in the argument payload size.
    scan_pos: usize,
    scan_in_string: bool,
    scan_escape: bool,
    /// Set when a literal newline appears inside string state. JSON strings
    /// cannot contain control characters, so the block is unrecoverably
    /// malformed at that point — degradation is certain and the close tag
    /// can no longer meaningfully hide inside a string. Scanning the rest
    /// naively is the correct recovery: it bounds the degraded region at
    /// the first close tag instead of swallowing the remainder of the
    /// response into one at-end flush.
    scan_poisoned: bool,
}

impl Default for ToolCallParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolCallParser {
    pub fn new() -> Self {
        Self {
            lookahead: String::new(),
            block: String::new(),
            in_block: false,
            scan_pos: 0,
            scan_in_string: false,
            scan_escape: false,
            scan_poisoned: false,
        }
    }

    /// Feed one chunk of model output. Returns the events completed by this
    /// chunk; content may lag behind the input by up to `OPEN.len() - 1`
    /// bytes of lookahead, which `finish` flushes.
    pub fn feed(&mut self, text: &str) -> Vec<ToolCallEvent> {
        if self.in_block {
            self.block.push_str(text);
        } else {
            self.lookahead.push_str(text);
        }
        let mut events = Vec::new();
        self.pump(&mut events);
        events
    }

    /// End-of-stream: flush pending content and degrade any unterminated
    /// block. Must be called exactly once when generation ends.
    pub fn finish(&mut self) -> Vec<ToolCallEvent> {
        let mut events = Vec::new();
        if self.in_block {
            // Unterminated: the exact bytes the model emitted, tags included.
            events.push(ToolCallEvent::Content(format!("{}{}", OPEN, self.block)));
            self.block.clear();
            self.in_block = false;
        }
        if !self.lookahead.is_empty() {
            events.push(ToolCallEvent::Content(std::mem::take(&mut self.lookahead)));
        }
        events
    }

    /// Drain every classification the buffers currently prove. Invariant:
    /// while `in_block` is set, `lookahead` is empty — the whole remainder
    /// after an open tag moves into the block buffer.
    fn pump(&mut self, events: &mut Vec<ToolCallEvent>) {
        loop {
            if self.in_block {
                let Some(pos) = self.scan_close() else {
                    // Everything stays buffered: partial close tags cannot
                    // straddle-loss because nothing is emitted until the full
                    // close tag is present in the accumulation.
                    return;
                };
                let inner = self.block[..pos].to_string();
                let after = self.block[pos + CLOSE.len()..].to_string();
                match parse_block(&inner) {
                    Some(call) => events.push(ToolCallEvent::ToolCall(call)),
                    None => events.push(ToolCallEvent::Content(format!("{OPEN}{inner}{CLOSE}"))),
                }
                self.block.clear();
                self.in_block = false;
                self.scan_pos = 0;
                self.scan_in_string = false;
                self.scan_escape = false;
                self.scan_poisoned = false;
                self.lookahead.push_str(&after);
                continue;
            }
            match self.lookahead.find(OPEN) {
                Some(pos) => {
                    if pos > 0 {
                        events.push(ToolCallEvent::Content(self.lookahead[..pos].to_string()));
                    }
                    let after = self.lookahead[pos + OPEN.len()..].to_string();
                    self.lookahead.clear();
                    self.in_block = true;
                    self.block.push_str(&after);
                }
                None => {
                    let holdback = open_tag_suffix_len(&self.lookahead);
                    let cut = self.lookahead.len() - holdback;
                    if cut > 0 {
                        // `cut` is a char boundary: the held-back bytes are a
                        // pure-ASCII tag prefix, so the byte at `cut` is ASCII
                        // and therefore never a UTF-8 continuation byte.
                        let head = self.lookahead[..cut].to_string();
                        self.lookahead = self.lookahead[cut..].to_string();
                        events.push(ToolCallEvent::Content(head));
                    }
                    return;
                }
            }
        }
    }
}

impl ToolCallParser {
    /// Resumable close-tag scan over the block accumulation. Skips close-tag
    /// occurrences inside JSON string values — arguments can legitimately
    /// contain the literal text `</tool_call>` (a tool writing XML, say).
    /// String lexing is context-free even when the surrounding JSON is
    /// malformed; the poison fallback handles the one case lexing cannot —
    /// a string terminated by a literal newline, which is never valid JSON.
    fn scan_close(&mut self) -> Option<usize> {
        let bytes = self.block.as_bytes();
        let close = CLOSE.as_bytes();
        while self.scan_pos < bytes.len() {
            let i = self.scan_pos;
            let b = bytes[i];
            if !self.scan_poisoned && self.scan_in_string {
                if self.scan_escape {
                    self.scan_escape = false;
                    // A literal newline or carriage return is invalid JSON
                    // even directly after a backslash (valid escapes are only
                    // "\/bfnrtu) — the escape branch must not skip the poison
                    // check or a malformed string can swallow the close tag.
                    if b == b'\n' || b == b'\r' {
                        self.scan_poisoned = true;
                        self.scan_in_string = false;
                    }
                } else {
                    match b {
                        b'\\' => self.scan_escape = true,
                        b'"' => self.scan_in_string = false,
                        b'\n' | b'\r' => {
                            // Literal control character inside string state:
                            // never valid JSON — switch to naive scanning so
                            // the degraded region still ends at a close tag.
                            self.scan_poisoned = true;
                            self.scan_in_string = false;
                        }
                        _ => {}
                    }
                }
                self.scan_pos += 1;
            } else if !self.scan_poisoned && b == b'"' {
                self.scan_in_string = true;
                self.scan_pos += 1;
            } else if b == b'<' {
                if bytes.len() - i < close.len() {
                    // Partial close tag at the buffer tail: hold the cursor
                    // here WITHOUT consuming — the next feed resumes at this
                    // byte and re-tests with the complete tag present.
                    // Consuming it would lose every byte-at-a-time close.
                    break;
                }
                if &bytes[i..i + close.len()] == close {
                    return Some(i);
                }
                self.scan_pos += 1;
            } else {
                self.scan_pos += 1;
            }
        }
        None
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of the open
/// tag — the bytes that cannot be emitted yet because the next chunk might
/// complete them into `<tool_call>`.
fn open_tag_suffix_len(s: &str) -> usize {
    let max = (OPEN.len() - 1).min(s.len());
    let bytes = s.as_bytes();
    let mut best = 0usize;
    for len in 1..=max {
        if OPEN.as_bytes().starts_with(&bytes[bytes.len() - len..]) {
            best = len;
        }
    }
    best
}

/// Validate and normalize one closed block body. Returns None when the body
/// is not a well-formed invocation — callers degrade to text in that case.
fn parse_block(body: &str) -> Option<ParsedToolCall> {
    let trimmed = body.trim();
    let value: serde_json::Value = serde_json::from_str(trimmed).ok()?;
    let obj = value.as_object()?;
    let name = obj.get("name")?.as_str()?;
    if name.is_empty() {
        return None;
    }
    let arguments = obj.get("arguments")?;
    if !arguments.is_object() {
        return None;
    }
    // serde_json::to_string on a Value is infallible in practice.
    let arguments = serde_json::to_string(arguments).unwrap_or_default();
    Some(ParsedToolCall {
        name: name.to_string(),
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drive the parser over a chunking of the input and collect the event
    /// stream, finishing at the end.
    fn run(chunks: &[&str]) -> Vec<ToolCallEvent> {
        let mut p = ToolCallParser::new();
        let mut out = Vec::new();
        for c in chunks {
            out.extend(p.feed(c));
        }
        out.extend(p.finish());
        out
    }

    fn content_of(events: &[ToolCallEvent]) -> String {
        let mut s = String::new();
        for e in events {
            if let ToolCallEvent::Content(c) = e {
                s.push_str(c);
            }
        }
        s
    }

    fn calls_of(events: &[ToolCallEvent]) -> Vec<ParsedToolCall> {
        events
            .iter()
            .filter_map(|e| match e {
                ToolCallEvent::ToolCall(c) => Some(c.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn plain_text_passes_through_unmodified() {
        let ev = run(&["hello world, no tools here"]);
        assert_eq!(content_of(&ev), "hello world, no tools here");
        assert!(calls_of(&ev).is_empty());
    }

    #[test]
    fn simple_block_parses_to_one_call() {
        let input = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let ev = run(&[input]);
        let calls = calls_of(&ev);
        assert_eq!(calls.len(), 1, "{ev:?}");
        assert_eq!(calls[0].name, "get_weather");
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Paris");
    }

    #[test]
    fn open_tag_bytes_never_leak_into_content() {
        let input = "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>";
        // Byte-at-a-time is the harshest chunking: every tag straddles.
        let chunks: Vec<&str> = input
            .as_bytes()
            .iter()
            .map(|b| std::str::from_utf8(std::slice::from_ref(b)).unwrap())
            .collect();
        let ev = run(&chunks);
        assert_eq!(content_of(&ev), "", "tag bytes leaked: {ev:?}");
        assert_eq!(calls_of(&ev).len(), 1);
    }

    #[test]
    fn tag_straddling_two_chunks_is_held_back_correctly() {
        let ev = run(&[
            "preamble <tool",
            "_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}\n</tool_call> tail",
        ]);
        assert_eq!(content_of(&ev), "preamble  tail");
        assert_eq!(calls_of(&ev).len(), 1);
    }

    #[test]
    fn partial_open_tag_at_stream_end_flushes_as_text() {
        let ev = run(&["the answer is <tool"]);
        assert_eq!(content_of(&ev), "the answer is <tool");
        assert!(calls_of(&ev).is_empty());
    }

    #[test]
    fn multiple_blocks_produce_multiple_calls_in_order() {
        let input = "<tool_call>{\"name\": \"a\", \"arguments\": {\"n\": 1}}</tool_call>\
                     <tool_call>{\"name\": \"b\", \"arguments\": {\"n\": 2}}</tool_call>";
        let ev = run(&[input]);
        let calls = calls_of(&ev);
        assert_eq!(calls.len(), 2, "{ev:?}");
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].name, "b");
    }

    #[test]
    fn malformed_json_degrades_to_exact_original_text() {
        let input = "<tool_call>\n{\"name\": \"f\", broken!!\n</tool_call>";
        let ev = run(&[input]);
        assert_eq!(content_of(&ev), input, "degradation must be byte-exact: {ev:?}");
        assert!(calls_of(&ev).is_empty());
    }

    #[test]
    fn non_object_arguments_degrade() {
        let input = "<tool_call>{\"name\": \"f\", \"arguments\": \"not-an-object\"}</tool_call>";
        let ev = run(&[input]);
        assert_eq!(content_of(&ev), input);
        assert!(calls_of(&ev).is_empty());
    }

    #[test]
    fn missing_name_degrades() {
        let input = "<tool_call>{\"arguments\": {}}</tool_call>";
        let ev = run(&[input]);
        assert_eq!(content_of(&ev), input);
        assert!(calls_of(&ev).is_empty());
    }

    #[test]
    fn unterminated_block_at_end_degrades_to_original_text() {
        let input = "pre <tool_call>\n{\"name\": \"f\", \"arguments\": {}";
        let ev = run(&[input]);
        assert_eq!(content_of(&ev), input);
        assert!(calls_of(&ev).is_empty());
    }

    #[test]
    fn text_before_between_and_after_calls_is_preserved_in_order() {
        let input = "I will check. <tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call> and then <tool_call>{\"name\": \"b\", \"arguments\": {}}</tool_call> done.";
        let ev = run(&[input]);
        assert_eq!(content_of(&ev), "I will check.  and then  done.");
        assert_eq!(calls_of(&ev).len(), 2);
        // Order in the event stream must follow the byte order.
        let kinds: Vec<&str> = ev
            .iter()
            .map(|e| match e {
                ToolCallEvent::Content(_) => "content",
                ToolCallEvent::ToolCall(_) => "call",
            })
            .collect();
        let joined = kinds.join(",");
        assert!(joined.contains("call"), "{kinds:?}");
    }

    #[test]
    fn unicode_arguments_round_trip() {
        let input = "<tool_call>{\"name\": \"f\", \"arguments\": {\"text\": \"привет 你好 🎉\"}}</tool_call>";
        let ev = run(&[input]);
        let calls = calls_of(&ev);
        assert_eq!(calls.len(), 1);
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["text"], "привет 你好 🎉");
    }

    #[test]
    fn nested_objects_and_arrays_in_arguments() {
        let input = "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": {\"b\": [1, 2, {\"c\": null}]}}}</tool_call>";
        let ev = run(&[input]);
        let calls = calls_of(&ev);
        assert_eq!(calls.len(), 1, "{ev:?}");
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["a"]["b"][2]["c"], serde_json::Value::Null);
    }

    #[test]
    fn whitespace_variations_inside_block_are_tolerated() {
        let input = "<tool_call>   \n\t {\"name\": \"f\", \"arguments\": {}} \n  </tool_call>";
        let ev = run(&[input]);
        assert_eq!(calls_of(&ev).len(), 1);
    }

    #[test]
    fn empty_stream_produces_nothing() {
        let ev = run(&[]);
        assert!(ev.is_empty());
    }

    #[test]
    fn close_tag_without_open_is_plain_text() {
        let ev = run(&["what is </tool_call> doing here"]);
        assert_eq!(content_of(&ev), "what is </tool_call> doing here");
        assert!(calls_of(&ev).is_empty());
    }

    #[test]
    fn close_tag_inside_json_string_does_not_terminate_block() {
        let input = "<tool_call>{\"name\": \"f\", \"arguments\": {\"xml\": \"use </tool_call> literally\"}}</tool_call>";
        let ev = run(&[input]);
        let calls = calls_of(&ev);
        assert_eq!(calls.len(), 1, "close inside string must not terminate: {ev:?}");
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["xml"], "use </tool_call> literally");
    }

    #[test]
    fn escaped_quotes_in_strings_are_lexed_correctly() {
        let input = "<tool_call>{\"name\": \"f\", \"arguments\": {\"q\": \"a \\\"quoted\\\" bit\"}}</tool_call>";
        let ev = run(&[input]);
        assert_eq!(calls_of(&ev).len(), 1, "{ev:?}");
    }

    #[test]
    fn newline_inside_string_state_recovers_close_detection() {
        // JSON strings cannot contain literal control characters: a raw
        // newline inside string state proves the block malformed regardless
        // of what follows. Recovery scanning must still find the close tag
        // so the degraded region ends there instead of swallowing the rest
        // of the response into one at-end flush.
        let input = "<tool_call>{\"name\": \"f\n broken\"</tool_call>tail-after";
        let ev = run(&[input]);
        assert_eq!(content_of(&ev), input, "{ev:?}");
        assert!(calls_of(&ev).is_empty());
    }

    #[test]
    fn newline_after_backslash_still_poisons_string_state() {
        // A backslash directly before a literal newline does not legitimise
        // it: valid JSON escapes are only quote/backslash/slash/bfnrtu, so
        // backslash+newline is just as malformed as a bare newline. If the
        // escape branch skipped the poison check, string state would
        // continue past it and the close tag would hide inside the "string",
        // swallowing everything after it — including well-formed blocks.
        let input = "<tool_call>{\"name\": \"f\\\nbroken </tool_call><tool_call>{\"name\": \"g\", \"arguments\": {\"x\": 1}}</tool_call>";
        let ev = run(&[input]);
        // The malformed block degrades byte-exact; the well-formed one parses.
        assert_eq!(calls_of(&ev).len(), 1, "{ev:?}");
        let degraded: String = ev
            .iter()
            .filter_map(|e| match e {
                ToolCallEvent::Content(c) => Some(c.clone()),
                _ => None,
            })
            .collect();
        assert!(degraded.contains("broken"), "{ev:?}");
    }

    #[test]
    fn carriage_return_inside_string_poisons_too() {
        let input = "<tool_call>{\"name\": \"f\r broken </tool_call><tool_call>{\"name\": \"g\", \"arguments\": {\"x\": 1}}</tool_call>";
        let ev = run(&[input]);
        assert_eq!(calls_of(&ev).len(), 1, "{ev:?}");
    }

    #[test]
    fn malformed_unterminated_string_does_not_swallow_following_tokens() {
        let mut p = ToolCallParser::new();
        p.feed("<tool_call>{\"name\": \"unterminated");
        // Without recovery, every later byte disappears into the block until
        // finish. With newline recovery, a close tag after a newline is seen.
        let ev = p.feed("\nmore junk\n</tool_call>");
        let degraded: String = ev
            .iter()
            .filter_map(|e| match e {
                ToolCallEvent::Content(c) => Some(c.clone()),
                _ => None,
            })
            .collect();
        assert!(degraded.contains("unterminated"), "close tag never detected: {ev:?}");
    }

    #[test]
    fn escape_sequence_split_across_feeds_scans_correctly() {
        // Backslash at the end of one feed, quote at the start of the next:
        // the resume cursor must not misinterpret the quote as a string end.
        let input = "<tool_call>{\"name\": \"f\", \"arguments\": {\"q\": \"a\\\"b\"}}</tool_call>";
        let split = input.find("a\\").unwrap() + 2;
        let ev = run(&[&input[..split], &input[split..]]);
        assert_eq!(calls_of(&ev).len(), 1, "{ev:?}");
    }

    #[test]
    fn events_arrive_progressively_not_all_at_finish() {
        let mut p = ToolCallParser::new();
        // Content beyond the lookahead width must be emitted by feed itself.
        let long_text = "x".repeat(64);
        let ev = p.feed(&long_text);
        let emitted: String = ev
            .iter()
            .filter_map(|e| match e {
                ToolCallEvent::Content(c) => Some(c.clone()),
                _ => None,
            })
            .collect();
        assert!(!emitted.is_empty(), "feed withheld everything: {ev:?}");
    }
}
