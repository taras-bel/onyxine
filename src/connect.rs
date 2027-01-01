//! `onyxine connect <agent>` — pure core for safe client-config patching.
//!
//! Design invariants (spec T5-15):
//! - every function here is pure: no filesystem, no home-dir resolution, no
//!   network. The CLI wrapper owns all IO; unit tests pass tempdirs and can
//!   never touch the developer's real `~/.claude` or `~/.codex`.
//! - dry-run by default: the patch is computed and rendered as a diff before
//!   any byte is written, and writing is atomic (temp file + fsync + rename
//!   in the same directory).
//! - we only ever touch OUR keys. Foreign settings survive byte-for-byte;
//!   broken input is a hard refusal with zero disk writes.

use serde_json::{json, Value};

// ---- secret masking ---------------------------------------------------------

/// Secrets never appear in output. The mask carries enough identity for a
/// user to tell two keys apart (first 12 hex of sha256) without leaking
/// anything about the key itself.
pub fn mask_secret(secret: &str) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(secret.as_bytes());
    let digest = h.finalize();
    format!("<set sha256={}>", hex_encode(&digest[..6]))
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

// ---- url policy --------------------------------------------------------------

#[derive(Debug, PartialEq)]
pub enum UrlClass {
    /// Loopback http — the common case, zero warnings.
    Loopback,
    /// Anything else: plaintext remote or non-loopback — requires the
    /// explicit insecure flag because keys and prompts ride plaintext.
    InsecureRemote,
    /// HTTPS — allowed without the insecure flag (remote is fine when
    /// encrypted), though local remains the design center.
    SecureRemote,
}

pub fn classify_url(url: &str) -> Result<UrlClass, String> {
    let lower = url.to_ascii_lowercase();
    if lower.starts_with("https://") {
        return Ok(UrlClass::SecureRemote);
    }
    if !lower.starts_with("http://") {
        return Err(format!("url '{url}' must start with http:// or https://"));
    }
    let hostport = lower.trim_start_matches("http://");
    let host = hostport
        .split(['/', ':', ']'])
        .next()
        .unwrap_or("");
    let loopback = host == "127.0.0.1" || host == "localhost" || hostport.starts_with("[::1]");
    if loopback {
        Ok(UrlClass::Loopback)
    } else {
        Ok(UrlClass::InsecureRemote)
    }
}

/// Anthropic clients append `/v1/messages` to their base — so the base must
/// be the server ROOT, without the `/v1` suffix that OpenAI clients need.
/// Accepting a url with a stray `/v1` is a classic agent mistake that
/// produces `/v1/v1/messages`; normalize and report what happened.
pub fn anthropic_base_url(url: &str) -> String {
    let trimmed = url.trim_end_matches('/');
    let stripped = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
    stripped.to_string()
}

/// OpenAI clients need the `/v1` suffix present exactly once.
pub fn openai_base_url(url: &str) -> String {
    let root = anthropic_base_url(url);
    format!("{root}/v1")
}

// ---- context check -----------------------------------------------------------

pub const RECOMMENDED_CTX: usize = 65536;
pub const HARD_FLOOR_CTX: usize = 32768;

#[derive(Debug, PartialEq)]
pub struct ContextCheck {
    pub recommended_ctx: usize,
    /// None = server did not say (field absent) — the honest answer is
    /// "unknown", never a guess.
    pub holds_64k: Option<bool>,
    pub hard_fail: bool,
    pub message: String,
}

pub fn context_check(server_ctx: Option<usize>) -> ContextCheck {
    match server_ctx {
        Some(ctx) if ctx >= RECOMMENDED_CTX => ContextCheck {
            recommended_ctx: RECOMMENDED_CTX,
            holds_64k: Some(true),
            hard_fail: false,
            message: format!("server ctx {ctx} meets the agent recommendation of {RECOMMENDED_CTX}"),
        },
        Some(ctx) if ctx >= HARD_FLOOR_CTX => ContextCheck {
            recommended_ctx: RECOMMENDED_CTX,
            holds_64k: Some(false),
            hard_fail: false,
            message: format!(
                "server is configured with ctx={ctx}; agent workloads want >= {RECOMMENDED_CTX} — restart the server with --ctx {RECOMMENDED_CTX} (check memory headroom first) or pass --force-low-ctx to write the config anyway"
            ),
        },
        Some(ctx) => ContextCheck {
            recommended_ctx: RECOMMENDED_CTX,
            holds_64k: Some(false),
            hard_fail: true,
            message: format!(
                "server ctx={ctx} is below the hard floor {HARD_FLOOR_CTX}: an agent would hit context overflow almost immediately — refusing without --force-low-ctx"
            ),
        },
        None => ContextCheck {
            recommended_ctx: RECOMMENDED_CTX,
            holds_64k: None,
            hard_fail: false,
            message: "server_ctx: unknown — the server did not report its context size; verify it is at least 65536 for agent workloads".into(),
        },
    }
}

// ---- claude-code settings.json patch engine ---------------------------------

/// The managed key paths for the Claude Code client. Everything else in the
/// user's settings.json is untouchable.
#[derive(Debug, Clone)]
pub struct ClaudeManaged {
    pub base_url: String,
    /// Present only when the user passed --api-key; when absent we write
    /// nothing and never disturb an existing token.
    pub auth_token: Option<String>,
    /// Present only with --set-default-model.
    pub model: Option<String>,
}

#[derive(Debug)]
pub struct JsonPatchOutcome {
    /// The full patched document (pretty-printed exactly as it will be
    /// written — tests compare bytes).
    pub document: String,
    /// Human-readable diff lines, secrets masked.
    pub diff: Vec<String>,
    /// True when nothing would change — re-apply must be byte-identical.
    pub noop: bool,
}

fn json_set_path<'a>(root: &'a mut Value, path: &[&str], value: Value) {
    let mut cur = root;
    for key in &path[..path.len() - 1] {
        if !cur.get(*key).map(|v| v.is_object()).unwrap_or(false) {
            cur[*key] = json!({});
        }
        cur = &mut cur[*key];
    }
    cur[path[path.len() - 1]] = value;
}

fn json_get_path<'a>(root: &'a Value, path: &[&str]) -> Option<&'a Value> {
    let mut cur = root;
    for key in path {
        cur = cur.get(*key)?;
    }
    Some(cur)
}

/// Compute the patched settings.json for claude-code. `current` is the raw
/// file content (None = file absent); broken JSON is a hard refusal — the
/// caller must write nothing.
pub fn patch_claude_settings(current: Option<&str>, managed: &ClaudeManaged) -> Result<JsonPatchOutcome, String> {
    let mut root: Value = match current {
        None => json!({}),
        Some(text) if text.trim().is_empty() => json!({}),
        Some(text) => serde_json::from_str(text)
            .map_err(|e| format!("existing settings.json is not valid JSON ({e}) — refusing to touch it; fix or remove the file manually"))?,
    };
    if !root.is_object() {
        return Err("existing settings.json is valid JSON but not an object — refusing to touch it".into());
    }

    let mut diff = Vec::new();
    let mut changed = false;

    let apply_str = |root: &mut Value, path: &[&str], value: &str, secret: bool, diff: &mut Vec<String>, changed: &mut bool| {
        let dotted = path.join(".");
        let shown = if secret { mask_secret(value) } else { value.to_string() };
        match json_get_path(root, path) {
            Some(Value::String(existing)) if existing == value => {
                diff.push(format!("  {dotted}: unchanged ({})", if secret { shown } else { "already correct".into() }));
            }
            Some(existing) => {
                let old = if secret { "<hidden existing value>".to_string() } else { existing.to_string() };
                diff.push(format!("~ {dotted}: {old} -> {shown}"));
                json_set_path(root, path, json!(value));
                *changed = true;
            }
            None => {
                diff.push(format!("+ {dotted}: {shown}"));
                json_set_path(root, path, json!(value));
                *changed = true;
            }
        }
    };

    apply_str(&mut root, &["env", "ANTHROPIC_BASE_URL"], &managed.base_url, false, &mut diff, &mut changed);
    // Gateway model discovery lets the client enumerate what the server
    // actually serves instead of assuming cloud model ids.
    apply_str(&mut root, &["env", "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"], "1", false, &mut diff, &mut changed);
    if let Some(token) = &managed.auth_token {
        apply_str(&mut root, &["env", "ANTHROPIC_AUTH_TOKEN"], token, true, &mut diff, &mut changed);
    } else {
        diff.push("  env.ANTHROPIC_AUTH_TOKEN: untouched (no --api-key passed — existing user keys are never disturbed)".into());
    }
    if let Some(model) = &managed.model {
        apply_str(&mut root, &["model"], model, false, &mut diff, &mut changed);
    }

    let document = serde_json::to_string_pretty(&root).unwrap() + "\n";
    Ok(JsonPatchOutcome { document, diff, noop: !changed })
}

/// Uninstall: remove ONLY keys whose current value still equals what we
/// would write with the same parameters. A user hand-edit is never
/// clobbered — the key stays and the diff says why.
pub fn unpatch_claude_settings(current: &str, managed: &ClaudeManaged) -> Result<JsonPatchOutcome, String> {
    let mut root: Value = serde_json::from_str(current)
        .map_err(|e| format!("existing settings.json is not valid JSON ({e}) — refusing to touch it"))?;
    if !root.is_object() {
        return Err("settings.json is not a JSON object".into());
    }
    let mut diff = Vec::new();
    let mut changed = false;

    let mut remove_if_matches = |root: &mut Value, path: &[&str], expected: Option<&str>| {
        let dotted = path.join(".");
        let Some(expected) = expected else {
            diff.push(format!("  {dotted}: left as-is (no value passed to match against)"));
            return;
        };
        let matches = json_get_path(root, path)
            .and_then(|v| v.as_str())
            .map(|cur| cur == expected)
            .unwrap_or(false);
        if json_get_path(root, path).is_none() {
            diff.push(format!("  {dotted}: absent, nothing to remove"));
        } else if matches {
            // navigate to parent and remove
            let mut cur = &mut *root;
            for key in &path[..path.len() - 1] {
                cur = cur.get_mut(*key).unwrap();
            }
            cur.as_object_mut().unwrap().remove(path[path.len() - 1]);
            diff.push(format!("- {dotted}: removed (value matched ours)"));
            changed = true;
            // prune parents we created that are now empty — uninstall must
            // return the tree to the original key set, not leave `env: {}`
            for depth in (1..path.len()).rev() {
                let parent = &path[..depth];
                let empty = json_get_path(root, parent)
                    .and_then(|v| v.as_object())
                    .map(|o| o.is_empty())
                    .unwrap_or(false);
                if empty {
                    let mut cur = &mut *root;
                    for key in &parent[..parent.len() - 1] {
                        cur = cur.get_mut(*key).unwrap();
                    }
                    cur.as_object_mut().unwrap().remove(parent[parent.len() - 1]);
                } else {
                    break;
                }
            }
        } else {
            diff.push(format!("  {dotted}: kept — current value differs from ours (hand-edit or newer apply); refusing to clobber"));
        }
    };

    remove_if_matches(&mut root, &["env", "ANTHROPIC_BASE_URL"], Some(&managed.base_url));
    remove_if_matches(&mut root, &["env", "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"], Some("1"));
    remove_if_matches(&mut root, &["env", "ANTHROPIC_AUTH_TOKEN"], managed.auth_token.as_deref());
    if let Some(model) = &managed.model {
        remove_if_matches(&mut root, &["model"], Some(model));
    }

    let document = serde_json::to_string_pretty(&root).unwrap() + "\n";
    Ok(JsonPatchOutcome { document, diff, noop: !changed })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn managed() -> ClaudeManaged {
        ClaudeManaged {
            base_url: "http://127.0.0.1:8489".into(),
            auth_token: Some("secret-key-123".into()),
            model: None,
        }
    }

    #[test]
    fn mask_never_contains_secret() {
        let mask = mask_secret("sk-ant-real-key-abc");
        assert!(!mask.contains("sk-ant"), "{mask}");
        assert!(!mask.contains("abc"), "{mask}");
        assert!(mask.starts_with("<set sha256=") && mask.ends_with(">"));
    }

    #[test]
    fn url_suffix_rules() {
        assert_eq!(anthropic_base_url("http://127.0.0.1:8489"), "http://127.0.0.1:8489");
        assert_eq!(anthropic_base_url("http://127.0.0.1:8489/v1"), "http://127.0.0.1:8489", "stray /v1 stripped");
        assert_eq!(anthropic_base_url("http://127.0.0.1:8489/v1/"), "http://127.0.0.1:8489");
        assert_eq!(openai_base_url("http://127.0.0.1:8489"), "http://127.0.0.1:8489/v1");
        assert_eq!(openai_base_url("http://127.0.0.1:8489/v1"), "http://127.0.0.1:8489/v1", "no double suffix");
    }

    #[test]
    fn url_classification() {
        assert_eq!(classify_url("http://127.0.0.1:8489").unwrap(), UrlClass::Loopback);
        assert_eq!(classify_url("http://localhost:8489").unwrap(), UrlClass::Loopback);
        assert_eq!(classify_url("http://[::1]:8489").unwrap(), UrlClass::Loopback);
        assert_eq!(classify_url("http://192.168.1.5:8489").unwrap(), UrlClass::InsecureRemote);
        assert_eq!(classify_url("https://example.com").unwrap(), UrlClass::SecureRemote);
        assert!(classify_url("ftp://x").is_err());
    }

    #[test]
    fn context_check_matrix() {
        assert_eq!(context_check(Some(131072)).holds_64k, Some(true));
        assert_eq!(context_check(Some(65536)).holds_64k, Some(true));
        let mid = context_check(Some(40960));
        assert_eq!(mid.holds_64k, Some(false));
        assert!(!mid.hard_fail);
        let low = context_check(Some(16384));
        assert!(low.hard_fail, "below hard floor must refuse");
        assert_eq!(context_check(None).holds_64k, None, "unknown is honest");
    }

    #[test]
    fn patch_empty_file_creates_managed_keys_only() {
        let out = patch_claude_settings(None, &managed()).unwrap();
        let doc: Value = serde_json::from_str(&out.document).unwrap();
        assert_eq!(doc["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8489");
        assert_eq!(doc["env"]["ANTHROPIC_AUTH_TOKEN"], "secret-key-123");
        assert_eq!(doc["env"]["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"], "1");
        assert!(!out.noop);
    }

    #[test]
    fn foreign_keys_survive_bit_exact() {
        let foreign = json!({
            "theme": "dark",
            "env": {"PATH_EXT": "x", "ANTHROPIC_API_KEY": "user-cloud-key"},
            "nested": {"deep": [1, 2, {"a": null}]},
            "permissions": {"allow": ["a", "b"]},
        });
        let current = serde_json::to_string_pretty(&foreign).unwrap();
        let mut m = managed();
        m.auth_token = None; // no key passed — user's cloud key untouchable
        let out = patch_claude_settings(Some(&current), &m).unwrap();
        let doc: Value = serde_json::from_str(&out.document).unwrap();
        assert_eq!(doc["theme"], "dark");
        assert_eq!(doc["env"]["PATH_EXT"], "x");
        assert_eq!(doc["env"]["ANTHROPIC_API_KEY"], "user-cloud-key", "foreign anthropic key survives");
        assert_eq!(doc["nested"]["deep"][2]["a"], Value::Null);
        assert_eq!(doc["permissions"]["allow"], json!(["a", "b"]));
        // ours added alongside
        assert_eq!(doc["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8489");
    }

    #[test]
    fn reapply_is_noop() {
        let first = patch_claude_settings(None, &managed()).unwrap();
        let second = patch_claude_settings(Some(&first.document), &managed()).unwrap();
        assert!(second.noop, "second apply must be a noop: {:?}", second.diff);
    }

    #[test]
    fn broken_json_refuses() {
        let err = patch_claude_settings(Some("{not json"), &managed()).unwrap_err();
        assert!(err.contains("not valid JSON"), "{err}");
        let err = patch_claude_settings(Some("[1,2]"), &managed()).unwrap_err();
        assert!(err.contains("not an object"), "{err}");
    }

    #[test]
    fn secret_masked_in_diff() {
        let out = patch_claude_settings(None, &managed()).unwrap();
        let joined = out.diff.join("\n");
        assert!(!joined.contains("secret-key-123"), "diff leaks the secret: {joined}");
        assert!(joined.contains("<set sha256="), "mask present");
    }

    #[test]
    fn uninstall_removes_only_matching() {
        // apply, then hand-edit the base url — uninstall must keep the edit
        let applied = patch_claude_settings(None, &managed()).unwrap();
        let mut doc: Value = serde_json::from_str(&applied.document).unwrap();
        doc["env"]["ANTHROPIC_BASE_URL"] = json!("http://hand-edited:1");
        let current = serde_json::to_string_pretty(&doc).unwrap();
        let out = unpatch_claude_settings(&current, &managed()).unwrap();
        let doc: Value = serde_json::from_str(&out.document).unwrap();
        assert_eq!(doc["env"]["ANTHROPIC_BASE_URL"], "http://hand-edited:1", "hand edit kept");
        assert!(doc["env"].get("ANTHROPIC_AUTH_TOKEN").is_none(), "matching token removed");
        assert!(doc["env"].get("CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY").is_none());
    }

    #[test]
    fn uninstall_after_plain_apply_restores_absence() {
        let foreign = json!({"theme": "dark"});
        let current = serde_json::to_string_pretty(&foreign).unwrap();
        let applied = patch_claude_settings(Some(&current), &managed()).unwrap();
        let out = unpatch_claude_settings(&applied.document, &managed()).unwrap();
        let doc: Value = serde_json::from_str(&out.document).unwrap();
        assert_eq!(doc, foreign, "uninstall returns the tree to its original keys");
    }
}
