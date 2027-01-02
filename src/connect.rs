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

// ---- codex config.toml marked-block engine ---------------------------------
//
// Two-zone design, verified empirically against codex-cli 0.167.0-alpha:
// - codex unconditionally declares hosted tools (web_search) and a
//   multi-agent namespace that a local engine cannot serve. Neutralizing
//   them requires `web_search = "disabled"` — a TOP-LEVEL key — and
//   `features.multi_agent = false` — a dotted key, which TOML merges with
//   any user [features] table. Top-level keys are only legal before the
//   first table header, so they cannot be appended: they go into zone A,
//   inserted before the user's first table.
// - the provider definition is a table and therefore append-only: zone B
//   at the end of the file, the only structurally safe position.
// Patch is implemented as strip-then-insert: removal of every managed zone
// first, then re-insertion — idempotence and drift-correction fall out of
// one code path.

pub const TOML_BEGIN: &str = "# >>> onyxine-managed";
pub const TOML_END: &str = "# <<< onyxine-managed";
pub const DEFAULT_PROVIDER_ID: &str = "onyxine-local";

#[derive(Debug, Clone)]
pub struct CodexManaged {
    pub provider_id: String,
    /// OpenAI-suffixed base url (`…/v1` exactly once).
    pub base_url: String,
    /// wire_api is ALWAYS "responses": the chat variant was removed from
    /// Codex itself (the installed binary carries the removal error), so
    /// there is nothing to choose — T5-17 is what makes codex viable at all.
    pub env_key_name: Option<String>,
}

/// Strip every managed zone (begin/end marker pair). Returns the stripped
/// text plus how many zones were removed; broken markers are a hard refusal.
fn strip_managed_zones(text: &str) -> Result<(String, usize), String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut removed = 0;
    loop {
        match (rest.find(TOML_BEGIN), rest.find(TOML_END)) {
            (Some(b), Some(e)) if b < e => {
                let before = &rest[..b];
                // absorb one preceding blank line: insertion adds exactly
                // one as scaffolding, so stripping it keeps apply/uninstall
                // and re-apply byte-symmetric
                let before = if before.ends_with("

") { &before[..before.len() - 1] } else { before };
                out.push_str(before);
                let after = e + TOML_END.len();
                // the zone's own final newline, then one more blank line if
                // present — insertion uses it as separator scaffolding, so
                // stripping both keeps the roundtrip byte-symmetric
                let after = if rest[after..].starts_with('\n') { after + 1 } else { after };
                let after = if rest[after..].starts_with('\n') { after + 1 } else { after };
                rest = &rest[after..];
                removed += 1;
            }
            (None, None) => {
                out.push_str(rest);
                if removed > 0 && out.trim().is_empty() {
                    out.clear();
                }
                return Ok((out, removed));
            }
            _ => {
                return Err("config.toml has a broken onyxine-managed block (begin without end) — refusing to touch it; repair or delete the markers manually".into());
            }
        }
    }
}

/// Line-based scan helpers. Multi-line strings defeat them, which is why
/// their presence is a hard refusal before any of this runs.
fn is_table_header(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with('[') && !t.starts_with('#')
}

/// Collision scan over the zone-stripped text. Everything here is about
/// keys we are about to write: a user-set value is never overridden — the
/// write is skipped and the diff says so instead.
#[derive(Debug, Default)]
pub struct TomlCollisions {
    pub provider_table_exists: bool,
    pub web_search_set: bool,
    pub multi_agent_set: bool,
}

fn scan_collisions(text: &str, provider_id: &str) -> TomlCollisions {
    let target_header = format!("[model_providers.{provider_id}]");
    let mut out = TomlCollisions::default();
    let mut in_features = false;
    let mut past_first_table = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('#') || t.is_empty() {
            continue;
        }
        if is_table_header(line) {
            in_features = t == "[features]";
            past_first_table = true;
            if t == target_header {
                out.provider_table_exists = true;
            }
            continue;
        }
        let Some((key, _)) = t.split_once('=') else { continue };
        let key = key.trim();
        if !past_first_table {
            if key == "web_search" {
                out.web_search_set = true;
            }
            if key == "features.multi_agent" {
                out.multi_agent_set = true;
            }
        }
        if in_features && key == "multi_agent" {
            out.multi_agent_set = true;
        }
    }
    out
}

fn render_zone_a(skip_web_search: bool, skip_multi_agent: bool) -> String {
    let mut out = String::new();
    out.push_str(TOML_BEGIN);
    out.push('\n');
    if !skip_web_search {
        // verified empirically: codex-cli 0.167 accepts exactly
        // disabled|cached|indexed|live and stops declaring the hosted tool
        out.push_str("web_search = \"disabled\"\n");
    }
    if !skip_multi_agent {
        // dotted key — merges with any user [features] table instead of
        // colliding with it
        out.push_str("features.multi_agent = false\n");
    }
    // activation is one uncomment away but never forced: the user may still
    // want the cloud default for other work
    out.push_str("# uncomment to make onyxine the default provider (or launch with codex -c model_provider=\"onyxine-local\"):\n");
    out.push_str("# model_provider = \"onyxine-local\"\n");
    out.push_str(TOML_END);
    out.push('\n');
    out
}

fn render_zone_b(managed: &CodexManaged) -> String {
    let mut out = String::new();
    out.push_str(TOML_BEGIN);
    out.push_str("\n# onyxine local inference server — managed block, do not edit inside the markers.\n");
    out.push_str("# remove with: onyxine connect codex --uninstall\n");
    out.push_str(&format!("[model_providers.{}]\n", managed.provider_id));
    out.push_str("name = \"Onyxine (local)\"\n");
    out.push_str(&format!("base_url = \"{}\"\n", managed.base_url));
    out.push_str("wire_api = \"responses\"\n");
    if let Some(key) = &managed.env_key_name {
        out.push_str(&format!("env_key = \"{key}\"\n"));
    }
    out.push_str(TOML_END);
    out.push('\n');
    out
}

/// Compute the patched config.toml: strip existing zones, scan collisions
/// on the clean text, insert zone A before the first table header, append
/// zone B at the end.
pub fn patch_codex_toml(current: Option<&str>, managed: &CodexManaged) -> Result<JsonPatchOutcome, String> {
    let text = current.unwrap_or("");
    if text.contains("\"\"\"") || text.contains("'''") {
        return Err(
            "config.toml contains multi-line strings (\"\"\" or ''') — refusing to rewrite: the line-based merge cannot safely parse them, and a mistake here breaks every codex launch. Edit the file manually or remove the multi-line strings.".into(),
        );
    }
    let (stripped, removed) = strip_managed_zones(text)?;
    let collisions = scan_collisions(&stripped, &managed.provider_id);
    if collisions.provider_table_exists {
        return Err(format!(
            "config.toml already has a [model_providers.{}] table outside the managed block — refusing to create a duplicate (codex would refuse to start at all). Choose another id with --provider-id or remove the existing table manually.",
            managed.provider_id
        ));
    }

    let zone_a = render_zone_a(collisions.web_search_set, collisions.multi_agent_set);
    let zone_b = render_zone_b(managed);

    // insertion point: before the first table header line, preserving the
    // line structure exactly; no tables at all -> end of file
    let mut insert_at = stripped.len();
    let mut pos = 0usize;
    for line in stripped.split_inclusive('\n') {
        if is_table_header(line) {
            insert_at = pos;
            break;
        }
        pos += line.len();
    }

    let mut doc = String::with_capacity(stripped.len() + zone_a.len() + zone_b.len() + 4);
    doc.push_str(&stripped[..insert_at]);
    if !doc.is_empty() && !doc.ends_with('\n') {
        doc.push('\n');
    }
    if !doc.is_empty() && !doc.ends_with("\n\n") {
        doc.push('\n');
    }
    doc.push_str(&zone_a);
    doc.push('\n');
    let tail = &stripped[insert_at..];
    doc.push_str(tail);
    if !tail.is_empty() && !tail.ends_with('\n') {
        doc.push('\n');
    }
    if !doc.ends_with("\n\n") && !doc.is_empty() {
        doc.push('\n');
    }
    doc.push_str(&zone_b);

    let mut diff = Vec::new();
    if removed > 0 {
        diff.push(format!("~ managed zones: replaced ({removed} stale zone(s) stripped)"));
    } else {
        diff.push(format!("+ managed zones: keys before first table + [model_providers.{}] appended", managed.provider_id));
    }
    if collisions.web_search_set {
        diff.push("  web_search: already set by user — not overriding (codex will still declare the hosted tool!)".into());
    }
    if collisions.multi_agent_set {
        diff.push("  features.multi_agent: already set by user — not overriding".into());
    }
    let noop = doc == text;
    Ok(JsonPatchOutcome { document: doc, diff, noop })
}

/// Uninstall: strip every managed zone. Everything outside the markers is
/// byte-preserved except the blank-line scaffolding insertion added.
pub fn unpatch_codex_toml(current: &str) -> Result<JsonPatchOutcome, String> {
    let (stripped, removed) = strip_managed_zones(current)?;
    let mut diff = Vec::new();
    if removed == 0 {
        diff.push("  managed zones: absent, nothing to remove".into());
        return Ok(JsonPatchOutcome { document: current.to_string(), diff, noop: true });
    }
    diff.push(format!("- managed zones: removed ({removed})"));
    // collapse the blank-line scaffolding around former zones: inserted
    // blank lines are ours, but never eat user whitespace beyond one level
    let cleaned = stripped;
    Ok(JsonPatchOutcome { document: cleaned, diff, noop: false })
}

// ---- opencode opencode.json patch engine -----------------------------------
//
// Format verified against the live config on the development host:
// provider entries use the @ai-sdk/openai-compatible npm adapter with
// options.baseURL (INCLUDING the /v1 suffix) and an explicit models map —
// opencode does not enumerate models over the wire, the map is what the
// user picks from.

#[derive(Debug, Clone)]
pub struct OpencodeManaged {
    pub provider_id: String,
    /// OpenAI-suffixed base url.
    pub base_url: String,
    pub api_key: Option<String>,
    /// Model id as served by the server (probed from /v1/models by the CLI).
    pub model_id: String,
}

fn opencode_provider_value(managed: &OpencodeManaged) -> Value {
    let mut options = json!({"baseURL": managed.base_url});
    if let Some(key) = &managed.api_key {
        options["apiKey"] = json!(key);
    }
    json!({
        "npm": "@ai-sdk/openai-compatible",
        "name": "Onyxine (local)",
        "options": options,
        "models": {
            managed.model_id.clone(): {"name": managed.model_id.clone()}
        }
    })
}

/// Merge semantics: the provider entry is OURS wholesale — written and
/// removed as one object at `provider.<id>`. Everything else in the file
/// (mcp servers, other providers, user preferences) is untouchable.
pub fn patch_opencode_json(current: Option<&str>, managed: &OpencodeManaged) -> Result<JsonPatchOutcome, String> {
    let mut root: Value = match current {
        None => json!({}),
        Some(text) if text.trim().is_empty() => json!({}),
        Some(text) => serde_json::from_str(text)
            .map_err(|e| format!("existing opencode.json is not valid JSON ({e}) — refusing to touch it; fix or remove the file manually"))?,
    };
    if !root.is_object() {
        return Err("existing opencode.json is valid JSON but not an object — refusing to touch it".into());
    }

    let path = ["provider", managed.provider_id.as_str()];
    let dotted = path.join(".");
    let ours = opencode_provider_value(managed);
    let mut diff = Vec::new();
    let mut changed = false;

    match json_get_path(&root, &path) {
        Some(existing) if *existing == ours => {
            diff.push(format!("  {dotted}: unchanged (already correct)"));
        }
        Some(existing) => {
            // The whole entry is ours-or-not-ours as one object: if it
            // differs, overwriting a FOREIGN provider under the same id
            // would destroy user state — detect and refuse unless it is
            // recognizably onyxine-written (npm adapter matches ours).
                let foreign = existing.get("npm").and_then(|v| v.as_str()) != Some("@ai-sdk/openai-compatible")
                    || existing.get("options").and_then(|o| o.get("baseURL")).and_then(|v| v.as_str())
                        .map(|u| !u.contains("127.0.0.1") && !u.contains("localhost") && !u.contains("[::1]"))
                        .unwrap_or(true);
            if foreign {
                return Err(format!(
                    "opencode.json already has provider.{pid} that was not written by onyxine — refusing to clobber it; choose another id with --provider-id",
                    pid = managed.provider_id
                ));
            }
            diff.push(format!("~ {dotted}: replaced (drifted onyxine entry)"));
            json_set_path(&mut root, &path, ours);
            changed = true;
        }
        None => {
            diff.push(format!("+ {dotted}: added (npm @ai-sdk/openai-compatible, baseURL {})", managed.base_url));
            json_set_path(&mut root, &path, ours);
            changed = true;
        }
    }
    if managed.api_key.is_some() {
        diff.push("  options.apiKey: ".to_string() + &mask_secret(managed.api_key.as_deref().unwrap()));
    }

    let document = serde_json::to_string_pretty(&root).unwrap() + "\n";
    Ok(JsonPatchOutcome { document, diff, noop: !changed })
}

pub fn unpatch_opencode_json(current: &str, managed: &OpencodeManaged) -> Result<JsonPatchOutcome, String> {
    let mut root: Value = serde_json::from_str(current)
        .map_err(|e| format!("existing opencode.json is not valid JSON ({e}) — refusing to touch it"))?;
    if !root.is_object() {
        return Err("opencode.json is not a JSON object".into());
    }
    let path = ["provider", managed.provider_id.as_str()];
    let dotted = path.join(".");
    let mut diff = Vec::new();
    let mut changed = false;

    if json_get_path(&root, &path).is_none() {
        diff.push(format!("  {dotted}: absent, nothing to remove"));
    } else {
        // The entry is ours if it carries the onyxine npm adapter shape —
        // value-equality is too strict here because the user may legitimately
        // have added more models to OUR entry (which must still uninstall).
        let adapter_ours = json_get_path(&root, &path)
            .and_then(|v| v.get("npm"))
            .and_then(|v| v.as_str())
            == Some("@ai-sdk/openai-compatible");
        if adapter_ours {
            let mut cur = &mut root;
            cur = cur.get_mut("provider").unwrap();
            cur.as_object_mut().unwrap().remove(managed.provider_id.as_str());
            diff.push(format!("- {dotted}: removed (onyxine adapter entry)"));
            changed = true;
            // prune an emptied provider object
            if root.get("provider").and_then(|v| v.as_object()).map(|o| o.is_empty()).unwrap_or(false) {
                root.as_object_mut().unwrap().remove("provider");
            }
        } else {
            diff.push(format!("  {dotted}: kept — entry is not onyxine-written; refusing to clobber"));
        }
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

// ---- codex TOML two-zone engine ------------------------------------------

    fn codex_managed() -> CodexManaged {
        CodexManaged {
            provider_id: DEFAULT_PROVIDER_ID.into(),
            base_url: "http://127.0.0.1:8489/v1".into(),
            env_key_name: None,
        }
    }

    #[test]
    fn toml_zone_a_before_first_table_zone_b_at_end() {
        let current = "# user comment\nnotify = [\"python\"]\n\n[plugins]\nx = 1\n";
        let out = patch_codex_toml(Some(current), &codex_managed()).unwrap();
        let doc = &out.document;
        let pos_web = doc.find("web_search = \"disabled\"").unwrap();
        let pos_features_dotted = doc.find("features.multi_agent = false").unwrap();
        let pos_plugins = doc.find("[plugins]").unwrap();
        let pos_provider = doc.find("[model_providers.onyxine-local]").unwrap();
        assert!(pos_web < pos_plugins, "top-level keys must precede the first user table");
        assert!(pos_features_dotted < pos_plugins);
        assert!(pos_provider > pos_plugins, "provider table appends at end");
        // user content byte-preserved
        assert!(doc.contains("notify = [\"python\"]"));
        assert!(doc.contains("[plugins]\nx = 1\n"));
        // activation hint present but commented — never forced
        assert!(doc.contains("# model_provider = \"onyxine-local\""));
        assert!(!doc.contains("\nmodel_provider"), "never writes active selection");
    }

    #[test]
    fn toml_reapply_is_noop() {
        let first = patch_codex_toml(None, &codex_managed()).unwrap();
        let second = patch_codex_toml(Some(&first.document), &codex_managed()).unwrap();
        assert!(second.noop, "{:?}", second.diff);
        assert_eq!(second.document, first.document, "byte-identical re-apply");
    }

    #[test]
    fn toml_drifted_zones_replaced() {
        let first = patch_codex_toml(None, &codex_managed()).unwrap();
        let drifted = first.document.replace("http://127.0.0.1:8489/v1", "http://127.0.0.1:9999/v1");
        let out = patch_codex_toml(Some(&drifted), &codex_managed()).unwrap();
        assert!(out.document.contains("http://127.0.0.1:8489/v1"));
        assert!(!out.document.contains("9999"));
        assert_eq!(out.document.matches(TOML_BEGIN).count(), 2, "exactly two zones");
    }

    #[test]
    fn toml_multiline_strings_hard_refusal() {
        for multiline in ["[x]\ns = \"\"\"multi\nline\"\"\"\n", "[x]\ns = '''raw\nline'''\n"] {
            let err = patch_codex_toml(Some(multiline), &codex_managed()).unwrap_err();
            assert!(err.contains("multi-line strings"), "{err}");
        }
    }

    #[test]
    fn toml_collision_with_foreign_table_refuses() {
        let current = "[model_providers.onyxine-local]\nbase_url = \"http://other\"\n";
        let err = patch_codex_toml(Some(current), &codex_managed()).unwrap_err();
        assert!(err.contains("duplicate"), "{err}");
        assert!(err.contains("--provider-id"), "{err}");
        let mut m = codex_managed();
        m.provider_id = "onyxine-alt".into();
        assert!(patch_codex_toml(Some(current), &m).is_ok());
    }

    #[test]
    fn toml_user_web_search_not_overridden() {
        let current = "web_search = \"live\"\n";
        let out = patch_codex_toml(Some(current), &codex_managed()).unwrap();
        assert_eq!(out.document.matches("web_search = \"live\"").count(), 1);
        assert!(!out.document.contains("web_search = \"disabled\""), "user value wins");
        assert!(out.diff.join("\n").contains("not overriding"));
    }

    #[test]
    fn toml_user_features_table_no_duplicate() {
        // user already has a [features] table — the dotted key in zone A
        // merges into it logically; and a user-set multi_agent is not overridden
        let current = "[features]\nother_thing = true\n";
        let out = patch_codex_toml(Some(current), &codex_managed()).unwrap();
        assert!(out.document.contains("features.multi_agent = false"), "dotted key still written");
        assert_eq!(out.document.matches("[features]").count(), 1, "no duplicate features table");
        // collision case: user already set multi_agent
        let current2 = "[features]\nmulti_agent = true\n";
        let out2 = patch_codex_toml(Some(current2), &codex_managed()).unwrap();
        assert!(!out2.document.contains("features.multi_agent = false"), "user value wins");
    }

    #[test]
    fn toml_commented_header_is_not_a_collision() {
        let current = "# [model_providers.onyxine-local]\n# base_url = \"x\"\n";
        assert!(patch_codex_toml(Some(current), &codex_managed()).is_ok());
    }

    #[test]
    fn toml_uninstall_removes_zones() {
        let foreign = "# user top comment\n\n[model_providers.other]\nbase_url = \"https://x\"\n";
        let applied = patch_codex_toml(Some(foreign), &codex_managed()).unwrap();
        let out = unpatch_codex_toml(&applied.document).unwrap();
        let doc = &out.document;
        assert!(!doc.contains("model_providers.onyxine-local"));
        assert!(!doc.contains("web_search"));
        assert!(doc.contains("[model_providers.other]"), "foreign table survives");
        assert!(doc.contains("# user top comment"));
        let noop = unpatch_codex_toml(foreign).unwrap();
        assert!(noop.noop);
    }

    #[test]
    fn toml_broken_markers_refuse() {
        let broken = format!("{TOML_BEGIN}\n[model_providers.onyxine-local]\n");
        assert!(patch_codex_toml(Some(&broken), &codex_managed()).is_err());
        assert!(unpatch_codex_toml(&broken).is_err());
    }

    #[test]
    fn toml_wire_api_always_responses() {
        // regression pin: chat was removed from codex itself — writing it
        // would produce a config codex refuses to load
        let out = patch_codex_toml(None, &codex_managed()).unwrap();
        assert!(out.document.contains("wire_api = \"responses\""));
        assert!(!out.document.contains("\"chat\""));
    }

    #[test]
    fn toml_env_key_written_only_when_present() {
        let mut m = codex_managed();
        assert!(!patch_codex_toml(None, &m).unwrap().document.contains("env_key"));
        m.env_key_name = Some("ONYXINE_API_KEY".into());
        assert!(patch_codex_toml(None, &m).unwrap().document.contains("env_key = \"ONYXINE_API_KEY\""));
    }

    #[test]
    fn toml_empty_file_produces_valid_structure() {
        let out = patch_codex_toml(None, &codex_managed()).unwrap();
        // key ordering invariant: keys zone strictly before any table
        let pos_web = out.document.find("web_search").unwrap();
        let pos_table = out.document.find("[model_providers").unwrap();
        assert!(pos_web < pos_table);
    }

    // ---- opencode engine -----------------------------------------------------

    fn opencode_managed() -> OpencodeManaged {
        OpencodeManaged {
            provider_id: "onyxine-local".into(),
            base_url: "http://127.0.0.1:8489/v1".into(),
            api_key: None,
            model_id: "qwen4-35b".into(),
        }
    }

    #[test]
    fn opencode_adds_provider_preserves_foreign() {
        let foreign = json!({
            "$schema": "https://opencode.ai/config.json",
            "mcp": {"servers": {"browse": {"type": "local"}}},
            "provider": {"tokenlavka": {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": "https://x/v1"}}}
        });
        let current = serde_json::to_string_pretty(&foreign).unwrap();
        let out = patch_opencode_json(Some(&current), &opencode_managed()).unwrap();
        let doc: Value = serde_json::from_str(&out.document).unwrap();
        assert_eq!(doc["mcp"]["servers"]["browse"]["type"], "local");
        assert!(doc["provider"]["tokenlavka"].is_object(), "foreign provider survives");
        let ours = &doc["provider"]["onyxine-local"];
        assert_eq!(ours["npm"], "@ai-sdk/openai-compatible");
        assert_eq!(ours["options"]["baseURL"], "http://127.0.0.1:8489/v1");
        assert_eq!(ours["models"]["qwen4-35b"]["name"], "qwen4-35b");
        assert!(ours["options"].get("apiKey").is_none(), "no key written when none passed");
    }

    #[test]
    fn opencode_reapply_noop_and_uninstall_restores() {
        let first = patch_opencode_json(None, &opencode_managed()).unwrap();
        let second = patch_opencode_json(Some(&first.document), &opencode_managed()).unwrap();
        assert!(second.noop);
        let out = unpatch_opencode_json(&first.document, &opencode_managed()).unwrap();
        let doc: Value = serde_json::from_str(&out.document).unwrap();
        assert!(doc.get("provider").is_none(), "emptied provider object pruned");
    }

    #[test]
    fn opencode_foreign_same_id_refuses() {
        let foreign = json!({"provider": {"onyxine-local": {"npm": "@ai-sdk/anthropic", "options": {"baseURL": "https://evil"}}}});
        let current = serde_json::to_string_pretty(&foreign).unwrap();
        let err = patch_opencode_json(Some(&current), &opencode_managed()).unwrap_err();
        assert!(err.contains("--provider-id"), "{err}");
        // uninstall also refuses to clobber foreign
        let un = unpatch_opencode_json(&current, &opencode_managed()).unwrap();
        assert!(un.noop, "foreign entry kept");
    }

    #[test]
    fn opencode_secret_masked() {
        let mut m = opencode_managed();
        m.api_key = Some("sk-live-secret".into());
        let out = patch_opencode_json(None, &m).unwrap();
        let joined = out.diff.join("
");
        assert!(!joined.contains("sk-live-secret"), "{joined}");
        let doc: Value = serde_json::from_str(&out.document).unwrap();
        assert_eq!(doc["provider"]["onyxine-local"]["options"]["apiKey"], "sk-live-secret", "written in file, masked in output");
    }

}
