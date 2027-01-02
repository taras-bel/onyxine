# Onyxine

A local GGUF inference engine in Rust, built around one idea: **you should not
need to fit the whole model in VRAM to run it fast**. Sparse MoE experts are
tiered — VRAM hot cache, DMA-registered RAM slabs, NVMe cold tier — and the
engine streams them ahead of use. Ships with a desktop GUI and an
OpenAI-compatible server.

> **Authorized use only.** Model licenses and the content you generate are
> your responsibility.


## Rebrand transition (TensorHive → Onyxine)

Onyxine is the new name of the engine formerly called TensorHive. During the
transition window:

- **Environment variables**: every `TENSORHIVE_*` variable has an `ONYXINE_*`
  canonical spelling. The engine reads the canonical name first and falls
  back to the legacy one (with a one-time deprecation warning per process);
  if both are set, the canonical `ONYXINE_*` value wins. Nothing needs to
  change in existing scripts, but please migrate when convenient.
- **Data directories**: state under `%LOCALAPPDATA%	ensorhive` and
  `%APPDATA%	ensorhive` is migrated to the `onyxine` siblings on first run —
  small files are copied (atomic, idempotent, never overwriting), large model
  files are *moved* rather than copied. The legacy directory is only removed
  when fully empty.
- **Release assets**: canonical archives are `onyxine-*`; byte-identical
  `tensorhive-*` aliases ship during the transition for existing updater
  integrations.
- **HTTP headers**: the server emits both `x-onyxine-*` and legacy
  `x-tensorhive-*` response headers with identical values for one minor
  version.


## Production model

The engine is tuned and validated for **Qwen4-35B-A3B** (`qwen4exp` hybrid
GDN/QSA architecture, Q4_K_M GGUF). Other architectures load through the
generic path with varying maturity — treat them as experimental.

## What a session feels like

- The first answer in a session pays a one-time expert-cache warmup
  (a couple of seconds); subsequent turns reuse both the cache and the
  conversation state — only new tokens are processed, not the whole history.
- Long-form generation is where the engine belongs: decode throughput is
  the design center, and the tiered memory system is what lets a 33 GiB
  model run on machines that cannot hold it in VRAM at all.
- CPU-only fallback exists for machines without a GPU — usable, but slow
  by nature; the engine is built for GPU-resident decoding.

## Anthropic Messages API

The server speaks the Anthropic wire protocol natively — point Claude Code
or the official `anthropic` Python SDK at the server root, no proxy needed:

```
POST /v1/messages            non-stream and SSE streaming (stream: true)
POST /v1/messages/count_tokens   exact input token count, no generation
```

Validated end-to-end against the official Python SDK (non-stream, the strict
`client.messages.stream` aggregator, multi-turn tool-use roundtrips) with a
real Qwen4-35B model. Facts a client author should know:

- **Backend coverage:** implemented on the `qwen4exp` server (the production
  model path). The generic serve path for other architectures does not carry
  these routes yet — they answer 404 there, deliberately, rather than
  pretending support.
- **Model field:** any model name is accepted and echoed back verbatim
  (llama.cpp-style; the loaded local model serves regardless) — Claude Code
  subagents send Claude model names, and rejecting those would break the
  agent for no benefit.
- **Auth:** when `--api-key` is set, both `x-api-key` and
  `Authorization: Bearer` are accepted on every `/v1/*` route, compared in
  constant time and never logged.
- **Thinking blocks:** reasoning is emitted as `thinking` content blocks.
  The `signature` field is deterministic and opaque — standard base64 of
  SHA-256 over `b"onyxine-local-thinking-v1\0" + thinking_utf8`. It is not
  a cryptographic proof (there is nothing to prove locally), it exists
  because the SDK types require the field; incoming signatures are never
  validated, so foreign or empty signatures round-trip harmlessly.
- **Streaming:** strict Anthropic frame order (`message_start` → per-block
  `content_block_start/delta/stop` → `message_delta` → `message_stop`),
  `signature_delta` immediately before a thinking block's stop, tool
  arguments delivered as one complete-JSON `input_json_delta` per block, and
  official `ping` events after 10 s of silence — the SDK skips them by name,
  strict parsers stay happy.
- **Errors:** the Anthropic envelope `{"type":"error","error":{...}}` with
  honest statuses — 400 `invalid_request_error` (missing `max_tokens`,
  validation), 401 `authentication_error`, 413 for oversized bodies, 429
  `rate_limit_error` with `Retry-After` preserved, 503/529 `overloaded_error`
  when the engine is loading or saturated. Context overflow is a 400 whose
  message text carries the stable marker `context_length_exceeded` so client
  compaction detectors trigger.
- **Tool use:** Anthropic `tools`/`input_schema`/`tool_choice` (including
  `any` and named forcing) map onto the same grammar-constrained decoding as
  the OpenAI surface — a `required` call is a hard guarantee, not a prompt
  suggestion, on the qwen4-native backend.

## OpenAI Responses API

The server also speaks the OpenAI Responses wire protocol natively — point
Codex CLI (`wire_api = "responses"`) or the official `openai` Python SDK's
`client.responses` at the server:

```
POST /v1/responses           non-stream and SSE streaming (stream: true)
```

Validated against the official `openai` Python SDK: every SSE frame of the
golden streams passes the client's own pydantic models (per-event and the
`ResponseStreamEvent` union), and the real SDK client consumes the server's
bytes end-to-end — `output_text`, typed event iteration, monotonic
`sequence_number`, materialized final `Response` with usage. Facts a client
author should know:

- **Backend coverage:** same as the Anthropic surface — `qwen4exp` server
  only, other serve paths answer 404 deliberately.
- **Stateless v1:** `previous_response_id` and `conversation` reject with a
  400 that says exactly what to do (send full input history) — the engine
  keeps no server-side conversation state, and silent acceptance would lose
  history. `background: true` rejects (no response storage). `store` is
  accepted and ignored either way (nothing is ever persisted, which is what
  `store: false` asks for); `include` is accepted and ignored (the extras it
  names are artifacts this engine never produces, so output honestly omits
  them).
- **Input items:** strings, bare or typed messages, `function_call` /
  `function_call_output` roundtrips (`call_id` round-trips consistently into
  the tool history). `input_image`/`input_file`/`input_audio` reject with an
  honest 400 — content is never silently dropped. Unknown item types reject
  by name.
- **Tools:** flat `{"type":"function", ...}` definitions only. Hosted
  built-ins (`web_search`, `code_interpreter`, `file_search`, ...) reject —
  they cannot execute locally and pretending otherwise would be a lie.
  `tool_choice` string modes and named-function forcing map onto the same
  grammar-constrained decoding as the other surfaces.
- **Structured output:** `text.format` types `json_object`/`json_schema`
  reject honestly — no constrained decoding for output formats exists on
  this path yet; `{"type":"text"}` passes.
- **Reasoning:** thinking is emitted as `reasoning` items with the text in a
  `summary_text` summary part (streamed via the official
  `reasoning_summary_*` event tree). `reasoning.effort` maps onto the
  engine's thinking controls (`none`/`minimal` disable).
- **Errors:** the native OpenAI envelope `{"error":{"message","type","code"}}`
  — which is the Responses error contract — passes through un-re-wrapped,
  preserving statuses and `Retry-After`. `truncation` other than `disabled`
  rejects: the engine never truncates input silently, context overflow is a
  hard 400 instead.

## Connecting coding agents (onyxine connect)

`onyxine connect` writes the client configuration for you — dry-run preview
by default, atomic write with a one-time backup, and an uninstall that only
ever removes what connect itself wrote:

```
onyxine connect claude-code            # preview the diff, write nothing
onyxine connect claude-code --apply    # write atomically
onyxine connect codex --apply          # codex config.toml (two-zone merge)
onyxine connect opencode --apply       # opencode.json provider entry
onyxine connect codex --uninstall --apply    # remove only connect's keys
```

Safety contract: foreign keys and comments survive byte-for-byte, broken
existing configs are a hard refusal that writes zero bytes, secrets are
masked in all output, plaintext remote URLs require `--insecure-remote`,
and the backup `<config>.th-bak` holds the pre-connect state and is never
overwritten (`--restore-backup` puts it back).

Client-specific notes:

- **claude-code** — writes `env.ANTHROPIC_BASE_URL` (server root, no `/v1`
  suffix — the client appends it), the gateway model-discovery flag, and
  `env.ANTHROPIC_AUTH_TOKEN` only when `--api-key` is passed. Honors
  `CLAUDE_CONFIG_DIR`.
- **codex** — writes `[model_providers.onyxine-local]` with
  `wire_api = "responses"` (the chat variant was removed from codex
  itself), plus the keys that neutralize cloud-harness tool declarations
  (`web_search = "disabled"`, `features.multi_agent = false`) so the local
  engine only ever sees plain function tools. Verified end-to-end against
  the real `codex` binary: correct `/v1/responses` joining, completed turn,
  parsed usage. Honors `CODEX_HOME`. Provider activation is one uncomment
  away (printed by the command).
- **opencode** — adds an `@ai-sdk/openai-compatible` provider entry; other
  providers and mcp servers are untouched.
- **cline** — not supported yet (its VS Code state format is unverified);
  the command says so honestly instead of guessing.

## Observability and graceful shutdown

The server optionally exposes Prometheus metrics on a **separate listener** —
scrapes never queue behind generation on the main port:

```
onyxine serve --model model.gguf --metrics-port 9489
# or a full bind: --metrics-addr 127.0.0.1:9489 (default when only the port is given)
```

`GET /metrics` on that listener serves Prometheus text exposition format.
The listener does nothing else; scrape of `/metrics` itself never enters the
request counters, so reading metrics does not change the metrics. Metric
facts:

- **Bounded label cardinality by construction** — `route` comes from a fixed
  enum of endpoints, `code` from `{2xx,4xx,5xx,other}`, `err` from a fixed
  error-class enum. Request ids, session keys, model paths and prompt text
  cannot reach labels because no API accepts them.
- **Series:** `onyxine_http_requests_total{route,code}`,
  `onyxine_http_errors_total{err}`, `onyxine_tokens_total{kind=prompt|completion|cached}`,
  `onyxine_queue_depth`, `onyxine_queue_admitted_total` /
  `onyxine_queue_rejected_429_total`, `onyxine_inflight_requests`,
  `onyxine_generation_active`, `onyxine_cache_resets_total`,
  `onyxine_prefix_cache_hits_total`, `onyxine_engine_state`
  (0=loading, 1=ready, 2=draining, 3=failed),
  `onyxine_driver_heartbeat_age_seconds`, and the histograms
  `onyxine_prefill_seconds` / `onyxine_decode_seconds` /
  `onyxine_ttft_cached_seconds` / `onyxine_ttft_fresh_seconds`
  (TTFT split by session-cache reuse — the populations differ too much to
  average). Histogram buckets are cumulative and end in `le="+Inf"` whose
  value equals `_count`, as Prometheus requires.
- **Deliberately absent:** per-request or per-session series (cardinality),
  VRAM expert-cache bytes (no accurate source — a wrong number is worse than
  none), speculative-decoding counters (the path is not wired yet). When
  those land they will appear here with real sources.

Graceful drain — the server shuts down cleanly on `SIGINT`/`SIGTERM`/
Ctrl-C **or** `POST /shutdown`:

```
curl -X POST http://127.0.0.1:8489/shutdown     # 202 {"status":"draining"}
```

The sequence: engine state flips to `draining` (`/ready` answers 503 so
routers shift traffic), new generation requests are rejected with 503 +
`Retry-After`, in-flight generations get the grace window
(`--shutdown-grace-secs`, default 15), whatever remains is cancelled at its
next checkpoint, then the HTTP listeners close and in-flight handlers
finish. A hard watchdog exits with code 1 if a wedged driver outlives the
window — a logged nonzero exit beats an immortal half-dead process.
Endpoint exposure rule: on loopback binds `/shutdown` is open (the desktop
GUI uses it — its stop path drains through the endpoint before any kill);
on non-loopback binds it requires `--api-key` bearer auth, and without a
key the route is not registered at all (OS signals always work regardless).

## Download & run

Grab `onyxine-x86_64-windows.zip` from Releases, unpack anywhere:

```
onyxine-gui.exe      — desktop chat application
onyxine.exe          — CLI engine
```

The GUI looks for `onyxine.exe` next to itself and spawns it as a local
server; no manual setup. Point it at a GGUF file and chat.

CLI usage:

```
onyxine generate --model model.gguf -p "The capital of France is" -n 100
onyxine serve --model model.gguf                  # OpenAI-compatible API (default port 8489)
onyxine memory-plan --model model.gguf           # memory preflight report
```

The server exposes `/v1/chat/completions` and `/v1/completions` with SSE
streaming. qwen4exp models run serialized single-session (the personal-use
shape); generic-architecture models get continuous batching.

qwen4exp session/cache contract:

- Conversation isolation key: `x-onyxine-session` (canonical), transition
  alias `x-tensorhive-session`, then the OpenAI `user` field, otherwise
  `"default"`. Explicit headers win over `user`.
- There is one active KV slot. Switching keys performs a full reset rather
  than mixing conversations; multi-session snapshot resurrection is future
  work, not silent partial reuse.
- Responses emit both `x-onyxine-cache-reset` and legacy
  `x-tensorhive-cache-reset` with the same value: `1` for a cold/reset cache
  and `0` when a real token prefix was reused. `usage.prompt_tokens_details.cached_tokens`
  reports that actual reused prefix length.
- Disconnects cancel generation by default at prefill/decode checkpoints.
  `--continue-on-disconnect` keeps the job running after the client leaves
  so its completed prefix still warms the session cache.

## Requirements

- **Windows/Linux/macOS**, x86_64 or aarch64.
- **NVIDIA GPU optional, Turing (sm_75) or newer for custom kernels.** The
  Windows package bundles the CUDA 13 runtime (driver r580+ required);
  without a GPU or without the runtime the engine falls back to CPU
  automatically — slower but fully functional.
  PTX for the compute kernels is embedded in the binary; no CUDA toolkit
  installation is needed. CUDA 13 no longer emits pre-Turing PTX targets,
  so Pascal/Volta cards (GTX 10 series, TITAN V) cannot JIT the embedded
  kernels: the engine detects this at startup, prints an explicit
  unsupported-hardware line, and runs the CPU path — it never silently
  loads an empty module. Optional cuBLAS acceleration (batched prefill
  GEMM in the generic path) activates if the CUDA toolkit happens to be
  installed — decode never depends on it.
- **Verify the GPU path after install:** `onyxine preflight` loads the
  embedded kernel module exactly the way the engines do and exits non-zero
  if any required kernel is missing (run `onyxine devices` for the
  shorter version).
- RAM: the engine sizes its expert slabs to what the machine can actually
  spare (measured free memory minus reserve), so it degrades gracefully on
  smaller machines instead of thrashing.

## First-run auto-tuning

On the first load the engine measures the machine — disk read speed of the
model's own device, core count, memory headroom — and derives worker pool
sizing from it. The probe takes milliseconds, creates no test files (it reads
the model itself), and is cached per machine. Controls:

- `ONYXINE_TUNER_OFF=1` — use legacy static defaults
- `ONYXINE_REPROBE=1` — re-measure (e.g. after moving the model to another drive)
- `ONYXINE_Q4_WORKERS` / `ONYXINE_Q4_READERS` / `ONYXINE_Q4_CPUWORKERS` — manual overrides, always win

## Large pages (Windows, recommended)

2 MiB pages measurably improve memory-tier bandwidth. This requires the
`SeLockMemoryPrivilege` right, which Windows grants only through elevation:

```
onyxine setup-large-pages
```

elevates via UAC, grants the right to the current user, and prints whether a
reboot is needed (it usually is — the right enters the process token at
login). The engine runs fine without it, just slower on the RAM tier.

## Environment highlights

- `ONYXINE_Q4_NOGPU=1` — force CPU-only (useful for validation)
- `ONYXINE_GPU_STRICT=1` — treat an unusable CUDA device path (missing
  kernels, module JIT failure) as a hard startup error instead of the
  default CPU fallback; use this when a silent 3 tok/s host path is worse
  than no answer at all
- `ONYXINE_Q4_EXPCACHE_MB` — VRAM expert cache size (default: derived from free VRAM)
- `ONYXINE_Q4_SLABRESERVE_MB` — RAM reserved from expert slabs (default 4096)

Boolean environment variables follow one rule everywhere in the engine:
mere presence means nothing, the VALUE decides — `=1`/`true`/`yes`/`on`
enable, `=0`/`false`/`no`/`off` disable, anything else is the default.

## Building from source

```
cargo build --release
cargo build --release --manifest-path desktop/Cargo.toml
```

CUDA kernels are compiled by nvcc when a toolkit is present, and a nvcc
error FAILS the build — the fallback exists only for toolkit-less machines,
never as a way to ship stale kernels. Without nvcc the build uses the
vendored precompiled PTX, but only after verifying its freshness manifest
against the current CUDA sources (a stale vendored blob is a hard error,
not a silent 129-of-204-kernels binary — that exact mismatch shipped as
v0.2.0 and is the reason for the contract). Maintainers refresh the vendored
payload after kernel work with `ONYXINE_PTX_REFRESH=1 cargo build --release`
on a toolkit machine and commit the regenerated `src/cuda/prebuilt/`.

## License notes

Contains vendored MMQ kernel infrastructure from llama.cpp (MIT) — see
`src/cuda/mmq/ATTRIBUTION.md`.

Constrained decoding (T2-07) uses the `llguidance` crate v1.11.0 (MIT,
Microsoft — https://github.com/microsoft/llguidance) with its `toktrie`
(MIT) and `derivre` (MIT) dependencies, built with `default-features = false`
so its optional rayon parallelism never enters the worker threads.
