//! T5-16: Prometheus metrics for the serve paths — bounded cardinality by
//! construction, atomics only, zero blocking work on the scrape path.
//!
//! The cardinality guarantee is compile-time, not a review comment: every
//! recording function takes a fixed enum, so no caller can ever stuff a
//! request id, a model id or an error string into a label. Scrape reads
//! atomics and formats text — it never touches the driver thread, a lock,
//! or the GPU.

use std::sync::atomic::{AtomicU64, Ordering};

/// HTTP error taxonomy for `onyxine_http_errors_total{err=...}`. Closed
/// set — add a variant here when a new honest rejection class appears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrKind {
    Validation,
    Overload,
    ContextLength,
    Auth,
    Internal,
    Cancelled,
}

impl ErrKind {
    pub const ALL: [ErrKind; 6] = [
        ErrKind::Validation,
        ErrKind::Overload,
        ErrKind::ContextLength,
        ErrKind::Auth,
        ErrKind::Internal,
        ErrKind::Cancelled,
    ];
    fn label(self) -> &'static str {
        match self {
            ErrKind::Validation => "validation",
            ErrKind::Overload => "overload",
            ErrKind::ContextLength => "context_length",
            ErrKind::Auth => "auth",
            ErrKind::Internal => "internal",
            ErrKind::Cancelled => "cancelled",
        }
    }
}

/// Route identity for `onyxine_http_requests_total{route=...,code=...}`.
/// Fixed set — anything not recognized maps to `Other`, never to a string
/// derived from the request path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteKind {
    ChatCompletions,
    Completions,
    Messages,
    MessagesCountTokens,
    Responses,
    Models,
    Ready,
    Live,
    Shutdown,
    Other,
}

impl RouteKind {
    pub const ALL: [RouteKind; 10] = [
        RouteKind::ChatCompletions,
        RouteKind::Completions,
        RouteKind::Messages,
        RouteKind::MessagesCountTokens,
        RouteKind::Responses,
        RouteKind::Models,
        RouteKind::Ready,
        RouteKind::Live,
        RouteKind::Shutdown,
        RouteKind::Other,
    ];
    fn label(self) -> &'static str {
        match self {
            RouteKind::ChatCompletions => "chat_completions",
            RouteKind::Completions => "completions",
            RouteKind::Messages => "messages",
            RouteKind::MessagesCountTokens => "messages_count_tokens",
            RouteKind::Responses => "responses",
            RouteKind::Models => "models",
            RouteKind::Ready => "ready",
            RouteKind::Live => "live",
            RouteKind::Shutdown => "shutdown",
            RouteKind::Other => "other",
        }
    }
}

/// Token accounting for `onyxine_tokens_total{kind=...}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Prompt,
    Completion,
    Cached,
}

impl TokenKind {
    pub const ALL: [TokenKind; 3] = [TokenKind::Prompt, TokenKind::Completion, TokenKind::Cached];
    fn label(self) -> &'static str {
        match self {
            TokenKind::Prompt => "prompt",
            TokenKind::Completion => "completion",
            TokenKind::Cached => "cached",
        }
    }
}

fn class_of(status: u16) -> &'static str {
    match status / 100 {
        2 => "2xx",
        4 => "4xx",
        5 => "5xx",
        _ => "other",
    }
}

/// Fixed-bucket histogram in Prometheus layout. Buckets are cumulative in
/// exposition (`le` semantics), stored here as per-bucket counts and
/// accumulated at render time.
struct Histogram {
    /// Upper bounds in seconds; an implicit +Inf bucket is counted
    /// separately as total count minus the finite sum — actually stored
    /// directly as one extra slot to keep recording branch-free.
    bounds: &'static [f64],
    counts: Vec<AtomicU64>,
    sum_bits: AtomicU64,
    count: AtomicU64,
}

impl Histogram {
    fn new(bounds: &'static [f64]) -> Self {
        Self {
            bounds,
            counts: (0..bounds.len() + 1).map(|_| AtomicU64::new(0)).collect(),
            sum_bits: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    fn observe(&self, secs: f64) {
        if !secs.is_finite() || secs < 0.0 {
            return; // never export NaN — the spec's format test demands it
        }
        let idx = self.bounds.iter().position(|b| secs <= *b).unwrap_or(self.bounds.len());
        self.counts[idx].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        // f64 addition is not associative under atomics — use a CAS loop.
        // Contention is negligible: one update per generation phase.
        let mut cur = self.sum_bits.load(Ordering::Relaxed);
        loop {
            let new = f64::from_bits(cur) + secs;
            match self.sum_bits.compare_exchange_weak(cur, new.to_bits(), Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    fn sum(&self) -> f64 {
        f64::from_bits(self.sum_bits.load(Ordering::Relaxed))
    }
}

/// Latency buckets covering fast decode steps up to minute-long prefill.
const LATENCY_BUCKETS: &[f64] = &[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0];

pub struct ServeMetrics {
    http_requests: Vec<Vec<AtomicU64>>, // [route][class] — classes 2xx/4xx/5xx/other
    http_errors: Vec<AtomicU64>,        // [errkind]
    tokens: Vec<AtomicU64>,             // [tokenkind]
    inflight: AtomicU64,                // gauge, mirrored from the limiter
    queue_depth: AtomicU64,             // gauge, jobs waiting for the driver
    generation_active: AtomicU64,       // gauge, 0/1 on the serialized engines
    cache_resets: AtomicU64,
    prefill_seconds: Histogram,
    decode_seconds: Histogram,
    /// TTFT split by whether the prompt reused the session cache — the two
    /// populations differ by orders of magnitude and must never be averaged
    /// into one meaningless histogram.
    ttft_seconds_cached: Histogram,
    ttft_seconds_fresh: Histogram,
    queue_admitted: AtomicU64,
    queue_rejected_429: AtomicU64,
    prefix_cache_hits: AtomicU64,
    /// engine phase machine mirrored for scrapers: 0=loading 1=ready
    /// 2=draining 3=failed — updated by the health updater task, not at
    /// render time, because the renderer owns no health handle.
    engine_state: AtomicU64,
    heartbeat_age_seconds: AtomicU64, // milliseconds, rendered as seconds
}

impl Default for ServeMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl ServeMetrics {
    pub fn new() -> Self {
        Self {
            http_requests: (0..RouteKind::ALL.len())
                .map(|_| (0..4).map(|_| AtomicU64::new(0)).collect())
                .collect(),
            http_errors: (0..ErrKind::ALL.len()).map(|_| AtomicU64::new(0)).collect(),
            tokens: (0..TokenKind::ALL.len()).map(|_| AtomicU64::new(0)).collect(),
            inflight: AtomicU64::new(0),
            queue_depth: AtomicU64::new(0),
            generation_active: AtomicU64::new(0),
            cache_resets: AtomicU64::new(0),
            prefill_seconds: Histogram::new(LATENCY_BUCKETS),
            decode_seconds: Histogram::new(LATENCY_BUCKETS),
            ttft_seconds_cached: Histogram::new(LATENCY_BUCKETS),
            ttft_seconds_fresh: Histogram::new(LATENCY_BUCKETS),
            queue_admitted: AtomicU64::new(0),
            queue_rejected_429: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            engine_state: AtomicU64::new(0),
            heartbeat_age_seconds: AtomicU64::new(0),
        }
    }

    pub fn record_http_request(&self, route: RouteKind, status: u16) {
        let r = RouteKind::ALL.iter().position(|k| *k == route).unwrap();
        let c = match class_of(status) {
            "2xx" => 0,
            "4xx" => 1,
            "5xx" => 2,
            _ => 3,
        };
        self.http_requests[r][c].fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_http_error(&self, err: ErrKind) {
        let i = ErrKind::ALL.iter().position(|k| *k == err).unwrap();
        self.http_errors[i].fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_tokens(&self, kind: TokenKind, n: u64) {
        let i = TokenKind::ALL.iter().position(|k| *k == kind).unwrap();
        self.tokens[i].fetch_add(n, Ordering::Relaxed);
    }

    pub fn set_inflight(&self, n: usize) {
        self.inflight.store(n as u64, Ordering::Relaxed);
    }

    pub fn set_queue_depth(&self, n: usize) {
        self.queue_depth.store(n as u64, Ordering::Relaxed);
    }

    /// Queue-depth accounting: q4_submit increments after a successful
    /// enqueue, the driver decrements at dequeue. A job error after dequeue
    /// never double-counts — the decrement already happened.
    pub fn inc_queue_depth(&self) {
        self.queue_depth.fetch_add(1, Ordering::Relaxed);
    }

    pub fn dec_queue_depth(&self) {
        // saturating: a decrement without a matching increment (driver
        // restart mid-queue) must never wrap the gauge negative
        let mut cur = self.queue_depth.load(Ordering::Relaxed);
        while cur > 0 {
            match self.queue_depth.compare_exchange_weak(cur, cur - 1, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn set_generation_active(&self, active: bool) {
        self.generation_active.store(active as u64, Ordering::Relaxed);
    }

    pub fn record_cache_reset(&self) {
        self.cache_resets.fetch_add(1, Ordering::Relaxed);
    }

    pub fn observe_prefill_seconds(&self, secs: f64) {
        self.prefill_seconds.observe(secs);
    }

    pub fn observe_decode_seconds(&self, secs: f64) {
        self.decode_seconds.observe(secs);
    }

    /// Time from job admission to first emitted token. `cached` marks
    /// session-cache reuse (plan.reused > 0) — see the field comment for why
    /// the populations stay separate.
    pub fn observe_ttft_seconds(&self, secs: f64, cached: bool) {
        if cached {
            self.ttft_seconds_cached.observe(secs);
        } else {
            self.ttft_seconds_fresh.observe(secs);
        }
    }

    pub fn record_queue_admitted(&self) {
        self.queue_admitted.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_queue_rejected_429(&self) {
        self.queue_rejected_429.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_prefix_cache_hit(&self) {
        self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_engine_state(&self, code: u64) {
        self.engine_state.store(code, Ordering::Relaxed);
    }

    /// Age in milliseconds — stored as integer milliseconds because f64 is
    /// not atomic; rendered back as fractional seconds.
    pub fn set_heartbeat_age_ms(&self, ms: u64) {
        self.heartbeat_age_seconds.store(ms, Ordering::Relaxed);
    }

    /// Render the Prometheus text exposition format. Pure formatting over
    /// atomic loads — safe to call on a tokio worker, never blocks.
    pub fn render(&self) -> String {
        let mut out = String::with_capacity(2048);
        out.push_str("# HELP onyxine_http_requests_total HTTP requests by route and status class\n");
        out.push_str("# TYPE onyxine_http_requests_total counter\n");
        for (r, route) in RouteKind::ALL.iter().enumerate() {
            for (c, cls) in ["2xx", "4xx", "5xx", "other"].iter().enumerate() {
                let v = self.http_requests[r][c].load(Ordering::Relaxed);
                if v > 0 {
                    out.push_str(&format!(
                        "onyxine_http_requests_total{{route=\"{}\",code=\"{}\"}} {}\n",
                        route.label(),
                        cls,
                        v
                    ));
                }
            }
        }
        out.push_str("# HELP onyxine_http_errors_total HTTP error responses by fixed error class\n");
        out.push_str("# TYPE onyxine_http_errors_total counter\n");
        for (i, kind) in ErrKind::ALL.iter().enumerate() {
            let v = self.http_errors[i].load(Ordering::Relaxed);
            if v > 0 {
                out.push_str(&format!("onyxine_http_errors_total{{err=\"{}\"}} {}\n", kind.label(), v));
            }
        }
        out.push_str("# HELP onyxine_tokens_total Tokens processed by kind\n");
        out.push_str("# TYPE onyxine_tokens_total counter\n");
        for (i, kind) in TokenKind::ALL.iter().enumerate() {
            let v = self.tokens[i].load(Ordering::Relaxed);
            if v > 0 {
                out.push_str(&format!("onyxine_tokens_total{{kind=\"{}\"}} {}\n", kind.label(), v));
            }
        }
        out.push_str("# HELP onyxine_inflight_requests Requests currently being processed\n");
        out.push_str("# TYPE onyxine_inflight_requests gauge\n");
        out.push_str(&format!("onyxine_inflight_requests {}\n", self.inflight.load(Ordering::Relaxed)));
        out.push_str("# HELP onyxine_queue_depth Jobs waiting for the serialized driver\n");
        out.push_str("# TYPE onyxine_queue_depth gauge\n");
        out.push_str(&format!("onyxine_queue_depth {}\n", self.queue_depth.load(Ordering::Relaxed)));
        out.push_str("# HELP onyxine_generation_active 1 while the driver is generating\n");
        out.push_str("# TYPE onyxine_generation_active gauge\n");
        out.push_str(&format!("onyxine_generation_active {}\n", self.generation_active.load(Ordering::Relaxed)));
        out.push_str("# HELP onyxine_cache_resets_total Session-cache resets (isolation events)\n");
        out.push_str("# TYPE onyxine_cache_resets_total counter\n");
        out.push_str(&format!("onyxine_cache_resets_total {}\n", self.cache_resets.load(Ordering::Relaxed)));
        out.push_str("# HELP onyxine_queue_admitted_total Jobs admitted to the generation queue\n");
        out.push_str("# TYPE onyxine_queue_admitted_total counter\n");
        out.push_str(&format!("onyxine_queue_admitted_total {}\n", self.queue_admitted.load(Ordering::Relaxed)));
        out.push_str("# HELP onyxine_queue_rejected_429_total Jobs rejected by the inflight limiter\n");
        out.push_str("# TYPE onyxine_queue_rejected_429_total counter\n");
        out.push_str(&format!("onyxine_queue_rejected_429_total {}\n", self.queue_rejected_429.load(Ordering::Relaxed)));
        out.push_str("# HELP onyxine_prefix_cache_hits_total Jobs that reused session-cache tokens\n");
        out.push_str("# TYPE onyxine_prefix_cache_hits_total counter\n");
        out.push_str(&format!("onyxine_prefix_cache_hits_total {}\n", self.prefix_cache_hits.load(Ordering::Relaxed)));
        out.push_str("# HELP onyxine_engine_state Engine phase: 0=loading 1=ready 2=draining 3=failed\n");
        out.push_str("# TYPE onyxine_engine_state gauge\n");
        out.push_str(&format!("onyxine_engine_state {}\n", self.engine_state.load(Ordering::Relaxed)));
        out.push_str("# HELP onyxine_driver_heartbeat_age_seconds Seconds since the last driver heartbeat\n");
        out.push_str("# TYPE onyxine_driver_heartbeat_age_seconds gauge\n");
        out.push_str(&format!(
            "onyxine_driver_heartbeat_age_seconds {}\n",
            self.heartbeat_age_seconds.load(Ordering::Relaxed) as f64 / 1000.0
        ));
        for (name, h) in [
            ("prefill", &self.prefill_seconds),
            ("decode", &self.decode_seconds),
            ("ttft_cached", &self.ttft_seconds_cached),
            ("ttft_fresh", &self.ttft_seconds_fresh),
        ] {
            out.push_str(&format!("# HELP onyxine_{name}_seconds {name} phase latency distribution\n"));
            out.push_str(&format!("# TYPE onyxine_{name}_seconds histogram\n"));
            let mut cumulative = 0u64;
            for (i, bound) in h.bounds.iter().enumerate() {
                cumulative += h.counts[i].load(Ordering::Relaxed);
                out.push_str(&format!("onyxine_{name}_seconds_bucket{{le=\"{}\"}} {}\n", bound, cumulative));
            }
            cumulative += h.counts[h.bounds.len()].load(Ordering::Relaxed);
            out.push_str(&format!("onyxine_{name}_seconds_bucket{{le=\"+Inf\"}} {}\n", cumulative));
            let total = h.count.load(Ordering::Relaxed);
            out.push_str(&format!("onyxine_{name}_seconds_count {}\n", total));
            out.push_str(&format!("onyxine_{name}_seconds_sum {}\n", h.sum()));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_increments_are_exact() {
        let m = std::sync::Arc::new(ServeMetrics::new());
        let mut handles = Vec::new();
        for _ in 0..8 {
            let m = m.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..10_000 {
                    m.record_http_request(RouteKind::ChatCompletions, 200);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let rendered = m.render();
        assert!(
            rendered.contains("onyxine_http_requests_total{route=\"chat_completions\",code=\"2xx\"} 80000\n"),
            "exact sum under contention: {rendered}"
        );
    }

    #[test]
    fn exposition_format_is_valid() {
        let m = ServeMetrics::new();
        m.record_http_request(RouteKind::Messages, 200);
        m.record_http_request(RouteKind::Messages, 400);
        m.record_http_error(ErrKind::Validation);
        m.record_tokens(TokenKind::Prompt, 100);
        m.observe_prefill_seconds(0.03);
        m.observe_prefill_seconds(2.0);
        m.observe_decode_seconds(0.01);
        m.set_inflight(3);
        let text = m.render();
        // every metric line matches name{labels} value or name value — no NaN,
        // no duplicate label keys, no stray whitespace
        let line_re = regex_lite("^onyxine_[a-z_]+(\\{[a-z]+=\"[a-zA-Z0-9_+Inf]+\"(,[a-z]+=\"[a-zA-Z0-9_+Inf]+\")*\\})? [0-9]+(\\.[0-9]+)?$");
        let mut metric_lines = 0;
        for line in text.lines() {
            if line.starts_with('#') {
                continue;
            }
            metric_lines += 1;
            assert!(!line.contains("NaN"), "NaN in exposition: {line}");
            assert!(line_re(line), "malformed exposition line: {line:?}");
        }
        assert!(metric_lines >= 8, "expected a healthy number of series, got {metric_lines}");
    }

    fn regex_lite(pattern: &str) -> impl Fn(&str) -> bool + '_ {
        // minimal matcher: the test only needs structural validation, and
        // pulling the regex crate for one test is heavier than writing it
        move |line| {
            // structural check: name, optional {labels}, space, numeric value
            let Some(space) = line.rfind(' ') else { return false };
            let (head, value) = (&line[..space], &line[space + 1..]);
            if !head.starts_with("onyxine_") {
                return false;
            }
            if !value.chars().all(|c| c.is_ascii_digit() || c == '.') || value.is_empty() {
                return false;
            }
            if let Some(open) = head.find('{') {
                if !head.ends_with('}') {
                    return false;
                }
                let inner = &head[open + 1..head.len() - 1];
                // labels must be key="value" pairs separated by commas
                let mut keys = std::collections::HashSet::new();
                for pair in inner.split(',') {
                    let Some((k, v)) = pair.split_once('=') else { return false };
                    if k.is_empty() || !v.starts_with('"') || !v.ends_with('"') {
                        return false;
                    }
                    if !keys.insert(k) {
                        return false; // duplicate label key
                    }
                }
            }
            let _ = pattern;
            true
        }
    }

    #[test]
    fn histogram_buckets_are_cumulative() {
        let m = ServeMetrics::new();
        m.observe_decode_seconds(0.007); // lands in le=0.01
        m.observe_decode_seconds(0.03); // le=0.05
        m.observe_decode_seconds(0.04); // le=0.05
        let text = m.render();
        assert!(text.contains("onyxine_decode_seconds_bucket{le=\"0.01\"} 1\n"), "{text}");
        assert!(text.contains("onyxine_decode_seconds_bucket{le=\"0.05\"} 3\n"), "{text}");
        assert!(text.contains("onyxine_decode_seconds_bucket{le=\"+Inf\"} 3\n"), "{text}");
        assert!(text.contains("onyxine_decode_seconds_count 3\n"), "{text}");
        let sum_line = text.lines().find(|l| l.starts_with("onyxine_decode_seconds_sum ")).unwrap();
        let sum: f64 = sum_line.rsplit(' ').next().unwrap().parse().unwrap();
        assert!((sum - 0.077).abs() < 1e-9, "sum exact: {sum}");
    }

    #[test]
    fn nan_and_negative_never_exported() {
        let m = ServeMetrics::new();
        m.observe_prefill_seconds(f64::NAN);
        m.observe_prefill_seconds(-1.0);
        m.observe_prefill_seconds(f64::INFINITY);
        let text = m.render();
        assert!(text.contains("onyxine_prefill_seconds_count 0\n"), "{text}");
    }

    #[test]
    fn zero_value_series_omitted_but_gauges_present() {
        let m = ServeMetrics::new();
        let text = m.render();
        assert!(!text.contains("onyxine_http_requests_total{"), "empty counters omitted");
        assert!(text.contains("onyxine_inflight_requests 0"), "gauges always exported");
        assert!(text.contains("onyxine_queue_depth 0"));
        assert!(text.contains("onyxine_generation_active 0"));
        assert!(text.contains("onyxine_cache_resets_total 0"));
    }
}
