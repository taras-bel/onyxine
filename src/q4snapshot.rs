//! T5-10: full qwen4exp session snapshots — the data types and budget
//! accounting, deliberately free of any engine or CUDA dependency so the
//! arithmetic is testable on synthetic state.
//!
//! Why this exists: `PromptCkpt` is a rewind checkpoint *inside one linear
//! session* — it stores no `kv_k`/`kv_v` and no indexer state, because its
//! restore path relies on those positions never having been overwritten.
//! That assumption dies the moment the driver keeps several sessions and
//! swaps them through one KV slot: session B's tokens overwrite the very
//! positions session A would rewind into. `SessionSnapshot` owns (not
//! borrows, not references) every byte needed to reconstruct a session on
//! a clean slot: attention KV and indexer state, GDN recurrent state and
//! conv history, PLE state, and the token/position bookkeeping.
//!
//! What this module deliberately does NOT know: how capture synchronizes
//! device-resident recurrent state back to host (that is engine surgery,
//! slice B), and how the serve driver's `processed`/`text_form` ride along
//! (they are serve-layer concerns carried beside this struct).

/// Provenance key: a snapshot is only meaningful for the exact model and
/// configuration it was captured from. Any mismatch is a full reset — the
/// spec forbids partial reuse because silent half-state is worse than none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotProvenance {
    /// Fingerprint of the model file (size + content hash mix — whatever
    /// the engine already uses to identify the weights; the point is that
    /// two different GGUFs never share one).
    pub model_fingerprint: u64,
    /// Hash of the chat-template/render configuration — token layout of the
    /// same conversation differs across templates, so KV is incomparable.
    pub template_hash: u64,
    /// RoPE base bits (f32 as u32 bits — positions are baked into KV, a
    /// different base is a different model for cache purposes).
    pub rope_base_bits: u32,
    /// KV cache quantization mode (0 = f32, 1 = int8, …) — layouts differ.
    pub kv_mode: u8,
}

impl SnapshotProvenance {
    pub fn matches(&self, other: &SnapshotProvenance) -> bool {
        self == other
    }
}

/// Full per-session state, owning every vector. Copy-on-write sharing of
/// the large KV blocks is a documented future optimization; v1 clones,
/// because correctness of the budget arithmetic is easier to verify with
/// plain ownership, and clone cost is paid once per session swap, not per
/// token.
pub struct SessionSnapshot {
    pub provenance: SnapshotProvenance,
    /// Attention layers only (recurrent layers stay empty): flat
    /// position-major `[pos][n_kv*head_dim]`, exactly the layout of
    /// `Q4State::kv_k`.
    pub kv_k: Vec<Vec<f32>>,
    pub kv_v: Vec<Vec<f32>>,
    pub kv_len: Vec<usize>,
    /// Indexer state: `[pos][idx_dim]` raw unroped keys and per-block
    /// pooled summaries — both are needed because the pooled blocks are
    /// derived state that is expensive to recompute for a long session.
    pub idx_raw: Vec<Vec<f32>>,
    pub idx_pooled: Vec<Vec<Option<Vec<f32>>>>,
    /// GDN recurrent state and conv history, per layer, host mirrors in
    /// the exact `Q4State` layout.
    pub gdn_state: Vec<Vec<f32>>,
    pub gdn_conv: Vec<Vec<f32>>,
    /// PLE conv history and phase counters.
    pub ple_conv: Vec<f32>,
    pub ple_host_steps: u64,
    pub ple_dev_steps: u64,
    pub ple_dev_seeded: bool,
    /// Position bookkeeping: token count at snapshot time and the token
    /// ids themselves (the LCP rollback algorithm works on token ids —
    /// retokenizing text at a BPE boundary is exactly the bug class this
    /// design exists to prevent).
    pub pos: usize,
    pub tokens: Vec<u32>,
    /// Byte-exact text form of `tokens` as the client saw it — serve-layer
    /// state, but it rides in the snapshot because a restored session must
    /// reproduce the exact bytes the chat template will diff against; the
    /// spec lists it as part of the session state explicitly.
    pub text_form: Vec<u8>,
    /// Device-resident recurrent state, downloaded at capture time. The
    /// host mirrors above step only on host-fallback excursions — after
    /// device decode they lag, and the device copies are authoritative.
    /// Restoring a session means re-uploading these, exactly like
    /// `PromptCkpt` does. `(layer, data)` pairs, recurrent layers only.
    pub dev_gdn_state: Vec<(usize, Vec<f32>)>,
    pub dev_gdn_hist: Vec<(usize, Vec<f32>)>,
    /// Device PLE conv state — present only when the device PLE chain was
    /// seeded at capture time (mirrors the PromptCkpt rule).
    pub dev_ple_convst: Option<Vec<f32>>,
}

fn vec_bytes<T>(v: &[T]) -> usize {
    v.len() * std::mem::size_of::<T>()
}

impl SessionSnapshot {
    /// Exact owned byte count — the LRU budget is meaningless if this
    /// drifts from reality, so the unit test builds snapshots of known
    /// shapes and checks the formula digit for digit.
    pub fn byte_size(&self) -> usize {
        let mut total = 0usize;
        for l in &self.kv_k {
            total += vec_bytes(l);
        }
        for l in &self.kv_v {
            total += vec_bytes(l);
        }
        total += vec_bytes(&self.kv_len);
        for l in &self.idx_raw {
            total += vec_bytes(l);
        }
        for layer in &self.idx_pooled {
            for blk in layer {
                // Option<Vec> owns the vec header either way; heap bytes
                // only when populated. The header cost of the Option itself
                // is counted per slot so empty sessions do not look free.
                total += std::mem::size_of::<Option<Vec<f32>>>();
                if let Some(b) = blk {
                    total += vec_bytes(b);
                }
            }
        }
        for l in &self.gdn_state {
            total += vec_bytes(l);
        }
        for l in &self.gdn_conv {
            total += vec_bytes(l);
        }
        total += vec_bytes(&self.ple_conv);
        total += vec_bytes(&self.tokens);
        total += self.text_form.len();
        for (_, l) in &self.dev_gdn_state {
            total += vec_bytes(l);
        }
        for (_, l) in &self.dev_gdn_hist {
            total += vec_bytes(l);
        }
        if let Some(b) = &self.dev_ple_convst {
            total += vec_bytes(b);
        }
        // vec headers of the per-layer containers themselves
        total += std::mem::size_of::<Vec<f32>>() * (self.kv_k.len() + self.kv_v.len() + self.idx_raw.len() + self.gdn_state.len() + self.gdn_conv.len());
        total
    }
}

/// Budgeted LRU store. Invariant, checked after every mutation and in the
/// tests: `total_bytes <= budget_bytes` whenever at least one snapshot fits
/// at all. A snapshot larger than the whole budget is still stored alone —
/// evicting it too would leave the session unresumable, which is the one
/// outcome worse than over-budget memory; the spec calls this out as a
/// deliberate exception and the invariant test encodes it.
pub struct SnapshotStore {
    budget_bytes: usize,
    /// insertion-ordered: front = least recently used, back = most recent
    entries: std::collections::VecDeque<(String, SessionSnapshot)>,
    total_bytes: usize,
}

impl SnapshotStore {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            entries: std::collections::VecDeque::new(),
            total_bytes: 0,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries.iter().any(|(k, _)| k == key)
    }

    /// Insert or replace. Same-key replacement subtracts the old size
    /// first — otherwise re-snapshotting one session would double-count.
    pub fn insert(&mut self, key: &str, snap: SessionSnapshot) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == key) {
            if let Some((_, old)) = self.entries.remove(pos) {
                self.total_bytes -= old.byte_size();
            }
        }
        self.total_bytes += snap.byte_size();
        self.entries.push_back((key.to_string(), snap));
        self.enforce_budget();
    }

    /// Borrow and refresh recency. Provenance check is the caller's job —
    /// the store does not know which provenance is current.
    pub fn touch(&mut self, key: &str) -> bool {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == key) {
            if let Some(entry) = self.entries.remove(pos) {
                self.entries.push_back(entry);
                return true;
            }
        }
        false
    }

    /// Inspect without affecting recency — rollback planning reads the
    /// snapshot before deciding whether a restore is even needed.
    pub fn peek(&self, key: &str) -> Option<&SessionSnapshot> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, s)| s)
    }

    /// Take ownership on restore — the bytes leave the budget the moment
    /// the session goes live in the KV slot again.
    pub fn take(&mut self, key: &str) -> Option<SessionSnapshot> {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == key) {
            let (_, snap) = self.entries.remove(pos).unwrap();
            self.total_bytes -= snap.byte_size();
            return Some(snap);
        }
        None
    }

    pub fn evict(&mut self, key: &str) -> bool {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == key) {
            if let Some((_, snap)) = self.entries.remove(pos) {
                self.total_bytes -= snap.byte_size();
                return true;
            }
        }
        false
    }

    fn enforce_budget(&mut self) {
        while self.total_bytes > self.budget_bytes && self.entries.len() > 1 {
            // front is LRU — but never evict the just-inserted entry when it
            // is the only one left; oversize-alone is the documented exception
            if let Some((_, snap)) = self.entries.pop_front() {
                self.total_bytes -= snap.byte_size();
            }
        }
    }

    /// Invariant probe for tests: recompute total from scratch — catches
    /// any drift between the accounting and reality.
    #[cfg(test)]
    pub fn accounting_is_exact(&self) -> bool {
        let real: usize = self.entries.iter().map(|(_, s)| s.byte_size()).sum();
        real == self.total_bytes
    }
}

// ---------------------------------------------------------------------------
// T5-10 slice D: periodic recurrent checkpoints and the rollback plan
//
// Why periodic checkpoints exist at all: attention KV below position L is
// valid after any suffix edit (prefix KV never changes), but the GDN/PLE
// recurrence is a running state — there is no way to "truncate" it to L.
// The only honest source of recurrent state at L is a checkpoint captured
// at some c <= L plus a re-forward of the known tokens in between.

/// One periodic checkpoint: the recurrent state at exactly `pos`. Device
/// downloads ride along for the same reason as in the session snapshot —
/// after device decode the host mirrors lag.
pub struct GdnCheckpoint {
    pub pos: usize,
    pub gdn_state: Vec<Vec<f32>>,
    pub gdn_conv: Vec<Vec<f32>>,
    pub ple_conv: Vec<f32>,
    pub ple_host_steps: u64,
    pub ple_dev_steps: u64,
    pub ple_dev_seeded: bool,
    pub dev_gdn_state: Vec<(usize, Vec<f32>)>,
    pub dev_gdn_hist: Vec<(usize, Vec<f32>)>,
    pub dev_ple_convst: Option<Vec<f32>>,
}

impl GdnCheckpoint {
    pub fn byte_size(&self) -> usize {
        let mut total = vec_bytes(&self.ple_conv);
        for l in &self.gdn_state {
            total += vec_bytes(l);
        }
        for l in &self.gdn_conv {
            total += vec_bytes(l);
        }
        for (_, l) in &self.dev_gdn_state {
            total += vec_bytes(l);
        }
        for (_, l) in &self.dev_gdn_hist {
            total += vec_bytes(l);
        }
        if let Some(b) = &self.dev_ple_convst {
            total += vec_bytes(b);
        }
        total
    }
}

/// Ring of the last periodic checkpoints. The budget is in real bytes per
/// the spec (the recurrent state size is model-fixed, so depth in tokens
/// is a derived consequence, not the other way round). Positions are
/// strictly increasing — the ring never holds two checkpoints of one
/// position, because a re-captured position is newer information, not
/// additional.
pub struct CheckpointRing {
    budget_bytes: usize,
    entries: std::collections::VecDeque<GdnCheckpoint>,
    total_bytes: usize,
}

impl CheckpointRing {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            entries: std::collections::VecDeque::new(),
            total_bytes: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Insert a checkpoint. Positions must advance monotonically — a pos
    /// that does not exceed the newest entry means the session was rolled
    /// back, in which case the caller must `truncate_after` first; pushing
    /// stale positions is a logic error, not a storage decision.
    pub fn push(&mut self, ckpt: GdnCheckpoint) {
        if let Some(back) = self.entries.back() {
            assert!(
                ckpt.pos > back.pos,
                "checkpoint positions must increase: {} <= {}",
                ckpt.pos,
                back.pos
            );
        }
        self.total_bytes += ckpt.byte_size();
        self.entries.push_back(ckpt);
        while self.total_bytes > self.budget_bytes && self.entries.len() > 1 {
            if let Some(old) = self.entries.pop_front() {
                self.total_bytes -= old.byte_size();
            }
        }
    }

    /// Drop everything after `pos` — the session rolled back, so later
    /// checkpoints describe a future that no longer exists. Checkpoints
    /// AT or before pos stay: they are exactly what the replay needs.
    pub fn truncate_after(&mut self, pos: usize) {
        while let Some(back) = self.entries.back() {
            if back.pos > pos {
                if let Some(old) = self.entries.pop_back() {
                    self.total_bytes -= old.byte_size();
                }
            } else {
                break;
            }
        }
    }

    /// Newest checkpoint at or below `pos` — the rollback starting point.
    pub fn nearest_at_or_below(&self, pos: usize) -> Option<&GdnCheckpoint> {
        // entries are position-ordered; scan from the back for the first fit
        self.entries.iter().rev().find(|c| c.pos <= pos)
    }

    pub fn positions(&self) -> Vec<usize> {
        self.entries.iter().map(|c| c.pos).collect()
    }
}

/// Longest common prefix of two token-id sequences — the ONLY correct LCP
/// basis per the spec: byte-level or retokenized comparisons diverge at
/// BPE merge boundaries, so the comparison happens on ids exactly as the
/// renderer produced them, never on text.
pub fn compute_lcp_tokens(processed: &[u32], new_prompt: &[u32]) -> usize {
    let mut n = 0;
    while n < processed.len() && n < new_prompt.len() && processed[n] == new_prompt[n] {
        n += 1;
    }
    n
}

/// What the driver must do to reuse a session at LCP position `lcp` when
/// the slot currently holds `live_end` tokens.
#[derive(Debug, PartialEq, Eq)]
pub enum RollbackPlan {
    /// Nothing to roll back: the new prompt extends the current state
    /// exactly. Prefill starts at the live end with zero state surgery.
    Extend,
    /// Exact hit on a checkpoint: restore recurrent state from the
    /// checkpoint at `pos`, replay nothing, truncate KV/indexer to `pos`.
    RewindTo { pos: usize },
    /// Restore the checkpoint at `ckpt`, re-forward the known tokens in
    /// `[ckpt, to)` without sampling, then truncate KV/indexer to `to`.
    Replay { ckpt: usize, to: usize },
    /// No usable state at all: full reset and honest re-prefill.
    Reset,
}

/// Decide the rollback. `checkpoint_positions` must be sorted ascending
/// (the ring's `positions()` output); `live_end` is the slot's current
/// token count. Pure function — the whole decision is testable without
/// any engine, which is the point of factoring it out.
pub fn plan_rollback(lcp: usize, live_end: usize, checkpoint_positions: &[usize]) -> RollbackPlan {
    if lcp == 0 {
        return RollbackPlan::Reset;
    }
    if lcp >= live_end {
        // the whole live state is a prefix of the new prompt — extension,
        // not rollback (lcp can never exceed live_end by construction)
        return RollbackPlan::Extend;
    }
    // lcp < live_end: a genuine rollback. The caller represents the
    // prompt-end checkpoint in checkpoint_positions when it exists.
    match checkpoint_positions.iter().rev().copied().find(|&c| c <= lcp) {
        Some(c) if c == lcp => RollbackPlan::RewindTo { pos: c },
        Some(c) => RollbackPlan::Replay { ckpt: c, to: lcp },
        // no checkpoint at or below lcp: replay from zero is a full
        // prefill in disguise — honest reset is the same work with less
        // machinery, so the plan admits it
        None => RollbackPlan::Reset,
    }
}

#[cfg(test)]
mod tests
 {
    use super::*;

    fn prov() -> SnapshotProvenance {
        SnapshotProvenance {
            model_fingerprint: 0xdead,
            template_hash: 0xbeef,
            rope_base_bits: 1_000_000f32.to_bits(),
            kv_mode: 0,
        }
    }

    /// Synthetic snapshot with exact known sizes: n_layer attention layers
    /// of `pos` positions, recurrent layers of fixed state width.
    fn synthetic(pos: usize, n_attn: usize, n_rec: usize) -> SessionSnapshot {
        let nkv = 2;
        let hd = 256;
        let idx_dim = 128;
        let ratio = 16;
        let n = n_attn + n_rec;
        let mut kv_k = Vec::new();
        let mut kv_v = Vec::new();
        let mut idx_raw = Vec::new();
        let mut idx_pooled = Vec::new();
        for _ in 0..n {
            kv_k.push(Vec::new());
            kv_v.push(Vec::new());
            idx_raw.push(Vec::new());
            idx_pooled.push(Vec::new());
        }
        for l in 0..n_attn {
            kv_k[l] = vec![0.0f32; pos * nkv * hd];
            kv_v[l] = vec![0.0f32; pos * nkv * hd];
            idx_raw[l] = vec![0.0f32; pos * idx_dim];
            idx_pooled[l] = (0..pos / ratio).map(|_| Some(vec![0.0f32; idx_dim])).collect();
        }
        SessionSnapshot {
            provenance: prov(),
            kv_len: {
                let mut v = vec![0usize; n];
                for x in v.iter_mut().take(n_attn) {
                    *x = pos;
                }
                v
            },
            kv_k,
            kv_v,
            idx_raw,
            idx_pooled,
            gdn_state: (0..n).map(|_| vec![0.0f32; 64]).collect(),
            gdn_conv: (0..n).map(|_| vec![0.0f32; 32]).collect(),
            ple_conv: vec![0.0f32; 48],
            ple_host_steps: pos as u64,
            ple_dev_steps: pos as u64,
            ple_dev_seeded: true,
            pos,
            tokens: vec![0u32; pos],
            text_form: vec![0u8; pos * 2],
            dev_gdn_state: (0..n_rec).map(|l| (n_attn + l, vec![0.0f32; 256])).collect(),
            dev_gdn_hist: (0..n_rec).map(|l| (n_attn + l, vec![0.0f32; 96])).collect(),
            dev_ple_convst: Some(vec![0.0f32; 40]),
        }
    }

    // ---- slice D: checkpoints and rollback planning ---------------------

    fn ckpt(pos: usize, state_floats: usize) -> GdnCheckpoint {
        GdnCheckpoint {
            pos,
            gdn_state: vec![vec![0.0f32; state_floats]],
            gdn_conv: vec![vec![0.0f32; 8]],
            ple_conv: vec![0.0f32; 4],
            ple_host_steps: pos as u64,
            ple_dev_steps: pos as u64,
            ple_dev_seeded: true,
            dev_gdn_state: vec![(0, vec![0.0f32; state_floats])],
            dev_gdn_hist: vec![(0, vec![0.0f32; 16])],
            dev_ple_convst: None,
        }
    }

    #[test]
    fn ring_budget_evicts_oldest_positions_first() {
        let one = ckpt(64, 32).byte_size();
        let mut ring = CheckpointRing::new(one * 2 + 1); // room for exactly 2
        ring.push(ckpt(64, 32));
        ring.push(ckpt(128, 32));
        ring.push(ckpt(192, 32));
        assert_eq!(ring.len(), 2, "budget holds two");
        assert_eq!(ring.positions(), vec![128, 192], "oldest evicted");
        assert!(ring.total_bytes() <= one * 2 + 1);
    }

    #[test]
    fn ring_positions_must_increase() {
        let mut ring = CheckpointRing::new(usize::MAX);
        ring.push(ckpt(64, 8));
        ring.push(ckpt(128, 8));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ring.push(ckpt(128, 8));
        }));
        assert!(r.is_err(), "stale position push must be a logic error");
    }

    #[test]
    fn ring_truncate_after_drops_the_erased_future() {
        let mut ring = CheckpointRing::new(usize::MAX);
        for p in [64, 128, 192, 256] {
            ring.push(ckpt(p, 8));
        }
        ring.truncate_after(150);
        assert_eq!(ring.positions(), vec![64, 128], "future beyond rollback dies");
        // and a re-captured position sequence can continue from there
        ring.push(ckpt(192, 8));
        assert_eq!(ring.positions(), vec![64, 128, 192]);
    }

    #[test]
    fn ring_nearest_at_or_below() {
        let mut ring = CheckpointRing::new(usize::MAX);
        for p in [64, 128, 192] {
            ring.push(ckpt(p, 8));
        }
        assert_eq!(ring.nearest_at_or_below(200).map(|c| c.pos), Some(192));
        assert_eq!(ring.nearest_at_or_below(192).map(|c| c.pos), Some(192), "exact hit inclusive");
        assert_eq!(ring.nearest_at_or_below(100).map(|c| c.pos), Some(64));
        assert_eq!(ring.nearest_at_or_below(63).map(|c| c.pos), None);
    }

    #[test]
    fn lcp_tokens_exact_prefix_semantics() {
        let a: Vec<u32> = vec![1, 2, 3, 4, 5];
        assert_eq!(compute_lcp_tokens(&a, &a), 5, "identical sequences");
        assert_eq!(compute_lcp_tokens(&a, &[1, 2, 3, 4, 5, 6]), 5, "extension");
        assert_eq!(compute_lcp_tokens(&a, &[1, 2, 3]), 3, "new prompt is a prefix");
        assert_eq!(compute_lcp_tokens(&a, &[1, 2, 9, 4, 5]), 2, "edit in the middle");
        assert_eq!(compute_lcp_tokens(&a, &[9, 2, 3, 4, 5]), 0, "edit at the head");
        assert_eq!(compute_lcp_tokens(&a, &[]), 0, "empty prompt");
        assert_eq!(compute_lcp_tokens(&[], &[1]), 0, "empty processed");
    }

    #[test]
    fn rollback_plan_extend_cases() {
        // new prompt exactly repeats the live state
        assert_eq!(plan_rollback(100, 100, &[64]), RollbackPlan::Extend);
        // pure continuation — no surgery at all
        assert_eq!(plan_rollback(100, 100, &[]), RollbackPlan::Extend);
    }

    #[test]
    fn rollback_plan_reset_cases() {
        assert_eq!(plan_rollback(0, 100, &[64]), RollbackPlan::Reset, "nothing shared");
        // rollback needed but no checkpoint covers it — honest reset beats
        // a replay-from-zero that costs the same with more machinery
        assert_eq!(plan_rollback(32, 100, &[64, 128]), RollbackPlan::Reset);
    }

    #[test]
    fn rollback_plan_exact_checkpoint_hit() {
        assert_eq!(
            plan_rollback(64, 100, &[64, 128]),
            RollbackPlan::RewindTo { pos: 64 },
            "checkpoint exactly at LCP needs no replay"
        );
    }

    #[test]
    fn rollback_plan_replay_window() {
        assert_eq!(
            plan_rollback(100, 200, &[64, 128]),
            RollbackPlan::Replay { ckpt: 64, to: 100 },
            "nearest checkpoint below LCP, replay the gap"
        );
        // checkpoint beyond the LCP is useless — must pick the one below
        assert_eq!(
            plan_rollback(70, 200, &[64, 128, 192]),
            RollbackPlan::Replay { ckpt: 64, to: 70 }
        );
    }

    #[test]
    fn rollback_plan_boundary_adversarial() {
        // LCP one token past a checkpoint: replay of exactly one token
        assert_eq!(
            plan_rollback(65, 200, &[64]),
            RollbackPlan::Replay { ckpt: 64, to: 65 }
        );
        // LCP one token BEFORE the checkpoint: the checkpoint is in the
        // erased future and must not be used
        assert_eq!(
            plan_rollback(63, 200, &[64]),
            RollbackPlan::Reset,
            "checkpoint beyond LCP is foreign state"
        );
        // LCP exactly at live end minus one token of suffix
        assert_eq!(
            plan_rollback(199, 200, &[64, 128, 192]),
            RollbackPlan::Replay { ckpt: 192, to: 199 }
        );
    }

    #[test]
    fn byte_size_is_exact_against_hand_computed() {
        let pos = 32usize;
        let n_attn = 2usize;
        let n_rec = 1usize;
        let snap = synthetic(pos, n_attn, n_rec);
        let n = n_attn + n_rec;
        let mut expect = 0usize;
        // kv: 2 tensors × 2 attn layers × pos×512 floats × 4 bytes
        expect += 2 * n_attn * pos * 512 * 4;
        expect += n * std::mem::size_of::<usize>(); // kv_len
        expect += n_attn * pos * 128 * 4; // idx_raw
        // idx_pooled: 2 blocks per attn layer; per-slot Option header + content
        for _ in 0..n_attn {
            for _ in 0..pos / 16 {
                expect += std::mem::size_of::<Option<Vec<f32>>>();
                expect += 128 * 4;
            }
        }
        expect += n * 64 * 4; // gdn_state
        expect += n * 32 * 4; // gdn_conv
        expect += 48 * 4; // ple_conv
        expect += pos * 4; // tokens
        expect += pos * 2; // text_form
        expect += n_rec * 256 * 4; // dev_gdn_state
        expect += n_rec * 96 * 4; // dev_gdn_hist
        expect += 40 * 4; // dev_ple_convst
        expect += std::mem::size_of::<Vec<f32>>() * n * 5; // per-layer vec headers
        assert_eq!(snap.byte_size(), expect, "byte_size formula drifted");
    }

    #[test]
    fn empty_snapshot_is_small_but_not_free() {
        let snap = synthetic(0, 0, 1);
        let sz = snap.byte_size();
        assert!(sz > 0, "headers and bookkeeping are never free");
        assert!(sz < 4096, "but must stay trivial: {sz}");
    }

    #[test]
    fn provenance_equality_is_total() {
        let a = prov();
        let mut b = a;
        assert!(a.matches(&b));
        b.kv_mode = 1;
        assert!(!a.matches(&b));
        let mut c = a;
        c.rope_base_bits = 500_000f32.to_bits();
        assert!(!a.matches(&c));
    }

    #[test]
    fn lru_budget_invariant_holds_after_inserts() {
        let one = synthetic(16, 1, 1).byte_size();
        // budget fits exactly three small snapshots
        let mut store = SnapshotStore::new(one * 3);
        for i in 0..5 {
            let key = format!("s{i}");
            store.insert(&key, synthetic(16, 1, 1));
            assert!(store.total_bytes() <= one * 3, "budget broken after insert {i}");
            assert!(store.accounting_is_exact());
        }
        // five inserts into a three-slot budget: oldest two gone, order is LRU
        assert_eq!(store.len(), 3);
        assert!(!store.contains("s0"));
        assert!(!store.contains("s1"));
        assert!(store.contains("s4"));
    }

    #[test]
    fn touch_refreshes_recency() {
        let one = synthetic(16, 1, 1).byte_size();
        let mut store = SnapshotStore::new(one * 2);
        store.insert("a", synthetic(16, 1, 1));
        store.insert("b", synthetic(16, 1, 1));
        assert!(store.touch("a"));
        store.insert("c", synthetic(16, 1, 1));
        assert!(store.contains("a"), "touched entry must survive");
        assert!(!store.contains("b"), "untouched LRU entry evicted");
        assert!(store.accounting_is_exact());
    }

    #[test]
    fn same_key_replace_does_not_double_count() {
        let mut store = SnapshotStore::new(usize::MAX);
        store.insert("x", synthetic(16, 1, 1));
        let first = store.total_bytes();
        store.insert("x", synthetic(32, 1, 1));
        assert_eq!(store.len(), 1, "replace must not duplicate");
        assert!(store.total_bytes() > first);
        assert!(store.accounting_is_exact());
    }

    #[test]
    fn oversize_single_snapshot_is_kept_alone() {
        let one = synthetic(64, 2, 1).byte_size();
        let mut store = SnapshotStore::new(one / 2); // smaller than one snapshot
        store.insert("big", synthetic(64, 2, 1));
        assert_eq!(store.len(), 1, "oversize-alone is the documented exception");
        assert!(store.total_bytes() > one / 2);
        // but a second insert still evicts down to the single newest
        store.insert("big2", synthetic(64, 2, 1));
        assert_eq!(store.len(), 1);
        assert!(store.contains("big2"));
        assert!(store.accounting_is_exact());
    }

    #[test]
    fn take_removes_from_budget() {
        let mut store = SnapshotStore::new(usize::MAX);
        store.insert("x", synthetic(16, 1, 1));
        let sz = store.total_bytes();
        assert!(sz > 0);
        let snap = store.take("x").expect("present");
        assert_eq!(store.total_bytes(), 0, "taken bytes leave the budget");
        assert_eq!(snap.pos, 16);
        assert!(store.take("x").is_none(), "second take finds nothing");
    }
}
