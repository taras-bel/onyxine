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

#[cfg(test)]
mod tests {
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
            dev_gdn_state: (0..n_rec).map(|l| (n_attn + l, vec![0.0f32; 256])).collect(),
            dev_gdn_hist: (0..n_rec).map(|l| (n_attn + l, vec![0.0f32; 96])).collect(),
            dev_ple_convst: Some(vec![0.0f32; 40]),
        }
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
