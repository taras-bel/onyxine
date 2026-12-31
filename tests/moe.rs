// Integration test: build a tiny synthetic MoE GGUF and run the engine.
// Verifies the MoE router, expert tier cache and int8 KV path end-to-end.

use onyxine::engine::Engine;
use onyxine::model::Model;
use onyxine::sample::GenParams;
use onyxine::test_util::{tiny_moe_gguf, tiny_moe_gguf_typed};
use std::sync::Mutex;

// Both tests mutate the process-wide MOE_COPY/MOE_ZC mode while the Rust test
// harness runs them concurrently. Serialize the whole test bodies: Engine
// construction caches the mode, but a concurrent removal before construction
// is enough to turn the copy-tier assertions into flaky zero-copy behavior.
static MOE_MODE_ENV_LOCK: Mutex<()> = Mutex::new(());

fn lock_moe_mode_env() -> std::sync::MutexGuard<'static, ()> {
    MOE_MODE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn synthetic_moe_forward_and_tier() {
    let _env_guard = lock_moe_mode_env();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("moe.gguf");
    std::fs::write(&path, tiny_moe_gguf()).unwrap();

    // This test exercises the copy-tier cache (hit/miss accounting); the zero-copy
    // path bypasses it by design, so force the tiered path here.
    unsafe { std::env::set_var("ONYXINE_MOE_COPY", "1") };
    let model = Model::open(&path).unwrap();
    assert_eq!(model.cfg.n_expert, 4);
    assert_eq!(model.cfg.n_expert_used, 2);
    assert_eq!(model.cfg.vocab, 8);

    let mut eng = Engine::new(model, 64, false, 16).unwrap();
    let logits = eng.forward(3).unwrap();
    assert_eq!(logits.len(), 8);
    assert!(logits.iter().all(|x| x.is_finite()));
    assert_eq!(eng.tier_hits(), 0);
    assert_eq!(eng.tier_misses(), 2);
    assert!(eng.advised_bytes() > 0);

    // Second token should hit the cache for at least one expert.
    let _ = eng.forward(4).unwrap();
    assert!(eng.tier_hits() >= 1);

    let mut eng = Engine::new(Model::open(&path).unwrap(), 64, true, 0).unwrap();
    let stats = eng
        .generate(
            &[1, 3],
            &GenParams { max_tokens: 3, temperature: 0.0, ..Default::default() },
            |_, _| {},
        )
        .unwrap();
    assert_eq!(stats.generated, 3);
    assert!(stats.kv_bytes > 0);
}

#[test]
fn synthetic_moe_q2k_end_to_end() {
    let _env_guard = lock_moe_mode_env();
    // Q2_K quantized experts through the whole engine on the zero-copy path
    // (the production configuration for RAM-resident MoE): GGUF load, mmap
    // expert compute in both single and batched prefill forwards.
    unsafe { std::env::remove_var("ONYXINE_MOE_COPY") };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("moe_q2k.gguf");
    std::fs::write(&path, tiny_moe_gguf_typed(256, 256, 10)).unwrap();

    let model = Model::open(&path).unwrap();
    assert_eq!(model.cfg.n_expert, 4);
    let mut eng = Engine::new(model, 64, false, 16).unwrap();
    let logits = eng.forward(3).unwrap();
    assert_eq!(logits.len(), 8);
    assert!(logits.iter().all(|x| x.is_finite()), "q2k logits not finite: {logits:?}");
    let _ = eng.forward(4).unwrap();
    let logits2 = eng.forward(5).unwrap();
    assert!(logits2.iter().all(|x| x.is_finite()));

    // Batched prefill exercises moe_ffn_batch on the zero-copy path.
    let mut eng = Engine::new(Model::open(&path).unwrap(), 64, true, 0).unwrap();
    let stats = eng
        .generate(
            &[1, 3, 4],
            &GenParams { max_tokens: 2, temperature: 0.0, ..Default::default() },
            |_, _| {},
        )
        .unwrap();
    assert!(stats.generated >= 1);
}

