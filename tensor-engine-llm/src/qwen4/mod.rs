//! Qwen4 MoE text decoding with portable Tensor Engine graphs. The model reads each projection, embedding
//! row and routed expert directly from a local safetensors checkpoint.
//! A session owns one sequence and a byte-limited cache of decoded weights.
mod attention;
mod device;
pub use device::DeviceStats;
mod model;
mod ops;
mod packed;
mod resident;
mod weights;

use model::{Config, Decoder};
use serde::Deserialize;
use std::{
    fs::File,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

pub use weights::WeightReadCache;
use weights::Weights;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_reader(File::open(path)?)?)
}

#[derive(Deserialize)]
struct Metadata {
    model_type: String,
    text_config: Config,
}

/// Reads served by the decoded weight cache and the backing files.
#[derive(Clone, Copy, Debug, Default)]
pub struct StorageStats {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub coalesced_reads: u64,
    pub expert_cache_hits: u64,
    pub expert_cache_misses: u64,
    pub expert_bytes: u64,
}

/// Single-sequence decoder for Qwen4-35B-A3B.
pub struct Session {
    model: Decoder,
    resident: Option<Box<dyn resident::Resident>>,
    stop: Vec<u32>,
}

impl Session {
    /// Index the checkpoint without reading tensor payloads. Each session
    /// starts with a private cache of retained F32 weights. Scratch space and
    /// sequence state are extra. Use [Self::open_shared] to opt into sharing.
    pub fn open(root: &Path, cache_bytes: usize) -> Result<Self> {
        let meta: Metadata = json(&root.join("config.json"))?;
        if meta.model_type != "qwen4_moe" {
            return Err("expected Qwen4 MoE".into());
        }
        let weights = Weights::open(root, cache_bytes)?;
        let mut stop = vec![meta.text_config.eos_token_id];
        let generation = root.join("generation_config.json");
        if generation.exists() {
            let cfg: serde_json::Value = json(&generation)?;
            if let Some(eos) = cfg.get("eos_token_id") {
                stop = if eos.is_array() {
                    serde_json::from_value(eos.clone())?
                } else {
                    vec![serde_json::from_value(eos.clone())?]
                };
            }
        }
        Ok(Self {
            resident: None,
            model: Decoder::new(meta.text_config, weights)?,
            stop,
        })
    }

    /// Share decoded host weights across sessions from this checkpoint. The
    /// canonical checkpoint directory is the namespace. Its files must stay
    /// immutable until all sessions opened against the cache have been dropped.
    /// Sequence state and accelerator caches are still owned by each session.
    pub fn open_shared(root: &Path, cache: &WeightReadCache) -> Result<Self> {
        let root = root.canonicalize()?;
        let mut session = Self::open(&root, 0)?;
        session.model.weights.coordinate(root, cache);
        Ok(session)
    }

    /// Use the same portable graphs with a TE device and a separate byte
    /// budget for placement and retained weights. Zero keeps all work on CPU.
    pub fn with_device<D: tensor_engine_runtime::Device + 'static>(
        mut self,
        device: D,
        budget: usize,
    ) -> Self {
        if self.resident.take().is_some() {
            self.reset()
        }
        self.model.weights.ops.backend = Some(device::accelerator(device, budget));
        self
    }

    /// Start a fresh sequence with strictly device-only graph execution.
    /// Insufficient budget or missing kernels return an error without CPU fallback.
    pub fn with_resident_device<D: tensor_engine_runtime::Device + 'static>(
        mut self,
        device: D,
        budget: usize,
    ) -> Self {
        self.reset();
        self.model.weights.ops.backend = None;
        self.resident = Some(resident::new(
            device,
            budget,
            self.model.c.num_hidden_layers,
            self.model.weights.combine,
        ));
        self
    }

    /// Cumulative device activity across steps and sequence resets.
    pub fn device_stats(&self) -> Option<DeviceStats> {
        if let Some(r) = &self.resident {
            return Some(r.stats());
        }
        self.model.weights.ops.backend.as_ref().map(|b| b.stats())
    }

    /// Cumulative physical buffer allocation and reuse counters of the resident
    /// pipeline, including earlier sequences. Driver allocations are separate.
    pub fn pool_stats(&self) -> Option<tensor_engine_runtime::ResidentPoolStats> {
        self.resident.as_ref()?.pool_stats()
    }

    /// Clear token history and layer states, keeping cached weights.
    pub fn reset(&mut self) {
        if let Some(r) = &mut self.resident {
            r.reset()
        }
        self.model.reset()
    }

    /// Check this flag at weight boundaries and before publishing a prediction.
    /// An interrupted inference drains queued GPU work and resets sequence state.
    /// Dropping the session also closes checkpoint files and releases the caches.
    pub fn set_cancel_flag(&mut self, flag: Arc<AtomicBool>) {
        self.model.weights.cancelled = Some(flag);
    }

    pub fn storage_stats(&self) -> StorageStats {
        self.model.weights.storage
    }

    /// Append one token. Request scores only where needed. On an execution
    /// error the sequence is cleared because some layers may have advanced.
    pub fn step(&mut self, token: u32, scores: bool) -> Result<Option<Vec<f32>>> {
        let result = if let Some(r) = &mut self.resident {
            r.step(&mut self.model.weights, &self.model.c, token, scores, None)
        } else {
            self.model
                .step(token)
                .and_then(|hidden| scores.then(|| self.model.logits(&hidden)).transpose())
        };
        let result = result.and_then(|value| {
            self.model.weights.check_cancelled()?;
            Ok(value)
        });
        if result.is_err() {
            self.reset();
        }
        result
    }

    /// Append a prompt, returning the greedy prediction at its final position.
    /// Eligible resident models process the prefix in layer-major chunks.
    pub fn prefill_greedy(&mut self, tokens: &[u32]) -> Result<u32> {
        let (&last, prefix) = tokens.split_last().ok_or("empty token sequence")?;
        if let Some(r) = &mut self.resident {
            let result = r
                .prefill(&mut self.model.weights, &self.model.c, tokens)
                .and_then(|next| {
                    self.model.weights.check_cancelled()?;
                    Ok(next)
                });
            if result.is_err() {
                self.reset();
            }
            return result;
        } else {
            for &id in prefix {
                self.step(id, false)?;
            }
        }
        self.step_greedy(last)
    }

    /// Append one token and select the next token. The resident path
    /// downloads the winning ID instead of the full vocabulary.
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        if let Some(r) = &mut self.resident {
            let mut next = 0;
            if let Err(error) = r
                .step(
                    &mut self.model.weights,
                    &self.model.c,
                    token,
                    true,
                    Some(&mut next),
                )
                .and_then(|_| self.model.weights.check_cancelled())
            {
                self.reset();
                return Err(error);
            }
            Ok(next)
        } else {
            Self::greedy(&self.step(token, true)?.ok_or("missing logits")?)
        }
    }

    /// Greedy choice with the same tie-breaking as other Tensor Engine graphs.
    pub fn greedy(scores: &[f32]) -> Result<u32> {
        if scores.is_empty() || scores.iter().any(|x| !x.is_finite()) {
            return Err("invalid logits".into());
        }
        Ok(ops::top(scores, 1, false)?[0].0 as u32)
    }

    /// True for an end-of-generation token listed by the checkpoint.
    pub fn is_stop(&self, id: u32) -> bool {
        self.stop.contains(&id)
    }
    /// Combined size of all indexed shard files.
    pub fn checkpoint_bytes(&self) -> u64 {
        self.model.weights.total
    }
    /// Bytes requested from the weight files, excluding headers.
    pub fn bytes_read(&self) -> u64 {
        self.model.weights.bytes
    }
    /// High water mark of retained weights in the private or shared cache.
    pub fn peak_cache_bytes(&self) -> usize {
        self.model.weights.peak_cache_bytes()
    }
}

/// The checkpoint's compatibility tokenizer for single-turn text prompts.
pub struct Tokenizer(tokenizers::Tokenizer);
impl Tokenizer {
    pub fn open(root: &Path) -> Result<Self> {
        Ok(Self(tokenizers::Tokenizer::from_file(
            root.join("tokenizer-compat/tokenizer.json"),
        )?))
    }
    /// Apply the single-user template with reasoning disabled.
    pub fn encode(&self, prompt: &str) -> Result<Vec<u32>> {
        let text = format!(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );

        Ok(self.0.encode(text, false)?.get_ids().to_vec())
    }
    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.0.decode(tokens, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_checkpoint_read_can_restart_the_sequence() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/qwen4/tiny");
        let mut session = Session::open(&root, 0)?;
        let ids = [4, 9, 1, 2, 7, 13, 33, 19, 5, 8, 10, 20];
        session.step_greedy(ids[0])?;
        let bytes = session.bytes_read();
        let flag = Arc::new(AtomicBool::new(true));
        session.set_cancel_flag(flag.clone());
        let error = session.step_greedy(ids[1]).unwrap_err();
        assert_eq!(
            error
                .downcast_ref::<tensor_engine_core::TensorError>()
                .unwrap()
                .code(),
            tensor_engine_core::ErrorCode::Cancelled
        );
        assert_eq!(session.bytes_read(), bytes);
        flag.store(false, std::sync::atomic::Ordering::Release);
        assert_eq!(session.prefill_greedy(&ids)?, 9);
        Ok(())
    }

    #[test]
    fn shared_checkpoint_cache_matches_private_cpu_outputs() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/qwen4/tiny");
        let cache = WeightReadCache::new(1 << 20);
        let ids = [4, 9, 1, 2, 7, 13, 33, 19, 5, 8, 10, 20];
        let mut private = Session::open(&root, 1 << 20)?;
        let mut separate = Session::open(&root, 1 << 20)?;
        let expected = private.prefill_greedy(&ids)?;
        assert_eq!(expected, 9);
        assert_eq!(separate.prefill_greedy(&ids)?, expected);
        assert_eq!(private.bytes_read(), separate.bytes_read());
        assert!(private.bytes_read() > 0);

        let mut first = Session::open_shared(&root, &cache)?;
        let mut second = Session::open_shared(&root, &cache)?;
        assert_eq!(first.prefill_greedy(&ids)?, expected);
        assert_eq!(second.prefill_greedy(&ids)?, expected);
        assert!(second.storage_stats().cache_hits > 0);
        assert!(second.bytes_read() < first.bytes_read());
        drop(first);
        assert!(cache.usage().bytes > 0);
        drop(second);
        assert_eq!(cache.usage().bytes, 0);
        Ok(())
    }

    #[cfg(all(target_os = "linux", feature = "cuda"))]
    #[test]
    #[ignore = "requires CUDA"]
    fn cuda_sessions_share_decoded_weights() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/qwen4/tiny");
        let cache = WeightReadCache::new(1 << 20);
        let ids = [4, 9, 1, 2, 7, 13, 33, 19, 5, 8, 10, 20];
        let mut first = Session::open_shared(&root, &cache)?
            .with_resident_device(tensor_engine_cuda::Device::new()?, 1 << 20);
        let mut second = Session::open_shared(&root, &cache)?
            .with_resident_device(tensor_engine_cuda::Device::new()?, 1 << 20);
        assert_eq!(first.prefill_greedy(&ids)?, 9);
        assert_eq!(second.prefill_greedy(&ids)?, 9);
        assert!(second.storage_stats().cache_hits > 0);
        assert!(second.bytes_read() < first.bytes_read());
        assert!(second.device_stats().unwrap().device_graphs > 0);
        Ok(())
    }

    fn fixture(cache: usize) -> Result<Decoder> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/qwen4/tiny");
        let meta: Metadata = json(&root.join("config.json"))?;
        Decoder::new(meta.text_config, Weights::open(&root, cache)?)
    }

    #[test]
    fn every_logit_matches_llama_cpp_with_and_without_eviction() -> Result<()> {
        let tokens = [4, 9, 1, 2, 7, 13, 33, 19, 5, 8, 10, 20];
        let expected = include_str!("../../examples/qwen4/tiny/llama.txt")
            .split_whitespace()
            .map(str::parse::<f32>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut reads = vec![];
        for limit in [0, 8192, 1 << 20] {
            let mut model = fixture(limit)?;
            let n = model.c.vocab_size;
            assert_eq!(expected.len(), n * tokens.len());
            for (pos, token) in tokens.into_iter().enumerate() {
                let hidden = model.step(token)?;
                let scores = model.logits(&hidden)?;
                let gold = &expected[pos * n..(pos + 1) * n];
                assert_eq!(
                    ops::top(&scores, 1, false)?[0].0,
                    ops::top(gold, 1, false)?[0].0
                );
                for (id, (a, b)) in scores.iter().zip(gold).enumerate() {
                    assert!((a - b).abs() < 1e-4, "step {pos} logit {id}: {a} vs {b}");
                }
                assert!(model.weights.peak <= limit);
            }
            reads.push(model.weights.bytes);
        }
        assert!(reads[2] < reads[0]);
        Ok(())
    }

    #[test]
    fn session_replays_after_reset_and_skips_prompt_logits() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/qwen4/tiny");
        let mut session = Session::open(&root, 1 << 20)?;
        let first = session.step(4, true)?.unwrap();
        let second = session.step(9, true)?.unwrap();
        session.reset();
        assert!(session.step(4, false)?.is_none());
        assert_eq!(session.step(9, true)?.unwrap(), second);
        assert!(session.step(u32::MAX, false).is_err());
        assert_eq!(session.step(4, true)?.unwrap(), first);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_budget_and_replay() -> Result<()> {
        check_device(tensor_engine_metal::Device::new)
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires an AMD GPU or HIP simulator"]
    fn rocm_budget_and_replay() -> Result<()> {
        check_device(tensor_engine_rocm::Device::new)
    }

    #[cfg(all(target_os = "linux", feature = "cuda"))]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_budget_and_replay() -> Result<()> {
        check_device(tensor_engine_cuda::Device::new)
    }

    #[cfg(all(target_os = "linux", feature = "cuda"))]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_region_replay_uses_current_tokens_and_state() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/qwen4/tiny");
        let mut direct = Session::open(&root, 1 << 20)?
            .with_resident_device(tensor_engine_cuda::Device::new()?, 1 << 20);
        let mut replay = Session::open(&root, 1 << 20)?.with_resident_device(
            tensor_engine_cuda::Device::new()?.with_region_replay(),
            1 << 20,
        );
        // Change token bindings at the same shape, then change the shape
        // and return to the first sequence after resetting the KV cache.
        let a = [4, 9, 1, 2, 7, 13, 33, 19, 5, 8, 10, 20];
        let mut b = a;
        b.reverse();
        for ids in [&a[..], &b, &b[..5], &a] {
            direct.reset();
            replay.reset();
            assert_eq!(direct.prefill_greedy(ids)?, replay.prefill_greedy(ids)?);
            for &token in ids.iter().take(5) {
                let expected = direct.step(token, true)?.unwrap();
                let actual = replay.step(token, true)?.unwrap();
                assert_eq!(actual, expected);
            }
        }
        assert_eq!(direct.device_stats().unwrap().regions, Default::default());
        let stats = replay.device_stats().unwrap().regions;
        assert!(stats.captures > 0 && stats.replays > 0, "{stats:?}");
        Ok(())
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn check_device<D: tensor_engine_runtime::Device + 'static>(
        new: impl Fn() -> std::result::Result<D, tensor_engine_core::TensorError>,
    ) -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/qwen4/tiny");
        let expected = include_str!("../../examples/qwen4/tiny/llama.txt")
            .split_whitespace()
            .map(str::parse::<f32>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        // Nonempty initial state, partial index groups and a second
        // chunk. Compare every continuation logit with sequential execution.
        let mut batched = Session::open(&root, 1 << 20)?;
        batched.model.weights.combine = true;
        let gpu = new()?;
        let routes = gpu.grouped_row_dispatches().is_some()
            && std::env::var("TE_QWEN4_DEVICE_ROUTES").as_deref() != Ok("0");
        let mut batched = batched.with_resident_device(gpu, 1 << 20);
        // Exercise both the original per-matrix bindings and packed banks
        // without changing a process-wide environment variable during tests.
        let mut sequential = Session::open(&root, 1 << 20)?;
        sequential.model.weights.combine = false;
        let mut sequential = sequential.with_resident_device(new()?, 1 << 20);
        for len in [3, 5, 34, 8] {
            let ids: Vec<u32> = (0..len).map(|i| (i * 17 + 4) % 64).collect();
            let before = batched.device_stats().unwrap().downloaded_bytes;
            let predicted = batched.prefill_greedy(&ids)?;
            if routes {
                // Only the predicted token crosses the device boundary.
                assert_eq!(batched.device_stats().unwrap().downloaded_bytes - before, 4);
            }
            for &id in &ids[..ids.len() - 1] {
                sequential.step(id, false)?;
            }
            assert_eq!(predicted, sequential.step_greedy(*ids.last().unwrap())?);
            let a = batched.step(5, true)?.unwrap();
            let b = sequential.step(5, true)?.unwrap();
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-3, "prefix {len}: {x} vs {y}");
            }
        }
        assert!(
            batched.device_stats().unwrap().device_graphs
                < sequential.device_stats().unwrap().device_graphs
        );
        if routes {
            assert!(batched.device_stats().unwrap().grouped_dispatches >= 2);
        }
        assert_eq!(sequential.device_stats().unwrap().products_saved, 0);
        assert!(batched.device_stats().unwrap().products_saved > 0);
        let mut too_small = Session::open(&root, 0)?.with_resident_device(new()?, 1);
        assert!(too_small.step(4, true).is_err());
        for (budget, strict) in [
            (1 << 20, true),
            (128 << 10, true),
            (0, false),
            (8192, false),
            (1 << 20, false),
        ] {
            let model = Session::open(&root, 0)?;
            let mut session = if strict {
                model.with_resident_device(new()?, budget)
            } else {
                model.with_device(new()?, budget)
            };
            for (pos, id) in [4, 9, 1, 2, 7, 13, 33, 19, 5, 8, 10, 20]
                .into_iter()
                .enumerate()
            {
                let scores = session.step(id, true)?.unwrap();
                for (i, &v) in scores.iter().enumerate() {
                    let gold = expected[pos * 64 + i];
                    assert!(
                        (v - gold).abs() < 1e-3,
                        "budget {budget} pos {pos} logit {i}: {v} vs {gold}"
                    );
                }
            }
            let stats = session.device_stats().unwrap();
            eprintln!("{budget} {stats:?}");
            if strict {
                assert!(stats.resident_bytes > 0);
                assert!(stats.plan_hits > 0);
                assert!(stats.scan_dispatches > 0);
                let selectors = if budget == 1 << 20 { 0 } else { 4 };
                assert_eq!(stats.downloaded_bytes, 12 * (64 + selectors) * 4);
                session.reset();
                assert_eq!(session.device_stats().unwrap().resident_bytes, 0);
                // Cross a sparse group boundary and then exercise the tail.
                let mut id = session.prefill_greedy(&[4, 9, 1, 2, 7, 13, 33, 19, 5, 8, 10, 20])?;
                assert_eq!(id, 9);
                for gold in [15, 32, 11, 50, 62, 43, 39] {
                    id = session.step_greedy(id)?;
                    assert_eq!(id, gold);
                }
                assert_eq!(
                    session.device_stats().unwrap().downloaded_bytes - stats.downloaded_bytes,
                    // Batching includes the final token in the first layer.
                    // Only the streamed path also reads selectors in decode.
                    if selectors == 0 && routes {
                        8 * 4
                    } else if selectors == 0 {
                        (12 * 2 + 8) * 4
                    } else {
                        (11 * 2 + 8 * selectors + 8) * 4
                    }
                );
                assert!(session.device_stats().unwrap().plan_hits > stats.plan_hits);
                session.reset();
                // Fail after the first token has queued some Metal work.
                assert!(session.prefill_greedy(&[4, 64, 1]).is_err());
                assert_eq!(session.device_stats().unwrap().resident_bytes, 0);
                assert_eq!(
                    session.prefill_greedy(&[4])?,
                    Session::greedy(&expected[..64])?
                );
            }
            assert!(stats.cached_bytes + stats.resident_bytes <= budget);
            assert_eq!(stats.uploaded_bytes > 0, budget > 0);
            assert_eq!(stats.device_graphs > 0, budget > 0);
            if budget == 1 << 20 {
                session.reset();
                session.step(4, true)?;
                assert!(
                    session.device_stats().unwrap().matched_weight_bytes
                        > stats.matched_weight_bytes
                );
            }
        }
        Ok(())
    }

    #[test]
    fn invalid_input_is_rejected_before_reading_weights() -> Result<()> {
        let mut model = fixture(0)?;
        assert!(model.step(64).is_err());
        assert!(
            model
                .weights
                .range("embed_tokens.weight", usize::MAX, 2)
                .is_err()
        );
        assert_eq!(model.weights.bytes, 0);
        Ok(())
    }
}
