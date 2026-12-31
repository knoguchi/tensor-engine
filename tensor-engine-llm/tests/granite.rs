use tensor_engine_ir::Graph;
use tensor_engine_llm::Granite;

// Two layers, two query heads sharing one KV head, two experts and eight tokens.
const MODEL: &str = include_str!("tiny.txt");

fn weights() -> Vec<u8> {
    let mut state = 8u32;
    (0..452)
        .flat_map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 24) as f32 / 128.0 - 1.0).to_le_bytes()
        })
        .collect()
}

#[test]
fn portable_graph_and_independent_sequences_match_the_original_example() {
    let model = Granite::read(MODEL, weights().as_slice()).unwrap();
    let text = model.graph().to_string();
    assert_eq!(text.parse::<Graph>().unwrap().to_string(), text);

    // Predictions from the pre-split Granite example at 5b1ffef.
    let mut a = model.session();
    let mut b = model.session();
    let mut x = a.step(&[0, 2, 6]).unwrap();
    let mut y = b.step(&[2, 1]).unwrap();
    assert_eq!((x, y), (3, 6));
    for pair in [(6, 4), (3, 6), (6, 4), (4, 6), (6, 4)] {
        x = a.step(&[x]).unwrap();
        y = b.step(&[y]).unwrap();
        assert_eq!((x, y), pair);
    }
    assert_eq!((a.tokens(), b.tokens()), (8, 7));
}

#[test]
fn failed_steps_leave_the_sequence_unchanged() {
    let model = Granite::read(MODEL, weights().as_slice()).unwrap();
    let mut session = model.session();
    session.step(&[0, 2]).unwrap();
    assert!(session.step(&[]).is_err());
    assert!(session.step(&[8]).is_err());
    assert_eq!(session.tokens(), 2);
    assert_eq!(session.step(&[6]).unwrap(), 3);
}

#[test]
fn reject_missing_or_inconsistent_weights_before_execution() {
    let data = weights();
    assert!(Granite::read(MODEL, &data[..data.len() - 1]).is_err());
    for bad in [
        MODEL.replace("heads 2", "heads 0"),
        MODEL.replace("blk.0.attn_q", "blk.0.missing"),
        MODEL.replace("weight 32 4", "weight 31 4"),
        MODEL.replace("weight 40 4 4", "weight 40 2 8"),
    ] {
        assert!(Granite::read(&bad, data.as_slice()).is_err());
    }
}

// Run the same sequence transitions in ordinary CI and on CUDA hardware.
fn check_device<D: tensor_engine_runtime::Device>(device: &mut D, resident: bool) {
    let model = Granite::read(MODEL, weights().as_slice()).unwrap();
    let mut session = model.device_session(device);
    let budget = 1024 * 1024;
    assert_eq!(session.step(&[0, 2, 6], budget).unwrap(), 3);
    assert_eq!(session.tokens(), 3);
    let cached = session.cached_bytes();
    assert_eq!(cached > 0, resident);
    assert!(cached <= budget);
    session.reset();
    assert_eq!(session.tokens(), 0);
    assert_eq!(session.cached_bytes(), cached);
    assert_eq!(session.step(&[2, 1], budget).unwrap(), 6);
    assert!(session.step(&[8], budget).is_err());
    assert_eq!(session.tokens(), 2);
    assert_eq!(session.step(&[6], 0).unwrap(), 4);
    assert_eq!(session.cached_bytes(), 0);
    assert_eq!(session.step(&[4], budget).unwrap(), 6);
    assert_eq!(session.cached_bytes() > 0, resident);
}

#[test]
fn device_session_with_cpu_fallback() {
    use tensor_engine_core::{BufferView, TensorError};
    use tensor_engine_runtime::{Device, DeviceOp};

    struct CpuOnly;
    impl Device for CpuOnly {
        type Buffer = ();
        fn workspace(&self, _: &DeviceOp<'_>) -> Option<usize> {
            None
        }
        fn upload(&mut self, _: BufferView<'_>) -> Result<(), TensorError> {
            unreachable!()
        }
        fn download(&mut self, _: &(), _: &mut [u8]) -> Result<(), TensorError> {
            unreachable!()
        }
        fn compute(&mut self, _: &DeviceOp<'_>, _: &[&()]) -> Result<(), TensorError> {
            unreachable!()
        }
    }
    check_device(&mut CpuOnly, false);
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
#[test]
#[ignore = "requires a CUDA GPU"]
fn cuda_reuses_granite_weights_after_reset() {
    check_device(&mut tensor_engine_cuda::Device::new().unwrap(), true);
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
#[test]
#[ignore = "requires a CUDA GPU"]
fn selected_experts_follow_the_decode_budget() {
    check_selected_experts(&mut tensor_engine_cuda::Device::new().unwrap());
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires an AMD GPU or HIP simulator"]
fn rocm_granite_sequences_and_expert_budgets() {
    let mut gpu = tensor_engine_rocm::Device::new().unwrap();
    check_device(&mut gpu, true);
    check_selected_experts(&mut gpu);
}

#[cfg(target_os = "linux")]
fn check_selected_experts(gpu: &mut impl tensor_engine_runtime::Device) {
    let model = Granite::read(MODEL, weights().as_slice()).unwrap();
    let mut cpu = model.session();
    let mut session = model.device_session(gpu);
    session.set_profiling(true);
    // 656 bytes of dense weights plus two 576-byte expert groups.
    for (tokens, budget, expected) in [
        (&[0, 2, 6][..], 4096, 6),
        (&[3][..], 1400, 3),
        (&[6][..], 1024, 0),
        (&[3][..], 4096, 6),
    ] {
        assert_eq!(
            session.step(tokens, budget).unwrap(),
            cpu.step(tokens).unwrap()
        );
        let selected: Vec<_> = session.profile().iter().filter(|op| op.selected).collect();
        assert_eq!(selected.len(), 6);
        assert_eq!(selected.iter().filter(|op| op.on_device).count(), expected);
        assert!(session.cached_bytes() <= budget);
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
#[test]
#[ignore = "requires a CUDA GPU"]
fn fused_session_switches_budgets_and_preserves_history() {
    let model = Granite::read(MODEL, weights().as_slice()).unwrap();
    let mut cpu = model.session();
    let mut gpu = tensor_engine_cuda::Device::new().unwrap();
    let mut session = model.cuda_session(&mut gpu).unwrap();
    session.set_profiling(true);
    for (tokens, budget) in [
        (&[0, 2, 6][..], 4096),
        (&[3], 1),
        (&[6, 2], 0),
        (&[4], 1400),
        (&[2, 1], 4096),
    ] {
        assert_eq!(
            session.step(tokens, budget).unwrap(),
            cpu.step(tokens).unwrap()
        );
        assert_eq!(session.kv_bytes() > 0, budget >= 1400);
        assert!(session.cached_bytes() + session.kv_bytes() <= budget);
        for (name, count) in [
            ("Embedding", 1),
            ("RmsNorm", 5),
            ("CudaAttention", 2),
            ("RouteTopK", 2),
            ("RouteWeights", 2),
            ("LastRow", 1),
            ("TokenTop1", 1),
            ("SiluMul", 2),
            ("Residual", 2),
            ("ExpertResidual", 2),
        ] {
            let calls = session
                .profile()
                .iter()
                .filter(|op| op.on_device && op.fused == Some(name))
                .count();
            assert_eq!(
                calls,
                if budget >= 1400 { count } else { 0 },
                "{name} at {budget}"
            );
        }
    }
    let old = session.tokens();
    assert!(session.step(&[8], 4096).is_err());
    assert_eq!(session.tokens(), old);
    assert_eq!(session.step(&[1], 4096).unwrap(), cpu.step(&[1]).unwrap());
    // Cross a capacity boundary on the device, then spill and restore.
    for budget in [65536, 0, 65536] {
        let tokens = [1, 3, 0, 2, 6, 4, 7];
        assert_eq!(
            session.step(&tokens, budget).unwrap(),
            cpu.step(&tokens).unwrap()
        );
        assert_eq!(
            session.kv_bytes(),
            if budget == 0 {
                0
            } else {
                session.tokens().next_power_of_two() * 32
            }
        );
    }
    session.reset();
    assert_eq!(session.kv_bytes(), 0);
    assert_eq!(session.step(&[0, 2, 6], 4096).unwrap(), 3);
}

fn reshape_model(mut edit: impl FnMut(&mut [String])) -> Granite {
    let mut metadata = String::new();
    let mut offset = 0;
    for line in MODEL.lines() {
        let mut words: Vec<_> = line.split_whitespace().map(str::to_owned).collect();
        edit(&mut words);
        if words[0] == "tensor" {
            words[2] = offset.to_string();
            offset += words[3..]
                .iter()
                .map(|v| v.parse::<usize>().unwrap())
                .product::<usize>();
        }
        metadata.push_str(&words.join(" "));
        metadata.push('\n');
    }
    let data: Vec<_> = weights().into_iter().cycle().take(offset * 4).collect();
    Granite::read(&metadata, data.as_slice()).unwrap()
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
#[test]
#[ignore = "requires a CUDA GPU"]
fn aligned_decode_selects_all_three_projections_per_layer() {
    let model = reshape_model(|words| {
        if words[1] == "embedding" {
            words[2] = "64".into();
        } else if words[0] == "tensor" {
            let kv = words[1].contains("attn_k.") || words[1].contains("attn_v.");
            for dim in &mut words[3..] {
                if dim == "4" || dim == "6" {
                    *dim = "64".into();
                }
            }
            if kv {
                words[4] = "32".into();
            }
        }
    });
    let mut gpu = tensor_engine_cuda::Device::new().unwrap();
    let mut session = model.cuda_session(&mut gpu).unwrap();
    for profile in [true, false] {
        session.set_profiling(profile);
        session.reset();
        let mut cpu = model.session();
        for (tokens, budget, expected) in [
            (&[1, 3][..], 1 << 20, 0),
            (&[2], 1 << 20, 2),
            (&[5], 1 << 20, 2),
            (&[3], 1 << 20, 2),
            (&[7], 1 << 20, 2),
            (&[4], 0, 0),
            (&[1], 1 << 20, 2),
        ] {
            assert_eq!(
                session.step(tokens, budget).unwrap(),
                cpu.step(tokens).unwrap(),
                "profile={profile} tokens={tokens:?} counts={:?}",
                session.graph_counts()
            );
            for name in ["ExpertGateUp", "SelectedMatMul"] {
                assert_eq!(
                    session
                        .profile()
                        .iter()
                        .filter(|e| e.on_device && e.fused == Some(name))
                        .count(),
                    if profile { expected } else { 0 },
                    "{name}"
                );
            }
        }
        assert_eq!(
            session.graph_counts(),
            if profile { (0, 0) } else { (2, 4) }
        );
    }
    session.reset();
    let mut cpu = model.session();
    for (tokens, budget, counts) in [
        (&[1, 2, 3][..], 1 << 20, (2, 4)),
        (&[2], 1 << 20, (3, 5)),
        (&[3], 1 << 20, (4, 6)),
        (&[0], 2 << 20, (5, 7)),
        (&[2, 5], 2 << 20, (5, 7)),
    ] {
        assert_eq!(
            session.step(tokens, budget).unwrap(),
            cpu.step(tokens).unwrap()
        );
        assert_eq!(session.graph_counts(), counts);
        let old = session.tokens();
        assert!(session.step(&[8], budget).is_err());
        assert_eq!(session.tokens(), old);
    }
    session.set_profiling(true);
    assert_eq!(
        session.step(&[6], 1 << 20).unwrap(),
        cpu.step(&[6]).unwrap()
    );
    assert_eq!(session.graph_counts(), (5, 7));
    assert_eq!(
        session.profile().iter().map(|e| e.uploaded).sum::<usize>(),
        4
    );
}

#[test]
fn incremental_kv_matches_full_prompt_with_two_kv_heads() {
    let model = reshape_model(|words| {
        if words[1] == "kv_heads" {
            words[2] = "2".into();
        } else if words[1].contains("attn_k.") || words[1].contains("attn_v.") {
            words[4] = "4".into();
        }
    });
    assert_eq!(model.graph().outputs().len(), 2);
    assert_eq!(model.session_graph().outputs().len(), 5);
    let mut seq = model.session();
    let mut prompt = Vec::new();
    for tokens in [&[1, 5, 3][..], &[2, 0], &[6], &[1, 1, 2, 7], &[3]] {
        prompt.extend_from_slice(tokens);
        assert_eq!(
            seq.step(tokens).unwrap(),
            model.session().step(&prompt).unwrap()
        );
        assert_eq!(seq.tokens(), prompt.len());
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
#[test]
#[ignore = "requires a CUDA GPU"]
fn grouped_prefill_respects_routing_threshold_and_budget() {
    let model = Granite::read(MODEL, weights().as_slice()).unwrap();
    let mut gpu = tensor_engine_cuda::Device::new().unwrap();
    let mut session = model.cuda_session(&mut gpu).unwrap();
    session.set_profiling(true);
    let mut cpu = model.session();
    for (count, budget, grouped) in [
        (7, 65536, false),
        (8, 65536, true),
        (1, 65536, false),
        (33, 64, false),
        (35, 65536, true),
    ] {
        let tokens: Vec<_> = (0..count).map(|i| i % 8).collect();
        assert_eq!(
            session.step(&tokens, budget).unwrap(),
            cpu.step(&tokens).unwrap()
        );
        let groups = session
            .profile()
            .iter()
            .filter(|event| event.on_device && event.fused == Some("GroupedExpertGEMM"))
            .count();
        let selected = session
            .profile()
            .iter()
            .filter(|event| event.selected)
            .count();
        assert_eq!((groups, selected), if grouped { (6, 0) } else { (0, 6) });
        assert!(session.cached_bytes() <= budget);
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
#[test]
#[ignore = "requires a CUDA GPU"]
fn expert_residual_obeys_the_exact_budget_and_avoids_down_downloads() {
    let model = Granite::read(MODEL, weights().as_slice()).unwrap();
    let mut gpu = tensor_engine_cuda::Device::new().unwrap();
    let mut session = model.cuda_session(&mut gpu).unwrap();
    session.set_profiling(true);
    // One token, two choices, four features. Count residual, down, shares and result.
    let bytes = 4 * (4 + 2 * 4 + 2 + 4);
    for (budget, tokens) in [
        (bytes - 1, &[1][..]),
        (bytes, &[1]),
        (65536, &[0, 1, 2, 3, 4, 5, 6, 7]),
        (65536, &[3]),
    ] {
        session.reset();
        assert_eq!(
            session.step(tokens, budget).unwrap(),
            model.session().step(tokens).unwrap()
        );
        let events: Vec<_> = session
            .profile()
            .iter()
            .filter(|e| e.fused == Some("ExpertResidual"))
            .collect();
        assert_eq!(events.len(), if budget < bytes { 0 } else { 2 });
        if budget == 65536 {
            // The final prediction export is outside the node profile.
            assert_eq!(
                session
                    .profile()
                    .iter()
                    .map(|e| e.downloaded)
                    .sum::<usize>(),
                0
            );
            for event in events {
                assert_eq!(event.downloaded, 0);
                assert_eq!(event.uploaded, 0);
            }
        }
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
#[test]
#[ignore = "requires a CUDA GPU"]
fn packed_q8_matches_expanded_cpu_through_growth_and_reset() {
    use tensor_engine_llm::GraniteQ8;
    let mut metadata = String::new();
    let mut packed = Vec::new();
    let mut expanded = Vec::new();
    let mut seed = 42u32;
    let mut code = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as i8
    };
    for line in MODEL.lines() {
        let mut w: Vec<_> = line.split_whitespace().map(str::to_owned).collect();
        if w[1] == "embedding" {
            w[2] = "128".into();
        }
        if w[0] == "tensor" {
            w[2] = (expanded.len() / 4).to_string();
            let kv = w[1].contains("attn_k.") || w[1].contains("attn_v.");
            for d in &mut w[3..] {
                if d == "4" {
                    *d = "128".into();
                } else if d == "6" || kv {
                    *d = "64".into();
                }
            }
            let dims: Vec<usize> = w[3..].iter().map(|v| v.parse().unwrap()).collect();
            let len = dims.iter().product::<usize>();
            if dims.len() == 1 || w[1].ends_with("gate_inp.weight") {
                for _ in 0..len {
                    let v = if dims.len() == 1 {
                        1f32
                    } else {
                        code() as f32 / 1024.
                    };
                    expanded.extend(v.to_le_bytes());
                    packed.extend(v.to_le_bytes());
                }
            } else {
                let k = dims[dims.len() - 2];
                let n = dims[dims.len() - 1];
                let mut matrix = vec![0f32; len];
                for i in 0..len {
                    let q = code();
                    packed.push(q as u8);
                    let scale = if i / 32 % 2 == 0 {
                        1. / 1024.
                    } else {
                        -1. / 2048.
                    };
                    matrix[i / (k * n) * k * n + i % k * n + i / k % n] = q as f32 * scale;
                }
                for i in 0..len / 32 {
                    packed.extend(if i % 2 == 0 { 0x1400u16 } else { 0x9000u16 }.to_le_bytes());
                }
                expanded.extend(matrix.into_iter().flat_map(f32::to_le_bytes));
            }
        }
        metadata.push_str(&w.join(" "));
        metadata.push('\n');
    }
    let cpu = Granite::read(&metadata, &expanded[..]).unwrap();
    let meta = format!("granite-q8_0-v1\n{metadata}");
    assert!(GraniteQ8::read(&meta, &packed[..packed.len() - 1]).is_err());
    let model = GraniteQ8::read(&meta, &packed[..]).unwrap();
    let gpu = tensor_engine_cuda::Device::new().unwrap();
    assert!(model.cuda_session(&gpu, packed.len() - 1).is_err());
    let mut limited = model.cuda_session(&gpu, packed.len()).unwrap();
    assert!(limited.step(&[1]).is_err());
    let mut session = model.cuda_session(&gpu, 1 << 23).unwrap();
    for prompt in [vec![1, 3], (0..35).map(|i| i % 8).collect()] {
        session.reset();
        let mut reference = cpu.session();
        assert_eq!(session.cached_bytes(), packed.len());
        assert!(session.step(&[8]).is_err());
        for batch in [&prompt[..], &[5], &[7], &[3], &[2, 1], &[4]] {
            assert_eq!(session.step(batch).unwrap(), reference.step(batch).unwrap());
        }
    }
    assert_eq!(session.graph_counts().1, 8);
    // Q8_1 changes rounding. Compare matrix prefill to token-at-a-time
    // DP4A over the same prompt with both 64- and 128-wide inputs.
    let mut quant = model.cuda_session_q81(&gpu, 1 << 23).unwrap();
    let prompt: Vec<_> = (0..35).map(|i| i % 8).collect();
    let first = quant.step(&prompt).unwrap();
    let next = quant.step(&[3]).unwrap();
    assert_eq!(quant.cached_bytes(), packed.len());
    quant.reset();
    let mut id = 0;
    for token in prompt {
        id = quant.step(&[token]).unwrap();
    }
    assert_eq!(id, first);
    assert_eq!(quant.step(&[3]).unwrap(), next);
    assert_eq!(quant.graph_counts().1, 37);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_reuses_granite_weights_after_reset() {
    check_device(&mut tensor_engine_metal::Device::new().unwrap(), true);
}
