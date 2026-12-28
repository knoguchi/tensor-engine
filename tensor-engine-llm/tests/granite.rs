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
    let model = Granite::read(MODEL, weights().as_slice()).unwrap();
    let mut cpu = model.session();
    let mut gpu = tensor_engine_cuda::Device::new().unwrap();
    let mut session = model.device_session(&mut gpu);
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
        for (name, count) in [("RmsNorm", 5), ("RoPE", 4), ("SiluMul", 2), ("Residual", 4)] {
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
    session.reset();
    assert_eq!(session.step(&[0, 2, 6], 4096).unwrap(), 3);
}
