use super::*;

// Compare every scattered value, including tiles with only one valid row.
// Integer inputs and power-of-two scales make the reference exact.
#[test]
fn grouped_products_preserve_route_order() {
    let device = MTLCreateSystemDefaultDevice().unwrap();
    let options = MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let lib = device
        .newLibraryWithSource_options_error(
            &NSString::from_str(include_str!("../../kernels/granite.metal")),
            Some(&options),
        )
        .unwrap();
    let queue = device.newCommandQueue().unwrap();
    let allocate = |n| {
        device
            .newBufferWithLength_options(n, MTLResourceOptions::StorageModeShared)
            .unwrap()
    };
    let upload = |data: &[u8]| {
        let b = allocate(data.len());
        // SAFETY: the new shared allocation has exactly data.len() bytes.
        unsafe {
            b.contents()
                .cast::<u8>()
                .as_ptr()
                .copy_from_nonoverlapping(data.as_ptr(), data.len())
        };
        b
    };
    let k = 64;
    let n = 96;
    let used = 2;
    let size = 32 * k * n;
    let mut weights: Vec<u8> = (0..size)
        .map(|i| ((i * 17 + i / 29) % 19) as u8)
        .map(|x| x.wrapping_sub(9))
        .collect();
    for block in 0..size / 32 {
        weights.extend(if block % 2 == 0 { 0x3c00u16 } else { 0x3800u16 }.to_le_bytes());
    }
    let w = upload(&weights);
    for rows in [2, 31, 32, 33, 65] {
        // A hot expert and two alternating experts leave 29 empty buckets.
        let ids: Vec<u32> = (0..rows).flat_map(|r| [31, (r % 2) as u32]).collect();
        let routes = ids.len();
        let id_buffer = upload(&ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
        let order = allocate(routes * 4);
        let tiles = allocate(tile_bound(routes) * 16);
        let x: Vec<f32> = (0..routes * k).map(|i| (i % 13) as f32 - 6.).collect();
        let input = upload(&x.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
        let y = allocate(4 * routes * n);
        for mode in [1, 2] {
            let cmd = queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            let launch = |name: &str, groups, buffers: &[&Buffer], words: [u32; 5]| {
                let function = lib.newFunctionWithName(&NSString::from_str(name)).unwrap();
                let pipeline = device
                    .newComputePipelineStateWithFunction_error(&function)
                    .unwrap();
                enc.setComputePipelineState(&pipeline);
                for (i, b) in buffers.iter().enumerate() {
                    // SAFETY: buffers match the test kernels and live through completion.
                    unsafe { enc.setBuffer_offset_atIndex(Some(b), 0, i) };
                }
                // SAFETY: the kernel copies these five parameter words during encoding.
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::from(&words).cast(),
                        size_of_val(&words),
                        8,
                    )
                };
                let size = |width| MTLSize {
                    width,
                    height: 1,
                    depth: 1,
                };
                enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(threads(name)));
            };
            launch(
                "expert_tiles",
                1,
                &[&id_buffer, &order, &tiles],
                [routes as u32, 0, 0, 0, 0],
            );
            launch(
                "expert_mm",
                tile_bound(routes) * (n / 32),
                &[&input, &w, &y, &order, &tiles],
                [k as u32, n as u32, size as u32, mode, used as u32],
            );
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
            // SAFETY: the GPU finished writing all routes*n Float32 outputs.
            let result = unsafe {
                std::slice::from_raw_parts(y.contents().cast::<f32>().as_ptr(), routes * n)
            };
            for (route, &id) in ids.iter().enumerate() {
                let src = if mode == 1 { route / used } else { route };
                for col in 0..n {
                    let base = (id as usize * n + col) * k;
                    let expected: f32 = (0..k)
                        .map(|j| {
                            let scale = if j < 32 { 1. } else { 0.5 };
                            x[src * k + j] * (weights[base + j] as i8 as f32) * scale
                        })
                        .sum();
                    assert_eq!(
                        result[route * n + col],
                        expected,
                        "rows={rows} mode={mode} route={route} col={col}"
                    );
                }
            }
        }
    }
}
