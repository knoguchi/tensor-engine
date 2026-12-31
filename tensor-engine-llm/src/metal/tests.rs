use super::*;

struct Fixture {
    device: Handle<dyn MTLDevice>,
    lib: Handle<dyn MTLLibrary>,
    queue: Handle<dyn MTLCommandQueue>,
}
impl Fixture {
    fn new() -> Self {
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
        Self { device, lib, queue }
    }
    fn allocate(&self, n: usize) -> Buffer {
        self.device
            .newBufferWithLength_options(n, MTLResourceOptions::StorageModeShared)
            .unwrap()
    }
    fn upload(&self, data: &[u8]) -> Buffer {
        let b = self.allocate(data.len());
        // SAFETY: the new shared allocation has exactly data.len() bytes.
        unsafe {
            b.contents()
                .cast::<u8>()
                .as_ptr()
                .copy_from_nonoverlapping(data.as_ptr(), data.len())
        };
        b
    }
    fn launch<const N: usize>(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        name: &str,
        groups: usize,
        buffers: &[&Buffer],
        words: [u32; N],
    ) {
        let function = self
            .lib
            .newFunctionWithName(&NSString::from_str(name))
            .unwrap();
        let pipeline = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .unwrap();
        enc.setComputePipelineState(&pipeline);
        for (i, b) in buffers.iter().enumerate() {
            // SAFETY: buffers match the test kernels and live through completion.
            unsafe { enc.setBuffer_offset_atIndex(Some(b), 0, i) };
        }
        // SAFETY: the kernel copies these parameter words during encoding.
        unsafe {
            enc.setBytes_length_atIndex(NonNull::from(&words).cast(), size_of_val(&words), 8)
        };
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(threads(name)));
    }
}

// Compare every scattered value, including tiles with only one valid row.
// Dyadic inputs and scales make the dot products exact. GLU also uses exp.
#[test]
fn grouped_products_preserve_route_order() {
    let gpu = Fixture::new();
    let k = 64;
    let n: usize = 96;
    let used = 2;
    let size = 32 * k * n;
    let mut weights: Vec<u8> = (0..size)
        .map(|i| ((i * 17 + i / 29) % 19) as u8)
        .map(|x| x.wrapping_sub(9))
        .collect();
    for block in 0..size / 32 {
        weights.extend(if block % 2 == 0 { 0x3c00u16 } else { 0x3800u16 }.to_le_bytes());
    }
    let w = gpu.upload(&weights);
    let mut up = weights.clone();
    up[..size].rotate_left(53);
    let up_buffer = gpu.upload(&up);
    for rows in [2, 31, 32, 33, 63, 64, 65, 129] {
        // A hot expert and two alternating experts leave 29 empty buckets.
        let ids: Vec<u32> = (0..rows).flat_map(|r| [31, (r % 2) as u32]).collect();
        let routes = ids.len();
        let id_buffer = gpu.upload(&ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
        let order = gpu.allocate(routes * 4);
        let tiles = gpu.allocate(tile_bound(routes) * 16);
        let x: Vec<f32> = (0..routes * k)
            .map(|i| ((i % 13) as f32 - 6.) / 64.)
            .collect();
        let input = gpu.upload(&x.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
        let y = gpu.allocate(4 * routes * n);
        for mode in [1, 2] {
            let cmd = gpu.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            gpu.launch(
                &enc,
                "expert_tiles",
                1,
                &[&id_buffer, &order, &tiles],
                [routes as u32, 0, 0, 0, 0],
            );
            let params = [k as u32, n as u32, size as u32, mode, used as u32];
            if mode == 1 {
                gpu.launch(
                    &enc,
                    "expert_glu",
                    tile_bound(routes) * (n / 32),
                    &[&input, &w, &y, &order, &tiles, &up_buffer],
                    params,
                );
            } else {
                gpu.launch(
                    &enc,
                    "tiled_mm",
                    tile_bound(routes) * n.div_ceil(64),
                    &[&input, &w, &y, &order, &tiles],
                    params,
                );
            }
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
            // SAFETY: the GPU finished writing all routes*n Float32 outputs.
            let result = unsafe {
                std::slice::from_raw_parts(y.contents().cast::<f32>().as_ptr(), routes * n)
            };
            // SAFETY: expert_tiles wrote one original route index per packed row.
            let packed = unsafe {
                std::slice::from_raw_parts(order.contents().cast::<u32>().as_ptr(), routes)
            };
            let mut permutation = packed.to_vec();
            permutation.sort_unstable();
            assert_eq!(permutation, (0..routes as u32).collect::<Vec<_>>());
            for (index, &route) in packed.iter().enumerate() {
                let route = route as usize;
                let id = ids[route] as usize;
                let (src, dst) = if mode == 1 {
                    (route / used, index)
                } else {
                    (index, route)
                };
                for col in 0..n {
                    let base = (id * n + col) * k;
                    let dot = |codes: &[u8]| -> f32 {
                        (0..k)
                            .map(|j| {
                                let scale = if j < 32 { 1. } else { 0.5 };
                                x[src * k + j] * (codes[base + j] as i8 as f32) * scale
                            })
                            .sum()
                    };
                    let gate = dot(&weights);
                    let expected = if mode == 1 {
                        gate / (1. + (-gate).exp()) * dot(&up)
                    } else {
                        gate
                    };
                    let actual = result[dst * n + col];
                    let tolerance = if mode == 1 {
                        1e-5 * (1. + expected.abs())
                    } else {
                        0.
                    };
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "rows={rows} mode={mode} route={route} col={col} {actual} vs {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn paged_attention_matches_serial_scan() {
    let gpu = Fixture::new();
    let floats = |n: usize| {
        gpu.upload(
            &(0..n)
                .flat_map(|i| (((i * 37 + i / 137) % 127) as f32 / 32. - 2.).to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    for (rows, prefix) in [
        (2usize, 0),
        (7, 13),
        (8, 8),
        (9, 15),
        (15, 7),
        (16, 0),
        (17, 1),
        (33, 16),
        (1, 16),
        (1, 1030),
        (1, 4096),
    ] {
        let pages = (rows + prefix).div_ceil(PAGE);
        let mut table: Vec<u32> = (0..rows)
            .flat_map(|i| [0, (prefix + i) as u32, (3 * rows) as u32])
            .collect();
        table.extend((0..pages as u32).rev());
        let meta = gpu.upload(
            &table
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let len = rows * 4 * 64;
        let q = floats(len);
        let kv = floats((1 + pages) * PAGE * 2 * 2 * 64);
        let expected = gpu.allocate(len * 4);
        let actual = gpu.allocate(len * 4);
        let params = |last: usize| [4, 2, PAGE as u32, 0.125f32.to_bits(), last as u32, 0];
        let cmd = gpu.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        gpu.launch(
            &enc,
            "attend",
            rows * 4,
            &[&q, &kv, &meta, &expected],
            params(1),
        );
        if rows > 1 {
            gpu.launch(
                &enc,
                "flash_prefill",
                rows.div_ceil(8) * 4,
                &[&q, &kv, &meta, &actual],
                params(rows),
            );
        } else {
            let parts = pages.min(MAX_PARTS);
            let tmp = gpu.allocate(4 * parts * 66 * 4);
            gpu.launch(
                &enc,
                "attend",
                4 * parts,
                &[&q, &kv, &meta, &tmp],
                params(parts),
            );
            gpu.launch(
                &enc,
                "merge_attention",
                4,
                &[&tmp, &actual],
                [parts as u32, 0, 0, 0, 0],
            );
        }
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        for i in 0..len {
            // SAFETY: both completed dispatches wrote len contiguous Float32 values.
            let read = |b: &Buffer| unsafe { *b.contents().cast::<f32>().as_ptr().add(i) };
            let (a, b) = (read(&actual), read(&expected));
            assert!(
                (a - b).abs() < 1e-4,
                "rows={rows} prefix={prefix} index={i} {a} vs {b}"
            );
        }
    }
}

// Compare every Q/K/V and residual element against CPU dot products.
// Reverse the page table and leave a prefix and a layer untouched.
#[test]
fn dense_prefill_matches_cpu() {
    let gpu = Fixture::new();
    const E: usize = 128;
    let matrix = |seed: usize, n: usize| {
        let codes: Vec<u8> = (0..n * E)
            .map(|i| (((i * seed + i / 71) % 17) as i8 - 8) as u8)
            .collect();
        let mut packed = codes.clone();
        for b in 0..n * E / 32 {
            packed.extend(if b % 2 == 0 { 0x3800u16 } else { 0x3400u16 }.to_le_bytes());
        }
        (codes, gpu.upload(&packed))
    };
    let (q, wq) = matrix(3, E);
    let (k, wk) = matrix(7, 64);
    let (v, wv) = matrix(11, 64);
    for (rows, first) in [
        (2usize, 0),
        (7, 0),
        (8, 0),
        (63, 0),
        (64, 0),
        (65, 0),
        (65, 64),
    ] {
        let prefix = 13;
        let pages = (rows + prefix).div_ceil(PAGE);
        let mut table: Vec<u32> = (0..rows)
            .flat_map(|i| [0, (prefix + i) as u32, (3 * rows) as u32])
            .collect();
        table.extend((0..pages as u32).rev());
        let meta = gpu.upload(
            &table
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let x: Vec<f32> = (0..rows * E)
            .map(|i| ((i % 23) as f32 - 11.) / 32.)
            .collect();
        let upload =
            |a: &[f32]| gpu.upload(&a.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
        let input = upload(&x);
        let mut query = vec![1.; rows * E];
        let mut cache = vec![1.; (pages + 1) * PAGE * 128];
        let mut residual = x.clone();
        let out = upload(&query);
        let kv = upload(&cache);
        let y = upload(&residual);
        let cmd = gpu.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        let blocks = (rows - first).div_ceil(64) * 2;
        gpu.launch(
            &enc,
            "dense_qkv",
            blocks + rows.div_ceil(64) * 2,
            &[&input, &wq, &wk, &wv, &out, &kv, &meta],
            [
                E as u32,
                rows as u32,
                1,
                16,
                10000f32.to_bits(),
                first as u32,
            ],
        );
        gpu.launch(
            &enc,
            "dense_residual",
            blocks,
            &[&input, &wq, &y],
            [E as u32, rows as u32, 1, 0, 0.25f32.to_bits(), first as u32],
        );
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        for row in 0..rows {
            let pos = prefix + row;
            let page = pages - pos / PAGE;
            let dst = page * PAGE * 128 + pos % PAGE * 64;
            let dot = |w: &[u8], col: usize| -> f32 {
                (0..E)
                    .map(|i| {
                        x[row * E + i]
                            * (w[col * E + i] as i8 as f32)
                            * if i / 32 % 2 == 0 { 0.5 } else { 0.25 }
                    })
                    .sum()
            };
            for col in (0..E).step_by(2) {
                let (sin, cos) = (pos as f32 * 10000f32.powf(-((col % 64) as f32) / 64.)).sin_cos();
                let rotate = |a: f32, b: f32| [a * cos - b * sin, a * sin + b * cos];
                if col < 64 {
                    cache[dst + col..dst + col + 2]
                        .copy_from_slice(&rotate(dot(&k, col), dot(&k, col + 1)));
                    for i in col..col + 2 {
                        cache[dst + PAGE * 64 + i] = dot(&v, i);
                    }
                }
                if row >= first {
                    let i = row * E + col;
                    let (a, b) = (dot(&q, col), dot(&q, col + 1));
                    query[i..i + 2].copy_from_slice(&rotate(a, b));
                    residual[i] += 0.25 * a;
                    residual[i + 1] += 0.25 * b;
                }
            }
        }
        for (label, b, reference) in [
            ("query", &out, query),
            ("kv", &kv, cache),
            ("residual", &y, residual),
        ] {
            // SAFETY: all three shared buffers were initialized in full and the GPU has finished.
            let values = unsafe {
                std::slice::from_raw_parts(b.contents().cast::<f32>().as_ptr(), reference.len())
            };
            for (i, (a, b)) in values.iter().zip(reference).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-4,
                    "{label} rows={rows} first={first} i={i} {a} vs {b}"
                );
            }
        }
    }
}
