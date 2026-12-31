//! Independent wall-clock probes for warm K panel scheduling (Linux).
#[cfg(target_os = "linux")]
fn main() {
    println!("kind,size,p25_ns,median_ns,p75_ns");
    if std::env::args().any(|s| s == "--allocation") {
        let gpu = tensor_engine_cuda::Device::new().unwrap();
        let ctx = gpu.graph_stream().context();
        for shift in [10, 14, 18, 20, 21, 22, 23, 24, 26, 28, 29] {
            let bytes = 1usize << shift;
            let mut samples = [0; 9];
            for ns in &mut samples {
                let start = std::time::Instant::now();
                // SAFETY: the initializer covers the full pinned allocation.
                let mut slot = unsafe { ctx.alloc_pinned_with_flags::<f32>(bytes / 4, 0) }.unwrap();
                slot.as_mut_slice().unwrap().fill(0.);
                *ns = start.elapsed().as_nanos();
                std::hint::black_box(&slot);
            }
            samples.sort_unstable();
            println!(
                "allocation,{bytes},{},{},{}",
                samples[2], samples[4], samples[6]
            );
        }
    } else if std::env::args().any(|s| s == "--pair") {
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| probe(Some(&barrier)));
            }
        });
    } else {
        probe(None);
    }
}

#[cfg(target_os = "linux")]
fn probe(barrier: Option<&std::sync::Barrier>) {
    use tensor_engine_core::BufferView;
    use tensor_engine_runtime::Device;
    let owner = barrier.map(|_| {
        cudarc::driver::CudaContext::new(0)
            .unwrap()
            .new_stream()
            .unwrap()
    });
    let mut gpu = if let Some(s) = &owner {
        // SAFETY: the stream uses primary context 0 and outlives gpu.
        unsafe { tensor_engine_cuda::Device::with_external_stream(0, s.cu_stream()) }.unwrap()
    } else {
        tensor_engine_cuda::Device::new().unwrap()
    };
    assert!(gpu.has_cublas());
    let stream = gpu.graph_stream().clone();
    let upload_stream = stream.context().new_stream().unwrap();
    for dim in [1usize, 1024] {
        let data = vec![0.25f32; dim * dim];
        let mut upload = || Device::upload(&mut gpu, BufferView::from_slice(&data)).unwrap();
        let (a, b, mut y) = (upload(), upload(), upload());
        let time = quartiles(barrier, |_| {
            assert!(
                gpu.accumulate_matmul((dim, dim, dim), &a, &b, &mut y)
                    .unwrap()
            );
        });
        println!("gemm,{dim},{time}");
    }
    // Rotate source panels to avoid repeatedly reading one hot cache line.
    let src = vec![1u8; 512 << 20];
    for shift in [10, 14, 18, 20, 21, 22, 23, 24, 26, 28, 29, 30] {
        let bytes = 1usize << shift;
        let size = bytes.min(src.len());
        let mut data = vec![];
        if size < bytes {
            data.resize(bytes, 1u8);
        }
        let source = |i: usize| {
            if size < bytes {
                &data[..]
            } else {
                let start = i % (src.len() / bytes) * bytes;
                &src[start..start + bytes]
            }
        };

        let pageable = quartiles(barrier, |i| {
            drop(Device::upload(&mut gpu, BufferView::from_slice(source(i))).unwrap());
            // The next X upload fences the release before the next W allocation.
            stream.synchronize().unwrap();
        });
        println!("pageable,{bytes},{pageable}");
        if bytes > src.len() {
            continue;
        }
        let pinned = || {
            // SAFETY: initialize the entire allocation before any DMA.
            let mut h =
                unsafe { stream.context().alloc_pinned_with_flags::<u8>(bytes, 0) }.unwrap();
            h.as_mut_slice().unwrap().fill(1);
            h
        };
        let mut slots = [pinned(), pinned()];
        let mut dev = [
            stream.alloc_zeros::<u8>(bytes).unwrap(),
            stream.alloc_zeros::<u8>(bytes).unwrap(),
        ];
        let staging = quartiles(barrier, |i| {
            let dst = slots[i % 2].as_mut_slice().unwrap();
            dst.copy_from_slice(source(i));
            std::hint::black_box(dst);
        });
        let mut transfer = |i: usize, pack: bool| {
            let s = i % 2;
            upload_stream.join(&stream).unwrap();
            upload_stream
                .memcpy_htod(slots[s].as_slice().unwrap(), &mut dev[s])
                .unwrap();
            if pack {
                slots[1 - s]
                    .as_mut_slice()
                    .unwrap()
                    .copy_from_slice(source(i));
            }
            upload_stream.synchronize().unwrap();
        };
        let dma = quartiles(barrier, |i| transfer(i, false));
        let joint = quartiles(barrier, |i| transfer(i, true));
        println!("stage,{bytes},{staging}\npinned,{bytes},{dma}\njoint,{bytes},{joint}");
    }
}
#[cfg(target_os = "linux")]
fn quartiles(barrier: Option<&std::sync::Barrier>, mut f: impl FnMut(usize)) -> String {
    for i in 0..3 {
        f(i);
    }
    let mut samples = [0; 9];
    for (i, ns) in samples.iter_mut().enumerate() {
        if let Some(b) = barrier {
            b.wait();
        }
        let now = std::time::Instant::now();
        f(i + 3);
        *ns = now.elapsed().as_nanos();
    }
    samples.sort_unstable();
    format!("{},{},{}", samples[2], samples[4], samples[6])
}
#[cfg(not(target_os = "linux"))]
fn main() {}
