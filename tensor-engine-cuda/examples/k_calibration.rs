//! Independent wall-clock probes for warm K panel scheduling (Linux).
#[cfg(target_os = "linux")]
fn main() {
    use tensor_engine_core::BufferView;
    use tensor_engine_runtime::Device;
    let mut gpu = tensor_engine_cuda::Device::new().unwrap();
    assert!(gpu.has_cublas());
    let stream = gpu.graph_stream().clone();
    let upload_stream = stream.context().new_stream().unwrap();
    println!("kind,size,p25_ns,median_ns,p75_ns");
    for dim in [1usize, 1024] {
        let data = vec![0.25f32; dim * dim];
        let mut upload = || Device::upload(&mut gpu, BufferView::from_slice(&data)).unwrap();
        let (a, b, mut y) = (upload(), upload(), upload());
        let time = quartiles(|_| {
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

        let pageable = quartiles(|i| {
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
        let staging = quartiles(|i| {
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
        let dma = quartiles(|i| transfer(i, false));
        let joint = quartiles(|i| transfer(i, true));
        println!("stage,{bytes},{staging}\npinned,{bytes},{dma}\njoint,{bytes},{joint}");
    }
}
#[cfg(target_os = "linux")]
fn quartiles(mut f: impl FnMut(usize)) -> String {
    for i in 0..3 {
        f(i);
    }
    let mut samples = [0; 9];
    for (i, ns) in samples.iter_mut().enumerate() {
        let now = std::time::Instant::now();
        f(i + 3);
        *ns = now.elapsed().as_nanos();
    }
    samples.sort_unstable();
    format!("{},{},{}", samples[2], samples[4], samples[6])
}
#[cfg(not(target_os = "linux"))]
fn main() {}
