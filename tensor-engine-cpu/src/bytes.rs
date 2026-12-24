//! Products of 8-bit integers, for `Int8` and `Q8_0` matrices.
//!
//! The `Float32` operand is rounded to 8 bits first: every 32 elements of a
//! row become a [`Block`] with a common scale, as llama.cpp does. The
//! products of a block are added as integers, which is exact, and only their
//! sum becomes a `Float32`.
//!
//! Many rows are multiplied by [`Panels`] of 16 rows or columns, few rows
//! without rearranging the matrix. All ways, and all processors with AVX2,
//! give the same result to the last bit.

use std::mem::MaybeUninit;

use tensor_engine_core::{Element, ErrorCode, Q8Block, TensorError};

/// Elements with a common scale.
pub(crate) const LEN: usize = Q8Block::LEN;
/// Rows or columns that a panel has side by side.
pub(crate) const WIDTH: usize = 16;
/// Elements whose products an instruction adds.
const GROUP: usize = 4;
/// Blocks that are multiplied by a panel at a time.
pub(crate) const TILE: usize = 6;
/// Memory for a part of an operand. It should fit into the L2 cache.
pub(crate) const PART_BYTES: usize = 1 << 18;

/// 32 consecutive elements: element `i` is `scale * values[i]`.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Block {
    pub(crate) values: [i8; LEN],
    pub(crate) scale: f32,
    /// -128 times the sum of the values. Some instructions need an unsigned
    /// factor. It is then 128 too large, and this corrects the sum.
    offset: i32,
}

impl Block {
    pub(crate) const ZERO: Block = Block {
        values: [0; LEN],
        scale: 0.0,
        offset: 0,
    };

    fn new(values: [i8; LEN], scale: f32) -> Self {
        let sum: i32 = values.iter().map(|&value| i32::from(value)).sum();
        Block {
            values,
            scale,
            offset: -128 * sum,
        }
    }

    pub(crate) fn from_q8(block: &Q8Block) -> Self {
        Block::new(block.values, block.scale())
    }

    /// Rounds to multiples of 1/127 of the largest element. A block with an
    /// infinity or NaN makes the results NaN.
    fn round(x: &[f32; LEN]) -> Self {
        let max = x.iter().fold(0.0f32, |max, x| max.max(x.abs()));
        if !x.iter().all(|x| x.is_finite()) {
            return Block::new([0; LEN], f32::NAN);
        }
        let inverse = 127.0 / max;
        if !inverse.is_finite() {
            return Self::round_small(x, max);
        }
        let values = x.map(|x| (x * inverse).round_ties_even() as i8);
        Block::new(values, max / 127.0)
    }

    // The reciprocal can overflow while the scale itself is representable.
    // Use division on this rare path. For a subnormal scale, one ULP can
    // change the largest quantized value by more than one integer.
    fn round_small(x: &[f32; LEN], max: f32) -> Self {
        if max == 0.0 {
            return Self::ZERO;
        }
        let mut scale = (max / 127.0).max(f32::from_bits(1));
        if (max / scale).round_ties_even() > 127.0 {
            scale = scale.next_up();
        }
        Self::new(x.map(|v| (v / scale).round_ties_even() as i8), scale)
    }
}

/// `WIDTH` rows or columns of one block each. `values[g][w * 4..][..4]` are
/// the elements `g * 4..` of row or column `w`.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(crate) struct Panel {
    values: [[i8; WIDTH * GROUP]; LEN / GROUP],
    scales: [f32; WIDTH],
}

impl Panel {
    pub(crate) const ZERO: Panel = Panel {
        values: [[0; WIDTH * GROUP]; LEN / GROUP],
        scales: [0.0; WIDTH],
    };

    /// Sets a row or column.
    pub(crate) fn set(&mut self, w: usize, block: &Block) {
        self.scales[w] = block.scale;
        for (values, group) in (self.values.iter_mut()).zip(block.values.as_chunks::<GROUP>().0) {
            values[w * GROUP..][..GROUP].copy_from_slice(group);
        }
    }

    /// Copies up to `WIDTH` columns and `LEN` rows of a row-major matrix with
    /// `m` columns, with scales of 1.
    pub(crate) fn from_columns(b: &[i8], m: usize, column: usize) -> Self {
        let mut panel = Panel::ZERO;
        panel.scales = [1.0; WIDTH];
        let columns = WIDTH.min(m - column);
        for (values, rows) in panel.values.iter_mut().zip(b.chunks(GROUP * m)) {
            for (i, row) in rows.chunks_exact(m).enumerate() {
                for (w, &value) in row[column..][..columns].iter().enumerate() {
                    values[w * GROUP + i] = value;
                }
            }
        }
        panel
    }
}

/// Which of the operands may contain -128. The other one was rounded here.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Full {
    Panel,
    Blocks,
}

/// Sums by block row and panel lane.
pub(crate) type Sums = [[f32; WIDTH]; TILE];

/// Processors with different instructions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Cpu {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
}

impl Cpu {
    /// All that this processor can run, the fastest one last.
    pub(crate) fn available() -> &'static [Cpu] {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            if is_x86_feature_detected!("avxvnni") {
                return &[Cpu::Portable, Cpu::Avx2, Cpu::AvxVnni];
            }
            return &[Cpu::Portable, Cpu::Avx2];
        }
        &[Cpu::Portable]
    }

    pub(crate) fn best() -> Cpu {
        *Cpu::available().last().unwrap_or(&Cpu::Portable)
    }

    /// Rounds rows of `n` elements. Every row has its own blocks, the last of
    /// which is filled up with zeros.
    pub(crate) fn round(self, a: &[f32], n: usize) -> Result<Vec<Block>, TensorError> {
        let mut blocks = reserve(a.len() / n * n.div_ceil(LEN))?;
        let round = |x: &[f32; LEN]| match self {
            Cpu::Portable => Block::round(x),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `available` found the instructions.
            _ => unsafe { rounding::round(x) },
        };
        for row in a.chunks_exact(n) {
            let (chunks, rest) = row.as_chunks::<LEN>();
            blocks.extend(chunks.iter().map(round));
            if !rest.is_empty() {
                let mut last = [0.0; LEN];
                last[..rest.len()].copy_from_slice(rest);
                blocks.push(round(&last));
            }
        }
        Ok(blocks)
    }

    /// Multiplies up to `TILE` rows of blocks by a panel. `rows` has them one
    /// after another, and each is as long as the panel.
    #[cfg_attr(not(target_arch = "x86_64"), expect(unused_variables))]
    pub(crate) fn multiply_panel(self, full: Full, panel: &[Panel], rows: &[Block]) -> Sums {
        let mut sums = [[0.0; WIDTH]; TILE];
        match self {
            Cpu::Portable => portable_panel(panel, rows, &mut sums),
            // SAFETY: `available` found the instructions.
            #[cfg(target_arch = "x86_64")]
            Cpu::Avx2 => unsafe { avx2::panel(full, panel, rows, &mut sums) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Cpu::AvxVnni => unsafe { avx_vnni::panel(full, panel, rows, &mut sums) },
        }
        sums
    }

    /// The dot products of a row and up to `COLUMNS` columns, which are one
    /// after another.
    pub(crate) fn dot(self, a: &[Block], columns: &[Q8Block]) -> [f32; COLUMNS] {
        match self {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `available` found the instructions.
            Cpu::Avx2 if columns.len() == a.len() * COLUMNS => unsafe { avx2::dot(a, columns) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above.
            Cpu::AvxVnni if columns.len() == a.len() * COLUMNS => unsafe {
                avx_vnni::dot(a, columns)
            },
            _ => {
                let mut sums = [0.0; COLUMNS];
                for (column, sum) in columns.chunks_exact(a.len()).zip(&mut sums) {
                    for (a, b) in a.iter().zip(column) {
                        let products = a.values.iter().zip(&b.values);
                        let products: i32 =
                            products.map(|(&a, &b)| i32::from(a) * i32::from(b)).sum();
                        *sum = self.add(*sum, products, b.scale() * a.scale);
                    }
                }
                sums
            }
        }
    }

    /// Adds the products of a block and up to `LEN` rows of a row-major
    /// matrix with `m` columns. `out` has a part of the columns, up to
    /// `ACROSS`, and `b` starts at the first of them.
    pub(crate) fn add_rows(self, a: &Block, b: &[i8], m: usize, out: &mut [f32]) {
        match self {
            Cpu::Portable => portable_rows(self, a, b, m, out),
            // SAFETY: `available` found the instructions.
            #[cfg(target_arch = "x86_64")]
            Cpu::Avx2 => unsafe { avx2::add_rows(a, b, m, out) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Cpu::AvxVnni => unsafe { avx_vnni::add_rows(a, b, m, out) },
        }
    }

    /// Rounds in the same way as the vector instructions of this processor.
    fn add(self, sum: f32, products: i32, scale: f32) -> f32 {
        match self {
            Cpu::Portable => sum + products as f32 * scale,
            #[cfg(target_arch = "x86_64")]
            _ => (products as f32).mul_add(scale, sum),
        }
    }
}

/// Columns that `dot` multiplies.
pub(crate) const COLUMNS: usize = 4;
/// Columns that `add_rows` multiplies. Their sums fit into the L1 cache.
pub(crate) const ACROSS: usize = 4096;

/// An empty vector for `len` elements.
pub(crate) fn reserve<T>(len: usize) -> Result<Vec<T>, TensorError> {
    let mut memory = Vec::new();
    memory.try_reserve_exact(len).map_err(|error| {
        TensorError::new(
            ErrorCode::ResourceExhausted,
            format!("no memory for {len} blocks: {error}"),
        )
    })?;
    Ok(memory)
}

/// Marks results as initialized, with zeros.
pub(crate) fn zeroed(out: &mut [MaybeUninit<f32>]) -> &mut [f32] {
    out.fill(MaybeUninit::new(0.0));
    // SAFETY: every element was just initialized, and `MaybeUninit<f32>` has
    // the layout of `f32`.
    unsafe { &mut *(std::ptr::from_mut(out) as *mut [f32]) }
}

fn portable_panel(panel: &[Panel], rows: &[Block], sums: &mut Sums) {
    for (row, sums) in rows.chunks_exact(panel.len()).zip(sums) {
        for (panel, block) in panel.iter().zip(row) {
            let mut products = [0i32; WIDTH];
            for (x, y) in (panel.values.iter()).zip(block.values.as_chunks::<GROUP>().0) {
                for (sum, x) in products.iter_mut().zip(x.as_chunks::<GROUP>().0) {
                    for (&x, &y) in x.iter().zip(y) {
                        *sum += i32::from(x) * i32::from(y);
                    }
                }
            }
            for ((sum, products), scale) in sums.iter_mut().zip(products).zip(panel.scales) {
                *sum += products as f32 * (scale * block.scale);
            }
        }
    }
}

fn portable_rows(cpu: Cpu, a: &Block, b: &[i8], m: usize, out: &mut [f32]) {
    let mut products = [0i32; ACROSS];
    let products = &mut products[..out.len()];
    for (&a, b) in a.values.iter().zip(b.chunks(m)) {
        for (sum, &b) in products.iter_mut().zip(b) {
            *sum += i32::from(a) * i32::from(b);
        }
    }
    for (out, &products) in out.iter_mut().zip(products.iter()) {
        *out = cpu.add(*out, products, a.scale);
    }
}

#[cfg(target_arch = "x86_64")]
mod rounding {
    use std::arch::x86_64::*;

    use super::{Block, LEN};

    const LANES: usize = 8;

    /// Like `Block::round`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn round(input: &[f32; LEN]) -> Block {
        let x = input.as_chunks::<LANES>().0;
        let x: [__m256; LEN / LANES] = std::array::from_fn(|i| {
            // SAFETY: `x[i]` has eight elements.
            unsafe { _mm256_loadu_ps(x[i].as_ptr()) }
        });
        let sign = _mm256_set1_ps(-0.0);
        let zero = _mm256_setzero_ps();
        let (mut max, mut check) = (zero, zero);
        for x in x {
            max = _mm256_max_ps(max, _mm256_andnot_ps(sign, x));
            // An infinity or NaN times 0 is NaN.
            check = _mm256_fmadd_ps(x, zero, check);
        }
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(check, check)) != 0 {
            return Block {
                scale: f32::NAN,
                ..Block::ZERO
            };
        }
        let max = _mm_max_ps(_mm256_castps256_ps128(max), _mm256_extractf128_ps::<1>(max));
        let max = _mm_max_ps(max, _mm_movehl_ps(max, max));
        let max = _mm_cvtss_f32(_mm_max_ss(max, _mm_movehdup_ps(max)));
        let inverse = 127.0 / max;
        if !inverse.is_finite() {
            return Block::round_small(input, max);
        }
        let x = x.map(|x| _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(inverse))));
        let x = _mm256_packs_epi16(
            _mm256_packs_epi32(x[0], x[1]),
            _mm256_packs_epi32(x[2], x[3]),
        );
        let x = _mm256_permutevar8x32_epi32(x, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        let mut values = [0; LEN];
        // SAFETY: `values` has 32 bytes.
        unsafe { _mm256_storeu_si256(values.as_mut_ptr().cast(), x) };
        // The sum of the values, each 128 too large.
        let sums = _mm256_sad_epu8(
            _mm256_xor_si256(x, _mm256_set1_epi8(-128)),
            _mm256_setzero_si256(),
        );
        let sums = _mm_add_epi64(
            _mm256_castsi256_si128(sums),
            _mm256_extracti128_si256::<1>(sums),
        );
        let sum = _mm_cvtsi128_si32(sums) + _mm_extract_epi32::<2>(sums) - 128 * LEN as i32;
        Block {
            values,
            scale: max / 127.0,
            offset: -128 * sum,
        }
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! kernels {
    ($name:ident, $features:literal) => {
        mod $name {
            use std::arch::x86_64::*;

            use tensor_engine_core::Q8Block;

            use super::instructions::$name::{products, start};
            use super::{
                ACROSS, Block, COLUMNS, Cpu, Full, GROUP, Panel, Sums, TILE, WIDTH, portable_rows,
            };

            const LANES: usize = 8;
            const BYTES: usize = 32;
            /// How far ahead a matrix is fetched. A large one comes from
            /// memory, and the processor alone does not fetch it early
            /// enough.
            const PREFETCH_BYTES: usize = 4096;

            #[target_feature(enable = $features)]
            #[inline]
            fn load(values: &[i8; BYTES]) -> __m256i {
                // SAFETY: `values` has 32 bytes.
                unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
            }

            #[target_feature(enable = $features)]
            #[inline]
            fn load_ps(values: &[f32; LANES]) -> __m256 {
                // SAFETY: `values` has eight elements.
                unsafe { _mm256_loadu_ps(values.as_ptr()) }
            }

            #[target_feature(enable = $features)]
            #[inline]
            fn store_ps(values: &mut [f32; LANES], x: __m256) {
                // SAFETY: `values` has eight elements.
                unsafe { _mm256_storeu_ps(values.as_mut_ptr(), x) }
            }

            #[target_feature(enable = $features)]
            #[inline]
            fn prefetch(address: *const i8) {
                // SAFETY: a prefetch accepts any address. Newer versions of
                // Rust declare it safe.
                #[allow(unused_unsafe)]
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(address)
                }
            }

            #[target_feature(enable = $features)]
            pub(super) fn panel(full: Full, panel: &[Panel], rows: &[Block], sums: &mut Sums) {
                match full {
                    Full::Panel => tile::<false>(panel, rows, sums),
                    Full::Blocks => tile::<true>(panel, rows, sums),
                }
            }

            #[target_feature(enable = $features)]
            fn tile<const FULL_Y: bool>(panel: &[Panel], rows: &[Block], sums: &mut Sums) {
                match rows.len() / panel.len() {
                    TILE => tile_rows::<FULL_Y, TILE>(panel, rows, sums),
                    _ => {
                        for (row, sums) in rows.chunks_exact(panel.len()).zip(sums) {
                            tile_rows::<FULL_Y, 1>(panel, row, std::slice::from_mut(sums));
                        }
                    }
                }
            }

            #[target_feature(enable = $features)]
            fn tile_rows<const FULL_Y: bool, const ROWS: usize>(
                panel: &[Panel],
                rows: &[Block],
                sums: &mut [[f32; WIDTH]],
            ) {
                let len = panel.len();
                assert!(rows.len() == ROWS * len && sums.len() >= ROWS);
                let mut totals = [[_mm256_setzero_ps(); 2]; ROWS];
                for (i, panel) in panel.iter().enumerate() {
                    let blocks: [&Block; ROWS] = std::array::from_fn(|row| {
                        // SAFETY: `row < ROWS` and `i < len`.
                        unsafe { rows.get_unchecked(row * len + i) }
                    });
                    let mut parts: [[__m256i; 2]; ROWS] = std::array::from_fn(|row| {
                        [_mm256_set1_epi32(start(blocks[row].offset)); 2]
                    });
                    for (group, x) in panel.values.iter().enumerate() {
                        let x = x.as_chunks::<BYTES>().0;
                        let x = [load(&x[0]), load(&x[1])];
                        for (block, parts) in blocks.iter().zip(&mut parts) {
                            let y = block.values.as_chunks::<GROUP>().0[group];
                            let y = _mm256_set1_epi32(i32::from_ne_bytes(y.map(|y| y as u8)));
                            parts[0] = products::<FULL_Y>(parts[0], x[0], y);
                            parts[1] = products::<FULL_Y>(parts[1], x[1], y);
                        }
                    }
                    let scales = panel.scales.as_chunks::<LANES>().0;
                    let scales = [load_ps(&scales[0]), load_ps(&scales[1])];
                    for ((totals, parts), block) in totals.iter_mut().zip(parts).zip(blocks) {
                        let scale = _mm256_set1_ps(block.scale);
                        for ((total, part), lanes) in totals.iter_mut().zip(parts).zip(scales) {
                            let scale = _mm256_mul_ps(lanes, scale);
                            *total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(part), scale, *total);
                        }
                    }
                }
                for (sums, totals) in sums.iter_mut().zip(totals) {
                    for (sums, total) in sums.as_chunks_mut::<LANES>().0.iter_mut().zip(totals) {
                        store_ps(sums, total);
                    }
                }
            }

            #[target_feature(enable = $features)]
            pub(super) fn dot(a: &[Block], columns: &[Q8Block]) -> [f32; COLUMNS] {
                let len = a.len();
                assert!(columns.len() == COLUMNS * len);
                let mut total = _mm_setzero_ps();
                for (i, a) in a.iter().enumerate() {
                    let y = load(&a.values);
                    // SAFETY: `column < COLUMNS` and `i < len`.
                    let blocks: [&Q8Block; COLUMNS] = std::array::from_fn(|column| unsafe {
                        columns.get_unchecked(column * len + i)
                    });
                    let parts = blocks.map(|block| {
                        let address = std::ptr::from_ref(block).cast::<i8>();
                        prefetch(address.wrapping_add(PREFETCH_BYTES));
                        products::<false>(_mm256_setzero_si256(), load(&block.values), y)
                    });
                    let low = _mm256_hadd_epi32(parts[0], parts[1]);
                    let high = _mm256_hadd_epi32(parts[2], parts[3]);
                    let part = _mm256_hadd_epi32(low, high);
                    let part = _mm_add_epi32(
                        _mm256_castsi256_si128(part),
                        _mm256_extracti128_si256::<1>(part),
                    );
                    let part = _mm_add_epi32(part, _mm_set1_epi32(start(a.offset)));
                    let scales = blocks.map(|block| i64::from(u16::from_le_bytes(block.scale)));
                    let scales = scales[0] | scales[1] << 16 | scales[2] << 32 | scales[3] << 48;
                    let scales = _mm_cvtph_ps(_mm_cvtsi64_si128(scales));
                    let scales = _mm_mul_ps(scales, _mm_set1_ps(a.scale));
                    total = _mm_fmadd_ps(_mm_cvtepi32_ps(part), scales, total);
                }
                let mut sums = [0.0; COLUMNS];
                // SAFETY: `sums` has four elements.
                unsafe { _mm_storeu_ps(sums.as_mut_ptr(), total) };
                sums
            }

            /// Rows whose products are added at a time.
            const ROWS: usize = 8;

            #[target_feature(enable = $features)]
            pub(super) fn add_rows(a: &Block, b: &[i8], m: usize, out: &mut [f32]) {
                static ZEROS: [i8; ACROSS] = [0; ACROSS];
                let len = out.len() / BYTES * BYTES;
                assert!(out.len() <= ACROSS && out.len() <= m);
                let mut sums = [[_mm256_set1_epi32(start(a.offset)); 4]; ACROSS / BYTES];
                let sums = &mut sums[..len / BYTES];
                let mut rows = b.chunks(m);
                for a in a.values.as_chunks::<ROWS>().0 {
                    // Rows that the matrix does not have are zeros.
                    let rows: [&[i8]; ROWS] =
                        std::array::from_fn(|_| rows.next().map_or(&ZEROS[..len], |b| &b[..len]));
                    add_eight(a, rows, m, sums);
                }
                let scale = _mm256_set1_ps(a.scale);
                for (sums, out) in sums.iter().zip(out.as_chunks_mut::<BYTES>().0) {
                    // `add_eight` leaves the two halves of the columns apart.
                    let sums = [
                        _mm256_permute2x128_si256::<0x20>(sums[0], sums[1]),
                        _mm256_permute2x128_si256::<0x20>(sums[2], sums[3]),
                        _mm256_permute2x128_si256::<0x31>(sums[0], sums[1]),
                        _mm256_permute2x128_si256::<0x31>(sums[2], sums[3]),
                    ];
                    for (sum, out) in sums.into_iter().zip(out.as_chunks_mut::<LANES>().0) {
                        let sum = _mm256_cvtepi32_ps(sum);
                        store_ps(out, _mm256_fmadd_ps(sum, scale, load_ps(out)));
                    }
                }
                if len < out.len() {
                    portable_rows(Cpu::Avx2, a, &b[len..], m, &mut out[len..]);
                }
            }

            #[target_feature(enable = $features)]
            #[inline]
            fn add_eight(a: &[i8; ROWS], b: [&[i8]; ROWS], m: usize, sums: &mut [[__m256i; 4]]) {
                assert!(b.iter().all(|b| b.len() == sums.len() * BYTES));
                let a = a.as_chunks::<GROUP>().0;
                let a: [__m256i; 2] = std::array::from_fn(|i| {
                    _mm256_set1_epi32(i32::from_ne_bytes(a[i].map(|a| a as u8)))
                });
                for (i, sums) in sums.iter_mut().enumerate() {
                    let b: [__m256i; ROWS] = std::array::from_fn(|row| {
                        // SAFETY: `b` has `sums.len() * BYTES` elements, as
                        // asserted, and `i < sums.len()`.
                        let address = unsafe { b[row].as_ptr().add(i * BYTES) };
                        if i.is_multiple_of(2) {
                            // The rows that are added next.
                            prefetch(address.wrapping_add(ROWS * m));
                        }
                        // SAFETY: see above.
                        unsafe { _mm256_loadu_si256(address.cast()) }
                    });
                    for (b, a) in b.as_chunks::<GROUP>().0.iter().zip(a) {
                        let low = [
                            _mm256_unpacklo_epi8(b[0], b[1]),
                            _mm256_unpacklo_epi8(b[2], b[3]),
                        ];
                        let high = [
                            _mm256_unpackhi_epi8(b[0], b[1]),
                            _mm256_unpackhi_epi8(b[2], b[3]),
                        ];
                        sums[0] =
                            products::<false>(sums[0], _mm256_unpacklo_epi16(low[0], low[1]), a);
                        sums[1] =
                            products::<false>(sums[1], _mm256_unpackhi_epi16(low[0], low[1]), a);
                        sums[2] =
                            products::<false>(sums[2], _mm256_unpacklo_epi16(high[0], high[1]), a);
                        sums[3] =
                            products::<false>(sums[3], _mm256_unpackhi_epi16(high[0], high[1]), a);
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
kernels!(avx2, "avx2,fma,f16c");
#[cfg(target_arch = "x86_64")]
kernels!(avx_vnni, "avx2,fma,f16c,avxvnni");

/// `products` adds the products of four neighbors to each sum. `start` is
/// what the sums must start with, given the offset of the block `y`.
#[cfg(target_arch = "x86_64")]
mod instructions {
    pub(super) mod avx2 {
        use std::arch::x86_64::*;

        pub(in super::super) fn start(_: i32) -> i32 {
            0
        }

        /// One operand may contain -128: `y` if `FULL_Y`, and `x` otherwise.
        /// With its sign moved to the other one, no sum of two products
        /// exceeds 16 bits.
        #[target_feature(enable = "avx2")]
        #[inline]
        pub(in super::super) fn products<const FULL_Y: bool>(
            sums: __m256i,
            x: __m256i,
            y: __m256i,
        ) -> __m256i {
            let (x, y) = if FULL_Y { (y, x) } else { (x, y) };
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(y, x));
            _mm256_add_epi32(sums, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
        }
    }

    pub(super) mod avx_vnni {
        use std::arch::x86_64::*;

        pub(in super::super) fn start(offset: i32) -> i32 {
            offset
        }

        /// The instruction needs an unsigned `x`, so 128 is added to it.
        #[target_feature(enable = "avx2,avxvnni")]
        #[inline]
        pub(in super::super) fn products<const FULL_Y: bool>(
            sums: __m256i,
            x: __m256i,
            y: __m256i,
        ) -> __m256i {
            let x = _mm256_xor_si256(x, _mm256_set1_epi8(-128));
            _mm256_dpbusd_avx_epi32(sums, x, y)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_nonzero_inputs_survive_reciprocal_overflow() {
        for &cpu in Cpu::available() {
            for x in [1e-37f32, 1e-40, f32::from_bits(128), f32::from_bits(1)] {
                let blocks = cpu.round(&[x, -x], 2).unwrap();
                let block = &blocks[0];
                assert!(block.scale > 0.0);
                assert_eq!(block.values[0], -block.values[1]);
                let restored = block.scale * f32::from(block.values[0]);
                assert!((restored - x).abs() <= block.scale * 0.5, "{cpu:?}: {x}");
            }
        }
    }

    #[test]
    fn all_processors_round_in_the_same_way() {
        let mut a: Vec<f32> = (0..LEN * 40)
            .map(|i| (i as f32 * 0.7).sin() * 3.0)
            .collect();
        a[LEN..LEN * 2].fill(0.0);
        a[LEN * 2..LEN * 3].fill(1e-40);
        a[LEN * 3 + 5] = f32::MAX;
        a[LEN * 4 + 9] = f32::NAN;
        a[LEN * 5 + 31] = f32::NEG_INFINITY;
        a.truncate(a.len() - 7);
        let expected = Cpu::Portable.round(&a, a.len()).unwrap();
        assert_eq!(expected.len(), 40);
        for (i, block) in expected.iter().enumerate() {
            assert_eq!(block.scale.is_nan(), i == 4 || i == 5);
        }
        for block in &expected[6..] {
            assert_eq!(block.values.iter().map(|x| x.abs()).max(), Some(127));
        }
        for cpu in Cpu::available() {
            for (block, expected) in cpu.round(&a, a.len()).unwrap().iter().zip(&expected) {
                assert_eq!(block.values, expected.values, "{cpu:?}");
                assert_eq!(block.scale.to_bits(), expected.scale.to_bits(), "{cpu:?}");
                assert_eq!(block.offset, expected.offset, "{cpu:?}");
            }
        }
    }
}
