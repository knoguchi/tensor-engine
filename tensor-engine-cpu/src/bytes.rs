//! Products of 8-bit integers, for `Int8` and `Q8_0` matrices.
//!
//! The `Float32` operand is rounded to 8 bits first: every 32 elements of a
//! row become a [`Block`] with a common scale, as llama.cpp does. The
//! products of a block are added as integers, which is exact, and only their
//! sum becomes a `Float32`.
//!
//! Many rows are multiplied by [`Panels`] of 16 rows or columns, few rows
//! without rearranging the matrix. All ways, and all vector
//! instructions, give the same result to the last bit.

use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};

use tensor_engine_core::memory::{Held, Space, hold};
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
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    /// NEON with the dot product instructions.
    #[cfg(target_arch = "aarch64")]
    NeonDot,
}

impl Cpu {
    /// The fastest one last.
    const ALL: &[Cpu] = &[
        Cpu::Portable,
        #[cfg(target_arch = "x86_64")]
        Cpu::Avx2,
        #[cfg(target_arch = "x86_64")]
        Cpu::AvxVnni,
        #[cfg(target_arch = "x86_64")]
        Cpu::Avx512Vnni,
        #[cfg(target_arch = "aarch64")]
        Cpu::NeonDot,
    ];

    fn is_available(self) -> bool {
        match self {
            Cpu::Portable => true,
            #[cfg(target_arch = "x86_64")]
            Cpu::Avx2 => {
                is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("fma")
                    && is_x86_feature_detected!("f16c")
            }
            #[cfg(target_arch = "x86_64")]
            Cpu::AvxVnni => Cpu::Avx2.is_available() && is_x86_feature_detected!("avxvnni"),
            #[cfg(target_arch = "x86_64")]
            Cpu::Avx512Vnni => {
                Cpu::Avx2.is_available()
                    && is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("avx512vnni")
            }
            // Miri does not run the assembly that this needs.
            #[cfg(target_arch = "aarch64")]
            Cpu::NeonDot => {
                #[cfg(test)]
                if crate::arm64::mask_dotprod() {
                    return false;
                }
                !cfg!(miri)
                    && std::arch::is_aarch64_feature_detected!("neon")
                    && std::arch::is_aarch64_feature_detected!("dotprod")
            }
        }
    }

    /// All that this processor can run, the fastest one last.
    pub(crate) fn available() -> impl DoubleEndedIterator<Item = Cpu> {
        (Cpu::ALL.iter().copied()).filter(|cpu| cpu.is_available())
    }

    pub(crate) fn best() -> Cpu {
        Cpu::available().next_back().unwrap_or(Cpu::Portable)
    }

    /// Rounds rows of `n` elements. Every row has its own blocks, the last of
    /// which is filled up with zeros.
    pub(crate) fn round(self, a: &[f32], n: usize) -> Result<Buffer<Block>, TensorError> {
        let mut blocks = reserve(a.len() / n * n.div_ceil(LEN))?;
        let round = |x: &[f32; LEN]| match self {
            Cpu::Portable => Block::round(x),
            // SAFETY: `available` found the instructions.
            #[cfg(target_arch = "x86_64")]
            _ => unsafe { rounding::round(x) },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            _ => unsafe { neon::round(x) },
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
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64")),
        expect(unused_variables)
    )]
    pub(crate) fn multiply_panel(self, full: Full, panel: &[Panel], rows: &[Block]) -> Sums {
        let mut sums = [[0.0; WIDTH]; TILE];
        match self {
            Cpu::Portable => portable_panel(panel, rows, &mut sums),
            // SAFETY: `available` found the instructions.
            #[cfg(target_arch = "x86_64")]
            Cpu::Avx2 => unsafe { avx2_panel::panel(full, panel, rows, &mut sums) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Cpu::AvxVnni => unsafe { avx_vnni_panel::panel(full, panel, rows, &mut sums) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Cpu::Avx512Vnni => unsafe { avx512_vnni_panel::panel(full, panel, rows, &mut sums) },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Cpu::NeonDot => unsafe { neon_panel::panel(full, panel, rows, &mut sums) },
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
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above.
            Cpu::Avx512Vnni if columns.len() == a.len() * COLUMNS => unsafe {
                avx512_vnni::dot(a, columns)
            },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: as above.
            Cpu::NeonDot if columns.len() == a.len() * COLUMNS => unsafe { neon::dot(a, columns) },
            _ => {
                #[cfg(all(test, target_arch = "aarch64"))]
                crate::arm64::portable();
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
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Cpu::Avx512Vnni => unsafe { avx512_vnni::add_rows(a, b, m, out) },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Cpu::NeonDot => unsafe { neon::add_rows(a, b, m, out) },
        }
    }

    /// Rounds in the same way as the vector instructions of this processor.
    fn add(self, sum: f32, products: i32, scale: f32) -> f32 {
        match self {
            Cpu::Portable => sum + products as f32 * scale,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            _ => (products as f32).mul_add(scale, sum),
        }
    }
}

/// Columns that `dot` multiplies.
pub(crate) const COLUMNS: usize = 4;
/// Columns that `add_rows` multiplies. Their sums fit into the L1 cache.
pub(crate) const ACROSS: usize = 4096;

/// Memory of a call.
pub(crate) struct Buffer<T> {
    values: Vec<T>,
    _held: Held,
}

impl<T> Deref for Buffer<T> {
    type Target = Vec<T>;

    fn deref(&self) -> &Vec<T> {
        &self.values
    }
}

impl<T> DerefMut for Buffer<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.values
    }
}

/// An empty vector for `len` elements.
pub(crate) fn reserve<T>(len: usize) -> Result<Buffer<T>, TensorError> {
    let mut memory = Vec::new();
    memory.try_reserve_exact(len).map_err(|error| {
        TensorError::new(
            ErrorCode::ResourceExhausted,
            format!("no memory for {len} blocks: {error}"),
        )
    })?;
    let held = hold(Space::Host, memory.capacity() * size_of::<T>());
    Ok(Buffer {
        values: memory,
        _held: held,
    })
}

/// Marks results as initialized, with zeros.
pub(crate) fn zeroed(out: &mut [MaybeUninit<f32>]) -> &mut [f32] {
    out.fill(MaybeUninit::new(0.0));
    // SAFETY: every element was just initialized, and `MaybeUninit<f32>` has
    // the layout of `f32`.
    unsafe { &mut *(std::ptr::from_mut(out) as *mut [f32]) }
}

fn portable_panel(panel: &[Panel], rows: &[Block], sums: &mut Sums) {
    #[cfg(all(test, target_arch = "aarch64"))]
    crate::arm64::portable();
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
    #[cfg(all(test, target_arch = "aarch64"))]
    crate::arm64::portable();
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

/// A local variable of this type aligns the stack frame of a function, with the
/// vectors that do not fit in the registers. Otherwise the caller decides where
/// they are, and a product takes three times as long if they cross a page.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[repr(align(64))]
#[expect(dead_code, reason = "only its alignment matters")]
struct AlignedFrame(std::mem::MaybeUninit<[u8; 64]>);

/// Products of a panel, with `$vectors` for the vectors and `$products` for
/// the instruction that multiplies.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! panel_kernels {
    ($name:ident, $features:literal, $vectors:ident, $products:ident) => {
        mod $name {
            use super::instructions::$products::{products, start};
            use super::instructions::$vectors::{
                Bytes, Floats, Ints, LANES, add_scaled, load, load_ps, splat, splat_group,
                store_ps, zero,
            };
            use super::{AlignedFrame, Block, Full, GROUP, Panel, Sums, TILE, WIDTH};

            /// Vectors that the sums of a row take.
            const VECTORS: usize = WIDTH / LANES;

            #[target_feature(enable = $features)]
            pub(super) fn panel(full: Full, panel: &[Panel], rows: &[Block], sums: &mut Sums) {
                std::hint::black_box(&mut AlignedFrame(std::mem::MaybeUninit::uninit()));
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
                let mut totals = [[zero(); VECTORS]; ROWS];
                for (i, panel) in panel.iter().enumerate() {
                    let blocks: [&Block; ROWS] = std::array::from_fn(|row| {
                        // SAFETY: `row < ROWS` and `i < len`.
                        unsafe { rows.get_unchecked(row * len + i) }
                    });
                    let mut parts: [[Ints; VECTORS]; ROWS] =
                        std::array::from_fn(|row| [splat(start(blocks[row].offset)); VECTORS]);
                    for (group, x) in panel.values.iter().enumerate() {
                        let x = x.as_chunks::<{ LANES * GROUP }>().0;
                        let x: [Bytes; VECTORS] = std::array::from_fn(|i| load(&x[i]));
                        for (block, parts) in blocks.iter().zip(&mut parts) {
                            let y = block.values.as_chunks::<GROUP>().0[group];
                            let y = splat_group(i32::from_ne_bytes(y.map(|y| y as u8)));
                            for (part, x) in parts.iter_mut().zip(x) {
                                *part = products::<FULL_Y>(*part, x, y);
                            }
                        }
                    }
                    let scales = panel.scales.as_chunks::<LANES>().0;
                    let scales: [Floats; VECTORS] = std::array::from_fn(|i| load_ps(&scales[i]));
                    for ((totals, parts), block) in totals.iter_mut().zip(parts).zip(blocks) {
                        for ((total, part), lanes) in totals.iter_mut().zip(parts).zip(scales) {
                            *total = add_scaled(*total, part, lanes, block.scale);
                        }
                    }
                }
                for (sums, totals) in sums.iter_mut().zip(totals) {
                    for (sums, total) in sums.as_chunks_mut::<LANES>().0.iter_mut().zip(totals) {
                        store_ps(sums, total);
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
panel_kernels!(avx2_panel, "avx2,fma,f16c", ymm, avx2);
#[cfg(target_arch = "x86_64")]
panel_kernels!(avx_vnni_panel, "avx2,fma,f16c,avxvnni", ymm, avx_vnni);
#[cfg(target_arch = "x86_64")]
panel_kernels!(
    avx512_vnni_panel,
    "avx2,fma,f16c,avx512f,avx512vl,avx512vnni",
    zmm,
    zmm
);
#[cfg(target_arch = "aarch64")]
panel_kernels!(neon_panel, "neon,dotprod", neon, neon);

/// Products of few rows, with vectors of 256 bits.
#[cfg(target_arch = "x86_64")]
macro_rules! kernels {
    ($name:ident, $features:literal) => {
        mod $name {
            use std::arch::x86_64::*;

            use tensor_engine_core::Q8Block;

            use super::instructions::ymm::{load, load_ps, store_ps};
            use super::instructions::$name::{products, start};
            use super::{ACROSS, Block, COLUMNS, Cpu, GROUP, portable_rows};

            const LANES: usize = 8;
            const BYTES: usize = 32;
            /// How far ahead a matrix is fetched. A large one comes from
            /// memory, and the processor alone does not fetch it early
            /// enough.
            const PREFETCH_BYTES: usize = 4096;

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
#[cfg(target_arch = "x86_64")]
kernels!(avx512_vnni, "avx2,fma,f16c,avx512f,avx512vl,avx512vnni");

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;
    use std::arch::asm;

    use tensor_engine_core::Q8Block;

    use super::instructions::neon::{load, load_ps, products, splat_group, store_ps};
    use super::{ACROSS, Block, COLUMNS, Cpu, GROUP, LEN, portable_rows};

    const LANES: usize = 4;
    const BYTES: usize = 16;
    /// How far ahead a matrix is fetched.
    const PREFETCH_BYTES: usize = 4096;

    /// Like `Block::round`.
    #[target_feature(enable = "neon")]
    pub(super) fn round(input: &[f32; LEN]) -> Block {
        let x = input.as_chunks::<LANES>().0;
        let x: [float32x4_t; LEN / LANES] = std::array::from_fn(|i| load_ps(&x[i]));
        let zero = vdupq_n_f32(0.0);
        let (mut max, mut check) = (zero, zero);
        for x in x {
            max = vmaxq_f32(max, vabsq_f32(x));
            // An infinity or NaN times 0 is NaN.
            check = vfmaq_f32(check, x, zero);
        }
        if vaddvq_f32(check).is_nan() {
            return Block {
                scale: f32::NAN,
                ..Block::ZERO
            };
        }
        let max = vmaxvq_f32(max);
        let inverse = 127.0 / max;
        if !inverse.is_finite() {
            return Block::round_small(input, max);
        }
        let x = x.map(|x| vcvtnq_s32_f32(vmulq_n_f32(x, inverse)));
        let mut values = [0; LEN];
        let mut sum = 0;
        for (x, values) in (x.as_chunks::<4>().0.iter()).zip(values.as_chunks_mut::<BYTES>().0) {
            let low = vcombine_s16(vqmovn_s32(x[0]), vqmovn_s32(x[1]));
            let high = vcombine_s16(vqmovn_s32(x[2]), vqmovn_s32(x[3]));
            let x = vcombine_s8(vqmovn_s16(low), vqmovn_s16(high));
            sum += i32::from(vaddlvq_s8(x));
            // SAFETY: `values` has 16 bytes.
            unsafe { vst1q_s8(values.as_mut_ptr(), x) };
        }
        Block {
            values,
            scale: max / 127.0,
            offset: -128 * sum,
        }
    }

    #[inline]
    fn prefetch(address: *const i8) {
        // SAFETY: a prefetch accepts any address.
        unsafe {
            asm!(
                "prfm pldl1keep, [{}]",
                in(reg) address,
                options(readonly, nostack, preserves_flags)
            );
        }
    }

    /// Converts from half precision.
    #[target_feature(enable = "neon")]
    #[inline]
    fn widen(halves: [u16; LANES]) -> float32x4_t {
        // SAFETY: `halves` has four elements.
        let halves = unsafe { vld1_u16(halves.as_ptr()) };
        let result;
        // SAFETY: the instruction only computes, and every processor with NEON
        // has it.
        unsafe {
            asm!(
                "fcvtl {to:v}.4s, {from:v}.4h",
                to = lateout(vreg) result,
                from = in(vreg) halves,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        result
    }

    #[target_feature(enable = "neon,dotprod")]
    pub(super) fn dot(a: &[Block], columns: &[Q8Block]) -> [f32; COLUMNS] {
        let len = a.len();
        assert!(columns.len() == COLUMNS * len);
        let mut total = vdupq_n_f32(0.0);
        for (i, a) in a.iter().enumerate() {
            let y = a.values.as_chunks::<BYTES>().0;
            let y = [load(&y[0]), load(&y[1])];
            // SAFETY: `column < COLUMNS` and `i < len`.
            let blocks: [&Q8Block; COLUMNS] =
                std::array::from_fn(|column| unsafe { columns.get_unchecked(column * len + i) });
            let parts = blocks.map(|block| {
                let address = std::ptr::from_ref(block).cast::<i8>();
                prefetch(address.wrapping_add(PREFETCH_BYTES));
                let x = block.values.as_chunks::<BYTES>().0;
                let part = products::<false>(vdupq_n_s32(0), load(&x[0]), y[0]);
                products::<false>(part, load(&x[1]), y[1])
            });
            let part = vpaddq_s32(
                vpaddq_s32(parts[0], parts[1]),
                vpaddq_s32(parts[2], parts[3]),
            );
            let scales = widen(blocks.map(|block| u16::from_le_bytes(block.scale)));
            let scales = vmulq_n_f32(scales, a.scale);
            total = vfmaq_f32(total, vcvtq_f32_s32(part), scales);
        }
        let mut sums = [0.0; COLUMNS];
        store_ps(&mut sums, total);
        sums
    }

    /// Rows whose products are added at a time.
    const ROWS: usize = 8;

    #[target_feature(enable = "neon,dotprod")]
    pub(super) fn add_rows(a: &Block, b: &[i8], m: usize, out: &mut [f32]) {
        static ZEROS: [i8; ACROSS] = [0; ACROSS];
        let len = out.len() / BYTES * BYTES;
        assert!(out.len() <= ACROSS && out.len() <= m);
        let mut sums = [[vdupq_n_s32(0); 4]; ACROSS / BYTES];
        let sums = &mut sums[..len / BYTES];
        let mut rows = b.chunks(m);
        for a in a.values.as_chunks::<ROWS>().0 {
            // Rows that the matrix does not have are zeros.
            let rows: [&[i8]; ROWS] =
                std::array::from_fn(|_| rows.next().map_or(&ZEROS[..len], |b| &b[..len]));
            add_eight(a, rows, m, sums);
        }
        for (sums, out) in sums.iter().zip(out.as_chunks_mut::<BYTES>().0) {
            for (&sum, out) in sums.iter().zip(out.as_chunks_mut::<LANES>().0) {
                let sum = vfmaq_n_f32(load_ps(out), vcvtq_f32_s32(sum), a.scale);
                store_ps(out, sum);
            }
        }
        if len < out.len() {
            portable_rows(Cpu::NeonDot, a, &b[len..], m, &mut out[len..]);
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    fn add_eight(a: &[i8; ROWS], b: [&[i8]; ROWS], m: usize, sums: &mut [[int32x4_t; 4]]) {
        assert!(b.iter().all(|b| b.len() == sums.len() * BYTES));
        let a = a.as_chunks::<GROUP>().0;
        let a: [int8x16_t; 2] =
            std::array::from_fn(|i| splat_group(i32::from_ne_bytes(a[i].map(|a| a as u8))));
        for (i, sums) in sums.iter_mut().enumerate() {
            let b: [int8x16_t; ROWS] = std::array::from_fn(|row| {
                // SAFETY: `b` has `sums.len() * BYTES` elements, as asserted,
                // and `i < sums.len()`.
                let address = unsafe { b[row].as_ptr().add(i * BYTES) };
                if i.is_multiple_of(4) {
                    // The rows that are added next.
                    prefetch(address.wrapping_add(ROWS * m));
                }
                // SAFETY: see above.
                unsafe { vld1q_s8(address) }
            });
            for (b, a) in b.as_chunks::<GROUP>().0.iter().zip(a) {
                let pairs = [
                    [vzip1q_s8(b[0], b[1]), vzip1q_s8(b[2], b[3])],
                    [vzip2q_s8(b[0], b[1]), vzip2q_s8(b[2], b[3])],
                ];
                for (pairs, sums) in pairs.iter().zip(sums.as_chunks_mut::<2>().0) {
                    let pairs = pairs.map(|pair| vreinterpretq_s16_s8(pair));
                    let low = vreinterpretq_s8_s16(vzip1q_s16(pairs[0], pairs[1]));
                    let high = vreinterpretq_s8_s16(vzip2q_s16(pairs[0], pairs[1]));
                    sums[0] = products::<false>(sums[0], low, a);
                    sums[1] = products::<false>(sums[1], high, a);
                }
            }
        }
    }
}

/// `products` adds the products of four neighbors to each sum. `start` is
/// what the sums must start with, given the offset of the block `y`.
#[cfg(target_arch = "x86_64")]
mod instructions {
    /// Vectors of 256 bits.
    pub(super) mod ymm {
        use std::arch::x86_64::*;

        pub(in super::super) type Bytes = __m256i;
        pub(in super::super) type Ints = __m256i;
        pub(in super::super) type Floats = __m256;
        pub(in super::super) const LANES: usize = 8;

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(in super::super) fn load(values: &[i8; LANES * 4]) -> Bytes {
            // SAFETY: `values` has 32 bytes.
            unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(in super::super) fn load_ps(values: &[f32; LANES]) -> Floats {
            // SAFETY: `values` has 8 elements.
            unsafe { _mm256_loadu_ps(values.as_ptr()) }
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(in super::super) fn store_ps(values: &mut [f32; LANES], x: Floats) {
            // SAFETY: `values` has 8 elements.
            unsafe { _mm256_storeu_ps(values.as_mut_ptr(), x) }
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(in super::super) fn zero() -> Floats {
            _mm256_setzero_ps()
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(in super::super) fn splat(x: i32) -> Ints {
            _mm256_set1_epi32(x)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(in super::super) fn splat_group(x: i32) -> Bytes {
            _mm256_set1_epi32(x)
        }

        /// `total + part * (lanes * scale)`
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub(in super::super) fn add_scaled(
            total: Floats,
            part: Ints,
            lanes: Floats,
            scale: f32,
        ) -> Floats {
            let scale = _mm256_mul_ps(lanes, _mm256_set1_ps(scale));
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(part), scale, total)
        }
    }

    /// Vectors of 512 bits.
    pub(super) mod zmm {
        use std::arch::x86_64::*;

        pub(in super::super) type Bytes = __m512i;
        pub(in super::super) type Ints = __m512i;
        pub(in super::super) type Floats = __m512;
        pub(in super::super) const LANES: usize = 16;

        #[target_feature(enable = "avx512f,avx512vnni")]
        #[inline]
        pub(in super::super) fn load(values: &[i8; LANES * 4]) -> Bytes {
            // SAFETY: `values` has 64 bytes.
            unsafe { _mm512_loadu_si512(values.as_ptr().cast()) }
        }

        #[target_feature(enable = "avx512f,avx512vnni")]
        #[inline]
        pub(in super::super) fn load_ps(values: &[f32; LANES]) -> Floats {
            // SAFETY: `values` has 16 elements.
            unsafe { _mm512_loadu_ps(values.as_ptr()) }
        }

        #[target_feature(enable = "avx512f,avx512vnni")]
        #[inline]
        pub(in super::super) fn store_ps(values: &mut [f32; LANES], x: Floats) {
            // SAFETY: `values` has 16 elements.
            unsafe { _mm512_storeu_ps(values.as_mut_ptr(), x) }
        }

        #[target_feature(enable = "avx512f,avx512vnni")]
        #[inline]
        pub(in super::super) fn zero() -> Floats {
            _mm512_setzero_ps()
        }

        #[target_feature(enable = "avx512f,avx512vnni")]
        #[inline]
        pub(in super::super) fn splat(x: i32) -> Ints {
            _mm512_set1_epi32(x)
        }

        #[target_feature(enable = "avx512f,avx512vnni")]
        #[inline]
        pub(in super::super) fn splat_group(x: i32) -> Bytes {
            _mm512_set1_epi32(x)
        }

        /// `total + part * (lanes * scale)`
        #[target_feature(enable = "avx512f,avx512vnni")]
        #[inline]
        pub(in super::super) fn add_scaled(
            total: Floats,
            part: Ints,
            lanes: Floats,
            scale: f32,
        ) -> Floats {
            let scale = _mm512_mul_ps(lanes, _mm512_set1_ps(scale));
            _mm512_fmadd_ps(_mm512_cvtepi32_ps(part), scale, total)
        }

        pub(in super::super) fn start(offset: i32) -> i32 {
            offset
        }

        /// The instruction needs an unsigned `x`, so 128 is added to it.
        #[target_feature(enable = "avx512f,avx512vnni")]
        #[inline]
        pub(in super::super) fn products<const FULL_Y: bool>(
            sums: __m512i,
            x: __m512i,
            y: __m512i,
        ) -> __m512i {
            let x = _mm512_xor_si512(x, _mm512_set1_epi8(-128));
            _mm512_dpbusd_epi32(sums, x, y)
        }
    }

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

    pub(super) mod avx512_vnni {
        use std::arch::x86_64::*;

        pub(in super::super) fn start(offset: i32) -> i32 {
            offset
        }

        /// The instruction needs an unsigned `x`, so 128 is added to it.
        #[target_feature(enable = "avx2,avx512vl,avx512vnni")]
        #[inline]
        pub(in super::super) fn products<const FULL_Y: bool>(
            sums: __m256i,
            x: __m256i,
            y: __m256i,
        ) -> __m256i {
            let x = _mm256_xor_si256(x, _mm256_set1_epi8(-128));
            _mm256_dpbusd_epi32(sums, x, y)
        }
    }
}

/// The same for ARM. `products` multiplies signed numbers, so it needs no
/// offset.
#[cfg(target_arch = "aarch64")]
mod instructions {
    pub(super) mod neon {
        use std::arch::aarch64::*;
        use std::arch::asm;

        pub(in super::super) type Bytes = int8x16_t;
        pub(in super::super) type Ints = int32x4_t;
        pub(in super::super) type Floats = float32x4_t;
        pub(in super::super) const LANES: usize = 4;

        #[target_feature(enable = "neon")]
        #[inline]
        pub(in super::super) fn load(values: &[i8; LANES * 4]) -> Bytes {
            // SAFETY: `values` has 16 bytes.
            unsafe { vld1q_s8(values.as_ptr()) }
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(in super::super) fn load_ps(values: &[f32; LANES]) -> Floats {
            // SAFETY: `values` has 4 elements.
            unsafe { vld1q_f32(values.as_ptr()) }
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(in super::super) fn store_ps(values: &mut [f32; LANES], x: Floats) {
            // SAFETY: `values` has 4 elements.
            unsafe { vst1q_f32(values.as_mut_ptr(), x) }
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(in super::super) fn zero() -> Floats {
            vdupq_n_f32(0.0)
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(in super::super) fn splat(x: i32) -> Ints {
            vdupq_n_s32(x)
        }

        #[target_feature(enable = "neon")]
        #[inline]
        pub(in super::super) fn splat_group(x: i32) -> Bytes {
            vreinterpretq_s8_s32(vdupq_n_s32(x))
        }

        /// `total + part * (lanes * scale)`
        #[target_feature(enable = "neon")]
        #[inline]
        pub(in super::super) fn add_scaled(
            total: Floats,
            part: Ints,
            lanes: Floats,
            scale: f32,
        ) -> Floats {
            vfmaq_f32(total, vcvtq_f32_s32(part), vmulq_n_f32(lanes, scale))
        }

        pub(in super::super) fn start(_: i32) -> i32 {
            0
        }

        /// `vdotq_s32`, which Rust 1.92 does not have yet.
        #[target_feature(enable = "neon,dotprod")]
        #[inline]
        pub(in super::super) fn products<const FULL_Y: bool>(
            mut sums: int32x4_t,
            x: int8x16_t,
            y: int8x16_t,
        ) -> int32x4_t {
            // SAFETY: the instruction only computes, and the caller has it.
            unsafe {
                asm!(
                    "sdot {sums:v}.4s, {x:v}.16b, {y:v}.16b",
                    sums = inout(vreg) sums,
                    x = in(vreg) x,
                    y = in(vreg) y,
                    options(pure, nomem, nostack, preserves_flags)
                );
            }
            #[cfg(test)]
            crate::arm64::neon_dot();
            sums
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_nonzero_inputs_survive_reciprocal_overflow() {
        for cpu in Cpu::available() {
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
            for (block, expected) in cpu.round(&a, a.len()).unwrap().iter().zip(&*expected) {
                assert_eq!(block.values, expected.values, "{cpu:?}");
                assert_eq!(block.scale.to_bits(), expected.scale.to_bits(), "{cpu:?}");
                assert_eq!(block.offset, expected.offset, "{cpu:?}");
            }
        }
    }
}
