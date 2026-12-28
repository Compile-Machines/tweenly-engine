//! Eight pixels at a time.
//!
//! The math is written once, for any `Simd`. On Intel and AMD processors it runs with AVX2 instructions; everywhere
//! else (Apple and ARM servers too) the compiler turns the plain version into whatever the processor has. Both give
//! exactly the same numbers: nothing here rounds differently.

pub const N: usize = 8;

/// All pointers must have eight readable (or writable) values. Planes have spare room on every side for that.
pub trait Simd: Copy {
    type F: Copy; // eight f32
    type I: Copy; // eight i32

    unsafe fn set(v: f32) -> Self::F;
    unsafe fn load(p: *const f32) -> Self::F;
    unsafe fn store(p: *mut f32, v: Self::F);
    unsafe fn add(a: Self::F, b: Self::F) -> Self::F;
    unsafe fn sub(a: Self::F, b: Self::F) -> Self::F;
    unsafe fn mul(a: Self::F, b: Self::F) -> Self::F;
    unsafe fn div(a: Self::F, b: Self::F) -> Self::F;
    /// The second value when the first one is not a number
    unsafe fn min(a: Self::F, b: Self::F) -> Self::F;
    unsafe fn max(a: Self::F, b: Self::F) -> Self::F;
    unsafe fn sqrt(a: Self::F) -> Self::F;
    unsafe fn abs(a: Self::F) -> Self::F;
    /// a < b, as a mask for `pick`
    unsafe fn less(a: Self::F, b: Self::F) -> Self::F;
    unsafe fn both(a: Self::F, b: Self::F) -> Self::F;
    /// a where the mask is set, b elsewhere
    unsafe fn pick(mask: Self::F, a: Self::F, b: Self::F) -> Self::F;
    unsafe fn any(mask: Self::F) -> bool;
    /// Rounded down for positive numbers
    unsafe fn int(a: Self::F) -> Self::I;
    unsafe fn float(a: Self::I) -> Self::F;
    unsafe fn iset(v: i32) -> Self::I;
    unsafe fn istore(p: *mut i32, v: Self::I);
    unsafe fn iadd(a: Self::I, b: Self::I) -> Self::I;
    unsafe fn imul(a: Self::I, b: Self::I) -> Self::I;
    /// 0, 1, 2 ... 7
    unsafe fn ramp() -> Self::F;
    /// Are these eight positions next to each other? Motion is smooth, so they usually are, and that is much faster.
    unsafe fn in_a_row(i: Self::I) -> Option<i32>;
    unsafe fn gather(p: *const f32, i: Self::I) -> Self::F;
    /// (a0 b0 a1 b1 a2 b2 a3 b3, a4 b4 ... b7)
    unsafe fn zip(a: Self::F, b: Self::F) -> (Self::F, Self::F);

    /// Colours between pixels, times 16. `x` and `y` are in 1/64 pixel; `taps` has the four weights for every 1/64.
    unsafe fn cubic(p: *const u8, stride: usize, x: Self::I, y: Self::I, taps: *const i32) -> Self::I;
    /// (a * w + b * (4096 - w)) / 65536, rounded, as eight bytes
    unsafe fn blend(a: Self::I, b: Self::I, w: Self::I, out: *mut u8);

    #[inline(always)]
    unsafe fn clamp(a: Self::F, high: Self::F) -> Self::F {
        Self::min(Self::max(a, Self::set(0.0)), high)
    }
}

// ---- any processor -------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct Plain;

macro_rules! each {
    ($i:ident => $e:expr) => {{
        let mut out = [Default::default(); N];
        for $i in 0..N {
            out[$i] = $e;
        }
        out
    }};
}

const YES: f32 = f32::from_bits(u32::MAX);

impl Simd for Plain {
    type F = [f32; N];
    type I = [i32; N];

    #[inline(always)]
    unsafe fn set(v: f32) -> Self::F {
        [v; N]
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self::F {
        p.cast::<Self::F>().read_unaligned()
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: Self::F) {
        p.cast::<Self::F>().write_unaligned(v)
    }
    #[inline(always)]
    unsafe fn add(a: Self::F, b: Self::F) -> Self::F {
        each!(i => a[i] + b[i])
    }
    #[inline(always)]
    unsafe fn sub(a: Self::F, b: Self::F) -> Self::F {
        each!(i => a[i] - b[i])
    }
    #[inline(always)]
    unsafe fn mul(a: Self::F, b: Self::F) -> Self::F {
        each!(i => a[i] * b[i])
    }
    #[inline(always)]
    unsafe fn div(a: Self::F, b: Self::F) -> Self::F {
        each!(i => a[i] / b[i])
    }
    #[inline(always)]
    unsafe fn min(a: Self::F, b: Self::F) -> Self::F {
        each!(i => if a[i] < b[i] { a[i] } else { b[i] })
    }
    #[inline(always)]
    unsafe fn max(a: Self::F, b: Self::F) -> Self::F {
        each!(i => if a[i] > b[i] { a[i] } else { b[i] })
    }
    #[inline(always)]
    unsafe fn sqrt(a: Self::F) -> Self::F {
        each!(i => a[i].sqrt())
    }
    #[inline(always)]
    unsafe fn abs(a: Self::F) -> Self::F {
        each!(i => a[i].abs())
    }
    #[inline(always)]
    unsafe fn less(a: Self::F, b: Self::F) -> Self::F {
        each!(i => if a[i] < b[i] { YES } else { 0.0 })
    }
    #[inline(always)]
    unsafe fn both(a: Self::F, b: Self::F) -> Self::F {
        each!(i => f32::from_bits(a[i].to_bits() & b[i].to_bits()))
    }
    #[inline(always)]
    unsafe fn pick(mask: Self::F, a: Self::F, b: Self::F) -> Self::F {
        each!(i => if mask[i].to_bits() != 0 { a[i] } else { b[i] })
    }
    #[inline(always)]
    unsafe fn any(mask: Self::F) -> bool {
        mask.iter().any(|m| m.to_bits() != 0)
    }
    #[inline(always)]
    unsafe fn int(a: Self::F) -> Self::I {
        each!(i => a[i] as i32)
    }
    #[inline(always)]
    unsafe fn float(a: Self::I) -> Self::F {
        each!(i => a[i] as f32)
    }
    #[inline(always)]
    unsafe fn iset(v: i32) -> Self::I {
        [v; N]
    }
    #[inline(always)]
    unsafe fn istore(p: *mut i32, v: Self::I) {
        p.cast::<Self::I>().write_unaligned(v)
    }
    #[inline(always)]
    unsafe fn iadd(a: Self::I, b: Self::I) -> Self::I {
        each!(i => a[i].wrapping_add(b[i]))
    }
    #[inline(always)]
    unsafe fn imul(a: Self::I, b: Self::I) -> Self::I {
        each!(i => a[i].wrapping_mul(b[i]))
    }
    #[inline(always)]
    unsafe fn ramp() -> Self::F {
        each!(i => i as f32)
    }
    #[inline(always)]
    unsafe fn in_a_row(v: Self::I) -> Option<i32> {
        (0..N).all(|i| v[i] == v[0] + i as i32).then_some(v[0])
    }
    #[inline(always)]
    unsafe fn gather(p: *const f32, v: Self::I) -> Self::F {
        each!(i => *p.offset(v[i] as isize))
    }
    #[inline(always)]
    unsafe fn zip(a: Self::F, b: Self::F) -> (Self::F, Self::F) {
        (each!(i => if i % 2 == 0 { a[i / 2] } else { b[i / 2] }), each!(i => if i % 2 == 0 { a[4 + i / 2] } else { b[4 + i / 2] }))
    }

    #[inline(always)]
    unsafe fn cubic(p: *const u8, stride: usize, x: Self::I, y: Self::I, taps: *const i32) -> Self::I {
        let mut out = [0i32; N];
        for i in 0..N {
            let start = p.offset(((y[i] >> 6) - 1) as isize * stride as isize + ((x[i] >> 6) - 1) as isize);
            let across = (*taps.add((x[i] & 63) as usize)).to_le_bytes();
            let down = (*taps.add((y[i] & 63) as usize)).to_le_bytes();
            let mut total = 0;
            for row in 0..4 {
                let from = start.add(row * stride);
                let mut sum = 0;
                for column in 0..4 {
                    sum += *from.add(column) as i32 * across[column] as i8 as i32;
                }
                total += sum * down[row] as i8 as i32;
            }
            out[i] = (total + 128) >> 8;
        }
        out
    }

    #[inline(always)]
    unsafe fn blend(a: Self::I, b: Self::I, w: Self::I, out: *mut u8) {
        for i in 0..N {
            *out.add(i) = ((a[i] * w[i] + b[i] * (4096 - w[i]) + 32768) >> 16).clamp(0, 255) as u8;
        }
    }
}

// ---- Intel and AMD -------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
pub use avx2::Avx2;

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::Simd;
    use std::arch::x86_64::*;

    /// Only used after checking that the processor has AVX2
    #[derive(Clone, Copy)]
    pub struct Avx2;

    // Small functions and not closures: a closure would lose the AVX2 instructions

    #[inline(always)]
    unsafe fn spread_row(p: *const u8, spread: __m256i) -> __m256i {
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.cast())), spread)
    }

    #[inline(always)]
    unsafe fn row_sum(row: __m256i, across: __m256i) -> __m256i {
        _mm256_madd_epi16(_mm256_maddubs_epi16(row, across), _mm256_set1_epi16(1))
    }

    /// Two numbers of 16 bits in each 32
    #[inline(always)]
    unsafe fn pair(a: __m256i, b: __m256i) -> __m256i {
        _mm256_blend_epi16::<0b10101010>(a, _mm256_slli_epi32::<16>(b))
    }

    impl Simd for Avx2 {
        type F = __m256;
        type I = __m256i;

        #[inline(always)]
        unsafe fn set(v: f32) -> __m256 {
            _mm256_set1_ps(v)
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> __m256 {
            _mm256_loadu_ps(p)
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: __m256) {
            _mm256_storeu_ps(p, v)
        }
        #[inline(always)]
        unsafe fn add(a: __m256, b: __m256) -> __m256 {
            _mm256_add_ps(a, b)
        }
        #[inline(always)]
        unsafe fn sub(a: __m256, b: __m256) -> __m256 {
            _mm256_sub_ps(a, b)
        }
        #[inline(always)]
        unsafe fn mul(a: __m256, b: __m256) -> __m256 {
            _mm256_mul_ps(a, b)
        }
        #[inline(always)]
        unsafe fn div(a: __m256, b: __m256) -> __m256 {
            _mm256_div_ps(a, b)
        }
        #[inline(always)]
        unsafe fn min(a: __m256, b: __m256) -> __m256 {
            _mm256_min_ps(a, b)
        }
        #[inline(always)]
        unsafe fn max(a: __m256, b: __m256) -> __m256 {
            _mm256_max_ps(a, b)
        }
        #[inline(always)]
        unsafe fn sqrt(a: __m256) -> __m256 {
            _mm256_sqrt_ps(a)
        }
        #[inline(always)]
        unsafe fn abs(a: __m256) -> __m256 {
            _mm256_andnot_ps(_mm256_set1_ps(-0.0), a)
        }
        #[inline(always)]
        unsafe fn less(a: __m256, b: __m256) -> __m256 {
            _mm256_cmp_ps::<_CMP_LT_OQ>(a, b)
        }
        #[inline(always)]
        unsafe fn both(a: __m256, b: __m256) -> __m256 {
            _mm256_and_ps(a, b)
        }
        #[inline(always)]
        unsafe fn pick(mask: __m256, a: __m256, b: __m256) -> __m256 {
            _mm256_blendv_ps(b, a, mask)
        }
        #[inline(always)]
        unsafe fn any(mask: __m256) -> bool {
            _mm256_movemask_ps(mask) != 0
        }
        #[inline(always)]
        unsafe fn int(a: __m256) -> __m256i {
            _mm256_cvttps_epi32(a)
        }
        #[inline(always)]
        unsafe fn float(a: __m256i) -> __m256 {
            _mm256_cvtepi32_ps(a)
        }
        #[inline(always)]
        unsafe fn iset(v: i32) -> __m256i {
            _mm256_set1_epi32(v)
        }
        #[inline(always)]
        unsafe fn istore(p: *mut i32, v: __m256i) {
            _mm256_storeu_si256(p.cast(), v)
        }
        #[inline(always)]
        unsafe fn iadd(a: __m256i, b: __m256i) -> __m256i {
            _mm256_add_epi32(a, b)
        }
        #[inline(always)]
        unsafe fn imul(a: __m256i, b: __m256i) -> __m256i {
            _mm256_mullo_epi32(a, b)
        }
        #[inline(always)]
        unsafe fn ramp() -> __m256 {
            _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
        }
        #[inline(always)]
        unsafe fn in_a_row(i: __m256i) -> Option<i32> {
            let first = _mm_cvtsi128_si32(_mm256_castsi256_si128(i));
            let row = _mm256_add_epi32(_mm256_set1_epi32(first), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            (_mm256_movemask_epi8(_mm256_cmpeq_epi32(i, row)) == -1).then_some(first)
        }
        #[inline(always)]
        unsafe fn gather(p: *const f32, i: __m256i) -> __m256 {
            _mm256_i32gather_ps::<4>(p, i)
        }
        #[inline(always)]
        unsafe fn zip(a: __m256, b: __m256) -> (__m256, __m256) {
            let (low, high) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
            (_mm256_permute2f128_ps::<0x20>(low, high), _mm256_permute2f128_ps::<0x31>(low, high))
        }

        #[inline(always)]
        unsafe fn cubic(p: *const u8, stride: usize, x: __m256i, y: __m256i, taps: *const i32) -> __m256i {
            let fraction = _mm256_set1_epi32(63);
            let across = _mm256_i32gather_epi32::<4>(taps, _mm256_and_si256(x, fraction));
            let down = _mm256_i32gather_epi32::<4>(taps, _mm256_and_si256(y, fraction));
            let start = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srai_epi32::<6>(y), _mm256_set1_epi32(stride as i32)), _mm256_srai_epi32::<6>(x));
            let p = p.sub(stride + 1);
            // The four pixels of each row, side by side in one 32-bit number
            let rows = match Self::in_a_row(start) {
                Some(first) => {
                    let p = p.offset(first as isize);
                    let spread = _mm256_setr_epi8(0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6, 4, 5, 6, 7, 5, 6, 7, 8, 6, 7, 8, 9, 7, 8, 9, 10);
                    [
                        spread_row(p, spread),
                        spread_row(p.add(stride), spread),
                        spread_row(p.add(2 * stride), spread),
                        spread_row(p.add(3 * stride), spread),
                    ]
                }
                None => [
                    _mm256_i32gather_epi32::<1>(p.cast(), start),
                    _mm256_i32gather_epi32::<1>(p.add(stride).cast(), start),
                    _mm256_i32gather_epi32::<1>(p.add(2 * stride).cast(), start),
                    _mm256_i32gather_epi32::<1>(p.add(3 * stride).cast(), start),
                ],
            };
            let w0 = _mm256_srai_epi32::<24>(_mm256_slli_epi32::<24>(down));
            let w1 = _mm256_srai_epi32::<24>(_mm256_slli_epi32::<16>(down));
            let w2 = _mm256_srai_epi32::<24>(_mm256_slli_epi32::<8>(down));
            let w3 = _mm256_srai_epi32::<24>(down);
            // Row sums fit in 16 bits, so two rows at a time can be multiplied by their weights and added
            let total = _mm256_add_epi32(
                _mm256_madd_epi16(pair(row_sum(rows[0], across), row_sum(rows[1], across)), pair(w0, w1)),
                _mm256_madd_epi16(pair(row_sum(rows[2], across), row_sum(rows[3], across)), pair(w2, w3)),
            );
            _mm256_srai_epi32::<8>(_mm256_add_epi32(total, _mm256_set1_epi32(128)))
        }

        #[inline(always)]
        unsafe fn blend(a: __m256i, b: __m256i, w: __m256i, out: *mut u8) {
            let weights = pair(w, _mm256_sub_epi32(_mm256_set1_epi32(4096), w));
            let mixed = _mm256_srai_epi32::<16>(_mm256_add_epi32(_mm256_madd_epi16(pair(a, b), weights), _mm256_set1_epi32(32768)));
            let words = _mm_packs_epi32(_mm256_castsi256_si128(mixed), _mm256_extracti128_si256::<1>(mixed));
            _mm_storel_epi64(out.cast(), _mm_packus_epi16(words, words));
        }
    }
}

/// `fast! { fn name(arguments) => implementation }` makes a function that runs the implementation with the best
/// instructions this processor has. TWEENLY_PLAIN=1 turns that off, for the tests.
#[macro_export]
macro_rules! fast {
    ($(#[$note:meta])* $vis:vis fn $name:ident($($arg:ident: $kind:ty),* $(,)?) => $body:ident) => {
        $(#[$note])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name($($arg: $kind),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn with_avx2($($arg: $kind),*) { $body::<$crate::simd::Avx2>($($arg),*) }
                if $crate::simd::has_avx2() {
                    return unsafe { with_avx2($($arg),*) };
                }
            }
            unsafe { $body::<$crate::simd::Plain>($($arg),*) }
        }
    };
}

#[cfg(target_arch = "x86_64")]
pub fn has_avx2() -> bool {
    static ANSWER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ANSWER.get_or_init(|| is_x86_feature_detected!("avx2") && std::env::var_os("TWEENLY_PLAIN").is_none())
}
