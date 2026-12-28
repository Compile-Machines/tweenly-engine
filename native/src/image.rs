//! Pictures, filters and the image pyramid.
//!
//! The pyramid lets optical flow handle large motion: 32 px of motion at full size is 2 px four levels down, where
//! Lucas-Kanade's small-motion assumption holds. Flow is solved at the coarsest level first, then refined level by
//! level. Level k has size ceil(size / 2^k), and pixel x at level k sits at pixel x * 2^k at level 0.

use std::sync::{Mutex, MutexGuard};

use crate::fast;
use crate::simd::{Simd, N};

/// Spare columns on the left, on the right, and spare rows above and below. Reading a little outside the picture gives
/// the nearest edge pixel, without checking every position.
const LEFT: usize = 16;
const RIGHT: usize = 32;
const ROWS: usize = 2;

/// A picture of one kind of value. `edges()` fills the spare room.
pub struct Plane<T: Value> {
    pub w: usize,
    pub h: usize,
    pub stride: usize,
    data: Vec<T>,
}

impl<T: Value> Plane<T> {
    /// The values can be anything: they still have to be written
    pub fn new(w: usize, h: usize) -> Self {
        let stride = (w + LEFT + RIGHT).next_multiple_of(16);
        Plane { w, h, stride, data: T::take(stride * (h + 2 * ROWS)) }
    }

    pub fn filled(w: usize, h: usize, value: T) -> Self {
        let mut plane = Self::new(w, h);
        plane.data.fill(value);
        plane
    }

    /// `each(y, row)` writes the w values of every row
    pub fn from_rows(w: usize, h: usize, mut each: impl FnMut(usize, &mut [T])) -> Self {
        let mut plane = Self::new(w, h);
        for y in 0..h {
            each(y, plane.row_mut(y));
        }
        plane.edges();
        plane
    }

    /// Pixel (0, y). y can be from -ROWS to h + ROWS - 1
    #[inline(always)]
    pub fn ptr(&self, y: isize) -> *const T {
        debug_assert!(y >= -(ROWS as isize) && y < (self.h + ROWS) as isize);
        unsafe { self.data.as_ptr().offset((y + ROWS as isize) * self.stride as isize + LEFT as isize) }
    }

    #[inline(always)]
    pub fn ptr_mut(&mut self, y: isize) -> *mut T {
        debug_assert!(y >= 0 && y < self.h as isize);
        unsafe { self.data.as_mut_ptr().offset((y + ROWS as isize) * self.stride as isize + LEFT as isize) }
    }

    #[inline(always)]
    pub fn row(&self, y: usize) -> &[T] {
        &self.data[(y + ROWS) * self.stride + LEFT..][..self.w]
    }

    #[inline(always)]
    pub fn row_mut(&mut self, y: usize) -> &mut [T] {
        &mut self.data[(y + ROWS) * self.stride + LEFT..][..self.w]
    }

    /// Only the picture, without the spare room
    pub fn packed(&self) -> Vec<T> {
        (0..self.h).flat_map(|y| self.row(y).iter().copied()).collect()
    }

    pub fn edges(&mut self) {
        let stride = self.stride;
        for y in 0..self.h {
            let row = &mut self.data[(y + ROWS) * stride..][..stride];
            let (first, last) = (row[LEFT], row[LEFT + self.w - 1]);
            row[..LEFT].fill(first);
            row[LEFT + self.w..].fill(last);
        }
        for spare in 0..ROWS {
            self.data.copy_within(ROWS * stride..(ROWS + 1) * stride, spare * stride);
            let last = (ROWS + self.h - 1) * stride;
            self.data.copy_within(last..last + stride, last + (spare + 1) * stride);
        }
    }
}

impl<T: Value> Clone for Plane<T> {
    fn clone(&self) -> Self {
        let mut data = T::take(self.data.len());
        data.copy_from_slice(&self.data);
        Plane { w: self.w, h: self.h, stride: self.stride, data }
    }
}

impl<T: Value> Drop for Plane<T> {
    fn drop(&mut self) {
        T::give_back(std::mem::take(&mut self.data));
    }
}

/// Every pair of frames needs the same pictures again. Asking the system for that memory each time costs more than
/// some of the math, so it is kept.
pub trait Value: Copy + Default + 'static {
    fn pool() -> MutexGuard<'static, Vec<Vec<Self>>>;

    fn take(len: usize) -> Vec<Self> {
        let mut pool = Self::pool();
        let kept = pool.iter().rposition(|data| data.len() == len).map(|k| pool.remove(k));
        drop(pool);
        kept.unwrap_or_else(|| vec![Self::default(); len])
    }

    fn give_back(data: Vec<Self>) {
        let mut pool = Self::pool();
        if pool.len() >= 1024 {
            pool.remove(0); // left over from another size
        }
        pool.push(data);
    }
}

macro_rules! value {
    ($kind:ty) => {
        impl Value for $kind {
            fn pool() -> MutexGuard<'static, Vec<Vec<Self>>> {
                static POOL: Mutex<Vec<Vec<$kind>>> = Mutex::new(Vec::new());
                POOL.lock().unwrap_or_else(|broken| broken.into_inner())
            }
        }
    };
}
value!(f32);
value!(u8);

pub type Image = Plane<f32>;

/// Motion: u is how far right, v how far down every pixel moves
#[derive(Clone)]
pub struct Flow {
    pub u: Image,
    pub v: Image,
}

impl Flow {
    pub fn filled(w: usize, h: usize, u: f32, v: f32) -> Self {
        Flow { u: Image::filled(w, h, u), v: Image::filled(w, h, v) }
    }

    pub fn edges(&mut self) {
        self.u.edges();
        self.v.edges();
    }
}

/// One size of a frame, with its brightness changes to the right and down
pub struct Level {
    pub image: Image,
    pub gx: Image,
    pub gy: Image,
}

// ---- filters -------------------------------------------------------------------------------

/// 5-tap binomial kernel ≈ Gaussian with sigma 1: the classic Burt & Adelson pyramid filter
const BINOMIAL: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

pub fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let radius = (3.0 * sigma).ceil().max(1.0) as i32;
    let raw: Vec<f32> = (-radius..=radius).map(|x| (-((x * x) as f32) / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = raw.iter().sum();
    raw.iter().map(|k| k / sum).collect()
}

fast! {
    /// The same symmetric kernel down the columns and along the rows. `step` 2 keeps every second row and pixel.
    fn convolve(from: &Image, kernel: &[f32], step: usize, to: &mut Image) => convolve_with
}

#[inline(always)]
unsafe fn convolve_with<S: Simd>(from: &Image, kernel: &[f32], step: usize, to: &mut Image) {
    let (w, r) = (from.w, kernel.len() / 2);
    let mut line = vec![0f32; w + 2 * r + 2 * N];
    let mut full = vec![0f32; w + N];
    for oy in 0..to.h {
        let y = oy * step;
        let at = |k: isize| from.ptr((y as isize + k).clamp(0, from.h as isize - 1));
        let middle = line.as_mut_ptr().add(r);
        for x in (0..w).step_by(N) {
            let mut sum = S::mul(S::set(kernel[r]), S::load(at(0).add(x)));
            for k in 1..=r {
                let pair = S::add(S::load(at(-(k as isize)).add(x)), S::load(at(k as isize).add(x)));
                sum = S::add(sum, S::mul(S::set(kernel[r + k]), pair));
            }
            S::store(middle.add(x), sum);
        }
        let (first, last) = (*middle, *middle.add(w - 1));
        for k in 0..r {
            line[k] = first;
            line[r + w + k] = last;
        }
        let middle = line.as_ptr().add(r);
        let out = if step == 1 { to.ptr_mut(oy as isize) } else { full.as_mut_ptr() };
        for x in (0..w).step_by(N) {
            let here = middle.add(x);
            let mut sum = S::mul(S::set(kernel[r]), S::load(here));
            for k in 1..=r {
                sum = S::add(sum, S::mul(S::set(kernel[r + k]), S::add(S::load(here.sub(k)), S::load(here.add(k)))));
            }
            S::store(out.add(x), sum);
        }
        if step != 1 {
            for (x, value) in to.row_mut(oy).iter_mut().enumerate() {
                *value = full[x * step];
            }
        }
    }
    to.edges();
}

pub fn blur(image: &Image, sigma: f32) -> Image {
    if sigma <= 0.0 {
        return image.clone();
    }
    let mut out = Image::new(image.w, image.h);
    convolve(image, &gaussian_kernel(sigma), 1, &mut out);
    out
}

/// Mean over a (2r+1) x (2r+1) window
pub fn box_filter(image: &Image, radius: usize) -> Image {
    let mut out = Image::new(image.w, image.h);
    let size = 2 * radius + 1;
    convolve(image, &vec![1.0 / size as f32; size], 1, &mut out);
    out
}

fast! {
    /// Central differences dI/dx and dI/dy, edges replicated
    pub fn gradients(image: &Image, gx: &mut Image, gy: &mut Image) => gradients_with
}

#[inline(always)]
unsafe fn gradients_with<S: Simd>(image: &Image, gx: &mut Image, gy: &mut Image) {
    let half = S::set(0.5);
    for y in 0..image.h as isize {
        let (up, row, down) = (image.ptr(y - 1), image.ptr(y), image.ptr(y + 1));
        for x in (0..image.w).step_by(N) {
            S::store(gx.ptr_mut(y).add(x), S::mul(S::sub(S::load(row.add(x + 1)), S::load(row.add(x).sub(1))), half));
            S::store(gy.ptr_mut(y).add(x), S::mul(S::sub(S::load(down.add(x)), S::load(up.add(x))), half));
        }
    }
    gx.edges();
    gy.edges();
}

// ---- pyramid -------------------------------------------------------------------------------

/// Blur, so no false patterns appear, then keep every second pixel
pub fn downsample(image: &Image) -> Image {
    let mut out = Image::new(image.w.div_ceil(2), image.h.div_ceil(2));
    convolve(image, &BINOMIAL, 2, &mut out);
    out
}

/// Full size, half, quarter... until the next one would be smaller than `min_side`
pub fn pyramid(image: Image, min_side: usize) -> Vec<Image> {
    let mut levels = vec![image];
    while levels.len() < 12 {
        let last = levels.last().unwrap();
        if last.w.div_ceil(2).min(last.h.div_ceil(2)) < min_side {
            break;
        }
        levels.push(downsample(last));
    }
    levels
}

pub fn level(image: Image) -> Level {
    let (mut gx, mut gy) = (Image::new(image.w, image.h), Image::new(image.w, image.h));
    gradients(&image, &mut gx, &mut gy);
    Level { image, gx, gy }
}

pub fn mean_difference(a: &Image, b: &Image) -> f32 {
    let total: f64 = (0..a.h).map(|y| a.row(y).iter().zip(b.row(y)).map(|(p, q)| (p - q).abs()).sum::<f32>() as f64).sum();
    (total / (a.w * a.h) as f64) as f32
}
