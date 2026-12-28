//! Dense optical flow: block-matching start + coarse-to-fine, robust, iterative Lucas-Kanade.
//!
//! Brightness constancy says a pixel keeps its value as it moves:  I1(x + u) = I0(x).
//! Linearising around the current estimate u gives, for the correction du:
//!
//!     Ix·du_x + Iy·du_y + It = 0          (It = I1(x + u) - I0(x))
//!
//! One equation, two unknowns, so Lucas-Kanade assumes du is constant in a small window W around x and solves the
//! weighted least-squares system
//!
//!     | Σw·Ix·Ix + λ   Σw·Ix·Iy     | |du_x|     | -Σw·Ix·It |
//!     | Σw·Ix·Iy       Σw·Iy·Iy + λ | |du_y|  =  | -Σw·Iy·It |
//!
//! for EVERY pixel (each Σ is a sum over W).
//!   - λ is a small Tikhonov term: in flat areas, where the system is singular, it makes du ≈ 0, so the flow
//!     inherited from the coarser level survives.
//!   - w = 1 / sqrt(1 + (It/σ)²) is the Charbonnier robust weight. A window that straddles two motions (an object's
//!     edge) would otherwise average them; down-weighting pixels that don't match lets the main motion win.
//!   - each correction is limited, because the linear approximation breaks on big steps.
//!
//! LK only refines what the coarser level started. Small fast objects vanish in a pyramid, so:
//!   1. the coarsest level starts from an exhaustive block-matching search instead of zero motion;
//!   2. every level compares its candidates (inherited, zero motion, refined) by patch cost and keeps the best one
//!      per pixel;
//!   3. good motion spreads: every pixel also tries the motion of pixels some distance away (PatchMatch).
//!
//! Everything goes through a picture row by row and keeps only the rows a 9x9 window needs, so it stays in the
//! processor's fast memory.

use crate::fast;
use crate::image::{blur, Flow, Image, Level};
use crate::simd::{Simd, N};

/// The Lucas-Kanade and matching window is 9x9 pixels
const RADIUS: isize = 4;
const AREA: f32 = 81.0;

#[derive(Clone)]
pub struct Settings {
    pub iterations: usize,           // warp/solve rounds per pyramid level
    pub regularization: f32,         // λ, in (intensity units)^2
    pub robust_sigma: f32,           // σ of the Charbonnier weight, in intensity units
    pub max_step: f32,               // largest correction per round (px)
    pub search_radius: i32,          // block-matching search at the coarsest level: ±r px there
    pub motion_penalty: f32,         // tie-breaker in block matching: prefer smaller motion
    pub median: bool,                // 3x3 median after each level
    pub smooth_sigma: f32,           // smoothing after each level. From 2.5, small fast objects smear
    pub propagation: &'static [i32], // how far away the motion of neighbours is tried
}

impl Settings {
    pub fn preset(name: &str) -> Settings {
        let medium = Settings {
            iterations: 3,
            regularization: 1.0,
            robust_sigma: 10.0,
            max_step: 2.0,
            search_radius: 4,
            motion_penalty: 0.05,
            median: true,
            smooth_sigma: 1.5,
            propagation: &[8, 4, 2],
        };
        match name {
            "ultrafast" => Settings { iterations: 1, median: false, search_radius: 3, propagation: &[], ..medium },
            "fast" => Settings { iterations: 2, propagation: &[4], ..medium },
            _ => medium,
        }
    }
}

// ---- reading between pixels ----------------------------------------------------------------

/// Where eight positions are in a picture: the pixel up and to the left, and how far past it
#[derive(Clone, Copy)]
pub struct Spot<S: Simd> {
    index: S::I,
    row: Option<i32>,
    wx: S::F,
    wy: S::F,
}

/// Positions must be inside the picture
#[inline(always)]
pub unsafe fn spot<S: Simd>(x: S::F, y: S::F, stride: usize) -> Spot<S> {
    let (x0, y0) = (S::int(x), S::int(y));
    let index = S::iadd(S::imul(y0, S::iset(stride as i32)), x0);
    Spot { index, row: S::in_a_row(index), wx: S::sub(x, S::float(x0)), wy: S::sub(y, S::float(y0)) }
}

/// The four neighbours, weighted by how close they are
#[inline(always)]
pub unsafe fn bilinear<S: Simd>(p: *const f32, stride: usize, at: Spot<S>) -> S::F {
    let (a, b, c, d) = match at.row {
        Some(first) => {
            let p = p.offset(first as isize);
            (S::load(p), S::load(p.add(1)), S::load(p.add(stride)), S::load(p.add(stride + 1)))
        }
        None => (S::gather(p, at.index), S::gather(p.add(1), at.index), S::gather(p.add(stride), at.index), S::gather(p.add(stride + 1), at.index)),
    };
    let top = S::add(a, S::mul(at.wx, S::sub(b, a)));
    let bottom = S::add(c, S::mul(at.wx, S::sub(d, c)));
    S::add(top, S::mul(at.wy, S::sub(bottom, top)))
}

/// Set where (x, y) is inside a w x h picture
#[inline(always)]
pub unsafe fn inside<S: Simd>(x: S::F, y: S::F, w: usize, h: usize) -> S::F {
    let zero = S::set(-f32::MIN_POSITIVE);
    S::both(
        S::both(S::less(zero, x), S::less(x, S::set((w as f32 - 1.0).next_up()))),
        S::both(S::less(zero, y), S::less(y, S::set((h as f32 - 1.0).next_up()))),
    )
}

// ---- sums over a 9x9 window ----------------------------------------------------------------

/// Adds up 9x9 windows while the rows come in one by one. 9 = 3 x 3, so it takes 2 + 2 sums across and 2 + 2 down.
struct Window {
    w: usize,
    row: Vec<f32>,
    threes: Vec<f32>,
    across: Vec<f32>, // the last 4 rows, summed across
    down: Vec<f32>,   // the last 8 sums of three rows
}

impl Window {
    const PAD: usize = 8;

    fn new(w: usize) -> Self {
        let stride = w + 2 * Self::PAD + N;
        Window { w, row: vec![0.0; stride], threes: vec![0.0; stride], across: vec![0.0; 4 * stride], down: vec![0.0; 8 * stride] }
    }

    /// Fill this with the values of the next row, then call `add`
    #[inline(always)]
    fn input(&mut self) -> *mut f32 {
        self.row[Self::PAD..].as_mut_ptr()
    }

    #[inline(always)]
    unsafe fn across<S: Simd>(&mut self, y: usize) {
        let (w, stride) = (self.w, self.row.len());
        let row = self.input();
        let (first, last) = (*row, *row.add(w - 1));
        for k in 1..=5 {
            *row.sub(k) = first;
            *row.add(w - 1 + k) = last;
        }
        let threes = self.threes[Self::PAD..].as_mut_ptr();
        let mut x = -3isize;
        while x < w as isize + 3 {
            let at = row.offset(x);
            S::store(threes.offset(x), S::add(S::add(S::load(at.sub(1)), S::load(at)), S::load(at.add(1))));
            x += N as isize;
        }
        let out = self.across[(y % 4) * stride..].as_mut_ptr();
        for x in (0..w).step_by(N) {
            let at = threes.add(x);
            S::store(out.add(x), S::add(S::add(S::load(at.sub(3)), S::load(at)), S::load(at.add(3))));
        }
    }
}

/// The three places in `down` that together are the 9 rows around row y
#[inline(always)]
fn thirds(y: isize) -> [usize; 3] {
    [(y & 7) as usize, ((y + 3) & 7) as usize, ((y + 6) & 7) as usize]
}

impl Window {
    /// After row `y` (which can be up to 4 above or below the picture) the sum around row y - 1 is known.
    #[inline(always)]
    unsafe fn down<S: Simd>(&mut self, y: isize, h: usize) {
        let stride = self.row.len();
        let at = |k: isize| self.across.as_ptr().add((k.clamp(0, h as isize - 1) as usize % 4) * stride);
        let (a, b, c) = (at(y - 2), at(y - 1), at(y));
        let out = self.down.as_mut_ptr().add(((y + 2) & 7) as usize * stride);
        for x in (0..self.w).step_by(N) {
            S::store(out.add(x), S::add(S::add(S::load(a.add(x)), S::load(b.add(x))), S::load(c.add(x))));
        }
    }

    #[inline(always)]
    unsafe fn total<S: Simd>(&self, rows: [usize; 3], x: usize) -> S::F {
        let (p, stride) = (self.down.as_ptr().add(x), self.row.len());
        S::add(S::add(S::load(p.add(rows[0] * stride)), S::load(p.add(rows[1] * stride))), S::load(p.add(rows[2] * stride)))
    }
}

// ---- how well does a motion fit? -----------------------------------------------------------

fast! {
    /// Tries the motion `from` has (dx, dy) away from every pixel. Where the 9x9 patches match better than `cost`,
    /// `flow` and `cost` get the new one. The cost is the mean difference between the patches, plus `extra`.
    pub fn try_motion(i0: &Image, i1: &Image, from: &Flow, dx: i32, dy: i32, extra: f32, flow: &mut Flow, cost: &mut Image) => try_motion_with
}

#[inline(always)]
unsafe fn try_motion_with<S: Simd>(i0: &Image, i1: &Image, from: &Flow, dx: i32, dy: i32, extra: f32, flow: &mut Flow, cost: &mut Image) {
    let (w, h) = (i0.w, i0.h);
    let (right, bottom) = (S::set(w as f32 - 1.0), S::set(h as f32 - 1.0));
    let (scale, extra) = (S::set(1.0 / AREA), S::set(extra));
    let mut window = Window::new(w);
    let second = i1.ptr(0);
    // The row that holds the motion for row y. Left and right of the picture there is spare room.
    let source = |y: isize| (y + dy as isize).clamp(0, h as isize - 1);
    let shift = dx as isize;
    for yy in -RADIUS..h as isize + RADIUS {
        // Rows above and below the picture repeat its first and last row, which are only read once
        let y = if yy == -RADIUS { 0 } else { yy };
        if (yy == -RADIUS || yy > 0) && y < h as isize {
            let (u, v, first) = (from.u.ptr(source(y)).offset(shift), from.v.ptr(source(y)).offset(shift), i0.ptr(y));
            let out = window.input();
            for x in (0..w).step_by(N) {
                let tx = S::clamp(S::add(S::add(S::set(x as f32), S::ramp()), S::load(u.add(x))), right);
                let ty = S::clamp(S::add(S::set(y as f32), S::load(v.add(x))), bottom);
                let value = bilinear::<S>(second, i1.stride, spot::<S>(tx, ty, i1.stride));
                S::store(out.add(x), S::abs(S::sub(value, S::load(first.add(x)))));
            }
            window.across::<S>(y as usize);
        }
        if yy >= -RADIUS + 2 {
            window.down::<S>(yy, h);
        }
        let done = yy - RADIUS;
        if done < 0 {
            continue;
        }
        let rows = thirds(done);
        let (best, fu, fv) = (cost.ptr_mut(done), flow.u.ptr_mut(done), flow.v.ptr_mut(done));
        let (u, v) = (from.u.ptr(source(done)).offset(shift), from.v.ptr(source(done)).offset(shift));
        for x in (0..w).step_by(N) {
            let new = S::add(S::mul(window.total::<S>(rows, x), scale), extra);
            let old = S::load(best.add(x));
            let better = S::less(new, old);
            if S::any(better) {
                S::store(best.add(x), S::pick(better, new, old));
                S::store(fu.add(x), S::pick(better, S::load(u.add(x)), S::load(fu.add(x))));
                S::store(fv.add(x), S::pick(better, S::load(v.add(x)), S::load(fv.add(x))));
            }
        }
    }
}

/// Exhaustive search: for every pixel, the whole-pixel shift within ±radius with the lowest patch cost
fn block_match(i0: &Image, i1: &Image, s: &Settings) -> Flow {
    let mut best = Flow::filled(i0.w, i0.h, 0.0, 0.0);
    let mut cost = Image::filled(i0.w, i0.h, f32::INFINITY);
    for dy in -s.search_radius..=s.search_radius {
        for dx in -s.search_radius..=s.search_radius {
            let (u, v) = (dx as f32, dy as f32);
            try_motion(i0, i1, &Flow::filled(i0.w, i0.h, u, v), 0, 0, s.motion_penalty * u.hypot(v), &mut best, &mut cost);
        }
    }
    best.edges();
    best
}

/// PatchMatch-style: every pixel also tries the motion of the pixels `d` to the left, right, above and below. Good
/// motion spreads into areas where the estimate went wrong (borders, motion boundaries, textureless patches).
fn propagate(i0: &Image, i1: &Image, flow: &mut Flow, cost: &mut Image, distances: &[i32]) {
    for &d in distances {
        let before = flow.clone();
        for (dx, dy) in [(d, 0), (-d, 0), (0, d), (0, -d)] {
            try_motion(i0, i1, &before, dx, dy, 0.0, flow, cost);
        }
        flow.edges();
    }
}

// ---- Lucas-Kanade --------------------------------------------------------------------------

/// What the first round worked out and the next ones use again. The gradients hardly change when the motion moves a
/// little, and they are most of the work.
struct Kept {
    wix: Image, // gradients times weight, for the right side of the system
    wiy: Image,
    a: Image, // the inverse of the 2x2 matrix: | a -b |
    b: Image, //                                | -b c |
    c: Image,
}

fast! {
    /// The first warp/solve round: corrects the motion of every pixel, in place
    fn first_round(first: &Level, second: &Level, s: &Settings, flow: &mut Flow, kept: &mut Kept) => first_round_with
}

#[inline(always)]
unsafe fn first_round_with<S: Simd>(first: &Level, second: &Level, s: &Settings, flow: &mut Flow, kept: &mut Kept) {
    let (w, h, stride) = (first.image.w, first.image.h, second.image.stride);
    let (right, bottom) = (S::set(w as f32 - 1.0), S::set(h as f32 - 1.0));
    let (zero, one, half) = (S::set(0.0), S::set(1.0), S::set(0.5));
    let robust = S::set(1.0 / (s.robust_sigma * s.robust_sigma));
    // The sums are not divided by the window's area. Multiplying λ by it instead gives the same answer
    let (lambda, longest) = (S::set(s.regularization * AREA), S::set(s.max_step));
    let mut windows: [Window; 5] = std::array::from_fn(|_| Window::new(w));

    for yy in -RADIUS..h as isize + RADIUS {
        let y = if yy == -RADIUS { 0 } else { yy };
        if (yy == -RADIUS || yy > 0) && y < h as isize {
            let (u, v) = (flow.u.ptr(y), flow.v.ptr(y));
            let (i0, gx0, gy0) = (first.image.ptr(y), first.gx.ptr(y), first.gy.ptr(y));
            let (i1, gx1, gy1) = (second.image.ptr(0), second.gx.ptr(0), second.gy.ptr(0));
            let out: [*mut f32; 5] = std::array::from_fn(|k| windows[k].input());
            let (keep_x, keep_y) = (kept.wix.ptr_mut(y), kept.wiy.ptr_mut(y));
            for x in (0..w).step_by(N) {
                let tx = S::add(S::add(S::set(x as f32), S::ramp()), S::load(u.add(x)));
                let ty = S::add(S::set(y as f32), S::load(v.add(x)));
                // Matches that land outside the frame read edge pixels: they carry no information
                let valid = inside::<S>(tx, ty, w, h);
                let at = spot::<S>(S::clamp(tx, right), S::clamp(ty, bottom), stride);
                let it = S::sub(bilinear::<S>(i1, stride, at), S::load(i0.add(x)));
                // Averaging both frames' gradients (the second one warped into place) is more accurate than using
                // the first one's alone when the motion isn't tiny
                let ix = S::mul(half, S::add(S::load(gx0.add(x)), bilinear::<S>(gx1, stride, at)));
                let iy = S::mul(half, S::add(S::load(gy0.add(x)), bilinear::<S>(gy1, stride, at)));
                let weight = S::div(one, S::sqrt(S::add(one, S::mul(S::mul(it, it), robust))));
                let weight = S::pick(valid, weight, zero);
                let (wix, wiy) = (S::mul(weight, ix), S::mul(weight, iy));
                S::store(keep_x.add(x), wix);
                S::store(keep_y.add(x), wiy);
                S::store(out[0].add(x), S::mul(wix, ix));
                S::store(out[1].add(x), S::mul(wiy, iy));
                S::store(out[2].add(x), S::mul(wix, iy));
                S::store(out[3].add(x), S::mul(wix, it));
                S::store(out[4].add(x), S::mul(wiy, it));
            }
            for window in &mut windows {
                window.across::<S>(y as usize);
            }
        }
        if yy >= -RADIUS + 2 {
            for window in &mut windows {
                window.down::<S>(yy, h);
            }
        }
        // Row `done` was read 4 rows ago, so it can be corrected now
        let done = yy - RADIUS;
        if done < 0 {
            continue;
        }
        let rows = thirds(done);
        let (u, v) = (flow.u.ptr_mut(done), flow.v.ptr_mut(done));
        for x in (0..w).step_by(N) {
            let (sxx, syy) = (S::add(windows[0].total::<S>(rows, x), lambda), S::add(windows[1].total::<S>(rows, x), lambda));
            let sxy = windows[2].total::<S>(rows, x);
            let (sxt, syt) = (windows[3].total::<S>(rows, x), windows[4].total::<S>(rows, x));
            // Never 0: λ makes the matrix positive definite
            let inverse = S::div(one, S::sub(S::mul(sxx, syy), S::mul(sxy, sxy)));
            let (a, b, c) = (S::mul(syy, inverse), S::mul(sxy, inverse), S::mul(sxx, inverse));
            S::store(kept.a.ptr_mut(done).add(x), a);
            S::store(kept.b.ptr_mut(done).add(x), b);
            S::store(kept.c.ptr_mut(done).add(x), c);
            step::<S>(u.add(x), v.add(x), S::sub(S::mul(b, syt), S::mul(a, sxt)), S::sub(S::mul(b, sxt), S::mul(c, syt)), longest);
        }
    }
    flow.edges();
}

/// Moves eight pixels by (du, dv), at most `longest`
#[inline(always)]
unsafe fn step<S: Simd>(u: *mut f32, v: *mut f32, du: S::F, dv: S::F, longest: S::F) {
    let length = S::sqrt(S::add(S::mul(du, du), S::mul(dv, dv)));
    let limit = S::min(S::set(1.0), S::div(longest, S::max(length, S::set(1e-6))));
    S::store(u, S::add(S::load(u), S::mul(du, limit)));
    S::store(v, S::add(S::load(v), S::mul(dv, limit)));
}

fast! {
    /// The rounds after that: only the difference between the frames is read again
    fn next_round(first: &Level, second: &Level, s: &Settings, flow: &mut Flow, kept: &Kept) => next_round_with
}

#[inline(always)]
unsafe fn next_round_with<S: Simd>(first: &Level, second: &Level, s: &Settings, flow: &mut Flow, kept: &Kept) {
    let (w, h, stride) = (first.image.w, first.image.h, second.image.stride);
    let (right, bottom, longest) = (S::set(w as f32 - 1.0), S::set(h as f32 - 1.0), S::set(s.max_step));
    let mut windows: [Window; 2] = std::array::from_fn(|_| Window::new(w));
    for yy in -RADIUS..h as isize + RADIUS {
        let y = if yy == -RADIUS { 0 } else { yy };
        if (yy == -RADIUS || yy > 0) && y < h as isize {
            let (u, v, i0, i1) = (flow.u.ptr(y), flow.v.ptr(y), first.image.ptr(y), second.image.ptr(0));
            let (wix, wiy) = (kept.wix.ptr(y), kept.wiy.ptr(y));
            let (out_x, out_y) = (windows[0].input(), windows[1].input());
            for x in (0..w).step_by(N) {
                let tx = S::add(S::add(S::set(x as f32), S::ramp()), S::load(u.add(x)));
                let ty = S::add(S::set(y as f32), S::load(v.add(x)));
                let at = spot::<S>(S::clamp(tx, right), S::clamp(ty, bottom), stride);
                let it = S::sub(bilinear::<S>(i1, stride, at), S::load(i0.add(x)));
                let it = S::pick(inside::<S>(tx, ty, w, h), it, S::set(0.0));
                S::store(out_x.add(x), S::mul(S::load(wix.add(x)), it));
                S::store(out_y.add(x), S::mul(S::load(wiy.add(x)), it));
            }
            for window in &mut windows {
                window.across::<S>(y as usize);
            }
        }
        if yy >= -RADIUS + 2 {
            for window in &mut windows {
                window.down::<S>(yy, h);
            }
        }
        let done = yy - RADIUS;
        if done < 0 {
            continue;
        }
        let rows = thirds(done);
        let (u, v) = (flow.u.ptr_mut(done), flow.v.ptr_mut(done));
        let (a, b, c) = (kept.a.ptr(done), kept.b.ptr(done), kept.c.ptr(done));
        for x in (0..w).step_by(N) {
            let (sxt, syt) = (windows[0].total::<S>(rows, x), windows[1].total::<S>(rows, x));
            let (a, b, c) = (S::load(a.add(x)), S::load(b.add(x)), S::load(c.add(x)));
            step::<S>(u.add(x), v.add(x), S::sub(S::mul(b, syt), S::mul(a, sxt)), S::sub(S::mul(b, sxt), S::mul(c, syt)), longest);
        }
    }
    flow.edges();
}

/// Corrects the motion of every pixel, a few times
pub fn lucas_kanade(first: &Level, second: &Level, s: &Settings, flow: &mut Flow) {
    let new = || Image::new(first.image.w, first.image.h);
    let mut kept = Kept { wix: new(), wiy: new(), a: new(), b: new(), c: new() };
    first_round(first, second, s, flow, &mut kept);
    for _ in 1..s.iterations {
        next_round(first, second, s, flow, &kept);
    }
}

#[inline(always)]
unsafe fn sort<S: Simd>(a: S::F, b: S::F) -> (S::F, S::F) {
    (S::min(a, b), S::max(a, b))
}

fast! {
    /// Median of 3x3 pixels with 19 compare-exchanges (the classic network from Paeth, Graphics Gems, 1990)
    pub fn median3(from: &Image, to: &mut Image) => median3_with
}

#[inline(always)]
unsafe fn median3_with<S: Simd>(from: &Image, to: &mut Image) {
    for y in 0..from.h as isize {
        let (up, row, down, out) = (from.ptr(y - 1), from.ptr(y), from.ptr(y + 1), to.ptr_mut(y));
        for x in (0..from.w).step_by(N) {
            let (up, row, down) = (up.add(x), row.add(x), down.add(x));
            let (v0, v1, v2) = (S::load(up.sub(1)), S::load(up), S::load(up.add(1)));
            let (v3, v4, v5) = (S::load(row.sub(1)), S::load(row), S::load(row.add(1)));
            let (v6, v7, v8) = (S::load(down.sub(1)), S::load(down), S::load(down.add(1)));
            let ((v1, v2), (v4, v5), (v7, v8)) = (sort::<S>(v1, v2), sort::<S>(v4, v5), sort::<S>(v7, v8));
            let ((v0, v1), (v3, v4), (v6, v7)) = (sort::<S>(v0, v1), sort::<S>(v3, v4), sort::<S>(v6, v7));
            let ((v1, v2), (v4, v5), (v7, v8)) = (sort::<S>(v1, v2), sort::<S>(v4, v5), sort::<S>(v7, v8));
            let (v3, v5) = (S::max(v0, v3), S::min(v5, v8));
            let (v4, v7) = sort::<S>(v4, v7);
            let (v6, v4, v2) = (S::max(v3, v6), S::max(v1, v4), S::min(v2, v5));
            let v4 = S::min(v4, v7);
            let (v4, v2) = sort::<S>(v4, v2);
            S::store(out.add(x), S::min(S::max(v6, v4), v2));
        }
    }
    to.edges();
}

// ---- coarse to fine ------------------------------------------------------------------------

/// The motion of a level twice as big: twice the pixels, and twice the distance
pub fn double(flow: &Flow, w: usize, h: usize) -> Flow {
    let plane = |from: &Image| {
        Image::from_rows(w, h, |y, out| {
            // Halfway positions are the mean of their neighbours; times two, that is their sum
            let (a, b) = (from.ptr((y / 2) as isize), from.ptr(y.div_ceil(2) as isize));
            for (x, value) in out.iter_mut().enumerate() {
                let (l, r) = (x / 2, x.div_ceil(2));
                *value = unsafe { (*a.add(l) + *a.add(r) + *b.add(l) + *b.add(r)) * 0.5 };
            }
        })
    };
    Flow { u: plane(&flow.u), v: plane(&flow.v) }
}

/// Motion from `first` to `second` at level `finest`, solved from the smallest level up. Stopping above level 0 keeps
/// the cost down on big frames: the motion is estimated on a small copy and drawn at full size.
pub fn estimate(first: &[Level], second: &[Level], s: &Settings, finest: usize) -> Flow {
    let coarsest = first.len() - 1;
    let mut flow: Option<Flow> = None;
    for level in (finest..=coarsest).rev() {
        let (a, b) = (&first[level], &second[level]);
        let (i0, i1, w, h) = (&a.image, &b.image, a.image.w, a.image.h);
        let mut cost = Image::filled(w, h, f32::INFINITY);
        let start = match flow {
            None => {
                let start = block_match(i0, i1, s);
                try_motion(i0, i1, &start.clone(), 0, 0, 0.0, &mut start.clone(), &mut cost);
                start
            }
            Some(smaller) => {
                let inherited = double(&smaller, w, h);
                let mut start = inherited.clone();
                try_motion(i0, i1, &inherited, 0, 0, 0.0, &mut start, &mut cost);
                try_motion(i0, i1, &Flow::filled(w, h, 0.0, 0.0), 0, 0, 0.0, &mut start, &mut cost);
                start.edges();
                start
            }
        };

        let mut refined = start.clone();
        lucas_kanade(a, b, s, &mut refined);
        for plane in [&mut refined.u, &mut refined.v] {
            if s.median {
                let mut out = Image::new(w, h);
                median3(plane, &mut out);
                *plane = out;
            }
            *plane = blur(plane, s.smooth_sigma);
        }
        // Refinement can drift where there is no texture or across motion boundaries: keep what matches
        let mut best = start;
        try_motion(i0, i1, &refined, 0, 0, 0.0, &mut best, &mut cost);
        best.edges();
        // Only on the coarse levels: that's where a bad estimate spreads widest, and the pictures are small there. At
        // the finest level Lucas-Kanade's own correction is enough.
        if level > finest {
            propagate(i0, i1, &mut best, &mut cost, s.propagation);
        }
        flow = Some(best);
    }
    flow.unwrap()
}
