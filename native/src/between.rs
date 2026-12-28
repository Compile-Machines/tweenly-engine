//! From the motion between two frames to the frames in between.
//!
//! 1. Occlusion, by forward-backward consistency (Sundaram, Brox & Keutzer, 2010). If pixel x in A really moves to
//!    y = x + F_ab(x) in B, then B's flow at y should point straight back. When it doesn't, x is covered up in B, or
//!    the flow there is wrong; either way B can't be trusted for that pixel:
//!
//!        occluded  ⇔  |F_ab(x) + F_ba(y)|² > α·(|F_ab(x)|² + |F_ba(y)|²) + β
//!
//! 2. Projection: where is every pixel at time t, and how is it moving? (Baker et al., 2011) Reading F_0→1 at the
//!    in-between pixel's own position breaks when a small object moves further than its own width: there, F_0→1 and
//!    F_1→0 describe DIFFERENT things. So the flow itself is moved to time t:
//!
//!        every pixel x of frame 0 lands at  x + t·F_0→1(x)       carrying motion  u = F_0→1(x)
//!        every pixel y of frame 1 lands at  y + (1-t)·F_1→0(y)   carrying motion  u = -F_1→0(y)
//!
//!    Two sources on one pixel are resolved z-buffer style, lowest key wins:
//!
//!        key = photometric error  +  penalty · occluded  -  κ · |u - global motion|
//!
//!    A source that doesn't match loses; between equally good ones, the one moving AGAINST the camera is taken as the
//!    object in front. Pixels nothing lands on are filled from their neighbours.
//!
//! 3. Drawing: both frames are pulled to time t and blended, weighting each by how close it is in time and whether the
//!    content is visible in it:
//!
//!        w0 = (1-t)·(1 - H0)      w1 = t·(1 - H1)      I_t = (w0·I_0(x - t·u) + w1·I_1(x + (1-t)·u)) / (w0 + w1)
//!
//!    H1 ("hidden in frame 1") is frame 0's mask read at x - t·u, H0 is frame 1's mask read at x + (1-t)·u. Moving
//!    objects are drawn once, at their in-between position, instead of the two faint copies a cross-fade gives.

use crate::fast;
use crate::flow::{bilinear, inside, spot};
use crate::image::{blur, box_filter, Flow, Image, Plane};
use crate::simd::{Simd, N};

const ALPHA: f32 = 0.01;
const BETA: f32 = 0.5;
/// Intensity units: an occluded source almost always loses
const OCCLUSION_PENALTY: f32 = 50.0;
/// κ, intensity units per pixel of motion away from the global motion
const FOREGROUND_BONUS: f32 = 0.25;
const FILL_ROUNDS: usize = 64;
/// Landing on whole pixels leaves small steps in the motion; without this, edges look torn
const SMOOTH_SIGMA: f32 = 1.5;
/// Keeps the division safe, and falls back to a plain blend where both masks say "hidden"
const EPSILON: f32 = 1e-3;

// ---- 1. occlusion --------------------------------------------------------------------------

#[inline(always)]
unsafe fn square<S: Simd>(a: S::F, b: S::F) -> S::F {
    S::add(S::mul(a, a), S::mul(b, b))
}

fast! {
    fn inconsistent(ab: &Flow, ba: &Flow, out: &mut Image) => inconsistent_with
}

#[inline(always)]
unsafe fn inconsistent_with<S: Simd>(ab: &Flow, ba: &Flow, out: &mut Image) {
    let (w, h, stride) = (out.w, out.h, ba.u.stride);
    let (right, bottom) = (S::set(w as f32 - 1.0), S::set(h as f32 - 1.0));
    let (alpha, beta, zero, one) = (S::set(ALPHA), S::set(BETA), S::set(0.0), S::set(1.0));
    for y in 0..h as isize {
        for x in (0..w).step_by(N) {
            let (u, v) = (S::load(ab.u.ptr(y).add(x)), S::load(ab.v.ptr(y).add(x)));
            let (tx, ty) = (S::add(S::add(S::set(x as f32), S::ramp()), u), S::add(S::set(y as f32), v));
            let at = spot::<S>(S::clamp(tx, right), S::clamp(ty, bottom), stride);
            let (bu, bv) = (bilinear::<S>(ba.u.ptr(0), stride, at), bilinear::<S>(ba.v.ptr(0), stride, at));
            let error = square::<S>(S::add(u, bu), S::add(v, bv));
            let limit = S::add(S::mul(alpha, S::add(square::<S>(u, v), square::<S>(bu, bv))), beta);
            let fits = S::pick(S::less(limit, error), one, zero);
            S::store(out.ptr_mut(y).add(x), S::pick(inside::<S>(tx, ty, w, h), fits, one));
        }
    }
    out.edges();
}

/// Soft mask over A's pixels: 1 = not visible in B, 0 = visible. Soft edges blend better than a hard cut-out.
pub fn occlusion(ab: &Flow, ba: &Flow, soften: f32) -> Image {
    let mut mask = Image::new(ab.u.w, ab.u.h);
    inconsistent(ab, ba, &mut mask);
    blur(&mask, soften)
}

// ---- 2. projection -------------------------------------------------------------------------

/// The camera's motion: the middle value of the flow, looking at every third row and column
pub fn global_motion(flow: &Flow) -> (f32, f32) {
    let middle = |plane: &Image| {
        let mut values: Vec<f32> = (0..plane.h).step_by(3).flat_map(|y| plane.row(y).iter().step_by(3).copied()).collect();
        let half = values.len() / 2;
        *values.select_nth_unstable_by(half, f32::total_cmp).1
    };
    (middle(&flow.u), middle(&flow.v))
}

/// The picture between pixels. Outside, the nearest edge pixel.
#[inline(always)]
unsafe fn at_edge<S: Simd>(image: &Image, x: S::F, y: S::F, right: S::F, bottom: S::F) -> S::F {
    bilinear::<S>(image.ptr(0), image.stride, spot::<S>(S::clamp(x, right), S::clamp(y, bottom), image.stride))
}

fast! {
    /// out(x) = image(x + flow(x)), between pixels, edges repeated
    pub fn warp(image: &Image, flow: &Flow, out: &mut Image) => warp_with
}

#[inline(always)]
unsafe fn warp_with<S: Simd>(image: &Image, flow: &Flow, out: &mut Image) {
    let (right, bottom) = (S::set(image.w as f32 - 1.0), S::set(image.h as f32 - 1.0));
    for y in 0..out.h as isize {
        for x in (0..out.w).step_by(N) {
            let tx = S::add(S::add(S::set(x as f32), S::ramp()), S::load(flow.u.ptr(y).add(x)));
            let ty = S::add(S::set(y as f32), S::load(flow.v.ptr(y).add(x)));
            S::store(out.ptr_mut(y).add(x), at_edge::<S>(image, tx, ty, right, bottom));
        }
    }
    out.edges();
}

/// How good every pixel of `i0` is as a source: see the key above. `camera` is the global motion seen from `i0`.
pub fn splat_key(i0: &Image, i1: &Image, flow: &Flow, occluded: &Image, camera: (f32, f32)) -> Image {
    let mut error = Image::new(i0.w, i0.h);
    warp(i1, flow, &mut error);
    for y in 0..i0.h {
        error.row_mut(y).iter_mut().zip(i0.row(y)).for_each(|(value, first)| *value = (*value - first).abs());
    }
    error.edges();
    let mut key = box_filter(&error, 1);
    for y in 0..key.h {
        let (u, v, hidden) = (flow.u.row(y), flow.v.row(y), occluded.row(y));
        for (x, value) in key.row_mut(y).iter_mut().enumerate() {
            let (du, dv) = (u[x] - camera.0, v[x] - camera.1);
            *value += OCCLUSION_PENALTY * hidden[x] - FOREGROUND_BONUS * (du * du + dv * dv).sqrt();
        }
    }
    key
}

/// Every source lands on the pixel nearest its target. The smallest key per target wins.
fn splat(flow: &Flow, key: &Image, time: f32, sign: f32, best: &mut Image, out: &mut Flow) {
    let mut targets = vec![0i32; key.w + N];
    for y in 0..key.h {
        landing(flow, y, time, best.stride, &mut targets);
        let (u, v, keys) = (flow.u.row(y), flow.v.row(y), key.row(y));
        let (best, to_u, to_v) = (best.ptr_mut(0), out.u.ptr_mut(0), out.v.ptr_mut(0));
        for (x, &target) in targets[..key.w].iter().enumerate() {
            if target >= 0 {
                // `landing` only gives places inside the picture, and all these planes have the same shape
                unsafe {
                    let best = best.add(target as usize);
                    if keys[x] < *best {
                        *best = keys[x];
                        *to_u.add(target as usize) = sign * u[x];
                        *to_v.add(target as usize) = sign * v[x];
                    }
                }
            }
        }
    }
}

fast! {
    /// Where every pixel of row y lands: its place in memory, or a negative number outside the picture
    fn landing(flow: &Flow, y: usize, time: f32, stride: usize, targets: &mut [i32]) => landing_with
}

#[inline(always)]
unsafe fn landing_with<S: Simd>(flow: &Flow, y: usize, time: f32, stride: usize, targets: &mut [i32]) {
    let (w, h) = (flow.u.w, flow.u.h);
    let (u, v, time, half) = (flow.u.ptr(y as isize), flow.v.ptr(y as isize), S::set(time), S::set(0.5));
    for x in (0..w).step_by(N) {
        let tx = S::add(S::add(S::add(S::set(x as f32), S::ramp()), S::mul(time, S::load(u.add(x)))), half);
        let ty = S::add(S::add(S::set(y as f32), S::mul(time, S::load(v.add(x)))), half);
        let lands = S::both(
            S::both(S::less(S::set(0.0), tx), S::less(tx, S::set(w as f32))),
            S::both(S::less(S::set(0.0), ty), S::less(ty, S::set(h as f32))),
        );
        let (tx, ty) = (S::pick(lands, tx, S::set(-1.0)), S::pick(lands, ty, S::set(0.0)));
        S::istore(targets.as_mut_ptr().add(x), S::iadd(S::imul(S::int(ty), S::iset(stride as i32)), S::int(tx)));
    }
}

/// Grows the known values into the holes, one ring of pixels per round (average of the known neighbours)
fn fill_holes(flow: &mut Flow, best: &mut Image, camera: (f32, f32)) {
    let (w, h) = (best.w, best.h);
    let mut holes: Vec<(u32, u32)> = Vec::new();
    for y in 0..h {
        holes.extend(best.row(y).iter().enumerate().filter(|(_, key)| **key == f32::INFINITY).map(|(x, _)| (x as u32, y as u32)));
    }
    let mut found = Vec::new();
    for _ in 0..FILL_ROUNDS {
        if holes.is_empty() {
            return;
        }
        found.clear();
        holes.retain(|&(x, y)| {
            let (x, y) = (x as usize, y as usize);
            let (mut u, mut v, mut known) = (0.0, 0.0, 0.0);
            for ny in y.saturating_sub(1)..(y + 2).min(h) {
                for nx in x.saturating_sub(1)..(x + 2).min(w) {
                    if best.row(ny)[nx] != f32::INFINITY {
                        u += flow.u.row(ny)[nx];
                        v += flow.v.row(ny)[nx];
                        known += 1.0;
                    }
                }
            }
            if known > 0.0 {
                found.push((x, y, u / known, v / known));
            }
            known == 0.0
        });
        if found.is_empty() {
            break;
        }
        for &(x, y, u, v) in &found {
            flow.u.row_mut(y)[x] = u;
            flow.v.row_mut(y)[x] = v;
            best.row_mut(y)[x] = 0.0;
        }
    }
    for (x, y) in holes {
        flow.u.row_mut(y as usize)[x as usize] = camera.0;
        flow.v.row_mut(y as usize)[x as usize] = camera.1;
    }
}

/// The frame 0 → frame 1 motion of whatever is at each pixel at time t
pub fn project(f01: &Flow, f10: &Flow, key0: &Image, key1: &Image, camera: (f32, f32), t: f32) -> Flow {
    let (w, h) = (key0.w, key0.h);
    let mut best = Image::filled(w, h, f32::INFINITY);
    let mut motion = Flow::filled(w, h, 0.0, 0.0);
    splat(f01, key0, t, 1.0, &mut best, &mut motion);
    splat(f10, key1, 1.0 - t, -1.0, &mut best, &mut motion);
    fill_holes(&mut motion, &mut best, camera);
    motion.edges();
    Flow { u: blur(&motion.u, SMOOTH_SIGMA), v: blur(&motion.v, SMOOTH_SIGMA) }
}

// ---- 3. drawing ----------------------------------------------------------------------------

fast! {
    /// How much of frame 0 every pixel takes, from 0 to 4096, at the size of the flow
    fn weights(motion: &Flow, hidden0: &Image, hidden1: &Image, t: f32, out: &mut Image) => weights_with
}

#[inline(always)]
unsafe fn weights_with<S: Simd>(motion: &Flow, hidden0: &Image, hidden1: &Image, t: f32, out: &mut Image) {
    let (right, bottom) = (S::set(out.w as f32 - 1.0), S::set(out.h as f32 - 1.0));
    let (before, after, visible) = (S::set(t), S::set(1.0 - t), S::set(1.0 + EPSILON));
    for y in 0..out.h as isize {
        for x in (0..out.w).step_by(N) {
            let (u, v) = (S::load(motion.u.ptr(y).add(x)), S::load(motion.v.ptr(y).add(x)));
            let (px, py) = (S::add(S::set(x as f32), S::ramp()), S::set(y as f32));
            let in1 = at_edge::<S>(hidden0, S::sub(px, S::mul(before, u)), S::sub(py, S::mul(before, v)), right, bottom);
            let in0 = at_edge::<S>(hidden1, S::add(px, S::mul(after, u)), S::add(py, S::mul(after, v)), right, bottom);
            let w0 = S::mul(after, S::sub(visible, in0));
            let w1 = S::mul(before, S::sub(visible, in1));
            S::store(out.ptr_mut(y).add(x), S::mul(S::set(4096.0), S::div(w0, S::add(w0, w1))));
        }
    }
    out.edges();
}

/// Catmull-Rom weights, in 1/64, of the four pixels around every 1/64 of a pixel. Bilinear sampling would blur the
/// picture a little. Each number holds four signed bytes.
fn taps() -> [i32; 64] {
    std::array::from_fn(|i| {
        let f = i as f64 / 64.0;
        let (f2, f3) = (f * f, f * f * f);
        let exact = [0.5 * (-f3 + 2.0 * f2 - f), 0.5 * (3.0 * f3 - 5.0 * f2 + 2.0), 0.5 * (-3.0 * f3 + 4.0 * f2 + f), 0.5 * (f3 - f2)];
        let mut near = exact.map(|w| (w * 64.0).round() as i32);
        near[if i < 32 { 1 } else { 2 }] += 64 - near.iter().sum::<i32>(); // flat areas stay flat
        i32::from_le_bytes(near.map(|w| w as i8 as u8))
    })
}

/// Everything needed to draw the frame at time t
pub struct Drawing {
    motion: Flow,
    share: Image,
    t: f32,
    taps: [i32; 64],
}

impl Drawing {
    pub fn new(motion: Flow, hidden0: &Image, hidden1: &Image, t: f32) -> Self {
        let mut share = Image::new(motion.u.w, motion.u.h);
        weights(&motion, hidden0, hidden1, t, &mut share);
        Drawing { motion, share, t, taps: taps() }
    }

    /// Draws one plane (brightness, or one colour) that is `2^doublings` times the size of the flow. `scale` is that
    /// too, or less for planes that have a pixel for every second one (colour in most videos).
    pub fn draw(&self, from0: &Plane<u8>, from1: &Plane<u8>, doublings: i32, out: &mut [u8]) {
        draw(self, from0, from1, doublings, out);
    }
}

fast! {
    fn draw(d: &Drawing, from0: &Plane<u8>, from1: &Plane<u8>, doublings: i32, out: &mut [u8]) => draw_with
}

/// One row of the flow, at the size of the picture: `doublings` times twice as many pixels
#[inline(always)]
unsafe fn stretch<S: Simd>(plane: &Image, y: usize, doublings: i32, gain: f32, line: &mut [f32], spare: &mut [f32]) {
    if doublings < 0 {
        // Colour at half the size of the flow: every second pixel
        let row = plane.ptr((y * 2).min(plane.h - 1) as isize);
        for (x, value) in line.iter_mut().enumerate().take(plane.w.div_ceil(2)) {
            *value = *row.add(x * 2) * gain;
        }
        return;
    }
    let scale = 1usize << doublings;
    let (top, bottom) = (plane.ptr((y / scale).min(plane.h - 1) as isize), plane.ptr((y / scale + 1).min(plane.h) as isize));
    let (part, gain) = (S::set((y % scale) as f32 / scale as f32), S::set(gain));
    let mut n = plane.w;
    for x in (0..n + 1).step_by(N) {
        let (a, b) = (S::load(top.add(x)), S::load(bottom.add(x)));
        S::store(line.as_mut_ptr().add(x), S::mul(gain, S::add(a, S::mul(part, S::sub(b, a)))));
    }
    for _ in 0..doublings {
        line[n] = line[n - 1];
        spare[..n + 1].copy_from_slice(&line[..n + 1]);
        for x in (0..n).step_by(N) {
            let (a, b) = (S::load(spare.as_ptr().add(x)), S::load(spare.as_ptr().add(x + 1)));
            let (left, right) = S::zip(a, S::mul(S::set(0.5), S::add(a, b)));
            S::store(line.as_mut_ptr().add(2 * x), left);
            S::store(line.as_mut_ptr().add(2 * x + N), right);
        }
        n *= 2;
    }
}

/// Where a pixel was, or will be, in 1/64 pixel
#[inline(always)]
unsafe fn fine<S: Simd>(at: S::F, time: S::F, motion: S::F, last: S::F) -> S::I {
    S::int(S::add(S::clamp(S::mul(S::set(64.0), S::add(at, S::mul(time, motion))), last), S::set(0.5)))
}

#[inline(always)]
unsafe fn draw_with<S: Simd>(d: &Drawing, from0: &Plane<u8>, from1: &Plane<u8>, doublings: i32, out: &mut [u8]) {
    let (w, h, stride) = (from0.w, from0.h, from0.stride);
    let room = (d.motion.u.w << doublings.max(0)).max(w) + 64;
    let mut lines: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; room]);
    let mut spare = vec![0.0; room];
    let mut last = [0u8; N];
    let gain = 2f32.powi(doublings);
    let half = S::set(0.5);
    let (right, bottom) = (S::set((w as f32 - 1.0) * 64.0), S::set((h as f32 - 1.0) * 64.0));
    let (before, after) = (S::set(-d.t), S::set(1.0 - d.t));
    for y in 0..h {
        stretch::<S>(&d.motion.u, y, doublings, gain, &mut lines[0], &mut spare);
        stretch::<S>(&d.motion.v, y, doublings, gain, &mut lines[1], &mut spare);
        stretch::<S>(&d.share, y, doublings, 1.0, &mut lines[2], &mut spare);
        let py = S::set(y as f32);
        let row = &mut out[y * w..][..w];
        for x in (0..w).step_by(N) {
            let px = S::add(S::set(x as f32), S::ramp());
            let (u, v) = (S::load(lines[0].as_ptr().add(x)), S::load(lines[1].as_ptr().add(x)));
            let (ax, ay) = (fine::<S>(px, before, u, right), fine::<S>(py, before, v, bottom));
            let (bx, by) = (fine::<S>(px, after, u, right), fine::<S>(py, after, v, bottom));
            let a = S::cubic(from0.ptr(0), stride, ax, ay, d.taps.as_ptr());
            let b = S::cubic(from1.ptr(0), stride, bx, by, d.taps.as_ptr());
            let share = S::int(S::add(S::load(lines[2].as_ptr().add(x)), half));
            if x + N <= w {
                S::blend(a, b, share, row.as_mut_ptr().add(x));
            } else {
                S::blend(a, b, share, last.as_mut_ptr());
                row[x..].copy_from_slice(&last[..w - x]);
            }
        }
    }
}
