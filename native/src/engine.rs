//! Two frames in, the frames between them out. The motion is worked out ONCE per pair; every new frame reuses it.

use crate::between::{global_motion, occlusion, project, splat_key, Drawing};
use crate::flow::{estimate, Settings};
use crate::image::{level, mean_difference, pyramid, Flow, Image, Level, Plane};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Layout {
    /// Blue, green, red for every pixel, 0 to 255: ordinary pictures
    Bgr,
    /// Brightness (16 to 235) for every pixel, then two colours for every 2x2 pixels: how videos are stored
    Yuv420,
}

impl Layout {
    pub fn bytes(self, w: usize, h: usize) -> usize {
        match self {
            Layout::Bgr => w * h * 3,
            Layout::Yuv420 => w * h + 2 * (w / 2) * (h / 2),
        }
    }
}

pub struct Frame {
    pub layout: Layout,
    pub planes: Vec<Plane<u8>>,
    /// From the size the motion is worked out at, down to a few pixels
    pub levels: Vec<Level>,
    /// The frame is 2^doublings times that size
    pub doublings: i32,
}

pub fn split(data: &[u8], w: usize, h: usize, layout: Layout) -> Vec<Plane<u8>> {
    match layout {
        Layout::Bgr => {
            let colour = |c: usize| {
                Plane::from_rows(w, h, |y, row| {
                    for (to, from) in row.iter_mut().zip(data[y * w * 3..].chunks_exact(3)) {
                        *to = from[c];
                    }
                })
            };
            vec![colour(0), colour(1), colour(2)]
        }
        Layout::Yuv420 => {
            let (cw, ch) = (w / 2, h / 2);
            let copy = |start: usize, w: usize, h: usize| Plane::from_rows(w, h, |y, row| row.copy_from_slice(&data[start + y * w..][..w]));
            vec![copy(0, w, h), copy(w * h, cw, ch), copy(w * h + cw * ch, cw, ch)]
        }
    }
}

/// Brightness from 0 to 255
pub fn gray(planes: &[Plane<u8>], layout: Layout) -> Image {
    Image::from_rows(planes[0].w, planes[0].h, |y, row| match layout {
        // ITU-R BT.601 weights
        Layout::Bgr => {
            let (b, g, r) = (planes[0].row(y), planes[1].row(y), planes[2].row(y));
            for (x, value) in row.iter_mut().enumerate() {
                *value = 0.114 * b[x] as f32 + 0.587 * g[x] as f32 + 0.299 * r[x] as f32;
            }
        }
        Layout::Yuv420 => {
            for (value, luma) in row.iter_mut().zip(planes[0].row(y)) {
                *value = (*luma as f32 - 16.0) * (255.0 / 219.0);
            }
        }
    })
}

impl Frame {
    fn new(data: &[u8], w: usize, h: usize, layout: Layout, max_side: usize) -> Frame {
        let planes = split(data, w, h, layout);
        let mut sizes = pyramid(gray(&planes, layout), 12);
        let doublings = sizes.iter().position(|size| size.w.max(size.h) <= max_side).unwrap_or(sizes.len() - 1);
        let levels = sizes.drain(doublings..).map(level).collect();
        Frame { layout, planes, levels, doublings: doublings as i32 }
    }
}

struct Pair {
    f01: Flow,
    f10: Flow,
    hidden0: Image,
    hidden1: Image,
    key0: Image,
    key1: Image,
    camera: (f32, f32),
}

pub struct Engine {
    settings: Settings,
    max_side: usize,
    scene_cut: f32,
    frames: [Option<Frame>; 2],
    pair: Option<Pair>,
}

impl Engine {
    pub fn new(max_side: usize, preset: &str, scene_cut: f32) -> Engine {
        Engine { settings: Settings::preset(preset), max_side, scene_cut, frames: [None, None], pair: None }
    }

    /// The next frame. The one before it is kept.
    pub fn load(&mut self, data: &[u8], w: usize, h: usize, layout: Layout) {
        let frame = Frame::new(data, w, h, layout, self.max_side);
        self.frames = [self.frames[1].take(), Some(frame)];
        self.pair = None;
    }

    /// Works out the motion between the last two frames. False at a scene cut: no motion connects those frames.
    pub fn compare(&mut self) -> bool {
        let [Some(a), Some(b)] = &self.frames else { return false };
        let (first, second) = (&a.levels[0].image, &b.levels[0].image);
        if a.layout != b.layout || (first.w, first.h) != (second.w, second.h) || mean_difference(first, second) > self.scene_cut {
            return false;
        }
        let f01 = estimate(&a.levels, &b.levels, &self.settings, 0);
        let f10 = estimate(&b.levels, &a.levels, &self.settings, 0);
        let (hidden0, hidden1) = (occlusion(&f01, &f10, 1.0), occlusion(&f10, &f01, 1.0));
        let camera = global_motion(&f01);
        let key0 = splat_key(first, second, &f01, &hidden0, camera);
        let key1 = splat_key(second, first, &f10, &hidden1, (-camera.0, -camera.1));
        self.pair = Some(Pair { f01, f10, hidden0, hidden1, key0, key1, camera });
        true
    }

    /// Draws the frame at time t between the last two (0 < t < 1). `compare` must have said yes.
    pub fn draw(&self, t: f32, out: &mut [u8]) {
        let ([Some(a), Some(b)], Some(pair)) = (&self.frames, &self.pair) else { return };
        let motion = project(&pair.f01, &pair.f10, &pair.key0, &pair.key1, pair.camera, t);
        let drawing = Drawing::new(motion, &pair.hidden0, &pair.hidden1, t);
        match a.layout {
            Layout::Yuv420 => {
                let mut rest = out;
                for (k, (from0, from1)) in a.planes.iter().zip(&b.planes).enumerate() {
                    let (plane, more) = rest.split_at_mut(from0.w * from0.h);
                    drawing.draw(from0, from1, a.doublings - (k > 0) as i32, plane);
                    rest = more;
                }
            }
            Layout::Bgr => {
                let mut plane = vec![0; out.len() / 3];
                for (c, (from0, from1)) in a.planes.iter().zip(&b.planes).enumerate() {
                    drawing.draw(from0, from1, a.doublings, &mut plane);
                    for (to, from) in out.chunks_exact_mut(3).zip(&plane) {
                        to[c] = *from;
                    }
                }
            }
        }
    }
}
