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

/// The sizes that belong to a frame of w x h
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Shape {
    pub layout: Layout,
    pub size: (usize, usize),
    /// The size the motion is worked out at
    pub flow: (usize, usize),
    /// The frame is 2^doublings times that
    pub doublings: i32,
}

/// Levels smaller than this say nothing about motion
pub const SMALLEST: usize = 12;

impl Shape {
    pub fn new(w: usize, h: usize, layout: Layout, max_side: usize) -> Shape {
        let (mut flow, mut doublings) = ((w, h), 0);
        while flow.0.max(flow.1) > max_side && flow.0.div_ceil(2).min(flow.1.div_ceil(2)) >= SMALLEST {
            flow = (flow.0.div_ceil(2), flow.1.div_ceil(2));
            doublings += 1;
        }
        Shape { layout, size: (w, h), flow, doublings }
    }

    pub fn planes(&self) -> [(usize, usize); 3] {
        let (w, h) = self.size;
        match self.layout {
            Layout::Bgr => [(w, h); 3],
            Layout::Yuv420 => [(w, h), (w / 2, h / 2), (w / 2, h / 2)],
        }
    }
}

pub struct Frame {
    pub shape: Shape,
    pub planes: Vec<Plane<u8>>,
    /// From the size the motion is worked out at, down to a few pixels
    pub levels: Vec<Level>,
    small: Image,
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

/// The average brightness of every 16x16 pixels: enough to see that the scene changed. Straight from the frame's bytes.
pub fn thumbnail(data: &[u8], w: usize, h: usize, layout: Layout) -> Image {
    const SIDE: usize = 16;
    // How far apart the pixels are, and how much each of their bytes counts
    let (apart, weights): (usize, &[f32]) = if layout == Layout::Bgr { (3, &[0.114, 0.587, 0.299]) } else { (1, &[255.0 / 219.0]) };
    Image::from_rows(w.div_ceil(SIDE), h.div_ceil(SIDE), |y, row| {
        let rows = y * SIDE..(y * SIDE + SIDE).min(h);
        for (x, value) in row.iter_mut().enumerate() {
            let columns = x * SIDE..(x * SIDE + SIDE).min(w);
            let pixels = (rows.len() * columns.len()) as f32;
            let mut sum = 0.0;
            for (c, weight) in weights.iter().enumerate() {
                let bytes = |y: usize| data[(y * w + columns.start) * apart..(y * w + columns.end) * apart].iter().skip(c).step_by(apart);
                sum += weight * rows.clone().map(|y| bytes(y).map(|v| *v as u32).sum::<u32>()).sum::<u32>() as f32;
            }
            *value = sum / pixels;
        }
    })
}

impl Frame {
    fn new(data: &[u8], w: usize, h: usize, layout: Layout, max_side: usize) -> Frame {
        let planes = split(data, w, h, layout);
        let shape = Shape::new(w, h, layout, max_side);
        let levels = pyramid(gray(&planes, layout), SMALLEST).drain(shape.doublings as usize..).map(level).collect();
        Frame { shape, small: thumbnail(data, w, h, layout), planes, levels }
    }
}

/// The motion between two frames, and what is hidden in each
pub struct Pair {
    f01: Flow,
    f10: Flow,
    hidden0: Image,
    hidden1: Image,
    key0: Image,
    key1: Image,
    camera: (f32, f32),
}

/// Never changes after it is made, so many threads can use the same one
pub struct Engine {
    settings: Settings,
    max_side: usize,
    scene_cut: f32,
}

impl Engine {
    pub fn new(max_side: usize, preset: &str, scene_cut: f32) -> Engine {
        Engine { settings: Settings::preset(preset), max_side: max_side.max(1), scene_cut }
    }

    pub fn frame(&self, data: &[u8], w: usize, h: usize, layout: Layout) -> Frame {
        Frame::new(data, w, h, layout, self.max_side)
    }

    /// Nothing at a scene cut: no motion connects those frames
    pub fn pair(&self, a: &Frame, b: &Frame) -> Option<Pair> {
        if a.shape != b.shape || mean_difference(&a.small, &b.small) > self.scene_cut {
            return None;
        }
        let (first, second) = (&a.levels[0].image, &b.levels[0].image);
        let f01 = estimate(&a.levels, &b.levels, &self.settings, 0);
        let f10 = estimate(&b.levels, &a.levels, &self.settings, 0);
        let (hidden0, hidden1) = (occlusion(&f01, &f10, 1.0), occlusion(&f10, &f01, 1.0));
        let camera = global_motion(&f01);
        let key0 = splat_key(first, second, &f01, &hidden0, camera);
        let key1 = splat_key(second, first, &f10, &hidden1, (-camera.0, -camera.1));
        Some(Pair { f01, f10, hidden0, hidden1, key0, key1, camera })
    }
}

impl Pair {
    /// Draws the frame at time t between the two it was made from (0 < t < 1)
    pub fn draw(&self, a: &Frame, b: &Frame, t: f32, out: &mut [u8]) {
        let motion = project(&self.f01, &self.f10, &self.key0, &self.key1, self.camera, t);
        let drawing = Drawing::new(motion, &self.hidden0, &self.hidden1, t);
        let doublings = a.shape.doublings;
        match a.shape.layout {
            Layout::Yuv420 => {
                let mut rest = out;
                for (k, (from0, from1)) in a.planes.iter().zip(&b.planes).enumerate() {
                    let (plane, more) = rest.split_at_mut(from0.w * from0.h);
                    drawing.draw(from0, from1, doublings - (k > 0) as i32, plane);
                    rest = more;
                }
            }
            Layout::Bgr => {
                let mut plane = vec![0; out.len() / 3];
                for (c, (from0, from1)) in a.planes.iter().zip(&b.planes).enumerate() {
                    drawing.draw(from0, from1, doublings, &mut plane);
                    for (to, from) in out.chunks_exact_mut(3).zip(&plane) {
                        to[c] = *from;
                    }
                }
            }
        }
    }
}
