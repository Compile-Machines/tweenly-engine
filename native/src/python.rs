//! What Python sees: `Engine`, and single steps of the math for the tests.
//!
//! Python makes the arrays, also the ones for results, and passes them here as plain memory.

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::engine::{self, Layout};
use crate::flow::{estimate, median3, Settings};
use crate::image::{self, Flow, Image, Plane};
use crate::{between, flow};

/// The memory of a NumPy array (or any bytes-like object). Python keeps it alive while we hold the buffer.
fn read<T: Element>(buffer: &PyBuffer<T>) -> PyResult<&[T]> {
    if !buffer.is_c_contiguous() {
        return Err(PyValueError::new_err("the array must be contiguous"));
    }
    Ok(unsafe { std::slice::from_raw_parts(buffer.buf_ptr().cast(), buffer.item_count()) })
}

#[allow(clippy::mut_from_ref)]
fn write<T: Element>(buffer: &PyBuffer<T>, len: usize) -> PyResult<&mut [T]> {
    if buffer.readonly() || !buffer.is_c_contiguous() || buffer.item_count() != len {
        return Err(PyValueError::new_err("the array for the result has the wrong size, or can't be changed"));
    }
    Ok(unsafe { std::slice::from_raw_parts_mut(buffer.buf_ptr().cast(), len) })
}

fn layout(name: &str, w: usize, h: usize) -> PyResult<Layout> {
    match name {
        "bgr24" if w > 0 && h > 0 => Ok(Layout::Bgr),
        "yuv420p" if w > 0 && h > 0 && w % 2 == 0 && h % 2 == 0 => Ok(Layout::Yuv420),
        _ => Err(PyValueError::new_err(format!("can't use {name} frames of {w}x{h}"))),
    }
}

#[pyclass(unsendable)]
struct Engine {
    engine: engine::Engine,
    size: (usize, usize, Layout),
}

#[pymethods]
impl Engine {
    #[new]
    fn new(max_side: usize, preset: &str, scene_cut: f32) -> Self {
        Engine { engine: engine::Engine::new(max_side.max(1), preset, scene_cut), size: (0, 0, Layout::Bgr) }
    }

    /// The next frame of the video
    fn load(&mut self, py: Python<'_>, frame: PyBuffer<u8>, width: usize, height: usize, pixels: &str) -> PyResult<()> {
        let layout = layout(pixels, width, height)?;
        let data = read(&frame)?;
        if data.len() != layout.bytes(width, height) {
            return Err(PyValueError::new_err("the frame has the wrong size"));
        }
        self.size = (width, height, layout);
        let engine = &mut self.engine;
        py.detach(|| engine.load(data, width, height, layout));
        Ok(())
    }

    /// Works out the motion between the last two frames. False at a scene cut.
    fn compare(&mut self, py: Python<'_>) -> bool {
        let engine = &mut self.engine;
        py.detach(|| engine.compare())
    }

    /// Draws the frame at time t (0 to 1) between the last two
    fn draw(&self, py: Python<'_>, t: f32, out: PyBuffer<u8>) -> PyResult<()> {
        let (w, h, layout) = self.size;
        let out = write(&out, layout.bytes(w, h))?;
        let engine = &self.engine;
        py.detach(|| engine.draw(t, out));
        Ok(())
    }
}

// ---- single steps, for the tests -----------------------------------------------------------

/// Splits (H, W) or (H, W, C) into C pictures
fn planes(buffer: &PyBuffer<f32>) -> PyResult<Vec<Image>> {
    let (data, shape) = (read(buffer)?, buffer.shape());
    let (h, w, channels) = (shape[0], shape[1], shape.get(2).copied().unwrap_or(1));
    Ok((0..channels)
        .map(|c| Image::from_rows(w, h, |y, row| row.iter_mut().enumerate().for_each(|(x, v)| *v = data[(y * w + x) * channels + c])))
        .collect())
}

fn motion(buffer: &PyBuffer<f32>) -> PyResult<Flow> {
    let mut both = planes(buffer)?.into_iter();
    match (both.next(), both.next()) {
        (Some(u), Some(v)) => Ok(Flow { u, v }),
        _ => Err(PyValueError::new_err("a flow needs two values per pixel")),
    }
}

fn give(planes: &[&Image], out: &PyBuffer<f32>) -> PyResult<()> {
    let (w, h, channels) = (planes[0].w, planes[0].h, planes.len());
    let out = write(out, w * h * channels)?;
    for (c, plane) in planes.iter().enumerate() {
        for y in 0..h {
            for (x, value) in plane.row(y).iter().enumerate() {
                out[(y * w + x) * channels + c] = *value;
            }
        }
    }
    Ok(())
}

fn each(from: &PyBuffer<f32>, out: &PyBuffer<f32>, step: impl Fn(&Image) -> Image) -> PyResult<()> {
    let done: Vec<Image> = planes(from)?.iter().map(step).collect();
    give(&done.iter().collect::<Vec<_>>(), out)
}

#[pyfunction]
fn gray(frame: PyBuffer<u8>, width: usize, height: usize, pixels: &str, out: PyBuffer<f32>) -> PyResult<()> {
    let layout = layout(pixels, width, height)?;
    let planes: Vec<Plane<u8>> = engine::split(read(&frame)?, width, height, layout);
    give(&[&engine::gray(&planes, layout)], &out)
}

#[pyfunction]
fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    image::gaussian_kernel(sigma)
}

#[pyfunction]
fn gradients(from: PyBuffer<f32>, gx: PyBuffer<f32>, gy: PyBuffer<f32>) -> PyResult<()> {
    let level = image::level(planes(&from)?.remove(0));
    give(&[&level.gx], &gx)?;
    give(&[&level.gy], &gy)
}

#[pyfunction]
fn blur(from: PyBuffer<f32>, sigma: f32, out: PyBuffer<f32>) -> PyResult<()> {
    each(&from, &out, |plane| image::blur(plane, sigma))
}

#[pyfunction]
fn box_filter(from: PyBuffer<f32>, radius: usize, out: PyBuffer<f32>) -> PyResult<()> {
    each(&from, &out, |plane| image::box_filter(plane, radius))
}

#[pyfunction]
fn downsample(from: PyBuffer<f32>, out: PyBuffer<f32>) -> PyResult<()> {
    each(&from, &out, image::downsample)
}

#[pyfunction]
#[pyo3(name = "median3")]
fn median(from: PyBuffer<f32>, out: PyBuffer<f32>) -> PyResult<()> {
    each(&from, &out, |plane| {
        let mut result = Image::new(plane.w, plane.h);
        median3(plane, &mut result);
        result
    })
}

/// out(x) = from(x + flow(x)), between pixels, edges repeated
#[pyfunction]
fn warp(from: PyBuffer<f32>, flow: PyBuffer<f32>, out: PyBuffer<f32>) -> PyResult<()> {
    let flow = motion(&flow)?;
    each(&from, &out, |plane| {
        let mut result = Image::new(flow.u.w, flow.u.h);
        between::warp(plane, &flow, &mut result);
        result
    })
}

#[pyfunction]
fn double(from: PyBuffer<f32>, width: usize, height: usize, out: PyBuffer<f32>) -> PyResult<()> {
    let bigger = flow::double(&motion(&from)?, width, height);
    give(&[&bigger.u, &bigger.v], &out)
}

/// The motion between two brightness pictures, at 1 / 2^level of their size
#[pyfunction]
fn estimate_flow(first: PyBuffer<f32>, second: PyBuffer<f32>, preset: &str, level: usize, out: PyBuffer<f32>) -> PyResult<()> {
    let levels = |buffer: &PyBuffer<f32>| -> PyResult<Vec<image::Level>> {
        Ok(image::pyramid(planes(buffer)?.remove(0), 12).into_iter().map(image::level).collect())
    };
    let flow = estimate(&levels(&first)?, &levels(&second)?, &Settings::preset(preset), level);
    give(&[&flow.u, &flow.v], &out)
}

#[pyfunction]
fn occlusion(ab: PyBuffer<f32>, ba: PyBuffer<f32>, soften: f32, out: PyBuffer<f32>) -> PyResult<()> {
    give(&[&between::occlusion(&motion(&ab)?, &motion(&ba)?, soften)], &out)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    m.add_function(wrap_pyfunction!(gray, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(gradients, m)?)?;
    m.add_function(wrap_pyfunction!(blur, m)?)?;
    m.add_function(wrap_pyfunction!(box_filter, m)?)?;
    m.add_function(wrap_pyfunction!(downsample, m)?)?;
    m.add_function(wrap_pyfunction!(median, m)?)?;
    m.add_function(wrap_pyfunction!(warp, m)?)?;
    m.add_function(wrap_pyfunction!(double, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_flow, m)?)?;
    m.add_function(wrap_pyfunction!(occlusion, m)?)?;
    Ok(())
}
