//! What Python sees: `Engine`, and single steps of the math for the tests.
//!
//! Python makes the arrays, also the ones for results, and passes them here as plain memory.

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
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

/// On the processor, or on the graphics card
enum On<C, G> {
    Cpu(C),
    #[cfg(feature = "gpu")]
    Gpu(G),
    #[cfg(not(feature = "gpu"))]
    #[allow(dead_code)]
    Never(std::marker::PhantomData<G>),
}

#[cfg(feature = "gpu")]
use crate::gpu;
#[cfg(not(feature = "gpu"))]
mod gpu {
    pub struct Frame;
    pub struct Pair;
    pub struct Gpu;
}

#[pyclass(frozen)]
struct Engine {
    on: On<engine::Engine, std::sync::Arc<gpu::Gpu>>,
    /// The name of the graphics card, or None on the processor
    #[pyo3(get)]
    card: Option<String>,
}

#[pyclass(frozen)]
struct Frame(On<engine::Frame, gpu::Frame>);

/// Two frames and the motion between them
#[pyclass(frozen)]
struct Pair {
    a: Py<Frame>,
    b: Py<Frame>,
    pair: On<engine::Pair, gpu::Pair>,
}

#[cfg(feature = "gpu")]
fn open_card(max_side: usize, preset: &str, scene_cut: f32, only_fast: bool) -> Result<gpu::Gpu, String> {
    // A broken driver should not take the whole program down
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let opened = std::panic::catch_unwind(|| gpu::Gpu::new(max_side, preset, scene_cut, only_fast));
    std::panic::set_hook(hook);
    opened.unwrap_or_else(|_| Err("the graphics card did not start".into()))
}

#[pymethods]
impl Engine {
    /// device: "cpu", "gpu", or "auto" (a graphics card when there is a fast one)
    #[new]
    fn new(py: Python<'_>, max_side: usize, preset: &str, scene_cut: f32, device: &str) -> PyResult<Self> {
        match device {
            "cpu" => {}
            #[cfg(feature = "gpu")]
            "gpu" | "auto" => match py.detach(|| open_card(max_side, preset, scene_cut, device == "auto")) {
                Ok(opened) => return Ok(Engine { card: Some(opened.name.clone()), on: On::Gpu(opened.into()) }),
                Err(why) if device == "gpu" => return Err(PyRuntimeError::new_err(format!("Can't use the graphics card: {why}"))),
                Err(_) => {}
            },
            #[cfg(not(feature = "gpu"))]
            "auto" => {}
            #[cfg(not(feature = "gpu"))]
            "gpu" => return Err(PyRuntimeError::new_err("This version of the engine was made without the graphics card mode")),
            _ => return Err(PyValueError::new_err("device must be cpu, gpu or auto")),
        }
        let _ = py;
        Ok(Engine { on: On::Cpu(engine::Engine::new(max_side, preset, scene_cut)), card: None })
    }

    fn frame(&self, py: Python<'_>, frame: PyBuffer<u8>, width: usize, height: usize, pixels: &str) -> PyResult<Frame> {
        let layout = layout(pixels, width, height)?;
        let data = read(&frame)?;
        if data.len() != layout.bytes(width, height) {
            return Err(PyValueError::new_err("the frame has the wrong size"));
        }
        Ok(Frame(py.detach(|| match &self.on {
            On::Cpu(engine) => On::Cpu(engine.frame(data, width, height, layout)),
            #[cfg(feature = "gpu")]
            On::Gpu(gpu) => On::Gpu(gpu.frame(data, width, height, layout)),
            #[cfg(not(feature = "gpu"))]
            On::Never(_) => unreachable!(),
        })))
    }

    /// Works out the motion between two frames. None at a scene cut.
    fn pair(&self, py: Python<'_>, a: Py<Frame>, b: Py<Frame>) -> Option<Pair> {
        let (first, second) = (&a.get().0, &b.get().0);
        let pair = py.detach(|| match (&self.on, first, second) {
            (On::Cpu(engine), On::Cpu(a), On::Cpu(b)) => engine.pair(a, b).map(On::Cpu),
            #[cfg(feature = "gpu")]
            (On::Gpu(gpu), On::Gpu(a), On::Gpu(b)) => gpu.pair(a, b).map(On::Gpu),
            _ => None,
        })?;
        Some(Pair { a, b, pair })
    }
}

#[pymethods]
impl Pair {
    /// Draws the frame at time t (0 to 1) between the two
    fn draw(&self, py: Python<'_>, t: f32, out: PyBuffer<u8>) -> PyResult<()> {
        match (&self.pair, &self.a.get().0, &self.b.get().0) {
            (On::Cpu(pair), On::Cpu(a), On::Cpu(b)) => {
                let out = write(&out, a.shape.layout.bytes(a.shape.size.0, a.shape.size.1))?;
                py.detach(|| pair.draw(a, b, t, out));
                Ok(())
            }
            #[cfg(feature = "gpu")]
            (On::Gpu(pair), On::Gpu(a), On::Gpu(b)) => {
                let out = write(&out, a.shape.layout.bytes(a.shape.size.0, a.shape.size.1))?;
                py.detach(|| pair.draw(a, b, t, out)).map_err(PyRuntimeError::new_err)
            }
            _ => Err(PyRuntimeError::new_err("these frames belong to different engines")),
        }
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
    m.add_class::<Frame>()?;
    m.add_class::<Pair>()?;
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
