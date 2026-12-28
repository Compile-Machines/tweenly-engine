//! The same math on a graphics card, through WebGPU: Vulkan, DirectX 12 or Metal, so NVIDIA, AMD, Intel and Apple.
//! The steps themselves are in gpu.wgsl.
//!
//! Everything a pair of frames needs (textures, and which step reads and writes which) is prepared once, in a `Desk`,
//! and used again for the next pair.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use wgpu::*;

use crate::engine::{split, thumbnail, Layout, Shape};
use crate::flow::Settings;
use crate::image::{gaussian_kernel, mean_difference, Image};

const NUMBERS: TextureFormat = TextureFormat::Rgba32Float;
const SMALL: TextureFormat = TextureFormat::Rgba16Float;
const BINS: u64 = 1024;

/// The settings of one step, laid out like `Step` in gpu.wgsl
#[derive(Clone, Copy, Default)]
struct Params {
    size: (usize, usize),
    from: (usize, usize),
    mode: i32,
    number: i32,
    gain: f32,
    weights: [f32; 8],
}

impl Params {
    fn bytes(&self) -> Vec<u8> {
        let ints = [self.size.0 as i32, self.size.1 as i32, self.from.0 as i32, self.from.1 as i32, self.mode, self.number];
        let floats = [self.gain, 0.0].into_iter().chain(self.weights);
        ints.iter().flat_map(|v| v.to_ne_bytes()).chain(floats.flat_map(|v| v.to_ne_bytes())).collect()
    }
}

/// Which pictures of the two frames a step reads
#[derive(Clone, Copy)]
enum Look {
    Level(usize, bool), // true: the second frame plays the first
    Plane(usize),
}

struct Step {
    name: &'static str,
    group: BindGroup,
    look: Look,
    groups: (u32, u32),
}

/// The card and the compiled steps
struct Card {
    device: Device,
    queue: Queue,
    steps: HashMap<&'static str, ComputePipeline>,
    step_layout: BindGroupLayout,
    look_layout: BindGroupLayout,
    shared_layout: BindGroupLayout,
    nothing: TextureView,
    nowhere: [TextureView; 2],
    nowhere_small: TextureView,
    sampler: Sampler,
}

const FRAME_STEPS: [&str; 4] = ["gray", "gray_half", "half", "gradients"];
const PAIR_STEPS: [&str; 16] = [
    "block_match",
    "double",
    "choose",
    "lucas_kanade",
    "median",
    "blur",
    "hidden",
    "count_motion",
    "find_camera",
    "source_keys",
    "splat",
    "landed",
    "shrink",
    "fill",
    "shares",
    "draw",
];
/// These work in groups of 12 x 12 pixels, the others in 8 x 8
const GROUPS_OF_12: [&str; 2] = ["choose", "lucas_kanade"];

pub struct Gpu {
    card: Card,
    pub name: String,
    settings: Settings,
    max_side: usize,
    scene_cut: f32,
    frames: Mutex<Vec<FrameTextures>>,
    desks: Mutex<Vec<Desk>>,
}

struct FrameTextures {
    shape: Shape,
    planes: Vec<Texture>,
    plane_groups: Vec<BindGroup>,
    level_groups: Vec<BindGroup>,
    prepare: Vec<Step>,
}

pub struct Frame {
    gpu: Arc<Gpu>,
    pub shape: Shape,
    small: Image,
    textures: Option<FrameTextures>,
}

/// Everything to compare two frames and draw the ones in between
struct Desk {
    shape: Shape,
    compare: Vec<Step>,
    draw: Vec<Step>,
    shared: BindGroup,
    winners: Buffer,
    counts: Buffer,
    image: Buffer,
    result: Buffer,
    time: Buffer,
    rows: Vec<Rows>,
}

/// Where a plane is in the result: rows there are a multiple of four long
struct Rows {
    start: usize,
    stride: usize,
    w: usize,
    h: usize,
}

pub struct Pair {
    gpu: Arc<Gpu>,
    desk: Mutex<Option<Desk>>,
}

fn sizes(shape: &Shape) -> Vec<(usize, usize)> {
    let mut all = vec![shape.flow];
    while all.len() < 12 {
        let (w, h) = all[all.len() - 1];
        let next = (w.div_ceil(2), h.div_ceil(2));
        if next.0.min(next.1) < 12 {
            break;
        }
        all.push(next);
    }
    all
}

/// All graphics cards that can do this, the most suitable first
fn adapters() -> Vec<Adapter> {
    let mut wanted = InstanceDescriptor::new_without_display_handle();
    wanted.backends = Backends::VULKAN | Backends::DX12 | Backends::METAL;
    let mut all = pollster::block_on(Instance::new(wanted).enumerate_adapters(Backends::all()));
    all.retain(|a| a.get_info().device_type != DeviceType::Cpu && Limits::default().check_limits(&a.limits()));
    // TWEENLY_GPU=intel picks the card with that in its name
    if let Ok(name) = std::env::var("TWEENLY_GPU") {
        all.retain(|a| a.get_info().name.to_lowercase().contains(&name.to_lowercase()));
    }
    all.sort_by_key(|a| {
        let info = a.get_info();
        (info.device_type != DeviceType::DiscreteGpu, info.backend == Backend::Dx12)
    });
    all
}

impl Gpu {
    /// `only_fast`: refuses the small graphics chips inside most processors, because our CPU version is as fast.
    /// Apple's are fine.
    pub fn new(max_side: usize, preset: &str, scene_cut: f32, only_fast: bool) -> Result<Gpu, String> {
        let adapter = adapters().into_iter().next().ok_or("there is no graphics card this can use")?;
        let info = adapter.get_info();
        if only_fast && info.device_type != DeviceType::DiscreteGpu && info.backend != Backend::Metal {
            return Err(format!("{} is not faster than the processor", info.name));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor::default())).map_err(|e| e.to_string())?;
        Ok(Gpu {
            card: Card::new(device, queue),
            name: info.name,
            settings: Settings::preset(preset),
            max_side: max_side.max(1),
            scene_cut,
            frames: Mutex::new(Vec::new()),
            desks: Mutex::new(Vec::new()),
        })
    }

    pub fn frame(self: &Arc<Self>, data: &[u8], w: usize, h: usize, layout: Layout) -> Frame {
        let shape = Shape::new(w, h, layout, self.max_side);
        let kept = {
            let mut kept = self.frames.lock().unwrap();
            kept.retain(|f| f.shape == shape);
            kept.pop()
        };
        let textures = kept.unwrap_or_else(|| self.card.frame(&shape));
        // Videos already have one plane after the other
        let separate: Vec<u8>;
        let bytes = match layout {
            Layout::Yuv420 => data,
            Layout::Bgr => {
                separate = split(data, w, h, layout).iter().flat_map(|plane| plane.packed()).collect();
                &separate
            }
        };
        let mut start = 0;
        for (texture, (w, h)) in textures.planes.iter().zip(shape.planes()) {
            self.card.queue.write_texture(
                texture.as_image_copy(),
                &bytes[start..start + w * h],
                TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w as u32), rows_per_image: None },
                texture.size(),
            );
            start += w * h;
        }
        let mut encoder = self.card.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for step in &textures.prepare {
                pass.set_pipeline(&self.card.steps[step.name]);
                pass.set_bind_group(0, &step.group, &[]);
                pass.dispatch_workgroups(step.groups.0, step.groups.1, 1);
            }
        }
        self.card.queue.submit([encoder.finish()]);
        Frame { gpu: self.clone(), small: thumbnail(data, w, h, layout), shape, textures: Some(textures) }
    }

    pub fn pair(self: &Arc<Self>, a: &Frame, b: &Frame) -> Option<Pair> {
        if a.shape != b.shape || mean_difference(&a.small, &b.small) > self.scene_cut {
            return None;
        }
        let kept = {
            let mut kept = self.desks.lock().unwrap();
            kept.retain(|d| d.shape == a.shape);
            kept.pop()
        };
        let desk = kept.unwrap_or_else(|| self.card.desk(&a.shape, &self.settings));
        let mut encoder = self.card.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&desk.counts, 0, None);
        self.card.run(&mut encoder, &desk, &desk.compare, a, b);
        self.card.queue.submit([encoder.finish()]);
        Some(Pair { gpu: self.clone(), desk: Mutex::new(Some(desk)) })
    }
}

impl Pair {
    pub fn draw(&self, a: &Frame, b: &Frame, t: f32, out: &mut [u8]) -> Result<(), String> {
        let desk = self.desk.lock().unwrap();
        let (desk, card) = (desk.as_ref().unwrap(), &self.gpu.card);
        let time: Vec<u8> = [t, 0.0, 0.0, 0.0].iter().flat_map(|v| v.to_ne_bytes()).collect();
        card.queue.write_buffer(&desk.time, 0, &time);
        let mut encoder = card.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&desk.winners, 0, None);
        card.run(&mut encoder, desk, &desk.draw, a, b);
        encoder.copy_buffer_to_buffer(&desk.image, 0, &desk.result, 0, desk.image.size());
        let submitted = card.queue.submit([encoder.finish()]);
        let (tell, told) = std::sync::mpsc::channel();
        desk.result.map_async(MapMode::Read, .., move |done| tell.send(done).unwrap_or(()));
        card.device.poll(PollType::Wait { submission_index: submitted, timeout: None }).map_err(|e| e.to_string())?;
        told.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        {
            let data = desk.result.get_mapped_range(..).map_err(|e| e.to_string())?;
            let packed = a.shape.layout == Layout::Bgr;
            let mut at = 0;
            for (c, rows) in desk.rows.iter().enumerate() {
                for y in 0..rows.h {
                    let row = &data[rows.start + y * rows.stride..][..rows.w];
                    if packed {
                        out[y * rows.w * 3..][..rows.w * 3].chunks_exact_mut(3).zip(row).for_each(|(to, from)| to[c] = *from);
                    } else {
                        out[at..at + rows.w].copy_from_slice(row);
                        at += rows.w;
                    }
                }
            }
        }
        desk.result.unmap();
        Ok(())
    }
}

impl Drop for Pair {
    fn drop(&mut self) {
        if let (Ok(desk), Ok(mut kept)) = (self.desk.get_mut(), self.gpu.desks.lock()) {
            kept.extend(desk.take());
        }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        if let Ok(mut kept) = self.gpu.frames.lock() {
            kept.extend(self.textures.take());
        }
    }
}

impl Card {
    fn new(device: Device, queue: Queue) -> Card {
        let texture = |binding| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: false },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let storage = |binding, format| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::StorageTexture { access: StorageTextureAccess::WriteOnly, format, view_dimension: TextureViewDimension::D2 },
            count: None,
        };
        let buffer = |binding, ty| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let sampler = BindGroupLayoutEntry {
            binding: 7,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Sampler(SamplerBindingType::Filtering),
            count: None,
        };
        let layout = |entries: &[BindGroupLayoutEntry]| device.create_bind_group_layout(&BindGroupLayoutDescriptor { label: None, entries });
        let write = BufferBindingType::Storage { read_only: false };
        let step_layout = layout(&[
            buffer(0, BufferBindingType::Uniform),
            texture(1),
            texture(2),
            texture(3),
            storage(4, NUMBERS),
            storage(5, NUMBERS),
            storage(6, SMALL),
            sampler,
        ]);
        let look = BindGroupLayoutEntry {
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            ..texture(0)
        };
        let look_layout = layout(&[look]);
        let shared_layout = layout(&[buffer(0, write), buffer(1, write), buffer(2, write), buffer(3, write), buffer(4, BufferBindingType::Uniform)]);

        let module = device
            .create_shader_module(ShaderModuleDescriptor { label: Some("tweenly"), source: ShaderSource::Wgsl(include_str!("gpu.wgsl").into()) });
        let pipelines = |groups: &[Option<&BindGroupLayout>]| {
            device.create_pipeline_layout(&PipelineLayoutDescriptor { label: None, bind_group_layouts: groups, immediate_size: 0 })
        };
        let alone = pipelines(&[Some(&step_layout)]);
        let full = pipelines(&[Some(&step_layout), Some(&look_layout), Some(&look_layout), Some(&shared_layout)]);
        let make = |name: &'static str, layout| {
            let made = device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            });
            (name, made)
        };
        let steps = FRAME_STEPS.iter().map(|name| make(name, &alone)).chain(PAIR_STEPS.iter().map(|name| make(name, &full))).collect();
        let empty = || numbers(&device, (1, 1), NUMBERS);
        let sampler =
            device.create_sampler(&SamplerDescriptor { mag_filter: FilterMode::Linear, min_filter: FilterMode::Linear, ..Default::default() });
        let nowhere_small = numbers(&device, (1, 1), SMALL);
        Card { nothing: empty(), nowhere: [empty(), empty()], nowhere_small, sampler, steps, step_layout, look_layout, shared_layout, device, queue }
    }

    fn texture(&self, size: (usize, usize)) -> TextureView {
        numbers(&self.device, size, NUMBERS)
    }

    /// `to`: up to two pictures of 32-bit numbers. "gradients" makes one of 16-bit numbers instead
    fn step(&self, name: &'static str, params: Params, from: &[&TextureView], to: &[&TextureView], look: Look) -> Step {
        let settings = self.buffer(64, BufferUsages::UNIFORM);
        self.queue.write_buffer(&settings, 0, &params.bytes());
        let from: Vec<_> = (0..3).map(|k| BindingResource::TextureView(from.get(k).copied().unwrap_or(&self.nothing))).collect();
        let (to, small) = if name == "gradients" { (&[][..], to[0]) } else { (to, &self.nowhere_small) };
        let to = (0..2).map(|k| to.get(k).copied().unwrap_or(&self.nowhere[k])).chain([small]).map(BindingResource::TextureView);
        let resources = std::iter::once(settings.as_entire_binding()).chain(from).chain(to).chain([BindingResource::Sampler(&self.sampler)]);
        let entries: Vec<_> = resources.enumerate().map(|(k, resource)| BindGroupEntry { binding: k as u32, resource }).collect();
        let group = self.device.create_bind_group(&BindGroupDescriptor { label: Some(name), layout: &self.step_layout, entries: &entries });
        let side = if GROUPS_OF_12.contains(&name) { 12 } else { 8 };
        Step { name, group, look, groups: (params.size.0.div_ceil(side) as u32, params.size.1.div_ceil(side) as u32) }
    }

    fn look(&self, view: &TextureView) -> BindGroup {
        let entries = [BindGroupEntry { binding: 0, resource: BindingResource::TextureView(view) }];
        self.device.create_bind_group(&BindGroupDescriptor { label: None, layout: &self.look_layout, entries: &entries })
    }

    fn buffer(&self, size: u64, usage: BufferUsages) -> Buffer {
        self.device.create_buffer(&BufferDescriptor { label: None, size, usage: usage | BufferUsages::COPY_DST, mapped_at_creation: false })
    }

    fn run(&self, encoder: &mut CommandEncoder, desk: &Desk, steps: &[Step], a: &Frame, b: &Frame) {
        let (Some(a), Some(b)) = (&a.textures, &b.textures) else { return };
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_bind_group(3, &desk.shared, &[]);
        for step in steps {
            let (first, second) = match step.look {
                Look::Level(k, false) => (&a.level_groups[k], &b.level_groups[k]),
                Look::Level(k, true) => (&b.level_groups[k], &a.level_groups[k]),
                Look::Plane(k) => (&a.plane_groups[k], &b.plane_groups[k]),
            };
            pass.set_pipeline(&self.steps[step.name]);
            pass.set_bind_group(0, &step.group, &[]);
            pass.set_bind_group(1, first, &[]);
            pass.set_bind_group(2, second, &[]);
            pass.dispatch_workgroups(step.groups.0, step.groups.1, 1);
        }
    }

    /// The textures of a frame, and the steps that turn it into brightness at every size
    fn frame(&self, shape: &Shape) -> FrameTextures {
        let planes: Vec<Texture> = shape
            .planes()
            .iter()
            .map(|&(w, h)| {
                self.device.create_texture(&TextureDescriptor {
                    label: None,
                    size: Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::R8Unorm,
                    usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            })
            .collect();
        let views: Vec<TextureView> = planes.iter().map(|t| t.create_view(&Default::default())).collect();
        let from: Vec<&TextureView> = views.iter().collect();
        let look = Look::Level(0, false); // these steps only read their own frame

        let bgr = shape.layout == Layout::Bgr;
        let mut weights = [0.0; 8];
        weights[..4].copy_from_slice(&if bgr { [0.114, 0.587, 0.299, 0.0] } else { [255.0 / 219.0, 0.0, 0.0, -16.0 * 255.0 / 219.0] });
        let colours = Params { weights, mode: bgr as i32, ..Params::default() };
        let mut prepare = Vec::new();
        let mut size = shape.size;
        let mut gray = None;
        for _ in 0..shape.doublings {
            let next = (size.0.div_ceil(2), size.1.div_ceil(2));
            let to = self.texture(next);
            prepare.push(match &gray {
                None => self.step("gray_half", Params { size: next, from: size, ..colours }, &from, &[&to], look),
                Some(gray) => self.step("half", Params { size: next, from: size, ..Params::default() }, &[gray], &[&to], look),
            });
            (gray, size) = (Some(to), next);
        }
        let mut gray = gray.unwrap_or_else(|| {
            let to = self.texture(size);
            prepare.push(self.step("gray", Params { size, ..colours }, &from, &[&to], look));
            to
        });
        let mut level_groups = Vec::new();
        for (k, &size) in sizes(shape).iter().enumerate() {
            if k > 0 {
                let to = self.texture(size);
                prepare.push(self.step("half", Params { size, from: sizes(shape)[k - 1], ..Params::default() }, &[&gray], &[&to], look));
                gray = to;
            }
            let level = numbers(&self.device, size, SMALL);
            prepare.push(self.step("gradients", Params { size, ..Params::default() }, &[&gray], &[&level], look));
            level_groups.push(self.look(&level));
        }
        FrameTextures { shape: *shape, plane_groups: views.iter().map(|v| self.look(v)).collect(), planes, level_groups, prepare }
    }

    fn blur(&self, steps: &mut Vec<Step>, size: (usize, usize), sigma: f32, from: &TextureView, spare: &TextureView, to: &TextureView) {
        let kernel = gaussian_kernel(sigma);
        let r = kernel.len() / 2;
        let mut weights = [0.0; 8];
        weights[..=r].copy_from_slice(&kernel[r..]);
        let params = Params { size, number: r as i32, weights, ..Params::default() };
        steps.push(self.step("blur", params, &[from], &[spare], Look::Level(0, false)));
        steps.push(self.step("blur", Params { mode: 1, ..params }, &[spare], &[to], Look::Level(0, false)));
    }

    /// The motion from one frame to the other, from the smallest level up: see `estimate` in flow.rs
    fn estimate(&self, steps: &mut Vec<Step>, shape: &Shape, s: &Settings, swapped: bool) -> TextureView {
        let sizes = sizes(shape);
        let mut flow: Option<TextureView> = None;
        for level in (0..sizes.len()).rev() {
            let size = sizes[level];
            let look = Look::Level(level, swapped);
            let plain = Params { size, ..Params::default() };
            let new = || self.texture(size);
            // Compares up to four candidates over the 9x9 window, and keeps the best
            let choose = |steps: &mut Vec<Step>, mode: i32, number: i32, candidates: &TextureView, best: &TextureView, to: &TextureView| {
                steps.push(self.step("choose", Params { mode, number, ..plain }, &[candidates, best], &[to], look));
            };

            let start = new();
            match &flow {
                None => {
                    steps.push(self.step("block_match", Params { number: s.search_radius, gain: s.motion_penalty, ..plain }, &[], &[&start], look))
                }
                Some(smaller) => {
                    let inherited = new();
                    steps.push(self.step("double", Params { from: sizes[level + 1], ..plain }, &[smaller], &[&inherited], look));
                    choose(steps, 0, 0, &inherited, &self.nothing, &start);
                }
            }

            let spare = [new(), new()];
            let mut now = &start;
            let mut limits = [0.0; 8];
            limits[..2].copy_from_slice(&[s.regularization, s.max_step]);
            let round = Params { gain: 1.0 / (s.robust_sigma * s.robust_sigma), weights: limits, ..plain };
            let mut next = 0;
            for _ in 0..s.iterations {
                steps.push(self.step("lucas_kanade", round, &[now], &[&spare[next]], look));
                now = &spare[next];
                next = 1 - next;
            }
            if s.median {
                steps.push(self.step("median", plain, &[now], &[&spare[next]], look));
                now = &spare[next];
                next = 1 - next;
            }
            let refined = new();
            self.blur(steps, size, s.smooth_sigma, now, &spare[next], &refined);

            let mut best = new();
            choose(steps, 1, 0, &refined, &start, &best);
            if level > 0 {
                let mut other = new();
                for &distance in s.propagation {
                    choose(steps, 2, distance, &best, &best, &other);
                    std::mem::swap(&mut best, &mut other);
                }
            }
            flow = Some(best);
        }
        flow.unwrap()
    }

    fn desk(&self, shape: &Shape, settings: &Settings) -> Desk {
        let size = shape.flow;
        let look = Look::Level(0, false);
        let plain = Params { size, ..Params::default() };
        let new = || self.texture(size);

        let mut compare = Vec::new();
        let f01 = self.estimate(&mut compare, shape, settings, false);
        let f10 = self.estimate(&mut compare, shape, settings, true);
        let (hard, spare, hidden, keys) = (new(), new(), new(), new());
        compare.push(self.step("hidden", plain, &[&f01, &f10], &[&hard], look));
        self.blur(&mut compare, size, 1.0, &hard, &spare, &hidden);
        let some = Params { size: (size.0.div_ceil(3), size.1.div_ceil(3)), ..plain };
        compare.push(self.step("count_motion", some, &[&f01], &[], look));
        compare.push(Step { groups: (1, 1), ..self.step("find_camera", some, &[], &[], look) });
        compare.push(self.step("source_keys", plain, &[&f01, &f10, &hidden], &[&keys], look));

        // The number of a source, and one more for "nothing", have to fit next to its key
        let bits = usize::BITS - (2 * size.0 * size.1 + 1).leading_zeros();
        let numbered = Params { number: bits as i32, ..plain };
        let mut draw = vec![self.step("splat", numbered, &[&f01, &f10, &keys], &[], look)];
        let mut known = vec![(new(), size)];
        draw.push(self.step("landed", numbered, &[&f01, &f10], &[&known[0].0], look));
        while known.last().unwrap().1 != (1, 1) {
            let (from, from_size) = known.last().unwrap();
            let size = (from_size.0.div_ceil(2), from_size.1.div_ceil(2));
            let to = self.texture(size);
            draw.push(self.step("shrink", Params { size, from: *from_size, ..plain }, &[from], &[&to], look));
            known.push((to, size));
        }
        let mut full: Option<(TextureView, (usize, usize))> = None;
        for (holes, size) in known.iter().rev() {
            let to = self.texture(*size);
            draw.push(match &full {
                None => self.step("fill", Params { size: *size, mode: 1, ..plain }, &[holes], &[&to], look),
                Some((small, from)) => self.step("fill", Params { size: *size, from: *from, ..plain }, &[holes, small], &[&to], look),
            });
            full = Some((to, *size));
        }
        let (smooth, share) = (new(), new());
        self.blur(&mut draw, size, 1.5, &full.unwrap().0, &spare, &smooth);
        draw.push(self.step("shares", plain, &[&smooth, &hidden], &[&share], look));

        let mut rows = Vec::new();
        let mut bytes = 0;
        for (k, &(w, h)) in shape.planes().iter().enumerate() {
            let stride = w.next_multiple_of(4);
            let gain = 2f32.powi(shape.doublings - (w < shape.size.0) as i32);
            let params = Params { size: (w, h), from: size, mode: (bytes / 4) as i32, number: (stride / 4) as i32, gain, ..plain };
            let step = self.step("draw", params, &[&share], &[], Look::Plane(k));
            draw.push(Step { groups: (w.div_ceil(32) as u32, h.div_ceil(8) as u32), ..step });
            rows.push(Rows { start: bytes, stride, w, h });
            bytes += stride * h;
        }

        let winners = self.buffer((size.0 * size.1 * 4) as u64, BufferUsages::STORAGE);
        let counts = self.buffer(2 * BINS * 4, BufferUsages::STORAGE);
        let camera = self.buffer(16, BufferUsages::STORAGE);
        let image = self.buffer(bytes as u64, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let result = self.buffer(bytes as u64, BufferUsages::MAP_READ);
        let time = self.buffer(16, BufferUsages::UNIFORM);
        let entries: Vec<_> = [&winners, &counts, &camera, &image, &time]
            .iter()
            .enumerate()
            .map(|(k, buffer)| BindGroupEntry { binding: k as u32, resource: buffer.as_entire_binding() })
            .collect();
        let shared = self.device.create_bind_group(&BindGroupDescriptor { label: None, layout: &self.shared_layout, entries: &entries });
        Desk { shape: *shape, compare, draw, shared, winners, counts, image, result, time, rows }
    }
}

fn numbers(device: &Device, size: (usize, usize), format: TextureFormat) -> TextureView {
    let texture = device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d { width: size.0 as u32, height: size.1 as u32, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    texture.create_view(&Default::default())
}
