// The same steps as image.rs, flow.rs and between.rs, which explain the math. Here every pixel is worked out by itself,
// and the graphics card does thousands at the same time.
//
// Pictures are textures with four numbers per pixel: a level of a frame is (brightness, change to the right, change
// down), a motion is (right, down, cost).

struct Step {
    size: vec2i,      // of the picture this step makes
    from_size: vec2i, // of the picture it reads, when that is another size
    mode: i32,
    number: i32,
    gain: f32,
    unused: f32,
    weights: array<vec4f, 2>,
}

@group(0) @binding(0) var<uniform> s: Step;
@group(0) @binding(1) var a: texture_2d<f32>;
@group(0) @binding(2) var b: texture_2d<f32>;
@group(0) @binding(3) var c: texture_2d<f32>;
@group(0) @binding(4) var out0: texture_storage_2d<rgba32float, write>;
@group(0) @binding(5) var out1: texture_storage_2d<rgba32float, write>;
@group(0) @binding(6) var out_small: texture_storage_2d<rgba16float, write>; // half the memory, for the frames themselves
@group(0) @binding(7) var smooth_: sampler;

// One level, or one plane, of the two frames
@group(1) @binding(0) var first: texture_2d<f32>;
@group(2) @binding(0) var second: texture_2d<f32>;

@group(3) @binding(0) var<storage, read_write> winners: array<atomic<u32>>;
@group(3) @binding(1) var<storage, read_write> counts: array<atomic<u32>>;
@group(3) @binding(2) var<storage, read_write> camera: vec4f;
@group(3) @binding(3) var<storage, read_write> image: array<u32>;
@group(3) @binding(4) var<uniform> time: vec4f; // x: t, from 0 to 1

const RADIUS = 4;
const AREA = 81.0;

fn edge(p: vec2i, size: vec2i) -> vec2i {
    return clamp(p, vec2i(0), size - 1);
}

// Between pixels: the four neighbours, weighted by how close they are
fn between(t: texture_2d<f32>, p: vec2f, size: vec2i) -> vec4f {
    let q = clamp(p, vec2f(0.0), vec2f(size - 1));
    let i = vec2i(q);
    let f = q - vec2f(i);
    let j = min(i + 1, size - 1);
    let top = mix(textureLoad(t, i, 0), textureLoad(t, vec2i(j.x, i.y), 0), f.x);
    let bottom = mix(textureLoad(t, vec2i(i.x, j.y), 0), textureLoad(t, j, 0), f.x);
    return mix(top, bottom, f.y);
}

// The same for a frame, where the card itself can do it
fn frame_between(t: texture_2d<f32>, p: vec2f, size: vec2i) -> vec4f {
    return textureSampleLevel(t, smooth_, (p + 0.5) / vec2f(size), 0.0);
}

fn inside(p: vec2f, size: vec2i) -> bool {
    return all(p >= vec2f(0.0)) && all(p <= vec2f(size - 1));
}

fn outside_step(id: vec3u) -> bool {
    return any(vec2i(id.xy) >= s.size);
}

// ---- a frame -------------------------------------------------------------------------------

fn gray_at(p: vec2i) -> f32 {
    var colours = vec3f(textureLoad(a, p, 0).x, 0.0, 0.0);
    if (s.mode == 1) { // blue, green, red. Otherwise the first plane is the brightness already
        colours = vec3f(colours.x, textureLoad(b, p, 0).x, textureLoad(c, p, 0).x);
    }
    return dot(colours * 255.0, s.weights[0].xyz) + s.weights[0].w;
}

@compute @workgroup_size(8, 8)
fn gray(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    textureStore(out0, p, vec4f(gray_at(p), 0.0, 0.0, 0.0));
}

// Blur and keep every second pixel, straight from the frame
@compute @workgroup_size(8, 8)
fn gray_half(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    var weights = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
    var sum = 0.0;
    for (var y = 0; y < 5; y++) {
        for (var x = 0; x < 5; x++) {
            sum += weights[x] * weights[y] * gray_at(edge(p * 2 + vec2i(x, y) - 2, s.from_size));
        }
    }
    textureStore(out0, p, vec4f(sum / 256.0, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn half(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    var weights = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
    var sum = 0.0;
    for (var y = 0; y < 5; y++) {
        for (var x = 0; x < 5; x++) {
            sum += weights[x] * weights[y] * textureLoad(a, edge(p * 2 + vec2i(x, y) - 2, s.from_size), 0).x;
        }
    }
    textureStore(out0, p, vec4f(sum / 256.0, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn gradients(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    let right = textureLoad(a, edge(p + vec2i(1, 0), s.size), 0).x - textureLoad(a, edge(p - vec2i(1, 0), s.size), 0).x;
    let down = textureLoad(a, edge(p + vec2i(0, 1), s.size), 0).x - textureLoad(a, edge(p - vec2i(0, 1), s.size), 0).x;
    // Numbers near 0 are more exact, so 128 is the middle
    textureStore(out_small, p, vec4f(textureLoad(a, p, 0).x - 128.0, 0.5 * right, 0.5 * down, 0.0));
}

// ---- motion --------------------------------------------------------------------------------

// Tries every shift. number: how far, gain: how much a longer one costs extra
@compute @workgroup_size(8, 8)
fn block_match(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    var best = vec4f(0.0);
    var lowest = 1e30;
    for (var dy = -s.number; dy <= s.number; dy++) {
        for (var dx = -s.number; dx <= s.number; dx++) {
            var sum = 0.0;
            for (var y = -RADIUS; y <= RADIUS; y++) {
                for (var x = -RADIUS; x <= RADIUS; x++) {
                    let q = edge(p + vec2i(x, y), s.size);
                    sum += abs(textureLoad(second, edge(q + vec2i(dx, dy), s.size), 0).x - textureLoad(first, q, 0).x);
                }
            }
            let cost = sum / AREA + s.gain * length(vec2f(vec2i(dx, dy)));
            if (cost < lowest) {
                lowest = cost;
                best = vec4f(f32(dx), f32(dy), sum / AREA, 0.0);
            }
        }
    }
    textureStore(out0, p, best);
}

@compute @workgroup_size(8, 8)
fn double(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    let i = p / 2;
    let j = min((p + 1) / 2, s.from_size - 1);
    let sum = textureLoad(a, i, 0) + textureLoad(a, vec2i(j.x, i.y), 0) + textureLoad(a, vec2i(i.x, j.y), 0) + textureLoad(a, j, 0);
    textureStore(out0, p, vec4f(0.5 * sum.xy, 0.0, 0.0));
}

const INHERITED = 0; // the motion in `a`, or no motion at all
const REFINED = 1;   // the motion in `a`
const NEIGHBOURS = 2; // the motion in `a` of the pixels `number` to the right, left, below and above

fn neighbour(k: i32) -> vec2i {
    var ways = array<vec2i, 4>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1));
    return ways[k] * s.number;
}

// Both big steps add something up over a 9x9 window around every pixel. A group of SIDE x SIDE pixels does that together:
// first the values of the group and 4 pixels around it, then sums of nine across, then each pixel nine of those down.
const SIDE = 12;
const WIDE = SIDE + 2 * RADIUS;
var<workgroup> values: array<vec4f, WIDE * WIDE>;
var<workgroup> more: array<f32, WIDE * WIDE>;
var<workgroup> across: array<vec4f, SIDE * WIDE>;
var<workgroup> across_more: array<f32, SIDE * WIDE>;

fn sum_across(index: u32) {
    for (var i = i32(index); i < SIDE * WIDE; i += SIDE * SIDE) {
        let start = (i / SIDE) * WIDE + i % SIDE;
        var sum = vec4f(0.0);
        for (var x = 0; x <= 2 * RADIUS; x++) { sum += values[start + x]; }
        across[i] = sum;
    }
}

fn sum_across_more(index: u32) {
    for (var i = i32(index); i < SIDE * WIDE; i += SIDE * SIDE) {
        let start = (i / SIDE) * WIDE + i % SIDE;
        var sum = 0.0;
        for (var x = 0; x <= 2 * RADIUS; x++) { sum += more[start + x]; }
        across_more[i] = sum;
    }
}

// The pixel in the picture that belongs to place i of `values`
fn place(group: vec3u, i: i32) -> vec2i {
    return edge(vec2i(group.xy) * SIDE + vec2i(i % WIDE, i / WIDE) - RADIUS, s.size);
}

// How wrong each candidate is at this pixel
fn differences(p: vec2i) -> vec4f {
    let here = textureLoad(first, p, 0).x;
    var wrong = vec4f(0.0);
    if (s.mode == NEIGHBOURS) {
        for (var k = 0; k < 4; k++) {
            let motion = textureLoad(a, edge(p + neighbour(k), s.size), 0).xy;
            wrong[k] = abs(frame_between(second, vec2f(p) + motion, s.size).x - here);
        }
    } else {
        wrong.x = abs(frame_between(second, vec2f(p) + textureLoad(a, p, 0).xy, s.size).x - here);
        wrong.y = abs(textureLoad(second, p, 0).x - here);
    }
    return wrong;
}

// Keeps the candidate whose 9x9 patches fit best. a: the candidates, b: the best so far
@compute @workgroup_size(SIDE, SIDE)
fn choose(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u,
          @builtin(local_invocation_id) local: vec3u, @builtin(local_invocation_index) index: u32) {
    for (var i = i32(index); i < WIDE * WIDE; i += SIDE * SIDE) { values[i] = differences(place(group, i)); }
    workgroupBarrier();
    sum_across(index);
    workgroupBarrier();
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    var cost = vec4f(0.0);
    for (var y = 0; y <= 2 * RADIUS; y++) { cost += across[(i32(local.y) + y) * SIDE + i32(local.x)]; }
    cost /= AREA;
    var best: vec3f;
    if (s.mode == INHERITED) {
        best = vec3f(textureLoad(a, p, 0).xy, cost.x);
        if (cost.y < best.z) { best = vec3f(0.0, 0.0, cost.y); }
    } else {
        best = textureLoad(b, p, 0).xyz;
        if (s.mode == REFINED) {
            if (cost.x < best.z) { best = vec3f(textureLoad(a, p, 0).xy, cost.x); }
        } else {
            for (var k = 0; k < 4; k++) {
                if (cost[k] < best.z) { best = vec3f(textureLoad(a, edge(p + neighbour(k), s.size), 0).xy, cost[k]); }
            }
        }
    }
    textureStore(out0, p, vec4f(best, 0.0));
}

// One Lucas-Kanade round. a: the motion, gain: 1 / sigma^2 of the robust weight, weights[0]: lambda, longest step
@compute @workgroup_size(SIDE, SIDE)
fn lucas_kanade(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u,
                @builtin(local_invocation_id) local: vec3u, @builtin(local_invocation_index) index: u32) {
    for (var i = i32(index); i < WIDE * WIDE; i += SIDE * SIDE) {
        let p = place(group, i);
        let moved = vec2f(p) + textureLoad(a, p, 0).xy;
        values[i] = vec4f(0.0);
        more[i] = 0.0;
        if (inside(moved, s.size)) {
            let here = textureLoad(first, p, 0).xyz;
            let there = frame_between(second, moved, s.size).xyz;
            let it = there.x - here.x;
            let g = 0.5 * (here.yz + there.yz);
            let weighted = g / sqrt(1.0 + it * it * s.gain);
            values[i] = vec4f(weighted.x * g.x, weighted.y * g.y, weighted.x * g.y, weighted.x * it);
            more[i] = weighted.y * it;
        }
    }
    workgroupBarrier();
    sum_across(index);
    sum_across_more(index);
    workgroupBarrier();
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    var m = vec4f(0.0);
    var yt = 0.0;
    for (var y = 0; y <= 2 * RADIUS; y++) {
        let i = (i32(local.y) + y) * SIDE + i32(local.x);
        m += across[i];
        yt += across_more[i];
    }
    m /= AREA;
    yt /= AREA;
    let xx = m.x + s.weights[0].x;
    let yy = m.y + s.weights[0].x;
    let step = vec2f(m.z * yt - yy * m.w, m.z * m.w - xx * yt) / (xx * yy - m.z * m.z);
    let limit = min(1.0, s.weights[0].y / max(length(step), 1e-6));
    textureStore(out0, p, vec4f(textureLoad(a, p, 0).xy + step * limit, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn median(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    var v: array<vec2f, 9>;
    for (var k = 0; k < 9; k++) {
        v[k] = textureLoad(a, edge(p + vec2i(k % 3, k / 3) - 1, s.size), 0).xy;
    }
    var pairs = array<vec2i, 19>(vec2i(1, 2), vec2i(4, 5), vec2i(7, 8), vec2i(0, 1), vec2i(3, 4), vec2i(6, 7), vec2i(1, 2), vec2i(4, 5),
        vec2i(7, 8), vec2i(0, 3), vec2i(5, 8), vec2i(4, 7), vec2i(3, 6), vec2i(1, 4), vec2i(2, 5), vec2i(4, 7), vec2i(4, 2), vec2i(6, 4), vec2i(4, 2));
    for (var k = 0; k < 19; k++) {
        let i = pairs[k].x;
        let j = pairs[k].y;
        let low = min(v[i], v[j]);
        v[j] = max(v[i], v[j]);
        v[i] = low;
    }
    textureStore(out0, p, vec4f(v[4], 0.0, 0.0));
}

// mode 0: along the row, 1: down the column. number: how many pixels to each side
@compute @workgroup_size(8, 8)
fn blur(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    var way = vec2i(1, 0);
    if (s.mode == 1) { way = vec2i(0, 1); }
    var sum = textureLoad(a, p, 0) * s.weights[0].x;
    for (var k = 1; k <= s.number; k++) {
        let pair = textureLoad(a, edge(p + way * k, s.size), 0) + textureLoad(a, edge(p - way * k, s.size), 0);
        sum += pair * s.weights[k / 4][k % 4];
    }
    textureStore(out0, p, sum);
}

// ---- the time between ----------------------------------------------------------------------

fn hidden_in(there: vec4f, motion: vec2f, target_: vec2f) -> f32 {
    if (!inside(target_, s.size)) { return 1.0; }
    let back = there.xy;
    let error = dot(motion + back, motion + back);
    return select(0.0, 1.0, error > 0.01 * (dot(motion, motion) + dot(back, back)) + 0.5);
}

// a, b: the two motions. Makes (hidden in the second frame, hidden in the first)
@compute @workgroup_size(8, 8)
fn hidden(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    let u = textureLoad(a, p, 0).xy;
    let v = textureLoad(b, p, 0).xy;
    let x = hidden_in(between(b, vec2f(p) + u, s.size), u, vec2f(p) + u);
    let y = hidden_in(between(a, vec2f(p) + v, s.size), v, vec2f(p) + v);
    textureStore(out0, p, vec4f(x, y, 0.0, 0.0));
}

const BINS = 1024;

// The camera's motion is the middle value: count how often each motion comes up, in 1/8 pixel
@compute @workgroup_size(8, 8)
fn count_motion(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let bins = clamp(vec2i(round(textureLoad(a, vec2i(id.xy) * 3, 0).xy * 8.0)) + BINS / 2, vec2i(0), vec2i(BINS - 1));
    atomicAdd(&counts[bins.x], 1u);
    atomicAdd(&counts[BINS + bins.y], 1u);
}

@compute @workgroup_size(1)
fn find_camera() {
    let half_way = u32(s.size.x * s.size.y) / 2u;
    var found = vec2f(0.0);
    for (var k = 0; k < 2; k++) {
        var seen = 0u;
        for (var bin = 0; bin < BINS; bin++) {
            seen += atomicLoad(&counts[k * BINS + bin]);
            if (seen > half_way) {
                found[k] = f32(bin - BINS / 2) / 8.0;
                break;
            }
        }
    }
    camera = vec4f(found, 0.0, 0.0);
}

// a, b: the two motions, c: what is hidden. Which pixels are good sources? The lowest number wins
@compute @workgroup_size(8, 8)
fn source_keys(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    var error = vec2f(0.0);
    for (var k = 0; k < 9; k++) {
        let q = edge(p + vec2i(k % 3, k / 3) - 1, s.size);
        error.x += abs(frame_between(second, vec2f(q) + textureLoad(a, q, 0).xy, s.size).x - textureLoad(first, q, 0).x);
        error.y += abs(frame_between(first, vec2f(q) + textureLoad(b, q, 0).xy, s.size).x - textureLoad(second, q, 0).x);
    }
    let away = vec2f(length(textureLoad(a, p, 0).xy - camera.xy), length(textureLoad(b, p, 0).xy + camera.xy));
    textureStore(out0, p, vec4f(error / 9.0 + 50.0 * textureLoad(c, p, 0).xy - 0.25 * away, 0.0, 0.0));
}

// The key and the source's own number in one integer, so the best source wins no matter which one comes first
fn land(target_: vec2f, key: f32, source: i32) {
    let q = vec2i(floor(target_ + 0.5));
    if (any(q < vec2i(0)) || any(q >= s.size)) { return; }
    let bits = u32(s.number);
    let most = f32((1u << (32u - bits)) - 1u);
    let rank = u32(clamp((448.0 - key) / 512.0, 0.0, 1.0) * most);
    atomicMax(&winners[q.y * s.size.x + q.x], (rank << bits) | u32(source + 1));
}

// a, b: the two motions, c: the keys
@compute @workgroup_size(8, 8)
fn splat(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    let key = textureLoad(c, p, 0).xy;
    let source = p.y * s.size.x + p.x;
    land(vec2f(p) + time.x * textureLoad(a, p, 0).xy, key.x, source);
    land(vec2f(p) + (1.0 - time.x) * textureLoad(b, p, 0).xy, key.y, source + s.size.x * s.size.y);
}

@compute @workgroup_size(8, 8)
fn landed(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    let winner = atomicLoad(&winners[p.y * s.size.x + p.x]) & ((1u << u32(s.number)) - 1u);
    var motion = vec4f(0.0);
    if (winner > 0u) {
        let all = s.size.x * s.size.y;
        let source = i32(winner) - 1;
        let origin = vec2i((source % all) % s.size.x, (source % all) / s.size.x);
        if (source < all) {
            motion = vec4f(textureLoad(a, origin, 0).xy, 1.0, 0.0);
        } else {
            motion = vec4f(-textureLoad(b, origin, 0).xy, 1.0, 0.0);
        }
    }
    textureStore(out0, p, motion);
}

// Holes: average what is known into smaller and smaller pictures...
@compute @workgroup_size(8, 8)
fn shrink(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    var sum = vec3f(0.0);
    for (var k = 0; k < 4; k++) {
        let q = p * 2 + vec2i(k % 2, k / 2);
        if (all(q < s.from_size)) {
            let value = textureLoad(a, q, 0).xyz;
            sum += vec3f(value.xy, 1.0) * value.z;
        }
    }
    var known = vec4f(0.0);
    if (sum.z > 0.0) { known = vec4f(sum.xy / sum.z, 1.0, 0.0); }
    textureStore(out0, p, known);
}

// ...then fill every hole from the smaller picture. mode 1: there is none
@compute @workgroup_size(8, 8)
fn fill(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    var value = textureLoad(a, p, 0);
    if (value.z == 0.0) {
        if (s.mode == 1) {
            value = vec4f(camera.xy, 1.0, 0.0);
        } else {
            value = between(b, (vec2f(p) + 0.5) * 0.5 - 0.5, s.from_size);
        }
    }
    textureStore(out0, p, value);
}

// a: the motion, b: what is hidden. Adds how much of the first frame to use
@compute @workgroup_size(8, 8)
fn shares(@builtin(global_invocation_id) id: vec3u) {
    if (outside_step(id)) { return; }
    let p = vec2i(id.xy);
    let motion = textureLoad(a, p, 0).xy;
    let in_second = between(b, vec2f(p) - time.x * motion, s.size).x;
    let in_first = between(b, vec2f(p) + (1.0 - time.x) * motion, s.size).y;
    let w0 = (1.0 - time.x) * (1.001 - in_first);
    let w1 = time.x * (1.001 - in_second);
    textureStore(out0, p, vec4f(motion, w0 / (w0 + w1), 0.0));
}

// ---- drawing -------------------------------------------------------------------------------

fn catmull_rom(f: f32) -> vec4f {
    let f2 = f * f;
    let f3 = f2 * f;
    return 0.5 * vec4f(-f3 + 2.0 * f2 - f, 3.0 * f3 - 5.0 * f2 + 2.0, -3.0 * f3 + 4.0 * f2 + f, f3 - f2);
}

fn sample_cubic(t: texture_2d<f32>, p: vec2f) -> f32 {
    let q = clamp(p, vec2f(0.0), vec2f(s.size - 1));
    let i = vec2i(q);
    let across = catmull_rom(q.x - f32(i.x));
    let down = catmull_rom(q.y - f32(i.y));
    var sum = 0.0;
    for (var y = 0; y < 4; y++) {
        let row = vec4f(
            textureLoad(t, edge(i + vec2i(-1, y - 1), s.size), 0).x, textureLoad(t, edge(i + vec2i(0, y - 1), s.size), 0).x,
            textureLoad(t, edge(i + vec2i(1, y - 1), s.size), 0).x, textureLoad(t, edge(i + vec2i(2, y - 1), s.size), 0).x);
        sum += down[y] * dot(row, across);
    }
    return sum;
}

// a: motion and share. Four pixels go into one number. gain: how many times bigger than the motion this plane is.
// mode: where it starts in the image, number: how long its rows are there
@compute @workgroup_size(8, 8)
fn draw(@builtin(global_invocation_id) id: vec3u) {
    let start = vec2i(i32(id.x) * 4, i32(id.y));
    if (any(start >= s.size)) { return; }
    var four = vec4f(0.0);
    for (var k = 0; k < 4; k++) {
        let p = vec2f(start + vec2i(k, 0));
        let motion = between(a, p / s.gain, s.from_size).xyz;
        let u = motion.xy * s.gain;
        four[k] = mix(sample_cubic(second, p + (1.0 - time.x) * u), sample_cubic(first, p - time.x * u), motion.z);
    }
    image[s.mode + start.y * s.number + i32(id.x)] = pack4x8unorm(clamp(four, vec4f(0.0), vec4f(1.0)));
}
