// `render_3d`'s ambient occlusion: how much of the light from all around reaches each pixel's
// surface past what stands within a radius of it, from the depth and normals the camera sees
// (GTAO, Jimenez et al. 2016), then filtered. Each texel holds that, and its distance along the
// view, or 0 where nothing is drawn.

struct Params {
    clip_to_world: mat4x4<f32>,
    // The camera's axes in world space, which normals are drawn in.
    right: vec3<f32>,
    // In world units.
    radius: f32,
    up: vec3<f32>,
    // How much of the occlusion shows.
    strength: f32,
    back: vec3<f32>,
    orthographic: u32,
    position: vec3<f32>,
    // Pixels across a world unit, a unit away with a perspective projection.
    scale: f32,
}

@group(0) @binding(0) var normals: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var output_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var depths: texture_depth_2d;
// What the first pass wrote.
@group(0) @binding(4) var unfiltered: texture_2d<f32>;

const OCCLUSION_PI: f32 = 3.141592653589793;
const SLICES: u32 = 4u;
const STEPS: u32 = 6u;

fn world_at(pixel: vec2<i32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(depths));
    let at = (vec2<f32>(pixel) + 0.5) / size * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    let world = params.clip_to_world * vec4<f32>(at, textureLoad(depths, pixel, 0), 1.0);
    return world.xyz / world.w;
}

// The normal drawn at `pixel` in world space, and whether anything is.
fn normal_at(pixel: vec2<i32>) -> vec4<f32> {
    let texel = textureLoad(normals, pixel, 0);
    let n = texel.xyz * 2.0 - 1.0;
    let world = params.right * n.x + params.up * n.y + params.back * n.z;
    return vec4<f32>(normalize(world + params.back * 1e-6), texel.a);
}

fn distance_of(world: vec3<f32>) -> f32 {
    return dot(params.position - world, params.back);
}

@compute @workgroup_size(8, 8, 1)
fn cs_occlusion(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(output_tex));
    let pixel = vec2<i32>(id.xy);
    if (any(pixel >= size)) {
        return;
    }
    let drawn = normal_at(pixel);
    if (drawn.w <= 0.0) {
        textureStore(output_tex, pixel, vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let n = drawn.xyz;
    let world = world_at(pixel);
    let away = distance_of(world);
    let v = select(normalize(params.position - world), params.back, params.orthographic != 0u);
    let reach = params.radius * params.scale / select(max(away, 1e-6), 1.0, params.orthographic != 0u);
    // Neighbours in each 4 by 4 pixels look along different lines, which the filter averages. The
    // pattern stays on the pixels from frame to frame.
    let cell = vec2<u32>(id.xy & vec2<u32>(3u));
    let turn = f32((((cell.x + cell.y) & 3u) << 2u) + cell.x) / 16.0;
    let shift = (f32((cell.y - cell.x) & 3u) + 0.5) / 4.0;
    var open = 0.0;
    for (var slice = 0u; slice < SLICES; slice += 1u) {
        let angle = (f32(slice) + turn) * OCCLUSION_PI / f32(SLICES);
        let along = vec2<f32>(cos(angle), sin(angle));
        let direction = params.right * along.x + params.up * along.y;
        let across = direction - v * dot(direction, v);
        let axis = normalize(cross(across, v));
        // The normal within the slice, and its angle from the view.
        let flat = n - axis * dot(n, axis);
        let flat_length = length(flat);
        if (flat_length < 1e-4) {
            continue;
        }
        let tilt = sign(dot(across, flat)) * acos(clamp(dot(flat, v) / flat_length, -1.0, 1.0));
        // The cosine of the horizon either way, from the surface's own.
        let lowest = vec2<f32>(cos(tilt + OCCLUSION_PI * 0.5), cos(tilt - OCCLUSION_PI * 0.5));
        var horizon = lowest;
        for (var step = 0u; step < STEPS; step += 1u) {
            let part = (f32(step) + shift) / f32(STEPS);
            // Closer together near the pixel, and never on it.
            let offset = along * vec2<f32>(1.0, -1.0) * (part * part * reach + 1.0);
            for (var side = 0u; side < 2u; side += 1u) {
                let at = vec2<i32>(round(vec2<f32>(pixel) + offset * select(1.0, -1.0, side == 1u)));
                if (any(at < vec2<i32>(0)) || any(at >= size) || textureLoad(depths, at, 0) >= 1.0) {
                    continue;
                }
                let to = world_at(at) - world;
                let far = length(to);
                // What nears the radius counts for less, so that nothing pops in.
                let near = clamp(2.0 - 2.0 * far / params.radius, 0.0, 1.0);
                let seen = mix(lowest[side], dot(to, v) / max(far, 1e-6), near);
                horizon[side] = max(horizon[side], seen);
            }
        }
        let h0 = -acos(clamp(horizon.y, -1.0, 1.0));
        let h1 = acos(clamp(horizon.x, -1.0, 1.0));
        let level = cos(tilt);
        let arc0 = level + 2.0 * h0 * sin(tilt) - cos(2.0 * h0 - tilt);
        let arc1 = level + 2.0 * h1 * sin(tilt) - cos(2.0 * h1 - tilt);
        open += flat_length * (arc0 + arc1) * 0.25;
    }
    let visible = clamp(open / f32(SLICES), 0.0, 1.0);
    textureStore(output_tex, pixel, vec4<f32>(mix(1.0, visible, params.strength), away, 0.0, 0.0));
}

// Averages the 4 by 4 pattern over the surface each pixel is on.
@compute @workgroup_size(8, 8, 1)
fn cs_filter(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(output_tex));
    let pixel = vec2<i32>(id.xy);
    if (any(pixel >= size)) {
        return;
    }
    let own = textureLoad(unfiltered, pixel, 0);
    let drawn = normal_at(pixel);
    if (drawn.w <= 0.0) {
        textureStore(output_tex, pixel, own);
        return;
    }
    let world = world_at(pixel);
    var sum = 0.0;
    var weights = 0.0;
    for (var y = -2; y <= 2; y += 1) {
        for (var x = -2; x <= 2; x += 1) {
            let at = pixel + vec2<i32>(x, y);
            if (any(at < vec2<i32>(0)) || any(at >= size)) {
                continue;
            }
            let there = normal_at(at);
            if (there.w <= 0.0) {
                continue;
            }
            let off = abs(dot(world_at(at) - world, drawn.xyz)) / (0.1 * params.radius);
            let edge = select(1.0, 0.5, abs(x) == 2) * select(1.0, 0.5, abs(y) == 2);
            let alike = max(dot(there.xyz, drawn.xyz), 0.0);
            let weight = edge * max(1.0 - off, 0.0) * alike * alike;
            sum += textureLoad(unfiltered, at, 0).r * weight;
            weights += weight;
        }
    }
    textureStore(output_tex, pixel, vec4<f32>(sum / max(weights, 1e-6), own.g, 0.0, 0.0));
}
