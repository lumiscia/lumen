
struct RaySettings {
    samples: u32,
    frame: u32,
    radius: f32,
}
@group(0) @binding(36) var geometry: acceleration_structure;
@group(0) @binding(37) var<uniform> rays: RaySettings;

fn visible(world: vec3f, face: vec3f, dir: vec3f, limit: f32) -> f32 {
    var q: ray_query;
    let origin = world + face * max(0.0001, length(world) * 0.000002);
    rayQueryInitialize(&q, geometry, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 255u, 0.0, limit, origin, dir));
    while rayQueryProceed(&q) {}
    return select(0.0, 1.0, rayQueryGetCommittedIntersection(&q).kind == RAY_QUERY_INTERSECTION_NONE);
}

fn rotation_seed(pixel: vec2f) -> vec2f {
    var h = u32(pixel.x) + u32(pixel.y) * 65536u + rays.frame * 2654435769u;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h ^= h >> 16u;
    return vec2f(f32(h & 65535u), f32(h >> 16u)) / 65536.0;
}

// A rotated sunflower disc. Its projection up onto a hemisphere is cosine weighted.
fn disc(axis: vec3f, seed: vec2f, i: u32) -> vec3f {
    let up = select(vec3f(0,1,0), vec3f(1,0,0), abs(axis.y) > 0.99);
    let t = normalize(cross(axis, up));
    let angle = seed.x * 2.0 * PI + f32(i) * 2.39996323;
    let r = sqrt((f32(i) + seed.y) / f32(rays.samples));
    return r * (cos(angle) * t + sin(angle) * cross(axis, t));
}

fn trace_shadow(light: Light, world: vec3f, face: vec3f, pixel: vec2f) -> f32 {
    if light.shadow < 0 { return 1.0; }
    let parallel = light.kind == LIGHT_DIRECTIONAL;
    let delta = select(light.position - world, -light.direction, parallel);
    let axis = normalize(delta);
    let seed = rotation_seed(pixel);
    var sum = 0.0;
    for (var i = 0u; i < rays.samples; i++) {
        // For parallel light interpret the width at one world unit.
        let d = delta + 0.5 * light.shadow_softness * disc(axis, seed, i);
        sum += visible(world, face, normalize(d), select(length(d), 1e6, parallel));
    }
    return sum / f32(rays.samples);
}

fn trace_ambient(world: vec3f, n: vec3f, face: vec3f, pixel: vec2f) -> f32 {
    if rays.radius <= 0.0 { return 1.0; }
    let seed = rotation_seed(pixel.yx + vec2f(17, 31));
    var sum = 0.0;
    for (var i = 0u; i < rays.samples; i++) {
        let d = disc(n, seed, i);
        sum += visible(world, face, d + n * sqrt(max(0.0, 1.0 - dot(d, d))), rays.radius);
    }
    return sum / f32(rays.samples);
}
