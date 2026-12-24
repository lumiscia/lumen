// Path traces the scene the raster shader before this draws, with its tables, lights, environment
// and surface response. Each sample is a ray through the pixel and the lens, which gathers light
// from the lights by shadow rays and from everything else by the bounces it goes on to.

struct Path {
    // The samples to trace of each pixel's.
    first_sample: u32,
    samples: u32,
    bounces: u32,
    // 1 when the environment shows behind the scene.
    background: u32,
    lens_radius: f32,
    focus: f32,
    blades: u32,
    lens_turn: f32,
    // The most light a bounce brings.
    brightest: f32,
    // 1 when a surface lets part of the light through its shadow.
    clear_casters: u32,
    // World width of a pixel's cone per unit of distance.
    spread: f32,
    // One over how many samples are traced in all, in the batch that ends them, and 1 before.
    scale: f32,
    size: vec2<u32>,
    // How far along the view the camera sees, from and to.
    near: f32,
    far: f32,
    perspective: u32,
    _pad: u32,
}

// The sum of a pixel's samples, and their mean once all are traced; `TracedPixel` in
// `resolve.wgsl`.
struct Pixel {
    light: vec3<f32>,
    alpha: f32,
    shown: vec3<f32>,
    cover: f32,
    bright_shade: u32,
    // The colour and the normal of what each sample first sees, which guide the denoiser.
    guides: array<u32, 3>,
}

// What an instance of the ray scene draws: the object it is, its buffers among `meshes`, and what
// it reads, by `MAP_` index, each a texture among `maps` with its sampling in the bits above.
struct Traced {
    tint: vec3<f32>,
    object: u32,
    vertices: u32,
    indices: u32,
    data: u32,
    double_sided: u32,
    maps: array<u32, 8>,
}

struct Words {
    data: array<u32>,
}

@group(0) @binding(40) var geometry: acceleration_structure;
@group(0) @binding(41) var<storage, read> path: Path;
@group(0) @binding(42) var<storage, read> traced: array<Traced>;
@group(0) @binding(43) var<storage, read> meshes: binding_array<Words, 4096>;
@group(0) @binding(44) var maps: binding_array<texture_2d<f32>, 1024>;
@group(0) @binding(45) var map_sampler: sampler;
@group(0) @binding(46) var show_sampler: sampler;
@group(0) @binding(47) var<storage, read_write> pixels: array<Pixel>;

const MAP_RASTER: u32 = 0u;
const MAP_BASE_COLOR: u32 = 1u;
const MAP_ROUGHNESS: u32 = 2u;
const MAP_NORMAL: u32 = 3u;
const MAP_EMISSIVE: u32 = 4u;
const MAP_METALLIC: u32 = 5u;
const MAP_SHEEN_COLOR: u32 = 6u;
const MAP_SHEEN_ROUGHNESS: u32 = 7u;
const SAMPLE_NEAREST: u32 = 1048576u;
const SAMPLE_FULL_SIZE: u32 = 2097152u;
const RAY_SURFACES: u32 = 1u;
const RAY_CATCHERS: u32 = 2u;
const RAY_SOLID: u32 = 4u;
const RAY_CLEAR: u32 = 8u;
// Vertex words: position, normal and texture coordinates.
const VERTEX_WORDS: u32 = 8u;
const FAR: f32 = 1e30;
// The most surfaces a path passes through where they are clear.
const CLEAR_LAYERS: u32 = 256u;

// Owen-scrambled Sobol points, a fresh pair of dimensions for each `random2` (Burley 2020).

var<private> sample_index: u32;
var<private> pixel_seed: u32;
var<private> dimension: u32;

fn mix_bits(a: u32) -> u32 {
    var h = a;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn scramble(x: u32, seed: u32) -> u32 {
    var v = reverseBits(x);
    v += seed;
    v ^= v * 0x6c50b47cu;
    v ^= v * 0xb82f1e52u;
    v ^= v * 0xc7afe638u;
    v ^= v * 0x8d22f6e6u;
    return reverseBits(v);
}

fn random2() -> vec2<f32> {
    let seed = mix_bits(pixel_seed + dimension * 0x9e3779b9u);
    dimension += 1u;
    let index = scramble(sample_index, seed);
    var p = index;
    p ^= p >> 16u;
    p ^= (p & 0xff00ff00u) >> 8u;
    p ^= (p & 0xf0f0f0f0u) >> 4u;
    p ^= (p & 0xccccccccu) >> 2u;
    p ^= (p & 0xaaaaaaaau) >> 1u;
    let x = scramble(reverseBits(index), mix_bits(seed ^ 0x51633e2du));
    let y = scramble(reverseBits(p), mix_bits(seed ^ 0x68bc21ebu));
    return vec2<f32>(f32(x >> 8u), f32(y >> 8u)) / 16777216.0;
}

struct Ray {
    origin: vec3<f32>,
    direction: vec3<f32>,
}

// A surface a ray met, ready to light.
struct Surface {
    t: f32,
    position: vec3<f32>,
    // Where rays leave from, lifted off a coarse mesh towards the curve its normals describe.
    lifted: vec3<f32>,
    // Both on the side the ray came from.
    face: vec3<f32>,
    normal: vec3<f32>,
    flags: u32,
    base: vec3<f32>,
    alpha: f32,
    emissive: vec3<f32>,
    metallic: f32,
    roughness: f32,
    unlit_shadows: f32,
    // The sheen's colour, then its roughness, and how much of the light along the ray it takes.
    sheen: vec4<f32>,
    sheen_view: f32,
}

fn word3(buffer: u32, at: u32) -> vec3<f32> {
    return vec3<f32>(
        bitcast<f32>(meshes[buffer].data[at]),
        bitcast<f32>(meshes[buffer].data[at + 1u]),
        bitcast<f32>(meshes[buffer].data[at + 2u]),
    );
}

fn word2(buffer: u32, at: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(meshes[buffer].data[at]), bitcast<f32>(meshes[buffer].data[at + 1u]));
}

// `at` along one axis of a map `size` texels long, wrapped as the two bits of `wrap` say.
fn wrapped(at: f32, wrap: u32, size: f32) -> f32 {
    switch (wrap & 3u) {
        case 1u: { return 1.0 - abs(2.0 * fract(0.5 * at) - 1.0); }
        case 2u: { return clamp(at, 0.5 / size, 1.0 - 0.5 / size); }
        default: { return at; }
    }
}

// The texel of the map in `entry` at `uv` for a cone covering `area` of the texture's square, a
// fraction.
fn texel_of(entry: u32, uv: vec2<f32>, area: f32) -> vec4<f32> {
    let map = entry & 0xffffu;
    let size = vec2<f32>(textureDimensions(maps[map]));
    var at = vec2<f32>(wrapped(uv.x, entry >> 16u, size.x), wrapped(uv.y, entry >> 18u, size.y));
    if (has(entry, SAMPLE_NEAREST)) {
        at = (floor(at * size) + 0.5) / size;
        return textureSampleLevel(maps[map], map_sampler, at, 0.0);
    }
    let level = select(max(0.5 * log2(max(area * size.x * size.y, 1e-8)), 0.0), 0.0, has(entry, SAMPLE_FULL_SIZE));
    return textureSampleLevel(maps[map], map_sampler, at, level);
}

// The premultiplied texel of the raster in `entry` at `uv`, as `texel_of` reads maps.
fn raster_of(entry: u32, uv: vec2<f32>, area: f32) -> vec4<f32> {
    let map = entry & 0xffffu;
    let size = vec2<f32>(textureDimensions(maps[map]));
    if (has(entry, SAMPLE_NEAREST)) {
        return textureSampleLevel(maps[map], show_sampler, (floor(uv * size) + 0.5) / size, 0.0);
    }
    let level = 0.5 * log2(max(area * size.x * size.y, 1e-8));
    return textureSampleLevel(maps[map], show_sampler, uv, max(level, 0.0));
}

fn slot_uv(o: Object, slot: u32, uv0: vec2<f32>, uv1: vec2<f32>) -> vec2<f32> {
    if (!has(o.flags, FLAG_MAP_UVS)) {
        return uv0;
    }
    let row = map_uvs[o.first_map_uv + slot];
    let uv = vec3<f32>(select(uv0, uv1, row.first.w > 0.5), 1.0);
    return vec2<f32>(dot(row.first.xyz, uv), dot(row.second.xyz, uv));
}

// Reads the surface `hit` found along `ray`, whose cone is `cone` across there.
fn surface_at(ray: Ray, hit: RayIntersection, cone: f32) -> Surface {
    let row = traced[hit.instance_index];
    let o = objects[row.object];
    let first = o.first_index + hit.primitive_index * 3u;
    let corner = vec3<u32>(
        meshes[row.indices].data[first],
        meshes[row.indices].data[first + 1u],
        meshes[row.indices].data[first + 2u],
    );
    let at = corner * VERTEX_WORDS;
    let w = vec3<f32>(1.0 - hit.barycentrics.x - hit.barycentrics.y, hit.barycentrics);
    let p0 = hit.object_to_world * vec4<f32>(word3(row.vertices, at.x), 1.0);
    let p1 = hit.object_to_world * vec4<f32>(word3(row.vertices, at.y), 1.0);
    let p2 = hit.object_to_world * vec4<f32>(word3(row.vertices, at.z), 1.0);
    // Normals turn by the transpose of world to object.
    let turn = transpose(mat3x3<f32>(hit.world_to_object[0], hit.world_to_object[1], hit.world_to_object[2]));
    let n0 = unit(turn * word3(row.vertices, at.x + 3u));
    let n1 = unit(turn * word3(row.vertices, at.y + 3u));
    let n2 = unit(turn * word3(row.vertices, at.z + 3u));
    var t0 = word2(row.vertices, at.x + 6u);
    var t1 = word2(row.vertices, at.y + 6u);
    var t2 = word2(row.vertices, at.z + 6u);
    if (has(o.flags, FLAG_PART)) {
        t0 = mix(o.part.xy, o.part.zw, t0);
        t1 = mix(o.part.xy, o.part.zw, t1);
        t2 = mix(o.part.xy, o.part.zw, t2);
    }
    let uv = t0 * w.x + t1 * w.y + t2 * w.z;
    var uv1 = uv;
    var color = vec4<f32>(1.0);
    if (o.extras != NO_EXTRAS) {
        let e = corner * 4u + o.extras;
        uv1 = word2(row.data, e.x) * w.x + word2(row.data, e.y) * w.y + word2(row.data, e.z) * w.z;
        if (has(o.flags, FLAG_VERTEX_COLORS)) {
            color = vec4<f32>(0.0);
            for (var i = 0u; i < 3u; i += 1u) {
                let c = vec4<f32>(unpack2x16unorm(meshes[row.data].data[e[i] + 2u]), unpack2x16unorm(meshes[row.data].data[e[i] + 3u]));
                color += c * w[i];
            }
        }
    }

    var s: Surface;
    s.t = hit.t;
    s.flags = o.flags;
    s.position = p0 * w.x + p1 * w.y + p2 * w.z;
    s.lifted = s.position;
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let crossed = cross(e1, e2);
    // Faces wind counter-clockwise in the object's space, which a mirroring transform turns.
    let own = select(crossed, -crossed, determinant(turn) < 0.0);
    let back = dot(own, ray.direction) > 0.0;
    s.face = unit(select(own, -own, back));
    let vertex = unit(n0 * w.x + n1 * w.y + n2 * w.z);
    s.normal = select(select(vertex, -vertex, back), s.face, has(o.flags, FLAG_FLAT_NORMALS) || all(vertex == vec3<f32>(0.0)));
    if (!has(o.flags, FLAG_FLAT_NORMALS)) {
        // Hanika's shadow terminator offset.
        let side = select(1.0, -1.0, back);
        let d0 = s.position - p0;
        let d1 = s.position - p1;
        let d2 = s.position - p2;
        s.lifted += -min(dot(d0, n0 * side), 0.0) * n0 * side * w.x
            - min(dot(d1, n1 * side), 0.0) * n1 * side * w.y
            - min(dot(d2, n2 * side), 0.0) * n2 * side * w.z;
    }

    // The cone's share of the texture's square, from the triangle's area in both.
    let u1 = t1 - t0;
    let u2 = t2 - t0;
    let doubled = length(crossed);
    let slant = max(abs(dot(s.face, ray.direction)), 0.05);
    let area = abs(u1.x * u2.y - u1.y * u2.x) / max(doubled, 1e-20) * cone * cone / slant;

    var texel = vec4<f32>(1.0);
    if (has(o.flags, FLAG_RASTER)) {
        let raw = raster_of(row.maps[MAP_RASTER], uv, area);
        texel = vec4<f32>(lumen_working_to_linear(max(raw.rgb, vec3<f32>(0.0)) / max(raw.a, 1e-6)), raw.a);
    }
    var plain = o.base_color * color * vec4<f32>(row.tint, 1.0);
    if (has(o.flags, FLAG_BASE_COLOR_MAP)) {
        plain *= texel_of(row.maps[MAP_BASE_COLOR], slot_uv(o, SLOT_BASE_COLOR, uv, uv1), area);
    }
    s.base = plain.rgb * texel.rgb;
    s.alpha = plain.a * texel.a;
    if (has(o.flags, FLAG_MASK)) {
        s.alpha = select(0.0, 1.0, s.alpha >= o.alpha_cutoff);
    } else if (!has(o.flags, FLAG_BLEND) && !has(o.flags, FLAG_SHADOW_CATCHER)) {
        s.alpha = 1.0;
    }
    if (back && row.double_sided == 0u) {
        s.alpha = 0.0;
    }
    s.emissive = o.emissive * row.tint * texel.rgb;
    if (has(o.flags, FLAG_EMISSIVE_MAP)) {
        s.emissive *= texel_of(row.maps[MAP_EMISSIVE], slot_uv(o, SLOT_EMISSIVE, uv, uv1), area).rgb;
    }
    s.metallic = o.metallic;
    s.roughness = o.roughness;
    if (has(o.flags, FLAG_METALLIC_ROUGHNESS_MAP)) {
        let mr = texel_of(row.maps[MAP_ROUGHNESS], slot_uv(o, SLOT_METALLIC_ROUGHNESS, uv, uv1), area);
        s.roughness *= mr.g;
        s.metallic *= mr.b;
    }
    if (has(o.flags, FLAG_ROUGHNESS_RASTER)) {
        let r = raster_of(row.maps[MAP_ROUGHNESS], uv, area);
        s.roughness *= lumen_straight_srgb(r.rgb, r.a).r;
    }
    if (has(o.flags, FLAG_METALLIC_RASTER)) {
        let r = raster_of(row.maps[MAP_METALLIC], uv, area);
        s.metallic *= lumen_straight_srgb(r.rgb, r.a).r;
    }
    s.metallic = clamp(s.metallic, 0.0, 1.0);
    s.roughness = clamp(s.roughness, 0.03, 1.0);
    s.unlit_shadows = o.unlit_shadows;
    if (has(o.flags, FLAG_NORMAL_MAP) || has(o.flags, FLAG_NORMAL_RASTER)) {
        var at_uv = uv;
        var encoded: vec3<f32>;
        if (has(o.flags, FLAG_NORMAL_RASTER)) {
            let r = raster_of(row.maps[MAP_NORMAL], uv, area);
            encoded = lumen_straight_srgb(r.rgb, r.a);
        } else {
            at_uv = slot_uv(o, SLOT_NORMAL, uv, uv1);
            encoded = texel_of(row.maps[MAP_NORMAL], at_uv, area).xyz;
        }
        let side = select(1.0, -1.0, back);
        let uv_b = slot_uv(o, SLOT_NORMAL, t1, t1) - slot_uv(o, SLOT_NORMAL, t0, t0);
        let uv_c = slot_uv(o, SLOT_NORMAL, t2, t2) - slot_uv(o, SLOT_NORMAL, t0, t0);
        s.normal = side * mapped_normal(side * s.normal, encoded, e1, e2, uv_b, uv_c, o.normal_scale);
    }
    // A normal tilted past the ray's horizon is brought back to it.
    let facing = dot(s.normal, -ray.direction);
    if (facing < 0.01) {
        s.normal = unit(s.normal - ray.direction * (0.01 - facing));
    }
    s.sheen = o.sheen;
    if (has(o.flags, FLAG_SHEEN_COLOR_MAP)) {
        s.sheen *= vec4<f32>(texel_of(row.maps[MAP_SHEEN_COLOR], slot_uv(o, SLOT_SHEEN_COLOR, uv, uv1), area).rgb, 1.0);
    }
    if (has(o.flags, FLAG_SHEEN_ROUGHNESS_MAP)) {
        s.sheen.a *= texel_of(row.maps[MAP_SHEEN_ROUGHNESS], slot_uv(o, SLOT_SHEEN_ROUGHNESS, uv, uv1), area).a;
    }
    s.sheen.a = clamp(s.sheen.a, MIN_SHEEN_ROUGHNESS, 1.0);
    if (has_sheen(s)) {
        s.sheen_view = sheen_albedo(max(dot(s.normal, -ray.direction), 1e-4), s.sheen.a);
    }
    return s;
}

fn has_sheen(s: Surface) -> bool {
    return any(s.sheen.rgb > vec3<f32>(0.0));
}

fn closest(ray: Ray, mask: u32, limit: f32) -> RayIntersection {
    var q: ray_query;
    rayQueryInitialize(&q, geometry, RayDesc(0u, mask, 0.0, limit, ray.origin, ray.direction));
    while (rayQueryProceed(&q)) {}
    return rayQueryGetCommittedIntersection(&q);
}

fn lift(position: vec3<f32>, face: vec3<f32>) -> vec3<f32> {
    let size = max(max(abs(position.x), abs(position.y)), max(abs(position.z), 1.0));
    return position + face * size * 1e-4;
}

// How much light passes from `origin` along `direction` before `limit`.
fn passes(origin: vec3<f32>, direction: vec3<f32>, limit: f32) -> f32 {
    var q: ray_query;
    rayQueryInitialize(&q, geometry, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, RAY_SOLID, 0.0, limit, origin, direction));
    while (rayQueryProceed(&q)) {}
    if (rayQueryGetCommittedIntersection(&q).kind != RAY_QUERY_INTERSECTION_NONE) {
        return 0.0;
    }
    if (path.clear_casters == 0u) {
        return 1.0;
    }
    var through = 1.0;
    var ray = Ray(origin, direction);
    var left = limit;
    for (var i = 0u; i < 8u; i += 1u) {
        let hit = closest(ray, RAY_CLEAR, left);
        if (hit.kind == RAY_QUERY_INTERSECTION_NONE) {
            break;
        }
        let row = traced[hit.instance_index];
        var s = surface_at(ray, hit, 0.0);
        if (s.alpha == 0.0 && row.double_sided == 0u) {
            // Shadows fall from both sides of a surface, as they do from shadow maps.
            s = surface_at(Ray(ray.origin, -ray.direction), hit, 0.0);
        }
        through *= 1.0 - s.alpha;
        if (through < 0.01) {
            return 0.0;
        }
        let step = hit.t + 1e-4 * max(hit.t, 1.0);
        ray.origin += direction * step;
        left -= step;
        if (left <= 0.0) {
            break;
        }
    }
    return through;
}

fn frame_of(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3<f32>(vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3<f32>(b, s + n.y * n.y * a, -n.y), n);
}

fn on_disc(u: vec2<f32>) -> vec2<f32> {
    let r = sqrt(u.x);
    return r * vec2<f32>(cos(2.0 * PI * u.y), sin(2.0 * PI * u.y));
}

// Reflected light per unit of incoming radiance, times the cosine, as `lit` works it out.
fn response(s: Surface, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let n_dot_l = dot(s.normal, l);
    if (n_dot_l <= 0.0 || dot(s.face, l) <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(s.normal, v), 1e-4);
    let h = normalize(l + v);
    let alpha = s.roughness * s.roughness;
    let f0 = mix(vec3<f32>(0.04), s.base, s.metallic);
    let fresnel = fresnel_schlick(f0, max(dot(v, h), 0.0));
    let specular = fresnel * distribution_ggx(max(dot(s.normal, h), 0.0), alpha) * visibility_smith(n_dot_v, n_dot_l, alpha);
    let diffuse = (vec3<f32>(1.0) - fresnel) * s.base * (1.0 - s.metallic) / PI;
    var reflected = diffuse + specular;
    if (has_sheen(s)) {
        let strength = max(max(s.sheen.r, s.sheen.g), s.sheen.b);
        let under = min(1.0 - strength * s.sheen_view, 1.0 - strength * sheen_albedo(n_dot_l, s.sheen.a));
        let fibres = charlie_distribution(max(dot(s.normal, h), 0.0), s.sheen.a * s.sheen.a)
            * sheen_visibility(n_dot_v, n_dot_l, s.sheen.a);
        reflected = reflected * under + s.sheen.rgb * fibres;
    }
    return reflected * n_dot_l;
}

// How often a bounce follows the highlight rather than the diffuse light.
fn specular_share(s: Surface, v: vec3<f32>) -> f32 {
    let f0 = mix(vec3<f32>(0.04), s.base, s.metallic);
    let shine = luminance(env_brdf(f0, s.roughness, max(dot(s.normal, v), 1e-4)));
    // The sheen spreads light about as widely as the diffuse layer does.
    let diffuse = luminance(s.base) * (1.0 - s.metallic) + luminance(s.sheen.rgb) * s.sheen_view;
    if (diffuse <= 0.0) {
        return 1.0;
    }
    return clamp(shine / max(shine + diffuse, 1e-6), 0.15, 0.9);
}

// How densely `bounce` sends rays along `l`.
fn density(s: Surface, v: vec3<f32>, l: vec3<f32>, share: f32) -> f32 {
    let n_dot_l = dot(s.normal, l);
    if (n_dot_l <= 0.0) {
        return 0.0;
    }
    let n_dot_v = max(dot(s.normal, v), 1e-4);
    let a = s.roughness * s.roughness;
    let h = normalize(l + v);
    let seen = 2.0 * n_dot_v / (n_dot_v + sqrt(a * a + (1.0 - a * a) * n_dot_v * n_dot_v));
    let specular = seen * distribution_ggx(max(dot(s.normal, h), 0.0), a) / (4.0 * n_dot_v);
    return share * specular + (1.0 - share) * n_dot_l / PI;
}

fn bounce(s: Surface, v: vec3<f32>, share: f32) -> vec3<f32> {
    let frame = frame_of(s.normal);
    let pick = random2();
    let u = random2();
    if (pick.x >= share) {
        let d = on_disc(u);
        return normalize(frame * vec3<f32>(d, sqrt(max(1.0 - dot(d, d), 0.0))));
    }
    // Normals the viewer sees, by Heitz 2018.
    let a = s.roughness * s.roughness;
    let local = v * frame;
    let stretched = normalize(vec3<f32>(a * local.xy, max(local.z, 1e-4)));
    let across = dot(stretched.xy, stretched.xy);
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-stretched.y, stretched.x, 0.0) / sqrt(across), across > 1e-12);
    let t2 = cross(stretched, t1);
    let d = on_disc(u);
    let lean = 0.5 * (1.0 + stretched.z);
    let y = (1.0 - lean) * sqrt(max(1.0 - d.x * d.x, 0.0)) + lean * d.y;
    let m = d.x * t1 + y * t2 + sqrt(max(1.0 - d.x * d.x - y * y, 0.0)) * stretched;
    let h = normalize(frame * vec3<f32>(a * m.xy, max(m.z, 0.0)));
    return reflect(-v, h);
}

fn rect_window(light: Light, world: vec3<f32>) -> f32 {
    if (light.range <= 0.0) {
        return 1.0;
    }
    let ratio = length(light.position - world) / light.range;
    let window = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
    return window * window;
}

// How far along `ray` rect `light` is met from its front, or -1.
fn meets_rect(light: Light, ray: Ray) -> f32 {
    let down = dot(ray.direction, light.direction);
    if (down >= -1e-6) {
        return -1.0;
    }
    let t = dot(light.position - ray.origin, light.direction) / down;
    let p = ray.origin + ray.direction * t - light.position;
    let x = dot(p, light.half_width) / dot(light.half_width, light.half_width);
    let y = dot(p, light.half_height) / dot(light.half_height, light.half_height);
    return select(-1.0, t, t > 0.0 && abs(x) <= 1.0 && abs(y) <= 1.0);
}

// How densely directions chosen over rect `light`'s area fall along one that meets it at `t`.
fn rect_density(light: Light, direction: vec3<f32>, t: f32) -> f32 {
    let area = 4.0 * length(light.half_width) * length(light.half_height);
    return t * t / max(area * -dot(direction, light.direction), 1e-8);
}

// Light a surface reflects if nothing between `direction` and `limit` stops it.
struct Aim {
    light: vec3<f32>,
    direction: vec3<f32>,
    // Zero when nothing can stop it.
    limit: f32,
}

// A shadow ray towards `light`, which without area has but the width its shadows blur by.
fn aim_at(light: Light, position: vec3<f32>, u: vec2<f32>) -> vec4<f32> {
    let parallel = light.kind == LIGHT_DIRECTIONAL;
    let to = select(light.position - position, -light.direction, parallel);
    let frame = frame_of(normalize(to));
    let d = on_disc(u) * 0.5 * light.shadow_softness;
    let aim = to + frame[0] * d.x + frame[1] * d.y;
    return vec4<f32>(normalize(aim), select(length(aim) * 0.999, FAR, parallel));
}

// The light `light` sends towards `v` off `s`, before shadows. A rect light's is shared with the
// bounce that may meet it when one `bounces` on.
fn from_light(light: Light, s: Surface, v: vec3<f32>, share: f32, bounces: bool) -> Aim {
    let u = random2();
    let shadowed = light.shadow >= 0 && has(s.flags, FLAG_RECEIVE_SHADOWS);
    if (light.kind == LIGHT_RECT) {
        let to = light.position + light.half_width * (2.0 * u.x - 1.0) + light.half_height * (2.0 * u.y - 1.0) - s.position;
        let t = length(to);
        let l = to / max(t, 1e-6);
        if (dot(l, light.direction) >= 0.0) {
            return Aim();
        }
        let by_light = rect_density(light, l, t);
        let by_bounce = select(0.0, density(s, v, l, share), bounces);
        let out = response(s, v, l) * light.radiance * rect_window(light, s.position)
            * (by_light / (by_light * by_light + by_bounce * by_bounce));
        return Aim(out, l, select(0.0, t * 0.999, shadowed));
    }
    let incoming = light_incoming(light, s.position);
    let out = response(s, v, incoming.direction) * incoming.radiance;
    if (!shadowed) {
        return Aim(out, incoming.direction, 0.0);
    }
    let aim = aim_at(light, s.position, u);
    return Aim(out, aim.xyz, aim.w);
}

fn sky_light(direction: vec3<f32>) -> vec3<f32> {
    return specular_environment(direction, 0.1);
}

// How much light `s` gets, as luminance times cosine: x without shadows and y with them.
fn caught(s: Surface, everywhere: bool) -> vec2<f32> {
    let origin = lift(s.lifted, s.face);
    let count = globals.light_count + globals.rect_lights;
    var sum = vec2<f32>(0.0);
    for (var i = 0u; i < count + select(0u, 1u, everywhere); i += 1u) {
        let u = random2();
        var strength = 0.0;
        var aim = vec4<f32>(0.0);
        if (i == count) {
            let d = on_disc(u);
            aim = vec4<f32>(frame_of(s.normal) * vec3<f32>(d, sqrt(max(1.0 - dot(d, d), 0.0))), FAR);
            strength = luminance(sky_light(aim.xyz)) * PI;
        } else {
            let light = lights[i];
            if (light.kind == LIGHT_RECT) {
                let to = light.position + light.half_width * (2.0 * u.x - 1.0) + light.half_height * (2.0 * u.y - 1.0) - s.position;
                let t = length(to);
                aim = vec4<f32>(to / max(t, 1e-6), t * 0.999);
                if (dot(aim.xyz, light.direction) < 0.0) {
                    strength = luminance(light.radiance) * max(dot(s.normal, aim.xyz), 0.0) * rect_window(light, s.position) / rect_density(light, aim.xyz, t);
                }
            } else {
                let incoming = light_incoming(light, s.position);
                strength = luminance(incoming.radiance) * max(dot(s.normal, incoming.direction), 0.0);
                aim = aim_at(light, s.position, u);
            }
            if (light.shadow < 0) {
                aim.w = 0.0;
            }
        }
        var open = 1.0;
        if (strength > 0.0 && aim.w > 0.0) {
            open = passes(origin, aim.xyz, aim.w);
        }
        sum += vec2<f32>(strength, strength * open);
    }
    return sum;
}

struct Gathered {
    // Exposed light and how much of the pixel it covers.
    light: vec4<f32>,
    // Colour shown as it is, and how much of the pixel it covers.
    shown: vec4<f32>,
    // How much of what a catcher stands before its shadow hides.
    shade: f32,
}

// What the sample first sees, or sees in a mirror: how the denoiser tells an edge from noise.
struct Guide {
    albedo: vec3<f32>,
    normal: vec3<f32>,
}
var<private> guide: Guide;

fn behind(ndc: vec2<f32>) -> vec4<f32> {
    if (path.background == 0u) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(background(BackgroundOut(vec4<f32>(0.0), ndc)), 1.0);
}

// Follows `first`, which leaves the camera's near plane `from` along it and ends `limit` on.
fn gather(first: Ray, ndc: vec2<f32>, before: f32, limit: f32) -> Gathered {
    var ray = first;
    var through = vec3<f32>(1.0);
    var light = vec3<f32>(0.0);
    var clear = 1.0;
    var cone = path.spread;
    var travelled = before;
    guide = Guide(vec3<f32>(1.0), vec3<f32>(0.0));
    var guiding = true;
    var depth = 0u;
    for (var step = 0u; step < path.bounces + CLEAR_LAYERS; step += 1u) {
        let primary = depth == 0u;
        let mask = select(RAY_SURFACES, RAY_SURFACES | RAY_CATCHERS, primary);
        let hit = closest(ray, mask, select(FAR, max(before + limit - travelled, 0.0), primary));
        if (hit.kind == RAY_QUERY_INTERSECTION_NONE) {
            if (primary) {
                let seen = behind(ndc);
                guide.albedo = min(seen.rgb * globals.exposure, vec3<f32>(1.0));
                return Gathered(vec4<f32>(seen.rgb * globals.exposure, seen.a), vec4<f32>(0.0), 0.0);
            }
            let sky = sky_light(ray.direction);
            if (guiding) {
                guide.albedo *= min(sky * globals.exposure, vec3<f32>(1.0));
            }
            light += limited(through * sky, depth);
            break;
        }
        travelled += hit.t;
        let s = surface_at(ray, hit, cone * travelled);
        // A clear surface lets as many samples past as its alpha says.
        if (s.alpha < 1.0 && !has(s.flags, FLAG_SHADOW_CATCHER) && random2().x >= s.alpha) {
            ray.origin = lift(s.position, -s.face);
            continue;
        }
        if (guiding && !has(s.flags, FLAG_SHADOW_CATCHER)) {
            guide.albedo *= min(select(s.base, s.base + s.emissive, has(s.flags, FLAG_UNLIT)), vec3<f32>(1.0));
            guide.normal = s.normal;
            guiding = s.metallic > 0.5 && s.roughness < 0.15 && !has(s.flags, FLAG_UNLIT);
        }
        if (primary) {
            clear = fog_transmittance(s.position);
            if (has(s.flags, FLAG_SHADOW_CATCHER)) {
                if (s.alpha <= 0.0) {
                    ray.origin = lift(s.position, -s.face);
                    continue;
                }
                // It hides what is behind it but for the environment.
                let got = caught(s, true);
                let shade = select(0.0, 1.0 - got.y / got.x, got.x > 0.0) * s.alpha * clear;
                let seen = behind(ndc);
                return Gathered(vec4<f32>(seen.rgb * globals.exposure, seen.a), vec4<f32>(0.0), shade);
            }
            if (has(s.flags, FLAG_UNLIT)) {
                var kept = 1.0;
                if (s.unlit_shadows > 0.0 && has(s.flags, FLAG_RECEIVE_SHADOWS)) {
                    let got = caught(s, false);
                    kept = 1.0 - s.unlit_shadows * select(0.0, 1.0 - got.y / got.x, got.x > 0.0);
                }
                let color = s.base + s.emissive;
                let fog = vec4<f32>(globals.fog_color, 1.0) * (1.0 - clear);
                if (has(s.flags, FLAG_RASTER)) {
                    return Gathered(vec4<f32>(0.0), vec4<f32>(color * kept, 1.0) * clear + fog, 0.0);
                }
                let bright = exposed(color);
                let flat = flat_share(bright, environment.tone_mapping);
                let own = min(bright, vec3<f32>(1.0));
                return Gathered(
                    vec4<f32>(bright * kept, 1.0) * clear * (1.0 - flat),
                    vec4<f32>(own * kept, 1.0) * clear * flat + fog,
                    0.0,
                );
            }
        }
        if (has(s.flags, FLAG_UNLIT)) {
            light += limited(through * (s.base + s.emissive), depth);
            break;
        }
        light += limited(through * s.emissive, depth);
        let v = -ray.direction;
        let share = specular_share(s, v);
        let count = globals.light_count + globals.rect_lights;
        // Every light at the surface the camera sees, and one at random from there on.
        var i = 0u;
        var end = count;
        if (!primary && count > 0u) {
            i = min(u32(random2().x * f32(count)), count - 1u);
            end = i + 1u;
        }
        let from_there = lift(s.lifted, s.face);
        for (; i < end; i += 1u) {
            let aim = from_light(lights[i], s, v, share, depth < path.bounces);
            if (all(aim.light <= vec3<f32>(0.0))) {
                continue;
            }
            var open = 1.0;
            if (aim.limit > 0.0) {
                open = passes(from_there, aim.direction, aim.limit);
            }
            light += limited(through * aim.light * open * select(f32(count), 1.0, primary), depth);
        }
        if (depth >= path.bounces) {
            break;
        }
        let next = bounce(s, v, share);
        let sent = density(s, v, next, share);
        if (sent <= 0.0) {
            break;
        }
        through *= response(s, v, next) / sent;
        let strongest = max(through.x, max(through.y, through.z));
        if (strongest <= 0.0) {
            break;
        }
        // The rect lights the bounce meets, stopped by what stops their shadow rays.
        for (var r = globals.light_count; r < count; r += 1u) {
            let rect = lights[r];
            let t = meets_rect(rect, Ray(s.position, next));
            if (t <= 0.0) {
                continue;
            }
            let other = rect_density(rect, next, t);
            let weight = sent * sent / (sent * sent + other * other);
            var open = 1.0;
            if (rect.shadow >= 0 && has(s.flags, FLAG_RECEIVE_SHADOWS)) {
                open = passes(from_there, next, t * 0.999);
            }
            light += limited(through * rect.radiance * rect_window(rect, s.position) * weight * open, depth + 1u);
        }
        if (depth >= 2u) {
            let keep = min(strongest, 0.95);
            if (random2().x >= keep) {
                break;
            }
            through /= keep;
        }
        // A rough bounce sees texture as blurred as its lobe is wide.
        cone = max(cone, s.roughness * 0.25);
        ray = Ray(lift(s.lifted, s.face), next);
        depth += 1u;
    }
    return Gathered(
        vec4<f32>(exposed(light), 1.0) * clear,
        vec4<f32>(globals.fog_color, 1.0) * (1.0 - clear),
        0.0,
    );
}

// Light by way of `depth` bounces, no brighter than `path.brightest`.
fn limited(light: vec3<f32>, depth: u32) -> vec3<f32> {
    if (depth == 0u) {
        return light;
    }
    let brightest = max(light.x, max(light.y, light.z));
    return light * min(1.0, path.brightest / max(brightest, 1e-6));
}

fn lens_point(u: vec2<f32>) -> vec2<f32> {
    if (path.blades < 3u) {
        return on_disc(u) * path.lens_radius;
    }
    let side = 2.0 * PI / f32(path.blades);
    let scaled = u.x * f32(path.blades);
    let corner = PI * 0.5 - path.lens_turn - side * floor(scaled);
    let a = vec2<f32>(cos(corner), sin(corner));
    let b = vec2<f32>(cos(corner - side), sin(corner - side));
    return sqrt(u.y) * mix(a, b, fract(scaled)) * path.lens_radius;
}

@compute @workgroup_size(8, 8, 1)
fn cs_path(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = path.size;
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    // The same for every frame, so that a still picture holds still.
    pixel_seed = mix_bits(id.x + id.y * 65536u);
    var light = vec4<f32>(0.0);
    var shown = vec4<f32>(0.0);
    var bright = 0.0;
    var shade = 0.0;
    var albedo = vec3<f32>(0.0);
    var normal = vec3<f32>(0.0);
    for (var i = 0u; i < path.samples; i += 1u) {
        sample_index = path.first_sample + i;
        dimension = 0u;
        let place = (vec2<f32>(id.xy) + random2()) / vec2<f32>(size);
        let ndc = vec2<f32>(place.x * 2.0 - 1.0, 1.0 - place.y * 2.0);
        let near = environment.clip_to_world * vec4<f32>(ndc, 0.0, 1.0);
        var ray = Ray(near.xyz / near.w, -globals.camera_back);
        var before = 0.0;
        if (path.perspective != 0u) {
            ray.direction = normalize(ray.origin - globals.camera_position);
            var from_lens = globals.camera_position;
            if (path.lens_radius > 0.0) {
                let along = path.focus / max(dot(ray.direction, -globals.camera_back), 1e-4);
                let sharp = from_lens + ray.direction * along;
                let offset = lens_point(random2());
                from_lens += globals.camera_right * offset.x + globals.camera_up * offset.y;
                ray.direction = normalize(sharp - from_lens);
            }
            before = path.near / max(dot(ray.direction, -globals.camera_back), 1e-4);
            ray.origin = from_lens + ray.direction * before;
        }
        let limit = (path.far - path.near) / max(dot(ray.direction, -globals.camera_back), 1e-4);
        let got = gather(ray, ndc, before, limit);
        // One path that isn't a number would blacken its pixel.
        if (dot(got.light, got.light) + dot(got.shown, got.shown) < 1e30) {
            light += got.light;
            shown += got.shown;
            shade += got.shade;
            albedo += guide.albedo;
            normal += guide.normal;
            let alone = tone_map(got.light.rgb, environment.tone_mapping);
            bright += max(alone.r, max(alone.g, alone.b));
        }
    }
    // The light's alpha takes in what the shown colours cover.
    light.a += shown.a;
    let at = id.y * size.x + id.x;
    if (path.first_sample > 0u) {
        let before = pixels[at];
        let bright_shade = unpack2x16float(before.bright_shade);
        let color = unpack2x16float(before.guides[0]);
        let across = unpack2x16float(before.guides[1]);
        let along = unpack2x16float(before.guides[2]);
        light += vec4<f32>(before.light, before.alpha);
        shown += vec4<f32>(before.shown, before.cover);
        bright += bright_shade.x;
        shade += bright_shade.y;
        albedo += vec3<f32>(color, across.x);
        normal += vec3<f32>(across.y, along);
    }
    light *= path.scale;
    shown *= path.scale;
    albedo *= path.scale;
    normal *= path.scale;
    pixels[at] = Pixel(
        light.rgb,
        light.a,
        shown.rgb,
        shown.a,
        pack2x16float(vec2<f32>(bright, shade) * path.scale),
        array<u32, 3>(
            pack2x16float(albedo.xy),
            pack2x16float(vec2<f32>(albedo.z, normal.x)),
            pack2x16float(normal.yz),
        ),
    );
}
