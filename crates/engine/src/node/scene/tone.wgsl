// `render_3d`'s tone mapping, shared by the scene, which tone maps each surface, and the resolve,
// which tone maps the light of views through a lens once they are averaged.

// `Globals.tone_mapping` while views through a lens are drawn: `display` keeps the exposed light,
// unclamped, for the resolve to tone map.
const TONE_LIGHT: u32 = 4u;

fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2
        + 0.1191 * x - 0.00232;
}

// Minimal AgX, returned in linear light.
fn agx(color: vec3<f32>) -> vec3<f32> {
    let inset = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let outset = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var v = inset * color;
    v = clamp(log2(max(v, vec3<f32>(1e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    v = (v - min_ev) / (max_ev - min_ev);
    v = outset * agx_contrast(v);
    return pow(max(v, vec3<f32>(0.0)), vec3<f32>(2.2));
}

// The highlights of Khronos' PBR Neutral: light up to 0.8 stays as it is, and brighter light nears 1
// without clipping, losing its colour as it goes.
fn neutral(color: vec3<f32>) -> vec3<f32> {
    let start = 0.8;
    let peak = max(color.r, max(color.g, color.b));
    if (peak <= start) {
        return color;
    }
    let room = 1.0 - start;
    let shown = 1.0 - room * room / (peak + room - start);
    let faded = 1.0 - 1.0 / (0.15 * (peak - shown) + 1.0);
    return mix(color * (shown / peak), vec3<f32>(shown), faded);
}

// How much of an unlit surface's colour `exposed` skips the neutral tone mapping, so that a flat
// colour stays the one given: all of it up to white, and none of it from twice as bright.
fn flat_share(exposed: vec3<f32>, tone_mapping: u32) -> f32 {
    let peak = max(exposed.r, max(exposed.g, exposed.b));
    return select(0.0, 1.0 - smoothstep(1.0, 2.0, peak), tone_mapping == 3u);
}

// Exposed light brought into the 0..1 range shown by `tone_mapping`: 0 none, 1 ACES, 2 AgX,
// 3 neutral.
fn tone_map(exposed: vec3<f32>, tone_mapping: u32) -> vec3<f32> {
    var shown = exposed;
    if (tone_mapping == 1u) {
        shown = aces(exposed);
    } else if (tone_mapping == 2u) {
        shown = agx(exposed);
    } else if (tone_mapping == 3u) {
        shown = neutral(exposed);
    }
    return clamp(shown, vec3<f32>(0.0), vec3<f32>(1.0));
}
