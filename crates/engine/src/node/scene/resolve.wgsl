// Averages a supersampled scene down to the output: its colour, stored as a Lumen raster of
// premultiplied colour in the working space, and its mattes, stored as they are: the first
// target's red, green and blue, then the second target's red as alpha. Each matte is a channel's
// coverage, so none is premultiplied by another.
//
// A pinhole resolves its one view, already tone mapped. A lens sums its views in full float: each
// but the last adds itself to the sums of those before it, and the last stores the mean of them
// all. Its views hold exposed light, which is tone mapped once averaged, so that a highlight
// brighter than white blurs at its full brightness. Beside it a view may hold colour displayed as
// it is, from unlit rasters and fog, which skips the tone mapping. Requires the colour chunk and
// `tone.wgsl`.

struct Params {
    supersample: u32,
    // 1 when the second matte target was drawn, for a fourth name.
    second: u32,
    // 1 for the first view through a lens, which has no sum before it.
    first: u32,
    // 1 over the number of views through a lens.
    weight: f32,
    // The tone mapping of the light of views through a lens.
    tone_mapping: u32,
    // 1 when views through a lens drew displayed colour beside their light.
    split: u32,
    _pad0: u32,
    _pad1: u32,
}

// The colour or the first matte target.
@group(0) @binding(0) var sample_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var output_tex: texture_storage_2d<rgba16float, write>;
// The second matte target; colour doesn't read it.
@group(0) @binding(3) var second_tex: texture_2d<f32>;
@group(0) @binding(4) var sum_tex: texture_2d<f32>;
@group(0) @binding(5) var next_tex: texture_storage_2d<rgba32float, write>;
// A view through a lens's displayed colour, and the target whose green is how much of the alpha
// that colour covers; a view without displayed colour doesn't read them.
@group(0) @binding(6) var shown_tex: texture_2d<f32>;
@group(0) @binding(7) var cover_tex: texture_2d<f32>;
// The sums of the views' displayed colour, read and written.
@group(0) @binding(8) var shown_sum_tex: texture_2d<f32>;
@group(0) @binding(9) var shown_next_tex: texture_storage_2d<rgba32float, write>;
// The sums of how bright the views' light is spread, read and written.
@group(0) @binding(10) var bright_sum_tex: texture_2d<f32>;
@group(0) @binding(11) var bright_next_tex: texture_storage_2d<r32float, write>;

fn color_at(id: vec2<u32>) -> vec4<f32> {
    let ss = max(params.supersample, 1u);
    var sum = vec4<f32>(0.0);
    for (var y = 0u; y < ss; y += 1u) {
        for (var x = 0u; x < ss; x += 1u) {
            sum += textureLoad(sample_tex, vec2<i32>(id * ss + vec2<u32>(x, y)), 0);
        }
    }
    return sum / f32(ss * ss);
}

// Exposed light covering `cover` of a pixel, tone mapped as a surface of that coverage shows.
fn curve(light: vec3<f32>, cover: f32) -> vec3<f32> {
    if (cover <= 1e-6) {
        return vec3<f32>(0.0);
    }
    return tone_map(light / cover, params.tone_mapping) * cover;
}

// The mean light of views through a lens, tone mapped as a surface of its coverage shows, or as
// light over black where that is brighter: a highlight blurred past the edge of what is behind it
// spreads over less than all of a pixel, and still glows over a transparent background.
fn spread(light: vec3<f32>, cover: f32) -> vec3<f32> {
    return max(curve(light, cover), tone_map(light, params.tone_mapping));
}

// A view through a lens averaged over its supersamples: its light, premultiplied by its coverage
// in alpha, and the colour shown as it is, premultiplied by the alpha. The latter takes what tone
// mapping each sample apart adds over tone mapping their mean, so that a view in focus draws the
// colour of a pinhole's, with the edges of bright surfaces antialiased as they are shown.
struct Lensed {
    light: vec4<f32>,
    shown: vec4<f32>,
    // The brightest channel of the view's light spread on its own.
    bright: f32,
}

fn lensed_at(id: vec2<u32>) -> Lensed {
    let ss = max(params.supersample, 1u);
    var light = vec4<f32>(0.0);
    var shown = vec4<f32>(0.0);
    for (var y = 0u; y < ss; y += 1u) {
        for (var x = 0u; x < ss; x += 1u) {
            let at = vec2<i32>(id * ss + vec2<u32>(x, y));
            let drawn = textureLoad(sample_tex, at, 0);
            var cover = drawn.a;
            var displayed = vec3<f32>(0.0);
            if (params.split != 0u) {
                displayed = textureLoad(shown_tex, at, 0).rgb;
                cover = max(drawn.a - textureLoad(cover_tex, at, 0).g, 0.0);
            }
            light += vec4<f32>(drawn.rgb, cover);
            shown += vec4<f32>(displayed + curve(drawn.rgb, cover), drawn.a);
        }
    }
    let samples = f32(ss * ss);
    light /= samples;
    shown /= samples;
    let glow = spread(light.rgb, light.a);
    return Lensed(light, vec4<f32>(shown.rgb - glow, shown.a), brightest(glow));
}

fn brightest(color: vec3<f32>) -> f32 {
    return max(color.r, max(color.g, color.b));
}

fn matte_at(id: vec2<u32>) -> vec4<f32> {
    let ss = max(params.supersample, 1u);
    var sum = vec4<f32>(0.0);
    for (var y = 0u; y < ss; y += 1u) {
        for (var x = 0u; x < ss; x += 1u) {
            let at = vec2<i32>(id * ss + vec2<u32>(x, y));
            let first = textureLoad(sample_tex, at, 0);
            var fourth = 0.0;
            if (params.second != 0u) {
                fourth = textureLoad(second_tex, at, 0).r;
            }
            sum += vec4<f32>(first.rgb, fourth);
        }
    }
    return sum / f32(ss * ss);
}

fn store_color(id: vec2<u32>, color: vec4<f32>) {
    if (color.a <= 1e-6) {
        textureStore(output_tex, vec2<i32>(id), vec4<f32>(0.0));
        return;
    }
    let alpha = min(color.a, 1.0);
    let light = max(color.rgb, vec3<f32>(0.0));
    textureStore(output_tex, vec2<i32>(id), vec4<f32>(lumen_premultiplied_linear_to_working(light, alpha), alpha));
}

fn store_matte(id: vec2<u32>, matte: vec4<f32>) {
    textureStore(output_tex, vec2<i32>(id), clamp(matte, vec4<f32>(0.0), vec4<f32>(1.0)));
}

fn summed(id: vec2<u32>, value: vec4<f32>) -> vec4<f32> {
    if (params.first != 0u) {
        return value;
    }
    return value + textureLoad(sum_tex, vec2<i32>(id), 0);
}

fn outside(id: vec2<u32>, size: vec2<u32>) -> bool {
    return id.x >= size.x || id.y >= size.y;
}

@compute @workgroup_size(8, 8, 1)
fn cs_color(@builtin(global_invocation_id) id: vec3<u32>) {
    if (outside(id.xy, textureDimensions(output_tex))) {
        return;
    }
    store_color(id.xy, color_at(id.xy));
}

@compute @workgroup_size(8, 8, 1)
fn cs_matte(@builtin(global_invocation_id) id: vec3<u32>) {
    if (outside(id.xy, textureDimensions(output_tex))) {
        return;
    }
    store_matte(id.xy, matte_at(id.xy));
}

fn summed_shown(id: vec2<u32>, value: vec4<f32>) -> vec4<f32> {
    if (params.first != 0u) {
        return value;
    }
    return value + textureLoad(shown_sum_tex, vec2<i32>(id), 0);
}

fn summed_bright(id: vec2<u32>, value: f32) -> f32 {
    if (params.first != 0u) {
        return value;
    }
    return value + textureLoad(bright_sum_tex, vec2<i32>(id), 0).r;
}

@compute @workgroup_size(8, 8, 1)
fn cs_color_add(@builtin(global_invocation_id) id: vec3<u32>) {
    if (outside(id.xy, textureDimensions(next_tex))) {
        return;
    }
    let view = lensed_at(id.xy);
    textureStore(next_tex, vec2<i32>(id.xy), summed(id.xy, view.light));
    textureStore(shown_next_tex, vec2<i32>(id.xy), summed_shown(id.xy, view.shown));
    textureStore(bright_next_tex, vec2<i32>(id.xy), vec4<f32>(summed_bright(id.xy, view.bright)));
}

// The mean light of the views, tone mapped, plus the colour they show as it is. The light the lens
// spreads beyond what each view spreads on its own covers as much more of the pixel as it is
// bright, so that a highlight blurred over a transparent background glows, and a view in focus
// keeps the alpha of a pinhole's.
@compute @workgroup_size(8, 8, 1)
fn cs_color_last(@builtin(global_invocation_id) id: vec3<u32>) {
    if (outside(id.xy, textureDimensions(output_tex))) {
        return;
    }
    let view = lensed_at(id.xy);
    let light = summed(id.xy, view.light) * params.weight;
    let shown = summed_shown(id.xy, view.shown) * params.weight;
    let bright = summed_bright(id.xy, view.bright) * params.weight;
    let glow = spread(light.rgb, light.a);
    let color = min(glow + shown.rgb, vec3<f32>(1.0));
    store_color(id.xy, vec4<f32>(color, shown.a + max(brightest(glow) - bright, 0.0)));
}

// The mean of a pixel's paths; keep in sync with `path.wgsl`.
struct TracedPixel {
    // Exposed light, premultiplied by the alpha.
    light: vec3<f32>,
    alpha: f32,
    // Colour shown as it is, and how much of the alpha it covers.
    shown: vec3<f32>,
    cover: f32,
    // How bright each path's light shows on its own, and how much of everything above the shadows
    // on catchers in front of it hide.
    bright_shade: u32,
    guides: array<u32, 3>,
}

@group(0) @binding(12) var<storage, read> traced: array<TracedPixel>;

// The traced frame, tone mapped as `cs_color_last` does the mean of a lens's views. What the lens
// blurred past the edge of a surface glows as far as it is brighter than the paths were apart;
// `first` is 1 for a pinhole, which blurs nothing.
@compute @workgroup_size(8, 8, 1)
fn cs_traced(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(output_tex);
    if (outside(id.xy, size)) {
        return;
    }
    let drawn = traced[id.y * size.x + id.x];
    let bright_shade = unpack2x16float(drawn.bright_shade);
    let light = max(drawn.light, vec3<f32>(0.0));
    let cover = max(drawn.alpha - drawn.cover, 0.0);
    let shade = clamp(bright_shade.y, 0.0, 1.0);
    var alpha = drawn.alpha;
    var glow = curve(light, cover);
    if (params.first == 0u) {
        glow = spread(light, cover);
        alpha += max(brightest(glow) - bright_shade.x, 0.0);
    }
    alpha = min(alpha, 1.0);
    let color = min(glow + drawn.shown, vec3<f32>(1.0)) * (1.0 - shade);
    store_color(id.xy, vec4<f32>(color, alpha + (1.0 - alpha) * shade));
}

@compute @workgroup_size(8, 8, 1)
fn cs_matte_add(@builtin(global_invocation_id) id: vec3<u32>) {
    if (outside(id.xy, textureDimensions(next_tex))) {
        return;
    }
    textureStore(next_tex, vec2<i32>(id.xy), summed(id.xy, matte_at(id.xy)));
}

@compute @workgroup_size(8, 8, 1)
fn cs_matte_last(@builtin(global_invocation_id) id: vec3<u32>) {
    if (outside(id.xy, textureDimensions(output_tex))) {
        return;
    }
    store_matte(id.xy, summed(id.xy, matte_at(id.xy)) * params.weight);
}
