// The programs of a material_3d's surface shader, appended to the scene's shader after the
// author's renamed source and the surface prelude. Each entry point draws what its namesake in
// the scene's shader draws, with `user_surface` run on the surface between reading the material
// and lighting it. Every pass reads the shader's surface where it reads the material, so a
// cut-out it makes agrees in colour, mattes, shadows and data outputs.

// `VsOut`, with what only a surface shader reads.
struct SurfaceVsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) object: u32,
    @location(3) uv: vec2<f32>,
    @location(4) uv1: vec2<f32>,
    @location(5) color: vec4<f32>,
    @location(6) @interpolate(flat) tint: vec3<f32>,
    @location(7) local: vec3<f32>,
    @location(8) @interpolate(flat) copy: u32,
}

// `SurfaceVsOut` seen from a shadow view, with `ShadowOut`'s place in the view.
struct SurfaceShadowOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) object: u32,
    @location(3) uv: vec2<f32>,
    @location(4) uv1: vec2<f32>,
    @location(5) color: vec4<f32>,
    @location(6) @interpolate(flat) tint: vec3<f32>,
    @location(7) local: vec3<f32>,
    @location(8) @interpolate(flat) copy: u32,
    @location(9) view_clip: vec3<f32>,
    @location(10) depth: f32,
}

fn surface_varyings(vertex: Posed, copy: u32) -> SurfaceVsOut {
    var out: SurfaceVsOut;
    out.clip = globals.view_proj * vertex.world;
    out.world = vertex.world.xyz;
    out.normal = vertex.normal;
    out.object = vertex.object;
    out.uv = vertex.uv;
    out.uv1 = vertex.uv1;
    out.color = vertex.color;
    out.tint = vertex.tint;
    out.local = vertex.local;
    out.copy = copy;
    return out;
}

@vertex
fn vs_surface(@builtin(vertex_index) index: u32, @builtin(instance_index) copy: u32) -> SurfaceVsOut {
    return surface_varyings(posed(index, copy), copy);
}

@vertex
fn vs_surface_shadow(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> SurfaceShadowOut {
    let copy = instance / run.views;
    let vertex = posed(index, copy);
    let view = shadow_views[instance % run.views];
    let clip = view.view_proj * vertex.world;
    let scale = view.tile.zw - view.tile.xy;
    let offset = vec2<f32>(view.tile.x + view.tile.z - 1.0, 1.0 - view.tile.y - view.tile.w);
    let v = surface_varyings(vertex, copy);
    return SurfaceShadowOut(
        vec4<f32>(clip.xy * scale + offset * clip.w, clip.z, clip.w),
        v.world, v.normal, v.object, v.uv, v.uv1, v.color, v.tint, v.local, v.copy,
        clip.xyw,
        dot(view.depth.xyz, vertex.world.xyz) + view.depth.w,
    );
}

// A fragment of a surface with a shader, with its derivatives.
struct Fragment {
    in: VsOut,
    local: vec3<f32>,
    copy: u32,
    o: Object,
    uvs: Uvs,
    world_dx: vec3<f32>,
    world_dy: vec3<f32>,
}

// Derivatives need uniform control flow, so each entry point makes its fragment before anything
// branches.
fn fragment_of(in: VsOut, local: vec3<f32>, copy: u32) -> Fragment {
    let uvs = Uvs(in.uv, dpdx(in.uv), dpdy(in.uv), in.uv1, dpdx(in.uv1), dpdy(in.uv1));
    return Fragment(in, local, copy, objects[in.object], uvs, dpdx(in.world), dpdy(in.world));
}

fn fragment(in: SurfaceVsOut) -> Fragment {
    let varyings = VsOut(in.clip, in.world, in.normal, in.object, in.uv, in.uv1, in.color, in.tint);
    return fragment_of(varyings, in.local, in.copy);
}

// The surface the shader makes of `f` from the material's base colour `base` and emissive light
// `glow`. The side drawn is the one facing the camera, decided by the face's own normal so that
// every pass, the shadows' too, decides it alike.
fn shaded_surface(f: Fragment, base: vec4<f32>, glow: vec3<f32>) -> Surface {
    let in = f.in;
    let v = view_direction(in.world);
    let face = unit(cross(f.world_dx, f.world_dy));
    let seen = select(face, -face, dot(face, v) < 0.0);
    let back = dot(unit(in.normal), seen) < 0.0;
    let normal = geometric_normal(f.o, in.normal, v, back, f.world_dx, f.world_dy);
    let metal_rough = metallic_roughness(f.o, f.uvs);
    let material = Surface(
        base,
        metal_rough.x,
        metal_rough.y,
        mapped_surface_normal(f.o, normal, back, f.uvs, f.world_dx, f.world_dy),
        glow,
    );
    let input = SurfaceInput(in.world, normal, v, in.uv, f.local, f.copy);
    return sanitised(user_surface(input, material), material);
}

// `shaded_surface` of the material as the colour pass reads it, with `colors`.
fn material_surface(f: Fragment, colors: Colors) -> Surface {
    let shown_texel = mix(vec4<f32>(1.0), colors.texel, colors.shows);
    return shaded_surface(f, colors.plain * shown_texel, colors.glow * shown_texel.rgb);
}

// `shaded_surface` of the material as `solid` reads it, from the raster's and maps' full-size
// levels, for passes drawn at another resolution than the colour. `face` is the normal of the
// side the view sees.
fn solid_surface(f: Fragment, face: vec3<f32>) -> Surface {
    let in = f.in;
    let o = f.o;
    let texel = solid_texel(o, in.uv, in.world, face);
    var base = o.base_color * in.color * vec4<f32>(in.tint, 1.0);
    var glow = o.emissive * in.tint;
    let still = vec2<f32>(0.0);
    let uvs = Uvs(in.uv, still, still, in.uv1, still, still);
    if (has(o.flags, FLAG_BASE_COLOR_MAP)) {
        base *= textureSampleLevel(base_color_map, base_color_sampler, map_coords(o, SLOT_BASE_COLOR, uvs).uv, 0.0);
    }
    if (has(o.flags, FLAG_EMISSIVE_MAP)) {
        glow *= textureSampleLevel(emissive_map, emissive_sampler, map_coords(o, SLOT_EMISSIVE, uvs).uv, 0.0).rgb;
    }
    return shaded_surface(f, base * texel, glow * texel.rgb);
}

// `s` with finite values in what is lit: colour and light no darker than black, alpha, metalness
// and roughness clamped as the material's are, and a unit normal, or `material`'s where `s` has
// none.
fn sanitised(s: Surface, material: Surface) -> Surface {
    let base = lumen_finite(s.base_color);
    let params = lumen_finite(vec4<f32>(s.metallic, s.roughness, 0.0, 0.0));
    let normal = unit(lumen_finite(vec4<f32>(s.normal, 0.0)).xyz);
    return Surface(
        vec4<f32>(max(base.rgb, vec3<f32>(0.0)), clamp(base.a, 0.0, 1.0)),
        clamp(params.x, 0.0, 1.0),
        clamp(params.y, 0.03, 1.0),
        select(material.normal, normal, any(normal != vec3<f32>(0.0))),
        max(lumen_finite(vec4<f32>(s.emissive, 0.0)).rgb, vec3<f32>(0.0)),
    );
}

// Discards where `o` isn't solid with the shader's alpha `alpha`, as `solid` decides.
fn discard_unless_solid(o: Object, alpha: f32) {
    if ((has(o.flags, FLAG_MASK) || has(o.flags, FLAG_BLEND))
        && alpha < select(0.5, o.alpha_cutoff, has(o.flags, FLAG_MASK))) {
        discard;
    }
}

// The shader's surface where a data pass draws `in`, read as `solid` reads the material, where it
// is solid.
fn data_surface(f: Fragment) -> Surface {
    let s = solid_surface(f, camera_seen_face(f.world_dx, f.world_dy));
    discard_unless_solid(f.o, s.base_color.a);
    return s;
}

// `shade` with the shader's surface. A shadow catcher can't have a shader, and a material with one
// has no sheen.
fn shade_surface(in: SurfaceVsOut) -> Drawn {
    let f = fragment(in);
    let o = f.o;
    let colors = colors(f.in, o, f.uvs, f.world_dx, f.world_dy);
    let s = material_surface(f, colors);
    var alpha = s.base_color.a;
    if (has(o.flags, FLAG_MASK)) {
        if (alpha < o.alpha_cutoff) {
            discard;
        }
        alpha = 1.0;
    } else if (!has(o.flags, FLAG_BLEND)) {
        alpha = 1.0;
    }
    let face = lit_face(s.normal, f.world_dx, f.world_dy);
    if (has(o.flags, FLAG_UNLIT)) {
        // What shows of the raster keeps its colours as in 2D, as without a shader.
        let unlit = s.base_color.rgb + s.emissive;
        var kept = 1.0;
        if (o.unlit_shadows > 0.0 && has(o.flags, FLAG_RECEIVE_SHADOWS)) {
            kept = unlit_kept(o, in.world, s.normal, face, in.clip.xy);
        }
        return unlit_drawn(unlit, unlit, colors.shows, kept, in.world, alpha);
    }
    let v = view_direction(in.world);
    let color = lit(in.world, in.clip.xy, o, f.uvs, false, s.base_color.rgb, s.emissive, s.metallic, s.roughness, s.normal, face, v);
    return lit_drawn(color, in.world, alpha);
}

@fragment
fn fs_surface(in: SurfaceVsOut) -> @location(0) vec4<f32> {
    return shade_surface(in).color;
}

@fragment
fn fs_surface_masked(in: SurfaceVsOut) -> Shaded {
    return Shaded(shade_surface(in).color, in.clip.z);
}

@fragment
fn fs_surface_matte(in: SurfaceVsOut) -> Matted {
    return matted(shade_surface(in).color, in.object);
}

@fragment
fn fs_surface_mattes(in: SurfaceVsOut) -> Mattes {
    return mattes(shade_surface(in).color, in.object);
}

@fragment
fn fs_surface_masked_matte(in: SurfaceVsOut) -> MaskedMatted {
    let s = matted(shade_surface(in).color, in.object);
    return MaskedMatted(s.color, s.matte, in.clip.z);
}

@fragment
fn fs_surface_masked_mattes(in: SurfaceVsOut) -> MaskedMattes {
    let s = mattes(shade_surface(in).color, in.object);
    return MaskedMattes(s.color, s.matte, s.fourth, in.clip.z);
}

@fragment
fn fs_surface_split(in: SurfaceVsOut) -> Split {
    return split(shade_surface(in), in.object);
}

@fragment
fn fs_surface_masked_split(in: SurfaceVsOut) -> MaskedSplit {
    let s = split(shade_surface(in), in.object);
    return MaskedSplit(s.light, s.shown, s.fourth, s.matte, in.clip.z);
}

// `fs_shadow` with the shader's surface, whose side and view are the render camera's.
@fragment
fn fs_surface_shadow(in: SurfaceShadowOut) -> @builtin(frag_depth) f32 {
    let varyings = VsOut(in.clip, in.world, in.normal, in.object, in.uv, in.uv1, in.color, in.tint);
    let f = fragment_of(varyings, in.local, in.copy);
    let face = seen_face(f.world_dx, f.world_dy);
    let s = solid_surface(f, select(face, -face, dot(face, view_direction(in.world)) < 0.0));
    if (any(abs(in.view_clip.xy) > vec2<f32>(in.view_clip.z))) {
        discard;
    }
    discard_unless_solid(f.o, s.base_color.a);
    return clamp(in.depth, 0.0, 1.0);
}

@fragment
fn fs_surface_depth(in: SurfaceVsOut) -> Shaded {
    data_surface(fragment(in));
    let distance = dot(globals.camera_position - in.world, globals.camera_back);
    let depth = clamp((distance - globals.depth_near) / (globals.depth_far - globals.depth_near), 0.0, 1.0);
    return Shaded(vec4<f32>(vec3<f32>(depth), 1.0), in.clip.z);
}

@fragment
fn fs_surface_normal(in: SurfaceVsOut) -> Shaded {
    let n = data_surface(fragment(in)).normal;
    let camera = vec3<f32>(dot(n, globals.camera_right), dot(n, globals.camera_up), dot(n, globals.camera_back));
    return Shaded(vec4<f32>(camera * 0.5 + 0.5, 1.0), in.clip.z);
}

@fragment
fn fs_surface_light(in: SurfaceVsOut) -> Shaded {
    let f = fragment(in);
    let n = data_surface(f).normal;
    let face = lit_face(n, f.world_dx, f.world_dy);
    let receives = has(f.o.flags, FLAG_RECEIVE_SHADOWS);
    var light = vec3<f32>(0.0);
    for (var i = 0u; i < globals.light_count; i += 1u) {
        let incoming = received(lights[i], in.world, n, face, receives, in.clip.xy);
        light += incoming.radiance * max(dot(n, incoming.direction), 0.0);
    }
    return Shaded(vec4<f32>(lumen_linear_to_working(light), 1.0), in.clip.z);
}

// Albedo output: the shader's base colour, from the material as the colour pass reads it.
@fragment
fn fs_surface_albedo(in: SurfaceVsOut) -> Shaded {
    let f = fragment(in);
    let s = material_surface(f, colors(f.in, f.o, f.uvs, f.world_dx, f.world_dy));
    discard_unless_solid(f.o, s.base_color.a);
    return Shaded(vec4<f32>(lumen_linear_to_working(s.base_color.rgb), 1.0), in.clip.z);
}
