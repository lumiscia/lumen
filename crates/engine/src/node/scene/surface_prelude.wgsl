// What a material_3d's surface shader reads and returns. Its `fn surface(in: SurfaceInput,
// material: Surface) -> Surface` runs after the material's params, texture and maps are read and
// before the surface is lit, in every pass that draws the surface.

// The point being shaded.
struct SurfaceInput {
    // World position.
    position: vec3<f32>,
    // Unit world normal before any normal map: the mesh's interpolated vertex normal, or the face's
    // own where its faces are lit flat, on the side facing the camera.
    normal: vec3<f32>,
    // Unit world direction from the point towards the render's camera, in shadow passes too.
    view: vec3<f32>,
    // The texture coordinates `texture` reads, V running down. (0, 0) on a text_3d, extrude_3d
    // or lathe_3d, which have none.
    uv: vec2<f32>,
    // Position in the object's own space, before its placement and any instance_3d copy or
    // particle places it, so a pattern stays on a moving object.
    local: vec3<f32>,
    // The index of the instance_3d copy or particle being drawn, as the copy's placement sees it,
    // or 0 for an object drawn once. Of nested instance_3d nodes, the innermost one's copy.
    instance: u32,
}

// A surface as it is lit. Colours are linear light, whatever the composition's `blend_space`.
struct Surface {
    // The base colour with straight alpha, texture and maps applied. Its alpha counts as a
    // texture's does: in `mask` mode against `alpha_cutoff`, and in `blend` mode where the
    // material is blended.
    base_color: vec4<f32>,
    // 0 is a dielectric, 1 a bare metal.
    metallic: f32,
    // 0 is a mirror finish, 1 fully diffuse.
    roughness: f32,
    // Unit world normal the surface is lit by, already tilted by a normal map.
    normal: vec3<f32>,
    // Light the surface gives off on its own.
    emissive: vec3<f32>,
}

struct SurfaceGlobals {
    // Seconds since the start of the composition: frame / fps.
    time: f32,
    // Composition frame index, rounded down at fractional frame times.
    frame: u32,
    // The render's output size in pixels.
    resolution: vec2<f32>,
}
@group(0) @binding(36) var<uniform> lumen: SurfaceGlobals;
