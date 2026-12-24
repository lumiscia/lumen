//! Records `render_3d`: the scene's shadow maps, depth-tested draws of its objects into a
//! supersampled float target, and into targets beside it for their mattes when those are read,
//! the environment map behind them if it shows, then resolves into the node's rasters. Depth,
//! normal, light and albedo output draw the objects once at the output's size, straight into the
//! raster, but for depth, which stores what it drew over opaque white.

use bytemuck::{Pod, Zeroable};
use lumen_3d::{
    Blending, Bounds, Camera, DrawKey, Draws, Filter, LightKind, Lighting, MAP_SLOTS,
    MAX_PROJECTORS, Map, MapUv, Object, Projection, Projector, Row, Sampler, ShadowAtlas, Wrap,
};
use lumen_gpu::{
    DEPTH_FORMAT, DepthTest, LayoutEntry, LayoutKind, RenderTargetSpec, Res, Size, TargetLoad,
    TexRef, TextureDomain, wgpu,
};

use super::collect::{Collected, CopySource, GpuMesh, SurfaceShader, linear_color};
use super::{Light3d, Material3d, Render3d, Render3dOutput, Render3dOutputDelegate};
use crate::error::{LumenError, RenderError};
use crate::gpu::frame_graph::{
    ComputeProgram, FrameCx, Programs, Raster, RecordNode, RenderProgram, dispatch_for,
};
use crate::node::{Deferred, DelegateEvalContext, DelegateEvaluable, required_input};
use crate::node::{JsonNode, Node, NodeId, NodeKind, OutputPort};
use std::borrow::Cow;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod path;

pub(crate) const SHADER: &str = wgsl!(angle, color, "tone.wgsl", "scene.wgsl");
#[cfg(not(target_arch = "wasm32"))]
const POSE_SHADER: &str = wgsl!(angle, color, "tone.wgsl", "scene.wgsl", "pose.wgsl");
const RESOLVE_SHADER: &str = wgsl!(color, "tone.wgsl", "resolve.wgsl");
const DEPTH_SHADER: &str = wgsl!("depth.wgsl");
const OCCLUSION_SHADER: &str = wgsl!("occlusion.wgsl");
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// What the views through the lens are summed in, so that adding many loses no precision.
const SUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
/// What the one channel of how bright the views' light is spread is summed in.
const BRIGHT_SUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// The most views `render_3d` draws through a lens.
const MAX_DOF_SAMPLES: u32 = 64;
/// `TONE_LIGHT` in `tone.wgsl`: the tone mapping views through a lens are drawn with, which keeps
/// their exposed light for the resolve to tone map.
const TONE_LIGHT: u32 = 4;

const VERTEX_FRAGMENT: wgpu::ShaderStages =
    wgpu::ShaderStages::VERTEX.union(wgpu::ShaderStages::FRAGMENT);
const LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::staged(0, VERTEX_FRAGMENT, LayoutKind::Uniform),
    LayoutEntry::staged(1, VERTEX_FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(2, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(3, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(4, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(5, wgpu::ShaderStages::VERTEX, LayoutKind::Uniform),
    LayoutEntry::staged(6, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(7, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(8, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(9, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(10, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(11, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(12, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(13, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(14, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(15, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(16, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(17, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(18, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(19, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(20, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(21, wgpu::ShaderStages::FRAGMENT, LayoutKind::DepthTexture),
    LayoutEntry::staged(
        22,
        wgpu::ShaderStages::FRAGMENT,
        LayoutKind::ComparisonSampler,
    ),
    LayoutEntry::staged(23, wgpu::ShaderStages::FRAGMENT, LayoutKind::Uniform),
    LayoutEntry::staged(24, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(26, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(27, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(28, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(29, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(30, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(31, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(32, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(33, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(34, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(35, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(38, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(39, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
];
/// What drawing depth or normals binds: the vertices, what cuts out masked and blended surfaces,
/// and the normal map.
const DATA_LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::staged(0, VERTEX_FRAGMENT, LayoutKind::Uniform),
    LayoutEntry::staged(1, VERTEX_FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(2, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(3, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(5, wgpu::ShaderStages::VERTEX, LayoutKind::Uniform),
    LayoutEntry::staged(6, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(7, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(8, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(9, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(10, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(12, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(15, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(17, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(28, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(29, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(30, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(31, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
];
/// What drawing light or albedo binds: what drawing the lit scene does, but for the environment.
const SHADED_DATA_LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::staged(0, VERTEX_FRAGMENT, LayoutKind::Uniform),
    LayoutEntry::staged(1, VERTEX_FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(2, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(3, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(4, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(5, wgpu::ShaderStages::VERTEX, LayoutKind::Uniform),
    LayoutEntry::staged(6, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(7, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(8, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(9, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(10, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(11, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(12, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(13, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(14, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(15, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(16, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(17, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(18, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(19, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(20, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(21, wgpu::ShaderStages::FRAGMENT, LayoutKind::DepthTexture),
    LayoutEntry::staged(
        22,
        wgpu::ShaderStages::FRAGMENT,
        LayoutKind::ComparisonSampler,
    ),
    LayoutEntry::staged(28, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(29, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(30, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(31, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
];
/// What finding and filtering the ambient occlusion binds: the normals, the params, the output,
/// the depths, and, for the filter, what it filters.
const OCCLUSION_LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::compute(0, LayoutKind::Texture),
    LayoutEntry::compute(1, LayoutKind::Uniform),
    LayoutEntry::compute(
        2,
        LayoutKind::StorageTexture(crate::gpu::WORKING_COLOR_FORMAT),
    ),
    LayoutEntry::compute(3, LayoutKind::DepthTexture),
    LayoutEntry::compute(4, LayoutKind::Texture),
];
/// What resolving the mattes binds: the first matte target, the params, the output and the second
/// target.
const MATTE_LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::compute(0, LayoutKind::Texture),
    LayoutEntry::compute(1, LayoutKind::Uniform),
    LayoutEntry::compute(
        2,
        LayoutKind::StorageTexture(crate::gpu::WORKING_COLOR_FORMAT),
    ),
    LayoutEntry::compute(3, LayoutKind::Texture),
];
/// What adding a view through the lens to the sums of its mattes binds: its first matte target, the
/// params, its second matte target, the sum before it and the sum written.
const LENS_ADD_LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::compute(0, LayoutKind::Texture),
    LayoutEntry::compute(1, LayoutKind::Uniform),
    LayoutEntry::compute(3, LayoutKind::Texture),
    LayoutEntry::compute(4, LayoutKind::UnfilterableTexture),
    LayoutEntry::compute(5, LayoutKind::StorageTexture(SUM_FORMAT)),
];
/// What adding the last view binds: the add's bindings, but for the output in place of the sum
/// written.
const LENS_LAST_LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::compute(0, LayoutKind::Texture),
    LayoutEntry::compute(1, LayoutKind::Uniform),
    LayoutEntry::compute(
        2,
        LayoutKind::StorageTexture(crate::gpu::WORKING_COLOR_FORMAT),
    ),
    LayoutEntry::compute(3, LayoutKind::Texture),
    LayoutEntry::compute(4, LayoutKind::UnfilterableTexture),
];
/// What adding a view through the lens to the sums of its colour binds: its light, the params, the
/// sum of the light before it and the sum written, its displayed colour and the target holding
/// how much that covers, and the same two sums of the displayed colour and of how bright the
/// light is spread.
const LENS_COLOR_ADD_LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::compute(0, LayoutKind::Texture),
    LayoutEntry::compute(1, LayoutKind::Uniform),
    LayoutEntry::compute(4, LayoutKind::UnfilterableTexture),
    LayoutEntry::compute(5, LayoutKind::StorageTexture(SUM_FORMAT)),
    LayoutEntry::compute(6, LayoutKind::Texture),
    LayoutEntry::compute(7, LayoutKind::Texture),
    LayoutEntry::compute(8, LayoutKind::UnfilterableTexture),
    LayoutEntry::compute(9, LayoutKind::StorageTexture(SUM_FORMAT)),
    LayoutEntry::compute(10, LayoutKind::UnfilterableTexture),
    LayoutEntry::compute(11, LayoutKind::StorageTexture(BRIGHT_SUM_FORMAT)),
];
/// What adding the last view's colour binds: the add's bindings, but for the output in place of
/// the sums written.
const LENS_COLOR_LAST_LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::compute(0, LayoutKind::Texture),
    LayoutEntry::compute(1, LayoutKind::Uniform),
    LayoutEntry::compute(
        2,
        LayoutKind::StorageTexture(crate::gpu::WORKING_COLOR_FORMAT),
    ),
    LayoutEntry::compute(4, LayoutKind::UnfilterableTexture),
    LayoutEntry::compute(6, LayoutKind::Texture),
    LayoutEntry::compute(7, LayoutKind::Texture),
    LayoutEntry::compute(8, LayoutKind::UnfilterableTexture),
    LayoutEntry::compute(10, LayoutKind::UnfilterableTexture),
];
/// What drawing the environment behind the scene binds.
const BACKGROUND_LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::staged(0, wgpu::ShaderStages::FRAGMENT, LayoutKind::Uniform),
    LayoutEntry::staged(23, wgpu::ShaderStages::FRAGMENT, LayoutKind::Uniform),
    LayoutEntry::staged(24, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(25, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(26, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
];
/// What drawing into the shadow atlas binds: the vertices, what cuts out masked and blended
/// surfaces, and the views.
const SHADOW_LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::staged(1, VERTEX_FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(2, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(3, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(5, wgpu::ShaderStages::VERTEX, LayoutKind::Uniform),
    LayoutEntry::staged(6, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(7, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(8, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(9, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(10, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(15, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(20, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(28, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(29, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
    LayoutEntry::staged(30, wgpu::ShaderStages::VERTEX, LayoutKind::Storage),
    LayoutEntry::staged(31, wgpu::ShaderStages::FRAGMENT, LayoutKind::Storage),
];

const SCENE_3D: RenderProgram = RenderProgram {
    label: "scene-3d",
    shader: SHADER,
    vertex: "vs_main",
    fragment: "fs_main",
    layout: LAYOUT,
};
/// The lit scene's programs by what they draw beside the colour, as [`lit_programs`] picks
/// them: nothing, up to three mattes in a second target, four with a third as well, or, for a view
/// through a lens of a scene with colours already displayed, those split from its light. Each is
/// drawn plain, masked, with a sheen, which only surfaces with one pay for, and both.
static LIT: [[RenderProgram; 4]; 4] = [
    [
        SCENE_3D,
        lit("scene-3d-masked", "fs_masked"),
        lit("scene-3d-sheen", "fs_sheen"),
        lit("scene-3d-masked-sheen", "fs_masked_sheen"),
    ],
    [
        lit("scene-3d-matte", "fs_matte"),
        lit("scene-3d-masked-matte", "fs_masked_matte"),
        lit("scene-3d-matte-sheen", "fs_matte_sheen"),
        lit("scene-3d-masked-matte-sheen", "fs_masked_matte_sheen"),
    ],
    [
        lit("scene-3d-mattes", "fs_mattes"),
        lit("scene-3d-masked-mattes", "fs_masked_mattes"),
        lit("scene-3d-mattes-sheen", "fs_mattes_sheen"),
        lit("scene-3d-masked-mattes-sheen", "fs_masked_mattes_sheen"),
    ],
    [
        lit("scene-3d-split", "fs_split"),
        lit("scene-3d-masked-split", "fs_masked_split"),
        lit("scene-3d-split-sheen", "fs_split_sheen"),
        lit("scene-3d-masked-split-sheen", "fs_masked_split_sheen"),
    ],
];

const fn lit(label: &'static str, fragment: &'static str) -> RenderProgram {
    RenderProgram {
        label,
        fragment,
        ..SCENE_3D
    }
}
const SCENE_3D_SHADOW: RenderProgram = RenderProgram {
    label: "scene-3d-shadow",
    shader: SHADER,
    vertex: "vs_shadow",
    fragment: "fs_shadow",
    layout: SHADOW_LAYOUT,
};
const SCENE_3D_BACKGROUND: RenderProgram = RenderProgram {
    label: "scene-3d-background",
    shader: SHADER,
    vertex: "vs_background",
    fragment: "fs_background",
    layout: BACKGROUND_LAYOUT,
};
const SCENE_3D_BACKGROUND_SPLIT: RenderProgram = RenderProgram {
    label: "scene-3d-background-split",
    fragment: "fs_background_split",
    ..SCENE_3D_BACKGROUND
};
const SCENE_3D_DEPTH: RenderProgram = RenderProgram {
    label: "scene-3d-depth",
    shader: SHADER,
    vertex: "vs_main",
    fragment: "fs_depth",
    layout: DATA_LAYOUT,
};
const SCENE_3D_NORMAL: RenderProgram = RenderProgram {
    label: "scene-3d-normal",
    shader: SHADER,
    vertex: "vs_main",
    fragment: "fs_normal",
    layout: DATA_LAYOUT,
};
const SCENE_3D_LIGHT: RenderProgram = RenderProgram {
    label: "scene-3d-light",
    shader: SHADER,
    vertex: "vs_main",
    fragment: "fs_light",
    layout: SHADED_DATA_LAYOUT,
};
const SCENE_3D_ALBEDO: RenderProgram = RenderProgram {
    label: "scene-3d-albedo",
    fragment: "fs_albedo",
    ..SCENE_3D_LIGHT
};

/// What a surface shader's programs bind beside their namesakes': the frame's `lumen` globals
/// and the material's uniforms.
const SURFACE_BINDINGS: [LayoutEntry; 2] = [
    LayoutEntry::staged(36, wgpu::ShaderStages::FRAGMENT, LayoutKind::Uniform),
    LayoutEntry::staged(37, wgpu::ShaderStages::FRAGMENT, LayoutKind::Uniform),
];
/// The maps a surface shader's data and shadow programs read beyond their namesakes', since the
/// shader may read any of the surface: metalness and roughness, normals, glow and the raster
/// metalness in the occlusion slot.
const SURFACE_MAPS: [LayoutEntry; 6] = [
    LayoutEntry::staged(11, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(13, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(14, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(16, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(18, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
    LayoutEntry::staged(19, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
];
/// What a surface shader's shadow program reads beyond the maps: the globals, for the render's
/// camera, and the normal map.
const SURFACE_SHADOW_EXTRA: [LayoutEntry; 3] = [
    LayoutEntry::staged(0, VERTEX_FRAGMENT, LayoutKind::Uniform),
    LayoutEntry::staged(12, wgpu::ShaderStages::FRAGMENT, LayoutKind::Texture),
    LayoutEntry::staged(17, wgpu::ShaderStages::FRAGMENT, LayoutKind::Sampler),
];

/// `parts` joined into one layout of `N` entries.
const fn joined<const N: usize>(parts: &[&[LayoutEntry]]) -> [LayoutEntry; N] {
    let mut out = [SURFACE_BINDINGS[0]; N];
    let (mut part, mut at) = (0, 0);
    while part < parts.len() {
        let mut entry = 0;
        while entry < parts[part].len() {
            out[at] = parts[part][entry];
            (entry, at) = (entry + 1, at + 1);
        }
        part += 1;
    }
    assert!(at == N, "the parts fill the layout");
    out
}

const SURFACE_LAYOUT: [LayoutEntry; LAYOUT.len() + 2] = joined(&[LAYOUT, &SURFACE_BINDINGS]);
const SURFACE_DATA_LAYOUT: [LayoutEntry; DATA_LAYOUT.len() + 8] =
    joined(&[DATA_LAYOUT, &SURFACE_MAPS, &SURFACE_BINDINGS]);
const SURFACE_SHADED_DATA_LAYOUT: [LayoutEntry; SHADED_DATA_LAYOUT.len() + 2] =
    joined(&[SHADED_DATA_LAYOUT, &SURFACE_BINDINGS]);
const SURFACE_SHADOW_LAYOUT: [LayoutEntry; SHADOW_LAYOUT.len() + 11] = joined(&[
    SHADOW_LAYOUT,
    &SURFACE_SHADOW_EXTRA,
    &SURFACE_MAPS,
    &SURFACE_BINDINGS,
]);

/// The programs drawing surfaces with a surface shader, each its namesake in [`LIT`] with the
/// shader run on the surface, by the same rows, plain and masked. Each shader builds them from its
/// own module, so they name no source.
static SURFACE_LIT: [[RenderProgram; 2]; 4] = [
    [
        surface("scene-3d-surface", "fs_surface"),
        surface("scene-3d-surface-masked", "fs_surface_masked"),
    ],
    [
        surface("scene-3d-surface-matte", "fs_surface_matte"),
        surface("scene-3d-surface-masked-matte", "fs_surface_masked_matte"),
    ],
    [
        surface("scene-3d-surface-mattes", "fs_surface_mattes"),
        surface("scene-3d-surface-masked-mattes", "fs_surface_masked_mattes"),
    ],
    [
        surface("scene-3d-surface-split", "fs_surface_split"),
        surface("scene-3d-surface-masked-split", "fs_surface_masked_split"),
    ],
];
const SURFACE_SHADOW: RenderProgram = RenderProgram {
    vertex: "vs_surface_shadow",
    layout: &SURFACE_SHADOW_LAYOUT,
    ..surface("scene-3d-surface-shadow", "fs_surface_shadow")
};
const SURFACE_DEPTH: RenderProgram = RenderProgram {
    layout: &SURFACE_DATA_LAYOUT,
    ..surface("scene-3d-surface-depth", "fs_surface_depth")
};
const SURFACE_NORMAL: RenderProgram = RenderProgram {
    layout: &SURFACE_DATA_LAYOUT,
    ..surface("scene-3d-surface-normal", "fs_surface_normal")
};
const SURFACE_LIGHT: RenderProgram = RenderProgram {
    layout: &SURFACE_SHADED_DATA_LAYOUT,
    ..surface("scene-3d-surface-light", "fs_surface_light")
};
const SURFACE_ALBEDO: RenderProgram = RenderProgram {
    layout: &SURFACE_SHADED_DATA_LAYOUT,
    ..surface("scene-3d-surface-albedo", "fs_surface_albedo")
};

const fn surface(label: &'static str, fragment: &'static str) -> RenderProgram {
    RenderProgram {
        label,
        shader: "",
        vertex: "vs_surface",
        fragment,
        layout: &SURFACE_LAYOUT,
    }
}

const SCENE_3D_DEPTH_STORE: ComputeProgram =
    ComputeProgram::spatial("scene-3d-depth-store", DEPTH_SHADER);
const SCENE_3D_OCCLUSION: [ComputeProgram; 2] = [
    ComputeProgram {
        label: "scene-3d-occlusion",
        shader: OCCLUSION_SHADER,
        entry: "cs_occlusion",
        layout: OCCLUSION_LAYOUT,
    },
    ComputeProgram {
        label: "scene-3d-occlusion-filter",
        shader: OCCLUSION_SHADER,
        entry: "cs_filter",
        layout: OCCLUSION_LAYOUT,
    },
];
const SCENE_3D_RESOLVE: ComputeProgram = ComputeProgram {
    entry: "cs_color",
    ..ComputeProgram::spatial("scene-3d-resolve", RESOLVE_SHADER)
};
const SCENE_3D_MATTE_RESOLVE: ComputeProgram = ComputeProgram {
    label: "scene-3d-matte-resolve",
    shader: RESOLVE_SHADER,
    entry: "cs_matte",
    layout: MATTE_LAYOUT,
};
/// Adding a view through the lens to the sums, and adding the last into the output, for colour and
/// for mattes.
const LENS_COLOR: [ComputeProgram; 2] = [
    ComputeProgram {
        label: "scene-3d-lens-color-add",
        shader: RESOLVE_SHADER,
        entry: "cs_color_add",
        layout: LENS_COLOR_ADD_LAYOUT,
    },
    ComputeProgram {
        label: "scene-3d-lens-color-last",
        shader: RESOLVE_SHADER,
        entry: "cs_color_last",
        layout: LENS_COLOR_LAST_LAYOUT,
    },
];
const LENS_MATTE: [ComputeProgram; 2] = [
    ComputeProgram {
        label: "scene-3d-lens-matte-add",
        shader: RESOLVE_SHADER,
        entry: "cs_matte_add",
        layout: LENS_ADD_LAYOUT,
    },
    ComputeProgram {
        label: "scene-3d-lens-matte-last",
        shader: RESOLVE_SHADER,
        entry: "cs_matte_last",
        layout: LENS_LAST_LAYOUT,
    },
];

const CLAMP_SAMPLER: u64 = 0x3d00_0001;
const NEAREST_SAMPLER: u64 = 0x3d00_0006;
const SHADOW_SAMPLER: u64 = 0x3d00_0002;
const ENVIRONMENT_SAMPLER: u64 = 0x3d00_0003;
/// Map samplers' keys are this with their settings in the low byte.
const MAP_SAMPLERS: u64 = 0x3d01_0000;

pub(crate) const FLAG_UNLIT: u32 = 1;
pub(crate) const FLAG_BLEND: u32 = 2;
pub(crate) const FLAG_MIRRORED: u32 = 4;
/// The bound texture is the object's raster.
pub(crate) const FLAG_RASTER: u32 = 8;
pub(crate) const FLAG_MASK: u32 = 16;
pub(crate) const FLAG_SKINNED: u32 = 32;
pub(crate) const FLAG_FLAT_NORMALS: u32 = 64;
pub(crate) const FLAG_BASE_COLOR_MAP: u32 = 128;
pub(crate) const FLAG_METALLIC_ROUGHNESS_MAP: u32 = 256;
pub(crate) const FLAG_NORMAL_MAP: u32 = 512;
pub(crate) const FLAG_EMISSIVE_MAP: u32 = 1024;
pub(crate) const FLAG_OCCLUSION_MAP: u32 = 2048;
pub(crate) const FLAG_RECEIVE_SHADOWS: u32 = 4096;
pub(crate) const FLAG_SHADOW_CATCHER: u32 = 8192;
pub(crate) const FLAG_VERTEX_COLORS: u32 = 16384;
/// The object's maps read through its rows of the map coordinates table.
pub(crate) const FLAG_MAP_UVS: u32 = 32768;
/// The object draws only its `part` of the textured quad.
pub(crate) const FLAG_PART: u32 = 65536;
/// The object's raster is projected from its row of the projector table.
pub(crate) const FLAG_PROJECTED: u32 = 131072;
pub(crate) const FLAG_SHEEN_COLOR_MAP: u32 = 262144;
pub(crate) const FLAG_SHEEN_ROUGHNESS_MAP: u32 = 524288;
/// The object has a material_3d's roughness, metallic or normal map.
pub(crate) const FLAG_ROUGHNESS_RASTER: u32 = 1048576;
pub(crate) const FLAG_METALLIC_RASTER: u32 = 2097152;
pub(crate) const FLAG_NORMAL_RASTER: u32 = 4194304;
pub(crate) const LIGHT_DIRECTIONAL: u32 = 0;
pub(crate) const LIGHT_POINT: u32 = 1;
pub(crate) const LIGHT_SPOT: u32 = 2;
pub(crate) const LIGHT_RECT: u32 = 3;

/// Keep in sync with `Globals` in `scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Globals", source = SHADER)]
pub(crate) struct GpuGlobals {
    pub(crate) view_proj: [[f32; 4]; 4],
    pub(crate) camera_position: [f32; 3],
    pub(crate) light_count: u32,
    pub(crate) camera_back: [f32; 3],
    pub(crate) orthographic: u32,
    pub(crate) ambient: [f32; 3],
    pub(crate) environment: f32,
    pub(crate) fog_color: [f32; 3],
    pub(crate) fog_density: f32,
    pub(crate) tone_mapping: u32,
    pub(crate) exposure: f32,
    pub(crate) supersample: u32,
    /// Rect lights, which follow the others in the light table.
    pub(crate) rect_lights: u32,
    pub(crate) camera_right: [f32; 3],
    pub(crate) depth_near: f32,
    pub(crate) camera_up: [f32; 3],
    pub(crate) depth_far: f32,
}

/// The `lumen` globals a surface shader reads.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "SurfaceGlobals", source = super::surface_shader::SURFACE_PRELUDE)]
struct SurfaceGlobals {
    time: f32,
    frame: u32,
    resolution: [f32; 2],
}

/// What runs drawn with a surface shader bind beside the scene shader's: the frame's `lumen`
/// globals and each of the scene's surface shaders' uniforms.
struct SurfaceDraws<'a> {
    shaders: &'a [SurfaceShader],
    lumen: Option<Res>,
    uniforms: Vec<Res>,
}

impl<'a> SurfaceDraws<'a> {
    /// The bindings of `shaders` for a render of `size`, which a scene without any doesn't
    /// upload.
    fn new(cx: &mut FrameCx<'_>, shaders: &'a [SurfaceShader], size: Size) -> Self {
        let lumen = (!shaders.is_empty()).then(|| {
            let expr = cx.expr();
            let globals = SurfaceGlobals {
                time: expr.time_seconds() as f32,
                frame: expr.frame as u32,
                resolution: [size.width as f32, size.height as f32],
            };
            cx.rec.uniform(&globals)
        });
        let uniforms = shaders
            .iter()
            .map(|shader| cx.rec.uniform_bytes(&shader.uniforms))
            .collect();
        Self {
            shaders,
            lumen,
            uniforms,
        }
    }

    /// `program` built from surface shader `index`'s module.
    fn program(
        &self,
        cx: &mut FrameCx<'_>,
        index: u32,
        program: &RenderProgram,
        target: RenderTargetSpec,
    ) -> crate::Result<lumen_gpu::ProgramRef> {
        let shader = &self.shaders[index as usize];
        cx.dynamic_render_program(
            (shader.material, Material3d::KIND),
            program,
            &shader.shader,
            target,
        )
    }

    /// What a run drawn with surface shader `index` binds beside the rest.
    fn bindings(&self, index: u32) -> [(u32, Res); 2] {
        [
            (36, self.lumen.expect("a scene with surface shaders")),
            (37, self.uniforms[index as usize]),
        ]
    }
}

/// Keep in sync with `Environment` in `scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Environment", source = SHADER)]
pub(crate) struct GpuEnvironment {
    pub(crate) irradiance: [[f32; 4]; 9],
    pub(crate) clip_to_world: [[f32; 4]; 4],
    pub(crate) turn: [f32; 2],
    pub(crate) roughest: f32,
    pub(crate) background_blur: f32,
    pub(crate) map: u32,
    pub(crate) tone_mapping: u32,
    pub(crate) occlusion: u32,
    _pad: u32,
    pub(crate) occlusion_view: [[f32; 4]; 4],
    pub(crate) occlusion_back: [f32; 4],
}

/// Keep in sync with `Light` in `scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Light", source = SHADER)]
pub(crate) struct GpuLight {
    pub(crate) position: [f32; 3],
    pub(crate) kind: u32,
    pub(crate) direction: [f32; 3],
    pub(crate) range: f32,
    pub(crate) radiance: [f32; 3],
    pub(crate) cos_outer: f32,
    pub(crate) cos_inner: f32,
    /// The light's first view in the shadow views, or -1 for a light without shadows.
    pub(crate) shadow: i32,
    pub(crate) shadow_softness: f32,
    pub(crate) shadow_distance: f32,
    /// A rect light's [`lumen_3d::Light::half_sides`].
    pub(crate) half_width: [f32; 3],
    _pad0: f32,
    pub(crate) half_height: [f32; 3],
    _pad1: f32,
}

/// Keep in sync with `ShadowView` in `scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "ShadowView", source = SHADER)]
pub(crate) struct GpuShadowView {
    pub(crate) view_proj: [[f32; 4]; 4],
    pub(crate) depth: [f32; 4],
    /// The view's tile as fractions of the atlas: left, top, right and bottom.
    pub(crate) tile: [f32; 4],
    pub(crate) texel: f32,
    pub(crate) perspective: u32,
    _pad: [u32; 2],
}

/// One row of the object table; keep in sync with `Object` in `scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Object", source = SHADER)]
pub(crate) struct GpuObject {
    pub(crate) model: [[f32; 4]; 4],
    /// The columns of the normal matrix, each padded to four floats.
    pub(crate) normal: [[f32; 4]; 3],
    pub(crate) base_color: [f32; 4],
    pub(crate) emissive: [f32; 3],
    pub(crate) metallic: f32,
    pub(crate) roughness: f32,
    pub(crate) flags: u32,
    pub(crate) first_vertex: u32,
    pub(crate) first_index: u32,
    pub(crate) first_joint: u32,
    pub(crate) alpha_cutoff: f32,
    pub(crate) normal_scale: f32,
    pub(crate) occlusion_strength: f32,
    /// Where the mesh's vertex extras start in its vertex data, in words, or `u32::MAX` for a
    /// mesh without any.
    pub(crate) extras: u32,
    /// Where the object's morph target displacements start in its mesh's vertex data, in words.
    pub(crate) first_delta: u32,
    /// The mesh vertex whose displacements come first.
    pub(crate) morph_vertex: u32,
    /// 0 for an object without morph targets.
    pub(crate) morph_targets: u32,
    pub(crate) first_weight: u32,
    /// Where the object's seven rows of the map coordinates table start.
    pub(crate) first_map_uv: u32,
    pub(crate) unlit_shadows: f32,
    /// The channel of the mattes the object's coverage goes to, or [`NO_MATTE`].
    pub(crate) matte: u32,
    /// The object's row of the projector table, with [`FLAG_PROJECTED`]; 0 otherwise.
    pub(crate) projector: u32,
    /// The index of the copy the object is, or [`COPY_FROM_LIST`] for its instances' own.
    pub(crate) copy: u32,
    _pad: [u32; 2],
    /// [`Object::part`]'s edges, or the whole quad's.
    pub(crate) part: [f32; 4],
    /// The sheen's colour, then its roughness.
    pub(crate) sheen: [f32; 4],
}

/// One row of the projector table; keep in sync with `Projector` in `scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Projector", source = SHADER)]
pub(crate) struct GpuProjector {
    /// World to the projector's clip space, whose X and Y span its texture from -1 to 1.
    pub(crate) view_proj: [[f32; 4]; 4],
    pub(crate) position: [f32; 3],
    pub(crate) orthographic: u32,
    /// The projector's +Z axis in world space, back towards it.
    pub(crate) back: [f32; 3],
    /// The projector's view in the shadow views, or -1 for a projector without occlusion.
    pub(crate) shadow: i32,
}

/// One map's row of the map coordinates table; keep in sync with `MapUv` in `scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "MapUv", source = SHADER)]
pub(crate) struct GpuMapUv {
    /// The transform's first row, then the set of texture coordinates it reads.
    pub(crate) first: [f32; 4],
    pub(crate) second: [f32; 4],
}

/// Keep in sync with `Run` in `scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Run", source = SHADER)]
pub(crate) struct GpuRun {
    pub(crate) first: u32,
    pub(crate) count: u32,
    pub(crate) base: u32,
    /// Where the run's copies start in the instance buffer, or [`NO_INSTANCES`] for a run of
    /// objects drawn once.
    pub(crate) first_instance: u32,
    /// What places a run's copies.
    pub(crate) parent: [[f32; 4]; 4],
    /// The shadow views each object or copy is drawn into, one draw instance each.
    pub(crate) views: u32,
    _pad: [u32; 3],
}

pub(crate) const NO_INSTANCES: u32 = u32::MAX;
pub(crate) const NO_MATTE: u32 = u32::MAX;
/// An object whose copies are drawn from a list, which gives each its index.
const COPY_FROM_LIST: u32 = u32::MAX;

/// One copy's row of an instance buffer, 64 bytes; keep in sync with `Instance` in `scene.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Instance", source = SHADER)]
pub(crate) struct GpuInstance {
    /// The rows of the copy's placement, which is affine.
    pub(crate) rows: [[f32; 4]; 3],
    /// The linear colour that multiplies the copy's base colour and emissive light; white leaves
    /// them as they are.
    pub(crate) tint: [f32; 3],
    /// The copy's index among those its `instance_3d` places, or a particle's slot.
    pub(crate) copy: u32,
}

/// The rows of `placements`' instance buffer.
fn gpu_instances(placements: &super::collect::Placements) -> Vec<GpuInstance> {
    placements
        .matrices()
        .iter()
        .enumerate()
        .map(|(index, placement)| {
            let rows = placement.transpose();
            GpuInstance {
                rows: [rows.x_axis, rows.y_axis, rows.z_axis].map(Into::into),
                tint: placements.tint(index),
                copy: placements.copy(index),
            }
        })
        .collect()
}

/// Keep in sync with `Params` in `resolve.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Params", source = RESOLVE_SHADER)]
struct ResolveParams {
    supersample: u32,
    second: u32,
    first: u32,
    weight: f32,
    tone_mapping: u32,
    split: u32,
    _pad: [u32; 2],
}

impl ResolveParams {
    /// A pinhole's one view, with the `second` matte target when one is drawn.
    fn pinhole(supersample: u32, second: bool) -> Self {
        Self {
            supersample,
            second: u32::from(second),
            first: 1,
            weight: 1.0,
            tone_mapping: 0,
            split: 0,
            _pad: [0; 2],
        }
    }
}

/// Keep in sync with `Params` in `depth.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Params", source = DEPTH_SHADER)]
struct DepthParams {
    drawn: u32,
    _pad: [u32; 3],
}

/// Keep in sync with `Params` in `occlusion.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Params", source = OCCLUSION_SHADER)]
struct OcclusionParams {
    clip_to_world: [[f32; 4]; 4],
    right: [f32; 3],
    radius: f32,
    up: [f32; 3],
    strength: f32,
    back: [f32; 3],
    orthographic: u32,
    position: [f32; 3],
    scale: f32,
}

fn spec(depth: DepthTest, cull: Option<wgpu::Face>) -> RenderTargetSpec {
    RenderTargetSpec {
        format: Some(COLOR_FORMAT),
        blend: wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        depth: Some(depth),
        cull,
        extra_targets: 0,
    }
}

/// The programs drawing the lit scene and its masked surfaces with `names` mattes, split for a view
/// through a lens when `split` is set, those of surfaces with a sheen when `sheen` is set, and the
/// targets they draw into beside the colour: one for up to three names and two for four, or, split,
/// two for the displayed colour and one more for any mattes.
fn lit_programs(
    names: usize,
    split: bool,
    sheen: bool,
) -> (&'static RenderProgram, &'static RenderProgram, u32) {
    let (row, extra_targets) = lit_row(names, split);
    let column = 2 * usize::from(sheen);
    (&LIT[row][column], &LIT[row][column + 1], extra_targets)
}

/// The row of [`LIT`] drawing `names` mattes, split when `split` is set, and its extra targets.
fn lit_row(names: usize, split: bool) -> (usize, u32) {
    match (split, names) {
        (false, 0) => (0, 0),
        (false, 1..=3) => (1, 1),
        (false, _) => (2, 2),
        (true, 0) => (3, 2),
        (true, _) => (3, 3),
    }
}

/// Whether `scene` drawn with `params` shows colour that skips tone mapping, which a view through
/// a lens draws apart from its light: fog, rasters shown unlit, unlit surfaces that shadows darken
/// or that the neutral tone mapping leaves as they are, and shadow catchers.
fn shows_displayed_color(
    scene: &lumen_3d::Scene<GpuMesh, TexRef>,
    params: &super::Render3dParams,
) -> bool {
    params.fog_density > 0.0
        || scene.objects.iter().any(|object| {
            let surface = &object.surface;
            surface.shadow_catcher
                || surface.unlit
                    && (surface.texture.is_some()
                        || params.tone_mapping == super::ToneMapping::Neutral
                        || surface.unlit_shadows > 0.0 && surface.receive_shadows)
        })
}

/// [`lit_programs`] for surfaces with a surface shader, which have no sheen.
fn surface_lit_programs(names: usize, split: bool) -> &'static [RenderProgram; 2] {
    &SURFACE_LIT[lit_row(names, split).0]
}

/// The background goes under what the scene drew, showing through as much as it leaves
/// uncovered.
fn background_spec() -> RenderTargetSpec {
    let under = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    RenderTargetSpec::flat(
        COLOR_FORMAT,
        wgpu::BlendState {
            color: under,
            alpha: under,
        },
    )
}

/// The background under a split view's three targets, whose alphas match.
fn split_background_spec() -> RenderTargetSpec {
    RenderTargetSpec {
        extra_targets: 2,
        ..background_spec()
    }
}

/// The programs drawing `output`, without and with a surface shader, unless it is drawn lit, as
/// colour and mattes are.
fn data_program(output: Render3dOutput) -> Option<[&'static RenderProgram; 2]> {
    match output {
        Render3dOutput::Color | Render3dOutput::Matte => None,
        Render3dOutput::Depth => Some([&SCENE_3D_DEPTH, &SURFACE_DEPTH]),
        Render3dOutput::Normal => Some([&SCENE_3D_NORMAL, &SURFACE_NORMAL]),
        Render3dOutput::Light => Some([&SCENE_3D_LIGHT, &SURFACE_LIGHT]),
        Render3dOutput::Albedo => Some([&SCENE_3D_ALBEDO, &SURFACE_ALBEDO]),
    }
}

/// What lights `scene`: its lights, or none where an environment map lights a scene without
/// lights in place of the default ones, as `lit_by_map` says one does.
fn scene_lighting(scene: &lumen_3d::Scene<GpuMesh, TexRef>, lit_by_map: bool) -> Lighting {
    if lit_by_map && scene.lights.is_empty() {
        no_lighting()
    } else {
        Lighting::of(&scene.lights)
    }
}

fn no_lighting() -> Lighting {
    Lighting {
        direct: Vec::new(),
        ambient: lumen_3d::glam::Vec3::ZERO,
    }
}

/// Whether drawing `scene` needs its objects' bounds in the world, which only the shadows of its
/// lights and projectors need.
fn needs_bounds(scene: &lumen_3d::Scene<GpuMesh, TexRef>) -> bool {
    scene.lights.iter().any(|light| light.shadow.is_some())
        || scene.objects.iter().any(|object| {
            object
                .surface
                .projector
                .is_some_and(|projector| projector.occlusion)
        })
}

/// Direct lights as the shaders read them, with the shadow atlas they cast into.
struct DirectLights {
    atlas: Option<ShadowAtlas>,
    /// One per light, rect lights last, or one unread for none, since a storage binding can't be
    /// empty.
    lights: Res,
    /// The lights before the rect lights, and the rect lights.
    count: [u32; 2],
}

/// Draws that replace what is behind them, whatever the object's blending: depth and normals,
/// and shadow catchers, so the nearest of overlapping ones shows alone.
fn replace_spec(cull: Option<wgpu::Face>) -> RenderTargetSpec {
    RenderTargetSpec {
        blend: wgpu::BlendState::REPLACE,
        ..spec(DepthTest::Write, cull)
    }
}

/// The faces a run culls seen through `camera`: none for a double-sided one, else those pointing
/// away, which wind clockwise, or counterclockwise when either the object or the camera, but not
/// both, is mirrored.
fn cull(key: &DrawKey<GpuMesh, TexRef>, camera: &Camera) -> Option<wgpu::Face> {
    match (
        key.double_sided,
        key.mirrored != lumen_3d::mirrors(&camera.world),
    ) {
        (true, _) => None,
        (false, false) => Some(wgpu::Face::Back),
        (false, true) => Some(wgpu::Face::Front),
    }
}

/// Programs differing only by blending need a variant apart.
const CATCHER_VARIANT: u64 = 1;

/// Opaque runs test and write depth, blended ones only test it. Single-sided runs cull the faces
/// that point away, which wind clockwise, or counterclockwise once mirrored.
const VARIANTS: [(DepthTest, Option<wgpu::Face>); 6] = [
    (DepthTest::Write, Some(wgpu::Face::Back)),
    (DepthTest::Write, Some(wgpu::Face::Front)),
    (DepthTest::Write, None),
    (DepthTest::Read, Some(wgpu::Face::Back)),
    (DepthTest::Read, Some(wgpu::Face::Front)),
    (DepthTest::Read, None),
];

/// `object`'s row of the object table, adding its maps' rows of the map coordinates table to
/// `map_uvs` when any moves its coordinates or reads the second set, and pointing at its row of
/// the projector table, which holds `projectors`. It is marked mirrored when its faces wind the
/// other way round on screen, as they do when either it or the camera, as `camera_mirrored`
/// says, but not both, is mirrored.
fn gpu_object(
    object: &Object<GpuMesh, TexRef>,
    row: &Row,
    map_uvs: &mut Vec<GpuMapUv>,
    projectors: &[Projector],
    camera_mirrored: bool,
) -> GpuObject {
    let surface = &object.surface;
    let mut flags = 0;
    let projector = surface
        .projector
        .and_then(|projector| projectors.iter().position(|&listed| listed == projector));
    if projector.is_some() {
        flags |= FLAG_PROJECTED;
    }
    let first_map_uv = map_uvs.len() as u32;
    if surface.map_uvs != [MapUv::default(); MAP_SLOTS] {
        flags |= FLAG_MAP_UVS;
        map_uvs.extend(surface.map_uvs.iter().map(|uv| {
            let [first, second] = uv.transform;
            GpuMapUv {
                first: [first[0], first[1], first[2], f32::from(uv.set)],
                second: [second[0], second[1], second[2], 0.0],
            }
        }));
    }
    if surface.vertex_colors {
        flags |= FLAG_VERTEX_COLORS;
    }
    if surface.unlit {
        flags |= FLAG_UNLIT;
    }
    let mut alpha_cutoff = 0.0;
    match surface.blending {
        Blending::Opaque => {}
        Blending::Mask { cutoff } => {
            flags |= FLAG_MASK;
            alpha_cutoff = cutoff;
        }
        Blending::Blend => flags |= FLAG_BLEND,
    }
    if object.first_joint.is_some() {
        flags |= FLAG_SKINNED;
    }
    if surface.flat_normals {
        flags |= FLAG_FLAT_NORMALS;
    }
    let maps = &surface.maps;
    for (map, flag) in [
        (&maps.base_color, FLAG_BASE_COLOR_MAP),
        (&maps.metallic_roughness, FLAG_METALLIC_ROUGHNESS_MAP),
        (&maps.normal, FLAG_NORMAL_MAP),
        (&maps.emissive, FLAG_EMISSIVE_MAP),
        (&maps.occlusion, FLAG_OCCLUSION_MAP),
        (&maps.sheen_color, FLAG_SHEEN_COLOR_MAP),
        (&maps.sheen_roughness, FLAG_SHEEN_ROUGHNESS_MAP),
    ] {
        if map.is_some() {
            flags |= flag;
        }
    }
    let rasters = &surface.raster_maps;
    for (raster, flag) in [
        (rasters.roughness, FLAG_ROUGHNESS_RASTER),
        (rasters.metallic, FLAG_METALLIC_RASTER),
        (rasters.normal, FLAG_NORMAL_RASTER),
    ] {
        if raster.is_some() {
            flags |= flag;
        }
    }
    if object.mirrored() != camera_mirrored {
        flags |= FLAG_MIRRORED;
    }
    if surface.receive_shadows {
        flags |= FLAG_RECEIVE_SHADOWS;
    }
    if surface.shadow_catcher {
        flags |= FLAG_SHADOW_CATCHER | FLAG_RECEIVE_SHADOWS;
    }
    if surface.texture.is_some() {
        flags |= FLAG_RASTER;
    }
    if object.part.is_some() {
        flags |= FLAG_PART;
    }
    let normal = row.normal;
    GpuObject {
        model: object.world.to_cols_array_2d(),
        normal: [normal.x_axis, normal.y_axis, normal.z_axis].map(|axis| axis.extend(0.0).into()),
        base_color: surface.base_color,
        emissive: surface.emissive,
        metallic: surface.metallic,
        roughness: surface.roughness,
        flags,
        first_vertex: row.first_vertex,
        first_index: object.first_index,
        first_joint: object.first_joint.unwrap_or(0),
        alpha_cutoff,
        normal_scale: surface.normal_scale,
        occlusion_strength: surface.occlusion_strength,
        extras: object.mesh.extras.unwrap_or(u32::MAX),
        first_delta: object.morph.map_or(0, |(morph, _)| {
            object.mesh.morphs + morph.first_delta * MORPH_DELTA_WORDS
        }),
        morph_vertex: object.morph.map_or(0, |(morph, _)| morph.first_vertex),
        morph_targets: object.morph.map_or(0, |(morph, _)| morph.targets),
        first_weight: object.morph.map_or(0, |(_, weight)| weight),
        first_map_uv,
        unlit_shadows: surface.unlit_shadows,
        matte: object.matte.map_or(NO_MATTE, u32::from),
        projector: projector.unwrap_or(0) as u32,
        copy: object.copy.unwrap_or(if object.instanced.is_some() {
            COPY_FROM_LIST
        } else {
            0
        }),
        _pad: [0; 2],
        part: object.part.unwrap_or([0.0, 0.0, 1.0, 1.0]),
        sheen: [
            surface.sheen_color[0],
            surface.sheen_color[1],
            surface.sheen_color[2],
            surface.sheen_roughness,
        ],
    }
}

/// The distinct projectors of the objects `draws` draws, in the order they are first drawn.
fn projectors(
    objects: &[Object<GpuMesh, TexRef>],
    draws: &Draws<GpuMesh, TexRef>,
) -> Result<Vec<Projector>, String> {
    let mut projectors: Vec<Projector> = Vec::new();
    let projected = draws
        .rows
        .iter()
        .filter_map(|row| objects[row.object].surface.projector);
    for projector in projected {
        if projectors.contains(&projector) {
            continue;
        }
        if projectors.len() == MAX_PROJECTORS {
            return Err(format!(
                "the scene's materials project textures from more than {MAX_PROJECTORS} \
                 projectors"
            ));
        }
        projectors.push(projector);
    }
    Ok(projectors)
}

/// `projector`'s row of the projector table, whose occlusion reads shadow view `shadow`.
fn gpu_projector(projector: &Projector, shadow: Option<u32>) -> GpuProjector {
    let camera = &projector.camera;
    GpuProjector {
        view_proj: (camera.projection_matrix(projector.aspect) * camera.view()).to_cols_array_2d(),
        position: camera.position().into(),
        orthographic: u32::from(matches!(camera.projection, Projection::Orthographic { .. })),
        back: camera.back().into(),
        shadow: shadow.map_or(-1, |view| view as i32),
    }
}

/// The words of one [`lumen_3d::MorphDelta`].
pub(crate) const MORPH_DELTA_WORDS: u32 = (size_of::<lumen_3d::MorphDelta>() / 4) as u32;

fn sampler_key(sampler: &Sampler) -> u64 {
    let wrap = |wrap: Wrap| match wrap {
        Wrap::Repeat => 0,
        Wrap::MirroredRepeat => 1,
        Wrap::ClampToEdge => 2,
    };
    let filter = |filter: Filter| match filter {
        Filter::Nearest => 0,
        Filter::Linear => 1,
    };
    let mipmap = sampler.mipmap.map_or(0, |mipmap| 1 + filter(mipmap));
    MAP_SAMPLERS
        | wrap(sampler.wrap_u)
        | wrap(sampler.wrap_v) << 2
        | filter(sampler.mag) << 4
        | filter(sampler.min) << 5
        | mipmap << 6
}

fn sampler_descriptor(sampler: &Sampler) -> wgpu::SamplerDescriptor<'static> {
    let wrap = |wrap: Wrap| match wrap {
        Wrap::Repeat => wgpu::AddressMode::Repeat,
        Wrap::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
        Wrap::ClampToEdge => wgpu::AddressMode::ClampToEdge,
    };
    let filter = |filter: Filter| match filter {
        Filter::Nearest => wgpu::FilterMode::Nearest,
        Filter::Linear => wgpu::FilterMode::Linear,
    };
    wgpu::SamplerDescriptor {
        label: Some("lumen 3d map sampler"),
        address_mode_u: wrap(sampler.wrap_u),
        address_mode_v: wrap(sampler.wrap_v),
        mag_filter: filter(sampler.mag),
        min_filter: filter(sampler.min),
        mipmap_filter: match sampler.mipmap {
            Some(Filter::Linear) => wgpu::MipmapFilterMode::Linear,
            _ => wgpu::MipmapFilterMode::Nearest,
        },
        // Without mipmapping, only the full-size level is read.
        lod_max_clamp: if sampler.mipmap.is_some() { 32.0 } else { 0.0 },
        ..wgpu::SamplerDescriptor::default()
    }
}

/// `light`, whose shadows start at `shadow` among the shadow views, if it has any.
fn gpu_light(light: &lumen_3d::Light, shadow: Option<u32>) -> GpuLight {
    let [half_width, half_height] = light.half_sides();
    GpuLight {
        position: light.position.into(),
        kind: match light.kind {
            LightKind::Directional => LIGHT_DIRECTIONAL,
            LightKind::Point => LIGHT_POINT,
            LightKind::Spot => LIGHT_SPOT,
            LightKind::Rect => LIGHT_RECT,
            LightKind::Ambient => unreachable!("ambient light is summed, not drawn"),
        },
        direction: light.direction.into(),
        range: light.range,
        radiance: light.radiance.into(),
        cos_outer: light.cos_outer,
        cos_inner: light.cos_inner,
        shadow: shadow.map_or(-1, |view| view as i32),
        shadow_softness: light.shadow.map_or(0.0, |shadow| shadow.softness),
        shadow_distance: light.shadow.map_or(0.0, |shadow| shadow.distance),
        half_width: half_width.into(),
        _pad0: 0.0,
        half_height: half_height.into(),
        _pad1: 0.0,
    }
}

fn gpu_shadow_views(atlas: &ShadowAtlas) -> Vec<GpuShadowView> {
    atlas
        .views
        .iter()
        .enumerate()
        .map(|(index, view)| GpuShadowView {
            view_proj: view.view_proj.to_cols_array_2d(),
            depth: view.depth.into(),
            tile: atlas.tile_rect(index),
            texel: view.texel,
            perspective: u32::from(view.perspective),
            _pad: [0; 2],
        })
        .collect()
}

/// The shadow views of `lights` and `projectors` over the objects `draws` draws, when any of them
/// casts shadows. Unlit surfaces that take no shadows of their own receive them when
/// `unlit_receive`, as in the light output, which shades every surface.
#[allow(clippy::too_many_arguments, reason = "what the atlas is fitted to")]
fn shadow_atlas(
    objects: &[Object<GpuMesh, TexRef>],
    draws: &Draws<GpuMesh, TexRef>,
    lights: &[lumen_3d::Light],
    projectors: &[Projector],
    camera: &Camera,
    aspect: f32,
    max_side: u32,
    unlit_receive: bool,
) -> Option<ShadowAtlas> {
    if !draws.runs.iter().any(|run| run.key.cast_shadows) {
        return None;
    }
    let (mut casters, mut receivers) = (Bounds::EMPTY, Bounds::EMPTY);
    for object in draws.rows.iter().map(|row| &objects[row.object]) {
        let surface = &object.surface;
        if surface.cast_shadows && !surface.shadow_catcher {
            casters = casters.union(object.bounds);
        }
        if (surface.receive_shadows
            && (!surface.unlit || unlit_receive || surface.unlit_shadows > 0.0))
            || surface.shadow_catcher
        {
            receivers = receivers.union(object.bounds);
        }
    }
    ShadowAtlas::plan(
        lights, projectors, camera, aspect, casters, receivers, max_side,
    )
}

pub(super) fn render_error(node_id: crate::node::NodeId, details: String) -> LumenError {
    RenderError::evaluating::<Render3d>(node_id, details).into()
}

/// What `build` builds, with the scene shader's rect-light shading when `rect_lights`, which
/// other scenes' programs leave out.
fn lit_program(
    cx: &mut FrameCx<'_>,
    rect_lights: bool,
    build: impl FnOnce(&mut FrameCx<'_>) -> crate::Result<lumen_gpu::ProgramRef>,
) -> crate::Result<lumen_gpu::ProgramRef> {
    if !rect_lights {
        return build(cx);
    }
    let blend = cx.composition().blend_space();
    cx.rec.set_overrides(blend.rect_light_overrides());
    let built = build(cx);
    cx.rec.set_overrides(blend.pipeline_overrides());
    built
}

/// Whether `flag` may be on at some frame.
fn may(flag: &Deferred<bool>) -> bool {
    !matches!(flag, Deferred::Value(false))
}

/// Builds the program drawing shadow maps, when `light` may cast shadows.
pub(crate) fn light_programs(light: &Light3d, programs: &mut Programs<'_>) -> crate::Result<()> {
    if may(&light.params.cast_shadows) {
        programs.render(
            &SCENE_3D_SHADOW,
            RenderTargetSpec::depth_only(DepthTest::Write, None),
            0,
        )?;
    }
    Ok(())
}

/// Builds the programs summing the views through `camera`'s lens, and those drawing a view of a
/// scene with displayed colour and no mattes, shadow catchers included, when its `f_stop` may be
/// above 0. The views are of a scene with rect lights when `rect_lights`. Views with mattes, masked
/// surfaces and those with a sheen build theirs when first drawn.
pub(crate) fn lens_programs(
    camera: &super::Camera3d,
    rect_lights: bool,
    programs: &mut Programs<'_>,
) -> crate::Result<()> {
    if lens_may_open(camera) {
        for program in LENS_COLOR.iter().chain(&LENS_MATTE) {
            programs.compute(program)?;
        }
        let (split, _, extra_targets) = lit_programs(0, true, false);
        let catchers = [Some(wgpu::Face::Back), Some(wgpu::Face::Front), None]
            .map(|cull| (replace_spec(cull), CATCHER_VARIANT));
        let lit = VARIANTS.map(|(depth, cull)| (spec(depth, cull), 0));
        programs.lit(rect_lights, |programs| {
            for (target, variant) in lit.into_iter().chain(catchers) {
                let target = RenderTargetSpec {
                    extra_targets,
                    ..target
                };
                programs.render(split, target, variant)?;
            }
            Ok(())
        })?;
        programs.render(&SCENE_3D_BACKGROUND_SPLIT, split_background_spec(), 0)?;
    }
    Ok(())
}

/// Whether `camera`'s `f_stop` may be above 0, opening its lens.
fn lens_may_open(camera: &super::Camera3d) -> bool {
    !matches!(camera.params.f_stop, Deferred::Value(f_stop) if f_stop <= 0.0)
}

/// Builds the programs drawing a surface as a shadow catcher, facing either way or both, when
/// `shadow_catcher` may be on.
pub(crate) fn catcher_programs(
    shadow_catcher: &Deferred<bool>,
    programs: &mut Programs<'_>,
) -> crate::Result<()> {
    if may(shadow_catcher) {
        for cull in [Some(wgpu::Face::Back), Some(wgpu::Face::Front), None] {
            programs.render(&SCENE_3D, replace_spec(cull), CATCHER_VARIANT)?;
        }
    }
    Ok(())
}

/// What the scene nodes a `render_3d` draws hold that its programs depend on.
#[derive(Default)]
struct SceneNodes<'a> {
    /// Materials with a surface shader.
    shaded: Vec<&'a Material3d>,
    /// Every material, for its shadow catcher programs.
    materials: Vec<&'a Material3d>,
    cameras: Vec<&'a super::Camera3d>,
    /// Whether a light may cast shadows.
    shadows: bool,
    rect_lights: bool,
}

impl<'a> SceneNodes<'a> {
    /// The nodes the scene `scene` reaches in `graph`.
    fn of(graph: &'a crate::graph::Graph, scene: NodeId) -> Self {
        let mut nodes = Self::default();
        let mut reached = std::collections::HashSet::new();
        let mut pending = vec![scene];
        while let Some(id) = pending.pop() {
            let Some(node) = graph.nodes.get(&id).filter(|_| reached.insert(id)) else {
                continue;
            };
            match node {
                NodeKind::Material3d(material) => {
                    nodes.materials.push(material);
                    if material.shared.is_some() {
                        nodes.shaded.push(material);
                    }
                }
                NodeKind::Light3d(light) => {
                    nodes.shadows |= may(&light.params.cast_shadows);
                    nodes.rect_lights |=
                        matches!(light.params.light, super::Light3dKindDelegate::Rect);
                }
                NodeKind::Camera3d(camera) => nodes.cameras.push(camera),
                _ => {}
            }
            pending.extend(
                node.input_ports()
                    .into_iter()
                    .flatten()
                    .map(|input| input.node),
            );
        }
        nodes
    }

    /// Whether `output`'s programs shade rect lights.
    fn lights_rects(&self, output: Render3dOutput) -> bool {
        self.rect_lights
            && !matches!(
                output,
                Render3dOutput::Depth | Render3dOutput::Normal | Render3dOutput::Albedo
            )
    }

    fn lens(&self) -> bool {
        self.cameras.iter().any(|camera| lens_may_open(camera))
    }
}

/// Builds the programs of the surface shaders of `nodes`' materials: the lit draw's with `mattes`
/// mattes when it is drawn, and split without mattes when a camera's lens may open, as
/// [`lens_programs`] builds them, and those of `data` outputs. The scenes of a clip's templates
/// build theirs when first drawn, as masked surfaces do.
fn surface_programs(
    programs: &mut Programs<'_>,
    nodes: &SceneNodes<'_>,
    mattes: Option<usize>,
    data: &[Render3dOutput],
) -> crate::Result<()> {
    let lens = nodes.lens();
    for material in &nodes.shaded {
        let shader = material.shared.as_deref().expect("a surface shader");
        let at = (material.id, Material3d::KIND);
        let lit = mattes.map(|mattes| (mattes, false));
        let split = (lens && mattes.is_some()).then_some((0, true));
        for (names, split) in lit.into_iter().chain(split) {
            let extra_targets = lit_row(names, split).1;
            programs.lit(nodes.rect_lights, |programs| {
                for (depth, cull) in VARIANTS {
                    let target = RenderTargetSpec {
                        extra_targets,
                        ..spec(depth, cull)
                    };
                    let program = &surface_lit_programs(names, split)[0];
                    programs.dynamic_render(at, program, shader, target)?;
                }
                Ok(())
            })?;
        }
        for &output in data {
            let Some([_, program]) = data_program(output) else {
                continue;
            };
            programs.lit(nodes.lights_rects(output), |programs| {
                for cull in [Some(wgpu::Face::Back), Some(wgpu::Face::Front), None] {
                    programs.dynamic_render(at, program, shader, replace_spec(cull))?;
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// Builds the shadow programs of `nodes`' surface shaders when a light may cast shadows.
fn surface_shadow_programs(
    programs: &mut Programs<'_>,
    nodes: &SceneNodes<'_>,
) -> crate::Result<()> {
    if !nodes.shadows {
        return Ok(());
    }
    for material in &nodes.shaded {
        if may(&material.params.cast_shadows) {
            let shader = material.shared.as_deref().expect("a surface shader");
            let target = RenderTargetSpec::depth_only(DepthTest::Write, None);
            programs.dynamic_render(
                (material.id, Material3d::KIND),
                &SURFACE_SHADOW,
                shader,
                target,
            )?;
        }
    }
    Ok(())
}

impl Render3d {
    /// Builds the programs drawing the scene `nodes` lit and its data outputs, those of a scene
    /// with rect lights with their shading. The cameras and materials of a scene with rect lights
    /// build their plain programs too, which go unused.
    fn lit_programs(
        &self,
        programs: &mut Programs<'_>,
        nodes: &SceneNodes<'_>,
    ) -> crate::Result<()> {
        let reads: Vec<_> = Render3dOutput::of_ports(programs.reads()).collect();
        // Colour and mattes, read together or alone, draw from one lit draw.
        let mattes = match reads.contains(&Render3dOutput::Matte) {
            true => self.params.mattes.0.len(),
            false => 0,
        };
        let color = reads.contains(&Render3dOutput::Color);
        let mut lit = false;
        let mut surface_data = Vec::new();
        for output in reads {
            if let Some([data_program, _]) = data_program(output) {
                programs.lit(nodes.lights_rects(output), |programs| {
                    for cull in [Some(wgpu::Face::Back), Some(wgpu::Face::Front), None] {
                        programs.render(data_program, replace_spec(cull), 0)?;
                    }
                    Ok(())
                })?;
                surface_data.push(output);
                if output == Render3dOutput::Depth {
                    programs.compute(&SCENE_3D_DEPTH_STORE)?;
                }
                continue;
            }
            if std::mem::replace(&mut lit, true) {
                continue;
            }
            #[cfg(not(target_arch = "wasm32"))]
            if color && may(&self.params.path_tracing) && programs.path_traces() {
                programs.compute(&path::program())?;
                programs.compute(&path::SHOW)?;
                // Mattes beside a traced colour are drawn as they are without it.
                if mattes == 0 {
                    continue;
                }
            }
            let (shader, _, extra_targets) = lit_programs(mattes, false, false);
            programs.lit(nodes.rect_lights, |programs| {
                for (depth, cull) in VARIANTS {
                    let target = RenderTargetSpec {
                        extra_targets,
                        ..spec(depth, cull)
                    };
                    programs.render(shader, target, 0)?;
                }
                Ok(())
            })?;
            crate::gpu::mips::programs(programs)?;
            // Mattes read alone resolve no colour and draw no background.
            if color {
                if self.may_occlude() {
                    for program in &SCENE_3D_OCCLUSION {
                        programs.compute(program)?;
                    }
                    for cull in [Some(wgpu::Face::Back), Some(wgpu::Face::Front), None] {
                        programs.render(&SCENE_3D_NORMAL, replace_spec(cull), 0)?;
                    }
                    surface_data.push(Render3dOutput::Normal);
                }
                if self.may_show_background() {
                    programs.render(&SCENE_3D_BACKGROUND, background_spec(), 0)?;
                }
                programs.compute(&SCENE_3D_RESOLVE)?;
            }
            if mattes > 0 {
                programs.compute(&SCENE_3D_MATTE_RESOLVE)?;
            }
        }
        if nodes.rect_lights && lit {
            for camera in &nodes.cameras {
                lens_programs(camera, true, programs)?;
            }
            programs.lit(true, |programs| {
                nodes.materials.iter().try_for_each(|material| {
                    catcher_programs(&material.params.shadow_catcher, programs)
                })
            })?;
        }
        surface_programs(programs, nodes, lit.then_some(mattes), &surface_data)
    }

    /// What the default `output` is: the output the `output` param selects.
    fn default_output(&self) -> Render3dOutput {
        match self.params.output {
            Render3dOutputDelegate::Depth => Render3dOutput::Depth,
            Render3dOutputDelegate::Normal => Render3dOutput::Normal,
            Render3dOutputDelegate::Matte => Render3dOutput::Matte,
            Render3dOutputDelegate::Light => Render3dOutput::Light,
            Render3dOutputDelegate::Albedo => Render3dOutput::Albedo,
            _ => Render3dOutput::Color,
        }
    }

    /// Draws `data`, depth, normals, light or albedo, of `collected`'s objects at `size` with
    /// `data_program`, from [`data_program`]. Light and albedo are shaded as the lit scene is,
    /// light with its lights and shadows, and albedo with the occlusion of its projectors. All but
    /// depth draw transparent where nothing is drawn, as the cleared raster is, and opaque
    /// elsewhere, so they draw straight into it.
    fn record_data(
        &self,
        cx: &mut FrameCx<'_>,
        params: &super::Render3dParams,
        collected: &Collected,
        size: Size,
        data: Render3dOutput,
        [data_program, surface_program]: [&'static RenderProgram; 2],
    ) -> crate::Result<Raster> {
        let shaded = matches!(data, Render3dOutput::Light | Render3dOutput::Albedo);
        let placed;
        let collected = if shaded && needs_bounds(&collected.scene) {
            let mut owned = collected.clone();
            owned.place_bounds();
            placed = owned;
            &placed
        } else {
            collected
        };
        let scene = &collected.scene;
        let camera = scene.camera.unwrap_or_default();
        if data == Render3dOutput::Depth {
            let (near, far) =
                depth_range(&camera, params).map_err(|details| render_error(self.id, details))?;
            if far <= near {
                return Err(render_error(
                    self.id,
                    format!("depth_far ({far}) must be farther than depth_near ({near})"),
                ));
            }
        }
        let draws = Draws::new(&scene.objects, &camera.view())
            .map_err(|error| render_error(self.id, error.to_string()))?;
        let unread = cx.transparent(size).tex;
        let depth_output = data == Render3dOutput::Depth;
        if draws.runs.is_empty() {
            if !depth_output {
                return Ok(cx.transparent(size));
            }
            return store_depth(cx, unread, false, size);
        }
        let aspect = size.width as f32 / size.height.max(1) as f32;
        let lighting = match data {
            Render3dOutput::Light => scene_lighting(scene, !params.environment_map.is_empty()),
            _ => no_lighting(),
        };
        let projectors =
            projectors(&scene.objects, &draws).map_err(|details| render_error(self.id, details))?;
        let direct = shaded.then(|| {
            self.direct_lights(
                cx,
                collected,
                &draws,
                &lighting,
                &projectors,
                &camera,
                aspect,
                data == Render3dOutput::Light,
            )
        });
        let light_count = direct.as_ref().map_or([0; 2], |direct| direct.count);
        let atlas = direct.as_ref().and_then(|direct| direct.atlas.as_ref());
        let globals = cx.rec.uniform(&globals(
            &camera,
            aspect,
            light_count,
            &lighting,
            params,
            [0.0; 4],
            1,
        ));
        let views = atlas.map_or(1, |atlas| atlas.views.len() as u32);
        let tables = Tables::new(cx, collected, &draws, views, (&projectors, atlas))?;
        let surfaces = SurfaceDraws::new(cx, &collected.shaders, size);
        let clamp = clamp_sampler(cx);
        let mut lit_bindings = Vec::new();
        if let Some(direct) = &direct {
            let shadows = shadow_pass(
                cx,
                atlas,
                (&draws, &tables, &surfaces),
                globals,
                unread,
                clamp,
            )?;
            lit_bindings = vec![
                (4, direct.lights),
                (20, shadows.views),
                (21, Res::Tex(shadows.map)),
                (22, Res::Sampler(shadows.sampler)),
            ];
        }
        let target = match depth_output {
            true => cx.rec.acquire(
                size,
                COLOR_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            false => cx.storage_target(size),
        };
        let depth = cx
            .rec
            .acquire(size, DEPTH_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT);
        draw_data(
            cx,
            &camera,
            (&draws, &tables, &surfaces),
            &DataDraw {
                programs: [data_program, surface_program],
                rect_lights: light_count[1] > 0,
                every_map: shaded,
                blended: true,
                globals,
                bindings: &lit_bindings,
                unread,
                clamp,
            },
            [target, depth],
        )?;
        if depth_output {
            return store_depth(cx, target, true, size);
        }
        Ok(Raster {
            tex: target,
            domain: TextureDomain::full_frame(size),
            bounds: None,
            reduced: None,
        })
    }

    /// Whether some frame may show ambient occlusion.
    fn may_occlude(&self) -> bool {
        !matches!(self.params.ambient_occlusion, Deferred::Value(strength) if strength <= 0.0)
    }

    /// Whether some frame may draw the environment map behind the scene.
    fn may_show_background(&self) -> bool {
        let params = &self.params;
        !matches!(params.environment_background, Deferred::Value(false))
            && !matches!(&params.environment_map, Deferred::Value(map) if map.is_empty())
    }

    /// The direct lights of `lighting`, and the atlas their shadows and those of `projectors`
    /// that hide what they can't see go into, fitted to what `camera` sees of `draws` at
    /// `aspect`, with unlit surfaces receiving them when `unlit_receive`. Warns of the lights the
    /// atlas has no room for.
    #[allow(clippy::too_many_arguments, reason = "what the atlas is fitted to")]
    fn direct_lights(
        &self,
        cx: &mut FrameCx<'_>,
        collected: &Collected,
        draws: &Draws<GpuMesh, TexRef>,
        lighting: &Lighting,
        projectors: &[Projector],
        camera: &Camera,
        aspect: f32,
        unlit_receive: bool,
    ) -> DirectLights {
        let max = cx.rec.device().limits().max_texture_dimension_2d;
        let atlas = shadow_atlas(
            &collected.scene.objects,
            draws,
            &lighting.direct,
            projectors,
            camera,
            aspect,
            max.min(lumen_3d::atlas_side(cx.pixel_scale())),
            unlit_receive,
        );
        if let Some(atlas) = &atlas
            && !atlas.dropped.is_empty()
        {
            self.warn_dropped_shadows(cx, collected, atlas);
        }
        let (rects, mut lights): (Vec<GpuLight>, Vec<GpuLight>) = lighting
            .direct
            .iter()
            .enumerate()
            .map(|(index, light)| {
                gpu_light(
                    light,
                    atlas.as_ref().and_then(|atlas| atlas.first_view[index]),
                )
            })
            .partition(|light| light.kind == LIGHT_RECT);
        let count = [lights.len() as u32, rects.len() as u32];
        lights.extend(rects);
        if lights.is_empty() {
            lights.push(GpuLight::zeroed());
        }
        DirectLights {
            atlas,
            lights: cx.rec.storage_parts(&[bytemuck::cast_slice(&lights)]),
            count,
        }
    }

    /// Warns that the shadow atlas had no room for the lights it dropped, naming each light's node
    /// once.
    fn warn_dropped_shadows(
        &self,
        cx: &mut FrameCx<'_>,
        collected: &Collected,
        atlas: &ShadowAtlas,
    ) {
        let scene = &collected.scene;
        // Lighting keeps direct lights in scene order.
        let direct_nodes: Vec<_> = scene
            .lights
            .iter()
            .zip(&collected.light_nodes)
            .filter(|(light, _)| light.kind != LightKind::Ambient)
            .map(|(_, &node)| node)
            .collect();
        let mut named = std::collections::HashSet::new();
        let dropped = atlas
            .dropped
            .iter()
            .map(|&index| direct_nodes[index])
            .filter(|&node| named.insert(node))
            .collect();
        cx.warn(
            self.id,
            crate::error::WarningKind::ShadowLimit { lights: dropped },
        );
    }
}

impl RecordNode for Render3d {
    /// Builds the programs scenes draw with, and the background's if the scene may show one, but
    /// for those drawing shadow maps and catchers, which the lights and surfaces asking for them
    /// build. Masked surfaces and those with a sheen build their programs when first drawn.
    fn programs(&self, programs: &mut Programs<'_>) -> crate::Result<()> {
        let graph = programs.graph();
        let nodes = self.scene.map_or_else(SceneNodes::default, |scene| {
            SceneNodes::of(graph, scene.node)
        });
        self.lit_programs(programs, &nodes)?;
        surface_shadow_programs(programs, &nodes)
    }

    /// Reads of `output` read what the `output` param selects.
    fn canonical_port(&self, port: OutputPort) -> OutputPort {
        match port.index() {
            None => self.default_output().port(),
            Some(_) => port,
        }
    }

    fn record(&self, cx: &mut FrameCx<'_>) -> crate::Result<Raster> {
        self.record_output(cx, OutputPort::DEFAULT)
    }

    /// Draws `port`, from a walk of the scene the other outputs the graph reads share.
    fn record_output(&self, cx: &mut FrameCx<'_>, port: OutputPort) -> crate::Result<Raster> {
        let params = self.params.eval(&DelegateEvalContext {
            node_id: self.id,
            expr: &cx.expr(),
            pixel_scale: cx.pixel_scale(),
        })?;
        let canvas = cx.canvas_size();
        let pick = |value: u32, fallback: u32| match cx.explicit_extent(value) {
            0 => fallback,
            value => value,
        };
        let size = Size::new(
            pick(params.width, canvas.width),
            pick(params.height, canvas.height),
        );
        let max = cx.rec.device().limits().max_texture_dimension_2d;
        if size.width > max || size.height > max {
            return Err(render_error(
                self.id,
                format!(
                    "a {}x{} output is larger than this device's {max}-pixel texture limit",
                    size.width, size.height
                ),
            ));
        }
        if let Some(problem) = params.mattes.problem("mattes") {
            return Err(render_error(self.id, problem));
        }
        let scene = required_input(self.id, "scene", self.scene)?.node;
        let mattes = std::sync::Arc::new(params.mattes.clone());
        let walk = |cx: &mut FrameCx<'_>| {
            let mut collected = Collected::new(self.id, cx.scene_id(), mattes);
            collected.add(cx, scene)?;
            #[cfg(feature = "test-hooks")]
            cx.count_scene_walk();
            let composition = cx.composition();
            cx.capture_scene(self.id, || collected.captured(composition));
            if let Some(camera) = cx.camera_override() {
                collected.scene.camera = Some(super::collect::override_camera(&camera));
            }
            Ok(collected)
        };
        let reads: Vec<_> = Render3dOutput::of_ports(cx.outputs_read(self)).collect();
        // Outputs the graph reads more than one of share a walk of the scene.
        let shared;
        let collected = if reads.len() > 1 {
            shared = cx.shared_scene_walk(self.id, walk)?;
            Cow::Borrowed(&*shared)
        } else {
            Cow::Owned(walk(cx)?)
        };
        let output = Render3dOutput::of_port(port).unwrap_or(self.default_output());
        if let Some(programs) = data_program(output) {
            return self.record_data(cx, &params, &collected, size, output, programs);
        }
        if output == Render3dOutput::Matte {
            for name in collected.unused_mattes() {
                let name = name.to_string();
                cx.warn(self.id, crate::error::WarningKind::MatteUnused { name });
            }
        }
        // Colour read with the mattes draws them both at once.
        let both = [Render3dOutput::Color, Render3dOutput::Matte]
            .iter()
            .all(|lit| reads.contains(lit));
        let mattes = match both || output == Render3dOutput::Matte {
            true => params.mattes.0.len(),
            false => 0,
        };
        let color = both || output != Render3dOutput::Matte;
        // A matte of no names is transparent, with nothing to draw.
        if !color && mattes == 0 {
            return Ok(cx.transparent(size));
        }
        let draw = |cx: &mut FrameCx<'_>| {
            #[cfg(not(target_arch = "wasm32"))]
            if color && params.path_tracing {
                match path::unsupported(cx, &collected) {
                    None => return self.record_traced(cx, &params, collected, size, mattes),
                    Some(reason) => cx.warn(
                        self.id,
                        crate::error::WarningKind::PathTracingUnavailable { reason },
                    ),
                }
            }
            self.record_lit(cx, &params, collected.into_owned(), size, (color, mattes))
        };
        let (color, matte) = match both {
            true => cx.shared_scene_draw(self.id, draw)?,
            false => draw(cx)?,
        };
        Ok(match output {
            Render3dOutput::Matte => matte,
            _ => color,
        })
    }
}

impl Render3d {
    /// [`Self::record_lit`] with the colour path traced beside mattes drawn as they always are.
    #[cfg(not(target_arch = "wasm32"))]
    fn record_traced(
        &self,
        cx: &mut FrameCx<'_>,
        params: &super::Render3dParams,
        collected: Cow<'_, Collected>,
        size: Size,
        mattes: usize,
    ) -> crate::Result<(Raster, Raster)> {
        let matte = match mattes {
            0 => cx.transparent(size),
            _ => {
                let collected = Collected::clone(&collected);
                self.record_lit(cx, params, collected, size, (false, mattes))?
                    .1
            }
        };
        let color = path::record(cx, self, params, collected.into_owned(), size)?;
        Ok((color, matte))
    }

    /// Draws the lit scene `collected` holds at `size`, with the mattes of its first `mattes`
    /// matte names beside it, and returns the colour and the mattes, transparent for none. The
    /// draws always write colour, but only `want_color` resolves it, or sums it through the lens,
    /// and draws the environment behind it; the colour returned without it is transparent.
    fn record_lit(
        &self,
        cx: &mut FrameCx<'_>,
        params: &super::Render3dParams,
        mut collected: Collected,
        size: Size,
        (want_color, mattes): (bool, usize),
    ) -> crate::Result<(Raster, Raster)> {
        let max = cx.rec.device().limits().max_texture_dimension_2d;
        if needs_bounds(&collected.scene) {
            collected.place_bounds();
        }
        let background = params.environment_background && !params.environment_map.is_empty();
        let environment =
            super::environment::environment(cx, self.id, &params.environment_map, background)?;
        let camera = collected.scene.camera.unwrap_or_default();
        // The output fits, so a supersample of 1 always does.
        let mut supersample = params.supersample.clamp(1, 4) as u32;
        while supersample > 1
            && size
                .width
                .max(size.height)
                .checked_mul(supersample)
                .is_none_or(|side| side > max)
        {
            supersample -= 1;
        }
        let target_size = Size::new(size.width * supersample, size.height * supersample);
        let aspect = size.width as f32 / size.height.max(1) as f32;
        let mipped = mip_rasters(cx, &mut collected, &camera, aspect, target_size)?;
        let scene = &collected.scene;
        let fog = linear_color(params.fog_color);
        let view = camera.view();
        let draws = Draws::new(&scene.objects, &view)
            .map_err(|error| render_error(self.id, error.to_string()))?;
        // The background shows only in the colour.
        let background = background && want_color;
        if draws.runs.is_empty() && !background {
            return Ok((cx.transparent(size), cx.transparent(size)));
        }

        let lighting = scene_lighting(scene, environment.is_some());
        let projectors =
            projectors(&scene.objects, &draws).map_err(|details| render_error(self.id, details))?;
        let DirectLights {
            atlas,
            lights,
            count: light_count,
        } = self.direct_lights(
            cx,
            &collected,
            &draws,
            &lighting,
            &projectors,
            &camera,
            aspect,
            false,
        );
        let samples = params.dof_samples.clamp(0, i64::from(MAX_DOF_SAMPLES)) as u32;
        let lens = lens_samples(&camera, samples);
        // Views through a lens draw exposed light, which the resolve tone maps once they are
        // summed, and the colour of unlit rasters and fog apart from it when the scene has any.
        let lensed = !lens.is_empty() && want_color;
        let split = lensed && shows_displayed_color(scene, params);
        let mut centre = globals(
            &camera,
            aspect,
            light_count,
            &lighting,
            params,
            fog,
            supersample,
        );
        if lensed {
            centre.tone_mapping = TONE_LIGHT;
        }
        let globals = cx.rec.uniform(&centre);
        let surfaces = SurfaceDraws::new(cx, &collected.shaders, size);
        let views = atlas.as_ref().map_or(1, |atlas| atlas.views.len() as u32);
        let tables = Tables::new(cx, &collected, &draws, views, (&projectors, atlas.as_ref()))?;

        let color = cx.rec.acquire(
            target_size,
            COLOR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let depth = cx.rec.acquire(
            target_size,
            DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let extra_targets = lit_programs(mattes, split, false).2;
        let mut targets = vec![color];
        for _ in 0..extra_targets {
            targets.push(cx.rec.acquire(
                target_size,
                COLOR_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ));
        }
        let clamp = clamp_sampler(cx);
        let mipped_sampler = cx
            .rec
            .sampler(super::mips::RASTER_SAMPLER, super::mips::raster_sampler);
        // Objects without a raster or a map still bind a texture and sampler in its place, which
        // their shader doesn't read, as meshes without skins bind their vertices.
        let unread = cx.transparent(size).tex;
        let Shadows {
            views: shadow_views,
            map: shadow_map,
            sampler: shadow_sampler,
        } = shadow_pass(
            cx,
            atlas.as_ref(),
            (&draws, &tables, &surfaces),
            globals,
            unread,
            clamp,
        )?;

        let occlusion = match want_color {
            true => occlusion_pass(
                cx,
                params,
                &camera,
                (&draws, &tables, &surfaces),
                (globals, &centre),
                (unread, clamp),
                size,
            )?,
            false => None,
        };
        let gpu_environment = |view_proj| {
            let seen = gpu_environment(environment.as_ref(), view_proj, params);
            match &occlusion {
                None => seen,
                Some(occlusion) => GpuEnvironment {
                    occlusion: 1,
                    occlusion_view: occlusion.view,
                    occlusion_back: occlusion.back,
                    ..seen
                },
            }
        };
        let environment_bindings = bind_environment(
            cx,
            environment.as_ref(),
            &gpu_environment(camera.projection_matrix(aspect) * camera.view()),
            unread,
            lights,
            draws.runs.iter().any(|run| run.key.sheen),
        );
        let EnvironmentBindings {
            uniform: environment_uniform,
            map: environment_map,
            sampler: environment_sampler,
            brdf: environment_brdf,
        } = environment_bindings;
        // Rect lights read the LTC table, which binds the lights in its place without them.
        let ltc = if light_count[1] > 0 {
            let (rec, cache) = cx.scene_cache();
            Res::Buffer(cache.environments.ltc(rec))
        } else {
            lights
        };

        let occlusion_map = occlusion.as_ref().map_or(unread, |occlusion| occlusion.map);

        // A pinhole records each run as it is built; a lens keeps them to record once per view.
        let mut lit_draws = Vec::with_capacity(if lens.is_empty() { 0 } else { draws.runs.len() });
        for (drawn, (run, &run_tables)) in draws.runs.iter().zip(&tables.runs).enumerate() {
            let depth_test = if run.key.blend {
                DepthTest::Read
            } else {
                DepthTest::Write
            };
            let cull = cull(&run.key, &camera);
            let (target, variant) = if run.key.shadow_catcher {
                (replace_spec(cull), CATCHER_VARIANT)
            } else {
                (spec(depth_test, cull), 0)
            };
            let target = RenderTargetSpec {
                extra_targets,
                ..target
            };
            let masked_run = run.key.masked && !run.key.shadow_catcher;
            let program = lit_program(cx, light_count[1] > 0, |cx| match run.key.shader {
                Some(index) => {
                    let program = &surface_lit_programs(mattes, split)[usize::from(masked_run)];
                    surfaces.program(cx, index, program, target)
                }
                None => {
                    let (lit, masked, _) = lit_programs(mattes, split, run.key.sheen);
                    cx.render_program(if masked_run { masked } else { lit }, target, variant)
                }
            })?;
            let sampler = |cx: &mut FrameCx<'_>, texture: TexRef| {
                if run.key.nearest {
                    nearest_sampler(cx)
                } else if mipped.contains(&texture) {
                    mipped_sampler
                } else {
                    clamp
                }
            };
            let raster_sampler = sampler(cx, run.key.texture.unwrap_or(unread));
            let maps = map_bindings(cx, &run.key, unread, clamp, sampler);
            let mut bindings = vec![
                (0, globals),
                (4, lights),
                (20, shadow_views),
                (21, Res::Tex(shadow_map)),
                (22, Res::Sampler(shadow_sampler)),
                (23, environment_uniform),
                (24, Res::Tex(environment_map)),
                (26, Res::Sampler(environment_sampler)),
                (27, environment_brdf),
                (38, ltc),
                (39, Res::Tex(occlusion_map)),
            ];
            bindings.extend(run_bindings(
                run,
                run_tables,
                &tables,
                unread,
                raster_sampler,
            ));
            // The first five maps bind their textures from 10 and samplers from 15, and the
            // sheen's from 32 and 34.
            for (slot, (texture, sampler)) in (0..).zip(maps) {
                let (texture_binding, sampler_binding) = match slot {
                    0..5 => (10 + slot, 15 + slot),
                    _ => (27 + slot, 29 + slot),
                };
                bindings.push((texture_binding, Res::Tex(texture)));
                bindings.push((sampler_binding, Res::Sampler(sampler)));
            }
            if let Some(index) = run.key.shader {
                bindings.extend(surfaces.bindings(index));
            }
            let draw = LitDraw {
                program,
                bindings,
                vertices: run.vertices,
                instances: run.instances,
            };
            if lens.is_empty() {
                record_lit(cx, &draw, drawn, &targets, depth);
            } else {
                lit_draws.push(draw);
            }
        }
        let background = environment.as_ref().filter(|_| background);
        if lens.is_empty() {
            if let Some(loaded) = background {
                background_pass(cx, loaded, globals, &environment_bindings, &[color], &draws)?;
            }
            let color = match want_color {
                true => resolve(cx, color, supersample, size)?,
                false => cx.transparent(size),
            };
            let matte = match targets[1..] {
                [first, ref second @ ..] if !draws.runs.is_empty() => {
                    resolve_mattes(cx, first, second.first().copied(), supersample, size)?
                }
                _ => cx.transparent(size),
            };
            return Ok((color, matte));
        }

        // A shadow catcher darkens the background as it is shown, so a split view draws it beside
        // the light rather than as light.
        let catcher = split
            && scene
                .objects
                .iter()
                .any(|object| object.surface.shadow_catcher);
        let background_targets = match catcher {
            true => &targets[..3],
            false => &targets[..1],
        };
        // Each view through the lens is drawn into the same targets and added to the sums.
        let drawn_mattes = !draws.runs.is_empty() && mattes > 0;
        let sums = LensSums::new(cx, size, want_color, drawn_mattes);
        let mut outputs = None;
        for (index, &offset) in lens.iter().enumerate() {
            let view_proj = camera.lens_view_projection(aspect, offset);
            let globals = cx.rec.uniform(&GpuGlobals {
                view_proj: view_proj.to_cols_array_2d(),
                camera_position: camera.lens_position(offset).into(),
                ..centre
            });
            let environment_uniform = cx.rec.uniform(&gpu_environment(view_proj));
            draw_lit(
                cx,
                &mut lit_draws,
                (globals, environment_uniform),
                &targets,
                depth,
            );
            if let Some(loaded) = background {
                let environment = EnvironmentBindings {
                    uniform: environment_uniform,
                    ..environment_bindings
                };
                background_pass(
                    cx,
                    loaded,
                    globals,
                    &environment,
                    background_targets,
                    &draws,
                )?;
            }
            let view = LensView {
                targets: &targets,
                split,
                supersample,
                tone_mapping: params.tone_mapping as u32,
            };
            outputs = sums.add(cx, &view, (index, lens.len()))?;
        }
        Ok(outputs.unwrap_or_else(|| (cx.transparent(size), cx.transparent(size))))
    }
}

/// A run of the lit scene ready to draw, but for the globals and environment uniforms each view
/// binds.
struct LitDraw {
    program: lumen_gpu::ProgramRef,
    bindings: Vec<(u32, Res)>,
    vertices: u32,
    instances: u32,
}

/// Draws `lit_draws` with `globals` and `environment` uniforms into `targets`, depth tested
/// against `depth`, clearing both first.
fn draw_lit(
    cx: &mut FrameCx<'_>,
    lit_draws: &mut [LitDraw],
    (globals, environment): (Res, Res),
    targets: &[TexRef],
    depth: TexRef,
) {
    for (drawn, draw) in lit_draws.iter_mut().enumerate() {
        for (slot, res) in &mut draw.bindings {
            match slot {
                0 => *res = globals,
                23 => *res = environment,
                _ => {}
            }
        }
        record_lit(cx, draw, drawn, targets, depth);
    }
}

/// Records the run `draw`, the one numbered `drawn` of the scene, which clears the targets and
/// depth when it is the first.
fn record_lit(
    cx: &mut FrameCx<'_>,
    draw: &LitDraw,
    drawn: usize,
    targets: &[TexRef],
    depth: TexRef,
) {
    let load = if drawn == 0 {
        TargetLoad::Clear
    } else {
        TargetLoad::Load
    };
    cx.rec.draw_targets_with_depth(
        draw.program,
        &draw.bindings,
        targets,
        load,
        depth,
        load,
        draw.vertices,
        draw.instances,
    );
}

/// What [`draw_data`] draws of a scene.
struct DataDraw<'a> {
    /// The program of runs without a surface shader, and of those with one.
    programs: [&'static RenderProgram; 2],
    rect_lights: bool,
    /// Whether the programs read every map, rather than those that cut surfaces out and tilt
    /// their normals.
    every_map: bool,
    /// Whether blended runs are drawn, where they are solid.
    blended: bool,
    globals: Res,
    /// What the programs bind beside every run's own.
    bindings: &'a [(u32, Res)],
    unread: TexRef,
    clamp: lumen_gpu::SamplerRef,
}

/// Draws a data output of `draws` seen through `camera` into `target`, depth tested against
/// `depth`, clearing both first. Returns whether there was a run to draw.
fn draw_data(
    cx: &mut FrameCx<'_>,
    camera: &Camera,
    (draws, tables, surfaces): (&Draws<GpuMesh, TexRef>, &Tables, &SurfaceDraws<'_>),
    data: &DataDraw<'_>,
    [target, depth]: [TexRef; 2],
) -> crate::Result<bool> {
    let runs = draws.runs.iter().zip(&tables.runs);
    let mut load = TargetLoad::Clear;
    let mut any = false;
    for (run, &run_tables) in runs.filter(|(run, _)| data.blended || !run.key.blend) {
        let spec = replace_spec(cull(&run.key, camera));
        let [program, surface_program] = data.programs;
        let program = lit_program(cx, data.rect_lights, |cx| match run.key.shader {
            Some(index) => surfaces.program(cx, index, surface_program, spec),
            None => cx.render_program(program, spec, 0),
        })?;
        let raster_sampler = plain_raster_sampler(cx, &run.key, data.clamp);
        let mut bindings = vec![(0, data.globals)];
        bindings.extend(run_bindings(
            run,
            run_tables,
            tables,
            data.unread,
            raster_sampler,
        ));
        bindings.extend_from_slice(data.bindings);
        let maps = map_bindings(cx, &run.key, data.unread, data.clamp, |_, _| raster_sampler);
        // A surface shader may read any map.
        let read_maps = (0..5).zip(maps).filter(|&(slot, _)| {
            data.every_map || run.key.shader.is_some() || slot == 0 || slot == 2
        });
        for (slot, (tex, map_sampler)) in read_maps {
            bindings.push((10 + slot, Res::Tex(tex)));
            bindings.push((15 + slot, Res::Sampler(map_sampler)));
        }
        if let Some(index) = run.key.shader {
            bindings.extend(surfaces.bindings(index));
        }
        cx.rec.draw_with_depth(
            program,
            &bindings,
            target,
            load,
            depth,
            load,
            run.vertices,
            run.instances,
        );
        load = TargetLoad::Load;
        any = true;
    }
    Ok(any)
}

/// The ambient occlusion of a scene seen through a camera's centre: how much of the light from all
/// around reaches each output pixel, and the view the lit draws look it up by.
struct Occlusion {
    map: TexRef,
    view: [[f32; 4]; 4],
    back: [f32; 4],
}

/// Draws the depth and normals of `draws` seen through `camera` at `size`, and finds the ambient
/// occlusion `params` ask for from them, or `None` when nothing shows it. Blended surfaces neither
/// hide light nor are darkened.
fn occlusion_pass(
    cx: &mut FrameCx<'_>,
    params: &super::Render3dParams,
    camera: &Camera,
    scene: (&Draws<GpuMesh, TexRef>, &Tables, &SurfaceDraws<'_>),
    (globals, centre): (Res, &GpuGlobals),
    (unread, clamp): (TexRef, lumen_gpu::SamplerRef),
    size: Size,
) -> crate::Result<Option<Occlusion>> {
    let strength = params.ambient_occlusion.clamp(0.0, 1.0) as f32;
    let radius = params.ambient_occlusion_radius as f32;
    let lit_around = centre.environment > 0.0 || centre.ambient != [0.0; 3];
    if strength <= 0.0 || radius.is_nan() || radius <= 0.0 || !lit_around {
        return Ok(None);
    }
    let normals = cx.rec.acquire(
        size,
        COLOR_FORMAT,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let depth = cx.rec.acquire(
        size,
        DEPTH_FORMAT,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let data = DataDraw {
        programs: [&SCENE_3D_NORMAL, &SURFACE_NORMAL],
        rect_lights: false,
        every_map: false,
        blended: false,
        globals,
        bindings: &[],
        unread,
        clamp,
    };
    if !draw_data(cx, camera, scene, &data, [normals, depth])? {
        return Ok(None);
    }
    let aspect = size.width as f32 / size.height.max(1) as f32;
    let projection = camera.projection_matrix(aspect);
    let view_proj = projection * camera.view();
    let uniform = cx.rec.uniform(&OcclusionParams {
        clip_to_world: view_proj.inverse().to_cols_array_2d(),
        right: centre.camera_right,
        radius,
        up: centre.camera_up,
        strength,
        back: centre.camera_back,
        orthographic: centre.orthographic,
        position: centre.camera_position,
        scale: projection.y_axis.y * size.height as f32 * 0.5,
    });
    let mut map = unread;
    for program in &SCENE_3D_OCCLUSION {
        let output = cx.storage_target(size);
        let program = cx.program(program)?;
        let bindings = [
            (0, Res::Tex(normals)),
            (1, uniform),
            (2, Res::Tex(output)),
            (3, Res::Tex(depth)),
            (4, Res::Tex(map)),
        ];
        cx.dispatch(program, &bindings, dispatch_for(size));
        map = output;
    }
    let back = lumen_3d::glam::Vec3::from(centre.camera_back);
    Ok(Some(Occlusion {
        map,
        view: view_proj.to_cols_array_2d(),
        back: back.extend(back.dot(camera.position())).into(),
    }))
}

/// The places on `camera`'s lens that `render_3d` draws `samples` views from for its depth of
/// field, or none when it draws one view, through a pinhole.
fn lens_samples(camera: &Camera, samples: u32) -> Vec<lumen_3d::glam::Vec2> {
    let lensed = camera.lens.aperture > 0.0
        && matches!(camera.projection, Projection::Perspective { .. })
        && samples > 1;
    match lensed {
        true => camera.lens.samples(samples.min(MAX_DOF_SAMPLES)),
        false => Vec::new(),
    }
}

/// The sums of the views through the lens drawn so far, averaged down to the output: the colour's,
/// as the light, the displayed colour and how bright the light is spread, and the mattes', each
/// when it is wanted. Each pair takes turns holding the sum read and the sum written.
struct LensSums {
    size: Size,
    color: Option<[[TexRef; 2]; 3]>,
    mattes: Option<[TexRef; 2]>,
}

/// A view through the lens drawn into `targets`: the colour, or split into the light, the
/// displayed colour and the target holding the fourth matte and how much the displayed colour
/// covers, then the matte targets.
struct LensView<'a> {
    targets: &'a [TexRef],
    split: bool,
    supersample: u32,
    tone_mapping: u32,
}

impl LensSums {
    fn new(cx: &mut FrameCx<'_>, size: Size, color: bool, mattes: bool) -> Self {
        let mut pair = |format| {
            [(); 2].map(|_| {
                cx.rec.acquire(
                    size,
                    format,
                    lumen_gpu::TextureDesc::storage(size, format).usage,
                )
            })
        };
        let color = color.then(|| [pair(SUM_FORMAT), pair(SUM_FORMAT), pair(BRIGHT_SUM_FORMAT)]);
        let mattes = mattes.then(|| pair(SUM_FORMAT));
        Self {
            size,
            color,
            mattes,
        }
    }

    /// Adds `view`, numbered `index` of `count`. The last view returns the colour and matte
    /// outputs, transparent for a sum not kept.
    fn add(
        &self,
        cx: &mut FrameCx<'_>,
        view: &LensView<'_>,
        (index, count): (usize, usize),
    ) -> crate::Result<Option<(Raster, Raster)>> {
        let targets = view.targets;
        let light = targets[0];
        let (shown, cover, mattes) = match view.split {
            true => (targets[1], targets[2], &targets[3..]),
            false => (light, light, &targets[1..]),
        };
        // A split view keeps its fourth matte beside the displayed colour's coverage.
        let (first, second) = match (view.split, mattes) {
            (true, &[first]) => (Some(first), Some(cover)),
            (false, &[first, ref second @ ..]) => (Some(first), second.first().copied()),
            _ => (None, None),
        };
        let summed = SummedView {
            params: cx.rec.uniform(&ResolveParams {
                supersample: view.supersample,
                second: u32::from(second.is_some()),
                first: u32::from(index == 0),
                weight: 1.0 / count as f32,
                tone_mapping: view.tone_mapping,
                split: u32::from(view.split),
                _pad: [0; 2],
            }),
            index,
            last: index + 1 == count,
            size: self.size,
        };
        let color = match self.color {
            Some([light_sums, shown_sums, bright_sums]) => summed.add(
                cx,
                &LENS_COLOR,
                &[(0, light), (6, shown), (7, cover)],
                &[(4, light_sums), (8, shown_sums), (10, bright_sums)],
            )?,
            None => None,
        };
        let matte = match (self.mattes, first) {
            (Some(sums), Some(first)) => summed.add(
                cx,
                &LENS_MATTE,
                &[(0, first), (3, second.unwrap_or(first))],
                &[(4, sums)],
            )?,
            _ => None,
        };
        if !summed.last {
            return Ok(None);
        }
        let color = color.unwrap_or_else(|| cx.transparent(self.size));
        let matte = matte.unwrap_or_else(|| cx.transparent(self.size));
        Ok(Some((color, matte)))
    }
}

/// One view through the lens being added to the sums.
struct SummedView {
    params: Res,
    index: usize,
    last: bool,
    size: Size,
}

impl SummedView {
    /// Adds the view, drawn into the `inputs` bound by number, the first of them first, to `sums`,
    /// each bound by the number reading it and written at the next, with the add and last of
    /// `programs`, and returns the output on the last view.
    fn add(
        &self,
        cx: &mut FrameCx<'_>,
        programs: &[ComputeProgram; 2],
        inputs: &[(u32, TexRef)],
        sums: &[(u32, [TexRef; 2])],
    ) -> crate::Result<Option<Raster>> {
        let mut bindings: Vec<_> = inputs
            .iter()
            .map(|&(binding, tex)| (binding, Res::Tex(tex)))
            .collect();
        bindings.push((1, self.params));
        for &(read, pair) in sums {
            // The first view reads no sum, so it binds its first input in its place.
            let previous = match self.index {
                0 => inputs[0].1,
                index => pair[(index + 1) % 2],
            };
            bindings.push((read, Res::Tex(previous)));
            if !self.last {
                bindings.push((read + 1, Res::Tex(pair[self.index % 2])));
            }
        }
        let output = self.last.then(|| cx.storage_target(self.size));
        if let Some(output) = output {
            bindings.push((2, Res::Tex(output)));
        }
        let program = cx.program(&programs[usize::from(self.last)])?;
        cx.dispatch(
            program,
            &bindings,
            crate::gpu::frame_graph::dispatch_for(self.size),
        );
        Ok(output.map(|tex| Raster {
            tex,
            domain: TextureDomain::full_frame(self.size),
            bounds: None,
            reduced: None,
        }))
    }
}

/// The shadow map the main pass samples, the views drawn into it, and its sampler.
#[derive(Clone, Copy)]
struct Shadows {
    views: Res,
    map: TexRef,
    sampler: lumen_gpu::SamplerRef,
}

/// Draws the shadow casters of `draws` into `atlas`'s views, or takes the empty shadow map when
/// no light casts one. Casters with a surface shader also bind the render's `globals`.
fn shadow_pass(
    cx: &mut FrameCx<'_>,
    atlas: Option<&ShadowAtlas>,
    (draws, tables, surfaces): (&Draws<GpuMesh, TexRef>, &Tables, &SurfaceDraws<'_>),
    globals: Res,
    unread: TexRef,
    clamp: lumen_gpu::SamplerRef,
) -> crate::Result<Shadows> {
    let shadow_views = match &atlas {
        Some(atlas) => cx
            .rec
            .storage_parts(&[bytemuck::cast_slice(&gpu_shadow_views(atlas))]),
        None => cx
            .rec
            .storage_parts(&[bytemuck::bytes_of(&GpuShadowView::zeroed())]),
    };
    let shadow_map = match &atlas {
        Some(atlas) => {
            let (width, height) = atlas.size();
            let map = cx.rec.acquire(
                Size::new(width, height),
                DEPTH_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let target = RenderTargetSpec::depth_only(DepthTest::Write, None);
            let program = cx.render_program(&SCENE_3D_SHADOW, target, 0)?;
            let views = atlas.views.len() as u32;
            let casting = draws.runs.iter().zip(&tables.runs);
            for (cast, (run, &run_tables)) in
                casting.filter(|(run, _)| run.key.cast_shadows).enumerate()
            {
                let (base_color, base_color_sampler) =
                    map_binding(cx, run.key.maps.base_color, unread, clamp);
                let raster_sampler = plain_raster_sampler(cx, &run.key, clamp);
                let mut bindings = vec![
                    (10, Res::Tex(base_color)),
                    (15, Res::Sampler(base_color_sampler)),
                    (20, shadow_views),
                ];
                bindings.extend(run_bindings(
                    run,
                    run_tables,
                    tables,
                    unread,
                    raster_sampler,
                ));
                let program = match run.key.shader {
                    Some(index) => {
                        let maps = map_bindings(cx, &run.key, unread, clamp, |_, _| raster_sampler);
                        for (slot, (tex, map_sampler)) in (0..5).zip(maps).skip(1) {
                            bindings.push((10 + slot, Res::Tex(tex)));
                            bindings.push((15 + slot, Res::Sampler(map_sampler)));
                        }
                        bindings.push((0, globals));
                        bindings.extend(surfaces.bindings(index));
                        surfaces.program(cx, index, &SURFACE_SHADOW, target)?
                    }
                    None => program,
                };
                let load = if cast == 0 {
                    TargetLoad::Clear
                } else {
                    TargetLoad::Load
                };
                cx.rec.draw_depth(
                    program,
                    &bindings,
                    map,
                    load,
                    run.vertices,
                    views * run.instances,
                );
            }
            map
        }
        None => {
            let (rec, cache) = cx.scene_cache();
            cache.no_shadows(rec)
        }
    };
    let shadow_sampler = cx.rec.sampler(SHADOW_SAMPLER, || wgpu::SamplerDescriptor {
        label: Some("lumen 3d shadow sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..wgpu::SamplerDescriptor::default()
    });
    Ok(Shadows {
        views: shadow_views,
        map: shadow_map,
        sampler: shadow_sampler,
    })
}

/// What the main and background passes bind of the environment.
#[derive(Clone, Copy)]
struct EnvironmentBindings {
    uniform: Res,
    map: TexRef,
    sampler: lumen_gpu::SamplerRef,
    brdf: Res,
}

/// Binds `environment`, seen as `gpu` describes, or `unread` and `lights` in place of its map
/// and table when there is none.
fn bind_environment(
    cx: &mut FrameCx<'_>,
    environment: Option<&super::environment::LoadedEnvironment>,
    gpu: &GpuEnvironment,
    unread: TexRef,
    lights: Res,
    sheen: bool,
) -> EnvironmentBindings {
    let environment_sampler = cx
        .rec
        .sampler(ENVIRONMENT_SAMPLER, || wgpu::SamplerDescriptor {
            label: Some("lumen 3d environment sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });
    let environment_uniform = cx.rec.uniform(gpu);
    // Without a map, the shader reads none of these but the BRDF table, which a sheen reads.
    let environment_map = environment.map_or(unread, |loaded| loaded.reflections);
    let environment_brdf = if environment.is_some() || sheen {
        let (rec, cache) = cx.scene_cache();
        Res::Buffer(cache.environments.brdf(rec))
    } else {
        lights
    };
    EnvironmentBindings {
        uniform: environment_uniform,
        map: environment_map,
        sampler: environment_sampler,
        brdf: environment_brdf,
    }
}

/// Draws `loaded`'s background behind what the main pass drew into `targets`: the colour, or a
/// split view's light, displayed colour and the target holding how much that covers.
fn background_pass(
    cx: &mut FrameCx<'_>,
    loaded: &super::environment::LoadedEnvironment,
    globals: Res,
    environment: &EnvironmentBindings,
    targets: &[TexRef],
    draws: &Draws<GpuMesh, TexRef>,
) -> crate::Result<()> {
    let EnvironmentBindings {
        uniform: environment_uniform,
        sampler: environment_sampler,
        ..
    } = *environment;
    let program = match targets.len() {
        1 => cx.render_program(&SCENE_3D_BACKGROUND, background_spec(), 0)?,
        _ => cx.render_program(&SCENE_3D_BACKGROUND_SPLIT, split_background_spec(), 0)?,
    };
    let bindings = [
        (0, globals),
        (23, environment_uniform),
        (24, Res::Tex(loaded.reflections)),
        (
            25,
            Res::Tex(loaded.background.unwrap_or(loaded.reflections)),
        ),
        (26, Res::Sampler(environment_sampler)),
    ];
    let load = if draws.runs.is_empty() {
        TargetLoad::Clear
    } else {
        TargetLoad::Load
    };
    cx.rec.draw_targets(program, &bindings, targets, load, 3, 1);
    Ok(())
}

/// Stores the depth drawn into `target`, or nothing when not `drawn`, over opaque white as the
/// depth output at `size`.
fn store_depth(
    cx: &mut FrameCx<'_>,
    target: TexRef,
    drawn: bool,
    size: Size,
) -> crate::Result<Raster> {
    let output = cx.storage_target(size);
    let params = DepthParams {
        drawn: u32::from(drawn),
        _pad: [0; 3],
    };
    cx.spatial_pass(&SCENE_3D_DEPTH_STORE, target, &params, output, size)?;
    Ok(Raster {
        tex: output,
        domain: TextureDomain::full_frame(size),
        bounds: None,
        reduced: None,
    })
}

/// Resolves the supersampled `color` into the output at `size`.
fn resolve(
    cx: &mut FrameCx<'_>,
    color: TexRef,
    supersample: u32,
    size: Size,
) -> crate::Result<Raster> {
    let output = cx.storage_target(size);
    cx.spatial_pass(
        &SCENE_3D_RESOLVE,
        color,
        &ResolveParams::pinhole(supersample, false),
        output,
        size,
    )?;
    Ok(Raster {
        tex: output,
        domain: TextureDomain::full_frame(size),
        bounds: None,
        reduced: None,
    })
}

/// Resolves the supersampled matte targets, `first` and the `second` a fourth name draws into, into
/// the matte output at `size`.
fn resolve_mattes(
    cx: &mut FrameCx<'_>,
    first: TexRef,
    second: Option<TexRef>,
    supersample: u32,
    size: Size,
) -> crate::Result<Raster> {
    let output = cx.storage_target(size);
    let program = cx.program(&SCENE_3D_MATTE_RESOLVE)?;
    let uniform = cx
        .rec
        .uniform(&ResolveParams::pinhole(supersample, second.is_some()));
    cx.dispatch(
        program,
        &[
            (0, Res::Tex(first)),
            (1, uniform),
            (2, Res::Tex(output)),
            (3, Res::Tex(second.unwrap_or(first))),
        ],
        crate::gpu::frame_graph::dispatch_for(size),
    );
    Ok(Raster {
        tex: output,
        domain: TextureDomain::full_frame(size),
        bounds: None,
        reduced: None,
    })
}

/// The storage both of `render_3d`'s ways of drawing `draws` bind: the object table and the
/// tables it points into, and each run's uniform with the instance buffer it draws copies from.
struct Tables {
    objects: Res,
    map_uvs: Res,
    weights: Res,
    joints: Res,
    projectors: Res,
    runs: Vec<(Res, Res)>,
}

impl Tables {
    /// The tables of `collected`'s objects that `draws` draws, into `views` shadow views when
    /// they are drawn into the shadow atlas, with the table of `projectors`, which take their
    /// views in `atlas`.
    fn new(
        cx: &mut FrameCx<'_>,
        collected: &Collected,
        draws: &Draws<GpuMesh, TexRef>,
        views: u32,
        (projectors, atlas): (&[Projector], Option<&ShadowAtlas>),
    ) -> crate::Result<Self> {
        let scene = &collected.scene;
        let camera_mirrored = lumen_3d::mirrors(&scene.camera.unwrap_or_default().world);
        let mut map_uvs = Vec::new();
        let objects: Vec<GpuObject> = draws
            .rows
            .iter()
            .map(|row| {
                let object = &scene.objects[row.object];
                gpu_object(object, row, &mut map_uvs, projectors, camera_mirrored)
            })
            .collect();
        let objects = cx.rec.storage_parts(&[bytemuck::cast_slice(&objects)]);
        let mut projector_rows: Vec<GpuProjector> = projectors
            .iter()
            .enumerate()
            .map(|(index, projector)| {
                let view = atlas.and_then(|atlas| atlas.projector_view[index]);
                gpu_projector(projector, view)
            })
            .collect();
        if projector_rows.is_empty() {
            projector_rows.push(GpuProjector::zeroed());
        }
        let projectors = cx
            .rec
            .storage_parts(&[bytemuck::cast_slice(&projector_rows)]);
        // A storage binding can't be empty.
        if map_uvs.is_empty() {
            map_uvs.push(GpuMapUv::zeroed());
        }
        let map_uvs = cx.rec.storage_parts(&[bytemuck::cast_slice(&map_uvs)]);
        let (weights, joints) = pose_tables(cx, scene);
        let mut lists: Vec<Option<Res>> = vec![None; collected.lists.len()];
        let runs = draws
            .runs
            .iter()
            .map(|run| {
                let copies = scene.objects[draws.rows[run.first as usize].object].instanced;
                let instances = match copies {
                    // Runs drawn once read no copy, and bind the object table in place of one.
                    None => objects,
                    Some(copies) => match lists[copies.list as usize] {
                        Some(instances) => instances,
                        None => {
                            let instances =
                                instance_buffer(cx, &collected.lists[copies.list as usize])?;
                            *lists[copies.list as usize].insert(instances)
                        }
                    },
                };
                let uniform = cx.rec.uniform(&GpuRun {
                    first: run.first,
                    count: run.count,
                    base: run.base,
                    first_instance: copies.map_or(NO_INSTANCES, |copies| copies.first),
                    parent: copies
                        .map_or(lumen_3d::glam::Mat4::IDENTITY, |copies| copies.parent)
                        .to_cols_array_2d(),
                    views,
                    _pad: [0; 3],
                });
                Ok((uniform, instances))
            })
            .collect::<crate::Result<_>>()?;
        Ok(Self {
            objects,
            map_uvs,
            weights,
            joints,
            projectors,
            runs,
        })
    }
}

/// The morph target weights and joint matrices that pose `scene`'s objects.
fn pose_tables(cx: &mut FrameCx<'_>, scene: &lumen_3d::Scene<GpuMesh, TexRef>) -> (Res, Res) {
    let mut weights = scene.weights.clone();
    if weights.is_empty() {
        weights.push(0.0);
    }
    let weights = cx.rec.storage_parts(&[bytemuck::cast_slice(&weights)]);
    let mut joints: Vec<[[f32; 4]; 4]> = scene
        .joints
        .iter()
        .map(|joint| joint.to_cols_array_2d())
        .collect();
    if joints.is_empty() {
        joints.push([[0.0; 4]; 4]);
    }
    (
        weights,
        cx.rec.storage_parts(&[bytemuck::cast_slice(&joints)]),
    )
}

/// The instance buffer of `list`: kept on the GPU while frames draw the same placements, else
/// uploaded for this frame.
fn instance_buffer(cx: &mut FrameCx<'_>, list: &super::collect::CopyList) -> crate::Result<Res> {
    let placements = match &list.source {
        CopySource::Placements(placements) => placements,
        CopySource::Particles(system) => return super::collect::particle_buffer(cx, system),
    };
    if list.kept
        && let Some(buffer) = cx.copy_buffer(list.key, placements, || gpu_instances(placements))
    {
        return Ok(Res::Buffer(buffer));
    }
    let records = gpu_instances(placements);
    Ok(cx.rec.storage_parts(&[bytemuck::cast_slice(&records)]))
}

/// The bindings every pass drawing `run` shares: the object tables, `run`'s mesh, its uniform
/// `rows` and the `instances` it copies, and its raster, or `unread`, read through
/// `raster_sampler`.
fn run_bindings(
    run: &lumen_3d::Run<GpuMesh, TexRef>,
    (rows, instances): (Res, Res),
    tables: &Tables,
    unread: TexRef,
    raster_sampler: lumen_gpu::SamplerRef,
) -> [(u32, Res); 12] {
    let mesh = &run.key.mesh;
    [
        (1, tables.objects),
        (2, Res::Buffer(mesh.vertices)),
        (3, Res::Buffer(mesh.indices)),
        (5, rows),
        (6, Res::Tex(run.key.texture.unwrap_or(unread))),
        (7, Res::Sampler(raster_sampler)),
        (8, tables.joints),
        (9, Res::Buffer(mesh.data.unwrap_or(mesh.vertices))),
        (28, tables.weights),
        (29, tables.map_uvs),
        (30, instances),
        (31, tables.projectors),
    ]
}

/// `map`'s texture and sampler, or `unread` and `clamp` in place of a missing map.
fn map_binding(
    cx: &mut FrameCx<'_>,
    map: Option<Map<TexRef>>,
    unread: TexRef,
    clamp: lumen_gpu::SamplerRef,
) -> (TexRef, lumen_gpu::SamplerRef) {
    match map {
        Some(Map { texture, sampler }) => (
            texture,
            cx.rec
                .sampler(sampler_key(&sampler), || sampler_descriptor(&sampler)),
        ),
        None => (unread, clamp),
    }
}

/// The texture and sampler of each of `key`'s map slots, or `unread` and `clamp` for an empty one.
/// A material_3d's raster maps take the slots of the glTF metallic-roughness, normal and occlusion
/// maps, which it never has, read with `raster_sampler` as its texture is: roughness, normals and
/// metalness.
fn map_bindings(
    cx: &mut FrameCx<'_>,
    key: &DrawKey<GpuMesh, TexRef>,
    unread: TexRef,
    clamp: lumen_gpu::SamplerRef,
    mut raster_sampler: impl FnMut(&mut FrameCx<'_>, TexRef) -> lumen_gpu::SamplerRef,
) -> [(TexRef, lumen_gpu::SamplerRef); MAP_SLOTS] {
    let maps = &key.maps;
    let mut slots = [
        maps.base_color,
        maps.metallic_roughness,
        maps.normal,
        maps.emissive,
        maps.occlusion,
        maps.sheen_color,
        maps.sheen_roughness,
    ]
    .map(|map| map_binding(cx, map, unread, clamp));
    let rasters = &key.raster_maps;
    for (slot, raster) in [
        (1, rasters.roughness),
        (2, rasters.normal),
        (4, rasters.metallic),
    ] {
        if let Some(texture) = raster {
            slots[slot] = (texture, raster_sampler(cx, texture));
        }
    }
    slots
}

/// The sampler a run reads its raster with outside the colour pass: `clamp`, or the nearest
/// sampler for a raster shown unfiltered.
fn plain_raster_sampler(
    cx: &mut FrameCx<'_>,
    key: &DrawKey<GpuMesh, TexRef>,
    clamp: lumen_gpu::SamplerRef,
) -> lumen_gpu::SamplerRef {
    if key.nearest {
        nearest_sampler(cx)
    } else {
        clamp
    }
}

/// Reads only a raster's full-size level, at its nearest texel.
fn nearest_sampler(cx: &mut FrameCx<'_>) -> lumen_gpu::SamplerRef {
    cx.rec.sampler(NEAREST_SAMPLER, || wgpu::SamplerDescriptor {
        label: Some("lumen 3d nearest raster sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        lod_max_clamp: 0.0,
        ..wgpu::SamplerDescriptor::default()
    })
}

fn clamp_sampler(cx: &mut FrameCx<'_>) -> lumen_gpu::SamplerRef {
    cx.rec.sampler(CLAMP_SAMPLER, || wgpu::SamplerDescriptor {
        label: Some("lumen 3d raster sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..wgpu::SamplerDescriptor::default()
    })
}

/// The distances along `camera`'s view that depth output maps to 0 and 1: `params`' own, or the
/// camera's near and far where they are 0. A distance that is negative, not a number or more than
/// a float holds is an error naming its param.
fn depth_range(camera: &Camera, params: &super::Render3dParams) -> Result<(f32, f32), String> {
    let pick = |name: &str, value: f64, fallback: f32| {
        if value == 0.0 {
            return Ok(fallback);
        }
        let distance = value as f32;
        if value > 0.0 && distance.is_finite() {
            Ok(distance)
        } else {
            Err(format!(
                "{name} ({value}) must be a distance of 0 or more that a float holds"
            ))
        }
    };
    Ok((
        pick("depth_near", params.depth_near, camera.near)?,
        pick("depth_far", params.depth_far, camera.far)?,
    ))
}

/// Gives each raster that objects show smaller than it is a mip chain, in place of the raster in
/// the objects that show it, so that they are filtered rather than sampled sparsely. Returns the
/// textures it made.
fn mip_rasters(
    cx: &mut FrameCx<'_>,
    collected: &mut Collected,
    camera: &Camera,
    aspect: f32,
    target: Size,
) -> crate::Result<std::collections::HashSet<TexRef>> {
    use super::mips;
    if collected.rasters.is_empty() {
        return Ok(Default::default());
    }
    let view_proj = camera.projection_matrix(aspect) * camera.view();
    let rasters: std::collections::HashMap<TexRef, _> = collected
        .rasters
        .iter()
        .map(|&(node, raster)| (raster.tex, (node, raster)))
        .collect();
    let rasters_of = |surface: &lumen_3d::Surface<TexRef>| {
        surface
            .texture
            .into_iter()
            .chain(surface.raster_maps.iter())
    };
    if collected.scene.objects.iter().any(|object| {
        rasters_of(&object.surface).next().is_some() && Some(object.mesh) != collected.quad
    }) {
        collected.place_bounds();
    }
    // The most texels of each raster any object shows in a pixel.
    let mut worst: std::collections::HashMap<TexRef, f32> = Default::default();
    for object in collected
        .scene
        .objects
        .iter()
        .filter(|object| !object.surface.nearest)
    {
        for tex in rasters_of(&object.surface) {
            let Some(&(_, raster)) = rasters.get(&tex) else {
                continue;
            };
            let size = raster.domain.storage_size;
            // A shape's or model's surface can stretch a raster across any form, so a texel's
            // footprint isn't known from the object's bounds: its raster gets all its levels
            // wherever it is in view.
            let shown = if Some(object.mesh) == collected.quad {
                mips::plane_texels_per_pixel(&object.world, &view_proj, size, target)
            } else {
                (mips::model_raster_is_mipped(size)
                    && mips::bounds_in_view(&object.bounds, &view_proj))
                .then_some(f32::INFINITY)
            };
            if let Some(shown) = shown {
                let worst = worst.entry(tex).or_insert(shown);
                *worst = worst.max(shown);
            }
        }
    }
    let mut made = std::collections::HashMap::new();
    for (node, raster) in collected.rasters.clone() {
        let Some(&shown) = worst.get(&raster.tex) else {
            continue;
        };
        let levels = mips::levels_for(raster.domain.storage_size, shown);
        if mips::is_minified(shown) && levels > 1 && !made.contains_key(&raster.tex) {
            made.insert(
                raster.tex,
                crate::gpu::mips::mipped(cx, node, raster, None, levels)?,
            );
        }
    }
    let mipped = |texture: TexRef| made.get(&texture).copied().unwrap_or(texture);
    for object in &mut collected.scene.objects {
        let surface = &mut object.surface;
        surface.texture = surface.texture.map(mipped);
        surface.raster_maps = surface.raster_maps.map(mipped);
    }
    Ok(made.into_values().collect())
}

/// The environment `loaded` lights the scene with, if any, seen through `view_proj`, world to
/// clip space.
fn gpu_environment(
    loaded: Option<&super::environment::LoadedEnvironment>,
    view_proj: lumen_3d::glam::Mat4,
    params: &super::Render3dParams,
) -> GpuEnvironment {
    let (sin, cos) = (params.environment_rotation as f32).to_radians().sin_cos();
    GpuEnvironment {
        irradiance: loaded.map_or([[0.0; 4]; 9], |loaded| loaded.irradiance),
        clip_to_world: view_proj.inverse().to_cols_array_2d(),
        turn: [cos, sin],
        roughest: loaded.map_or(0.0, |loaded| loaded.levels.saturating_sub(1) as f32),
        background_blur: params.environment_background_blur.clamp(0.0, 1.0) as f32,
        map: u32::from(loaded.is_some()),
        tone_mapping: params.tone_mapping as u32,
        occlusion: 0,
        _pad: 0,
        occlusion_view: [[0.0; 4]; 4],
        occlusion_back: [0.0; 4],
    }
}

/// The globals with `[light_count, rect_lights]` lights.
fn globals(
    camera: &Camera,
    aspect: f32,
    [light_count, rect_lights]: [u32; 2],
    lighting: &Lighting,
    params: &super::Render3dParams,
    fog: [f32; 4],
    supersample: u32,
) -> GpuGlobals {
    let axis = |axis: lumen_3d::glam::Vec3| camera.world.transform_vector3(axis).normalize_or(axis);
    // Only depth output reads the range, and it has refused a bad one by now.
    let (depth_near, depth_far) = depth_range(camera, params).unwrap_or((camera.near, camera.far));
    GpuGlobals {
        view_proj: (camera.projection_matrix(aspect) * camera.view()).to_cols_array_2d(),
        camera_position: camera.position().into(),
        light_count,
        camera_back: camera.back().into(),
        orthographic: u32::from(matches!(camera.projection, Projection::Orthographic { .. })),
        ambient: lighting.ambient.into(),
        environment: params.environment.max(0.0) as f32,
        fog_color: [fog[0], fog[1], fog[2]],
        fog_density: params.fog_density.max(0.0) as f32,
        tone_mapping: params.tone_mapping as u32,
        exposure: (params.exposure as f32).exp2(),
        supersample,
        rect_lights,
        camera_right: axis(lumen_3d::glam::Vec3::X).into(),
        depth_near,
        camera_up: axis(lumen_3d::glam::Vec3::Y).into(),
        depth_far,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_depth_distance_that_is_negative_not_a_number_or_past_a_float_names_its_param() {
        let camera = Camera::default();
        for (near, far, named) in [
            (-3.0, 11.0, "depth_near (-3)"),
            (f64::NAN, 11.0, "depth_near (NaN)"),
            (3.0, 1e40, "depth_far (1000000"),
        ] {
            let params = super::super::Render3dParams {
                depth_near: near,
                depth_far: far,
                ..Default::default()
            };
            let error = depth_range(&camera, &params).expect_err(named);
            assert!(error.contains(named), "{named}: {error}");
        }
    }
}
