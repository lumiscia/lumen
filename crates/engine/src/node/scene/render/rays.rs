use super::{
    Collected, CopySource, FrameCx, LAYOUT, LayoutEntry, LayoutKind, RenderProgram, Res, SHADER,
    wgpu,
};
use lumen_3d::glam::Mat4;
use std::{env, sync::LazyLock};

pub(super) fn program(base: &RenderProgram) -> RenderProgram {
    static SOURCE: LazyLock<String> = LazyLock::new(|| {
        let mut source = SHADER
            .replace(
                "shadow_visibility(light, world, face, pixel)",
                "trace_shadow(light, world, face, pixel)",
            )
            .replace(
                "let direct = color;",
                "let direct = color; occlusion *= trace_ambient(in.world, n, face, in.clip.xy);",
            );
        source.insert_str(0, "enable wgpu_ray_query;\n");
        source.push_str(include_str!("rays.wgsl"));
        source
    });
    static BINDINGS: LazyLock<Vec<LayoutEntry>> = LazyLock::new(|| {
        let mut layout = LAYOUT.to_vec();
        layout.push(LayoutEntry::staged(
            36,
            wgpu::ShaderStages::FRAGMENT,
            LayoutKind::Tlas,
        ));
        layout.push(LayoutEntry::staged(
            37,
            wgpu::ShaderStages::FRAGMENT,
            LayoutKind::Uniform,
        ));
        layout
    });
    RenderProgram {
        shader: &SOURCE,
        layout: &BINDINGS,
        ..*base
    }
}

pub(super) fn prepare(cx: &mut FrameCx<'_>, collected: &Collected) -> Option<[(u32, Res); 2]> {
    let samples = env::var("LUMEN_RAYS").ok()?.parse::<u32>().ok()?.min(256);
    if samples == 0
        || !cx
            .rec
            .device()
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        return None;
    }
    let mut instances = Vec::new();
    for o in &collected.scene.objects {
        if o.first_joint.is_some() || o.morph.is_some() || o.part.is_some() {
            return None;
        }
        if !o.surface.cast_shadows || o.surface.shadow_catcher || o.index_count == 0 {
            continue;
        }
        let blas = cx.rec.triangle_mesh(
            o.mesh.vertices,
            o.mesh.indices,
            o.first_index,
            o.index_count,
            size_of::<lumen_3d::Vertex>() as u64,
        );
        let mut push = |world: Mat4| {
            let rows = world.transpose().to_cols_array();
            instances.push(wgpu::TlasInstance::new(
                blas,
                rows[..12].try_into().unwrap(),
                0,
                255,
            ));
        };
        if let Some(copies) = o.instanced {
            let CopySource::Placements(list) = &collected.lists[copies.list as usize].source else {
                return None;
            };
            for placement in
                &list.matrices()[copies.first as usize..(copies.first + copies.count) as usize]
            {
                push(copies.parent * *placement * o.world);
            }
        } else {
            push(o.world);
        }
    }
    if instances.is_empty() {
        return None;
    }
    let frame = if env::var_os("LUMEN_RAY_ANIMATE").is_some() {
        cx.expr().frame as u32
    } else {
        0
    };
    let radius = env::var("LUMEN_AO_RADIUS")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.6);
    Some([
        (36, cx.rec.trace_scene(instances)),
        (37, cx.rec.uniform(&[samples, frame, radius.to_bits(), 0])),
    ])
}
