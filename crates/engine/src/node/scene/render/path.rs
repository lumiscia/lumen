//! Draws the lit scene by path tracing: rays from the camera through each pixel, on through their
//! reflections and the light bounced between surfaces, with the raster scene's own materials,
//! lights, environment and tone mapping. It needs a device with ray queries, and draws the scenes
//! [`unsupported`] finds nothing against.

use std::{
    num::NonZeroU32,
    sync::{Arc, LazyLock},
};

use foldhash::HashMap;
use lumen_3d::glam::{DMat3, DVec3, Mat3, Mat4, Vec3};
use lumen_gpu::{
    BufRef, DenoisedFrame, Denoiser, FrameError, MeshInstance, NoisyPixels, Recorder, TriangleMesh,
};

use super::*;
use crate::gpu::frame_graph::{dispatch_for, gpu_error};

/// The most mesh buffers and textures a scene may read, as `path.wgsl`'s arrays are sized.
const MAX_BUFFERS: u32 = 4096;
const MAX_TEXTURES: u32 = 1024;
/// No map, in [`GpuTraced::maps`].
const NO_MAP: u32 = u32::MAX;

/// Camera paths traced in one submission: one every pixel of 1080p traces 16 of, which takes a
/// slow GPU well under the two seconds after which Windows resets it.
const BATCH_PATHS: u64 = 16 * 1920 * 1080;

/// The brightest exposed light a bounce brings, which keeps the rare path that finds a small
/// bright thing from speckling the picture.
const BRIGHTEST_BOUNCE: f32 = 10.0;

/// Which rays an instance stops; keep in sync with `path.wgsl`.
const MASK_SURFACE: u8 = 1;
const MASK_CATCHER: u8 = 2;
const MASK_SOLID_CASTER: u8 = 4;
const MASK_CLEAR_CASTER: u8 = 8;

const LAYOUT: &[LayoutEntry] = &[
    LayoutEntry::compute(0, LayoutKind::Storage),
    LayoutEntry::compute(1, LayoutKind::Storage),
    LayoutEntry::compute(4, LayoutKind::Storage),
    LayoutEntry::compute(23, LayoutKind::Storage),
    LayoutEntry::compute(24, LayoutKind::Texture),
    LayoutEntry::compute(25, LayoutKind::Texture),
    LayoutEntry::compute(26, LayoutKind::Sampler),
    LayoutEntry::compute(27, LayoutKind::Storage),
    LayoutEntry::compute(29, LayoutKind::Storage),
    LayoutEntry::compute(40, LayoutKind::RayScene),
    LayoutEntry::compute(41, LayoutKind::Storage),
    LayoutEntry::compute(42, LayoutKind::Storage),
    LayoutEntry::compute(
        43,
        LayoutKind::Buffers(NonZeroU32::new(MAX_BUFFERS).unwrap()),
    ),
    LayoutEntry::compute(
        44,
        LayoutKind::Textures(NonZeroU32::new(MAX_TEXTURES).unwrap()),
    ),
    LayoutEntry::compute(45, LayoutKind::Sampler),
    LayoutEntry::compute(46, LayoutKind::Sampler),
    LayoutEntry::compute(47, LayoutKind::StorageReadWrite),
];

/// Shows a traced frame.
pub(super) const SHOW: ComputeProgram = ComputeProgram {
    label: "scene-3d-path-show",
    shader: RESOLVE_SHADER,
    entry: "cs_traced",
    layout: &[
        LayoutEntry::compute(1, LayoutKind::Uniform),
        LayoutEntry::compute(
            2,
            LayoutKind::StorageTexture(crate::gpu::WORKING_COLOR_FORMAT),
        ),
        LayoutEntry::compute(12, LayoutKind::Storage),
    ],
};

const POSE: ComputeProgram = ComputeProgram {
    label: "scene-3d-path-pose",
    shader: POSE_SHADER,
    entry: "cs_pose",
    layout: &[
        LayoutEntry::compute(1, LayoutKind::Storage),
        LayoutEntry::compute(2, LayoutKind::Storage),
        LayoutEntry::compute(3, LayoutKind::Storage),
        LayoutEntry::compute(5, LayoutKind::Uniform),
        LayoutEntry::compute(8, LayoutKind::Storage),
        LayoutEntry::compute(9, LayoutKind::Storage),
        LayoutEntry::compute(28, LayoutKind::Storage),
        LayoutEntry::compute(48, LayoutKind::StorageReadWrite),
    ],
};
/// Workgroups of 64 vertices in a row of them, as in `pose.wgsl`.
const POSE_ROW: u32 = 1024;

/// Where `Pixel` in `path.wgsl` keeps what the denoiser reads.
const PIXELS: NoisyPixels = NoisyPixels {
    stride: 48,
    light: 0,
    shade: 34,
    albedo: 36,
    normal: 42,
};

/// Frames a buffer is kept for after the last that used it.
const KEPT_FRAMES: u64 = 60;

/// The denoiser, once it has been asked for, the buffers frames are traced into, and those holding
/// the vertices of the models they pose.
#[derive(Default)]
pub(crate) struct TracedFrames {
    denoiser: Option<Result<Arc<Denoiser>, FrameError>>,
    frames: Vec<TracedFrame>,
    posed: Vec<PosedVertices>,
}

struct PosedVertices {
    buffer: BufRef,
    size: u64,
    used: u64,
}

struct TracedFrame {
    size: Size,
    buffer: BufRef,
    /// What denoises the buffer, which stays noisy without.
    denoised: Option<Arc<DenoisedFrame>>,
    used: u64,
}

impl TracedFrames {
    pub(crate) fn release(&mut self, rec: &mut Recorder) {
        for frame in self.frames.drain(..) {
            rec.forget_buffer(frame.buffer);
        }
        for posed in self.posed.drain(..) {
            rec.forget_buffer(posed.buffer);
        }
    }

    /// Lets go of what frames have stopped using.
    fn retire(&mut self, rec: &mut Recorder, tick: u64) {
        let mut keep = |used: u64, buffer: BufRef| {
            let keep = used + KEPT_FRAMES > tick;
            if !keep {
                rec.forget_buffer(buffer);
            }
            keep
        };
        self.frames.retain(|frame| keep(frame.used, frame.buffer));
        self.posed.retain(|posed| keep(posed.used, posed.buffer));
    }

    /// A buffer for posed vertices of `size` bytes, none of `taken`.
    fn posed(&mut self, rec: &mut Recorder, tick: u64, size: u64, taken: &[BufRef]) -> BufRef {
        let kept = self
            .posed
            .iter_mut()
            .find(|posed| posed.size == size && !taken.contains(&posed.buffer));
        if let Some(posed) = kept {
            posed.used = tick;
            return posed.buffer;
        }
        let buffer = rec.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("lumen posed vertices"),
            size,
            usage: rec.mesh_usage(),
            mapped_at_creation: false,
        });
        let buffer = rec.adopt_buffer(Arc::new(buffer));
        self.posed.push(PosedVertices {
            buffer,
            size,
            used: tick,
        });
        buffer
    }

    /// The buffer to trace a frame of `size` into and what denoises it, when `denoise` asks for it,
    /// or why it can't be denoised. Fails when there is no memory to denoise it in.
    #[allow(clippy::type_complexity)]
    fn frame(
        &mut self,
        rec: &mut Recorder,
        tick: u64,
        size: Size,
        denoise: bool,
    ) -> Result<(BufRef, Option<Result<Arc<DenoisedFrame>, String>>), FrameError> {
        let denoiser = denoise.then(|| {
            self.denoiser
                .get_or_insert_with(|| Denoiser::open(rec.device(), rec.denoiser()))
                .clone()
        });
        let (denoiser, mut missing) = match denoiser {
            Some(Ok(denoiser)) => (Some(denoiser), None),
            Some(Err(error @ FrameError::OutOfMemory(_))) => return Err(error),
            Some(Err(error)) => (None, Some(error.to_string())),
            None => (None, None),
        };
        let kept = self
            .frames
            .iter_mut()
            .find(|frame| frame.size == size && frame.denoised.is_some() == denoiser.is_some());
        if let Some(frame) = kept {
            frame.used = tick;
            let denoised = missing.map(Err).or(frame.denoised.clone().map(Ok));
            return Ok((frame.buffer, denoised));
        }
        let made = denoiser.map(|denoiser| denoiser.frame(rec.device(), rec.queue(), size, PIXELS));
        let denoised = match made {
            Some(Ok(frame)) => Some(Arc::new(frame)),
            Some(Err(error @ FrameError::OutOfMemory(_))) => return Err(error),
            Some(Err(error)) => {
                missing = Some(error.to_string());
                None
            }
            None => None,
        };
        let bytes = PIXELS.stride as u64 * u64::from(size.width) * u64::from(size.height);
        let buffer = match &denoised {
            Some(frame) => Arc::clone(frame.buffer()),
            None => Arc::new(rec.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("lumen traced frame"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })),
        };
        let buffer = rec.adopt_buffer(buffer);
        self.frames.push(TracedFrame {
            size,
            buffer,
            denoised: denoised.clone(),
            used: tick,
        });
        Ok((buffer, missing.map(Err).or(denoised.map(Ok))))
    }
}

/// How a batch of samples is traced; keep in sync with `Path` in `path.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Path", source = SHADER.as_str())]
pub(crate) struct GpuPath {
    first_sample: u32,
    samples: u32,
    bounces: u32,
    background: u32,
    lens_radius: f32,
    focus: f32,
    blades: u32,
    lens_turn: f32,
    brightest: f32,
    clear_casters: u32,
    /// World width of a pixel's cone per unit of distance.
    spread: f32,
    /// One over how many samples are traced in all, in the batch that ends them, and 1 before.
    scale: f32,
    size: [u32; 2],
    near: f32,
    far: f32,
    perspective: u32,
    _pad: u32,
}

/// One instance's row; keep in sync with `Traced` in `path.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, lumen_macros::ShaderLayout)]
#[shader_layout(wgsl = "Traced", source = SHADER.as_str())]
pub(crate) struct GpuTraced {
    tint: [f32; 3],
    object: u32,
    vertices: u32,
    indices: u32,
    data: u32,
    double_sided: u32,
    /// The raster, the base colour, metallic-roughness, normal and emissive maps, the metallic
    /// raster, and the sheen's colour and roughness maps, a material's own rasters in place of
    /// the maps they stand in for: each a texture's index with its sampling in the bits above.
    maps: [u32; 8],
}

/// `path.wgsl` after the scene shader whose shading it calls. A bind group holding arrays takes no
/// dynamic offsets, which uniforms have, so those are read as storage.
static SHADER: LazyLock<String> = LazyLock::new(|| {
    let scene = super::SHADER
        .replace("var<uniform> globals", "var<storage, read> globals")
        .replace("var<uniform> environment", "var<storage, read> environment");
    format!(
        "enable wgpu_ray_query;\nenable wgpu_binding_array;\n{scene}\n{}",
        include_str!("path.wgsl")
    )
});

pub(super) fn program() -> ComputeProgram {
    ComputeProgram {
        label: "scene-3d-path",
        shader: &SHADER,
        entry: "cs_path",
        layout: LAYOUT,
    }
}

/// Whether `rec`'s device can path trace.
pub(crate) fn traces(rec: &Recorder) -> bool {
    let limits = rec.device().limits();
    rec.traces_rays()
        && limits.max_binding_array_elements_per_shader_stage >= MAX_BUFFERS + MAX_TEXTURES
}

/// Lets `rec` compile the shader as fast as it can be.
pub(crate) fn trust(rec: &mut Recorder) {
    if traces(rec) {
        // SAFETY: `closest` and `passes` are all that trace, and initialize their queries first.
        unsafe { rec.trust_ray_queries(&SHADER) };
    }
}

/// Why `collected` can't be path traced on the recorder's device, if it can't.
pub(super) fn unsupported(cx: &FrameCx<'_>, collected: &Collected) -> Option<&'static str> {
    if !traces(cx.rec) {
        return Some("the GPU or its driver doesn't support it");
    }
    collected.scene.objects.iter().find_map(|object| {
        if object.surface.projector.is_some() {
            return Some("the scene has a projected texture");
        }
        if object.surface.shader.is_some() {
            return Some("the scene has a surface shader");
        }
        let particles = object.instanced.is_some_and(|copies| {
            matches!(
                collected.lists[copies.list as usize].source,
                CopySource::Particles(_)
            )
        });
        particles.then_some("the scene has particles placed on the GPU")
    })
}

/// Distinct values, numbered in the order they are first asked for.
struct Table<T> {
    list: Vec<T>,
    index: HashMap<T, u32>,
}

impl<T> Default for Table<T> {
    fn default() -> Self {
        Self {
            list: Vec::new(),
            index: HashMap::default(),
        }
    }
}

impl<T: Copy + Eq + std::hash::Hash> Table<T> {
    fn at(&mut self, value: T) -> u32 {
        *self.index.entry(value).or_insert_with(|| {
            self.list.push(value);
            self.list.len() as u32 - 1
        })
    }
}

/// The scene as rays read it.
#[derive(Default)]
struct TracedScene {
    objects: Vec<GpuObject>,
    map_uvs: Vec<GpuMapUv>,
    instances: Vec<MeshInstance>,
    /// One per instance.
    rows: Vec<GpuTraced>,
    buffers: Table<BufRef>,
    textures: Table<TexRef>,
    poses: Vec<Pose>,
    /// Whether some surface lets part of the light through its shadow.
    clear_casters: bool,
}

/// The vertices of a skinned or morphed object, posed for the frame. Its blended copies share them.
struct Pose {
    first_index: u32,
    index_count: u32,
    /// Where its joints and morph target weights start.
    joints: Option<u32>,
    weights: Option<u32>,
    mesh: GpuMesh,
    /// Its row among the objects.
    object: u32,
    vertices: BufRef,
}

impl TracedScene {
    /// `posed` gives a buffer to pose the vertices of another into, one apart from those it lists.
    fn of(
        collected: &Collected,
        draws: &Draws<GpuMesh, TexRef>,
        camera_mirrored: bool,
        mut posed: impl FnMut(BufRef, &[BufRef]) -> BufRef,
    ) -> Self {
        let mut traced = Self::default();
        for row in &draws.rows {
            traced.add(collected, row, camera_mirrored, &mut posed);
        }
        traced
    }

    /// The posed vertices of `object`, whose row is `index`, if anything moves them.
    fn pose(
        &mut self,
        object: &Object<GpuMesh, TexRef>,
        index: u32,
        posed: &mut impl FnMut(BufRef, &[BufRef]) -> BufRef,
    ) -> Option<BufRef> {
        let joints = object.first_joint;
        let weights = object.morph.map(|(_, weight)| weight);
        if joints.is_none() && weights.is_none() {
            return None;
        }
        let mut taken = Vec::new();
        for pose in &self.poses {
            // A model's primitives have vertices of their own, so one buffer holds them all.
            let same = pose.mesh == object.mesh && pose.first_index == object.first_index;
            if same && (pose.joints, pose.weights) == (joints, weights) {
                return Some(pose.vertices);
            }
            if same || pose.mesh != object.mesh {
                taken.push(pose.vertices);
            }
        }
        let vertices = posed(object.mesh.vertices, &taken);
        self.poses.push(Pose {
            first_index: object.first_index,
            index_count: object.index_count,
            joints,
            weights,
            mesh: object.mesh,
            object: index,
            vertices,
        });
        Some(vertices)
    }

    fn add(
        &mut self,
        collected: &Collected,
        row: &Row,
        camera_mirrored: bool,
        posed: &mut impl FnMut(BufRef, &[BufRef]) -> BufRef,
    ) {
        let object = &collected.scene.objects[row.object];
        let surface = &object.surface;
        let index = self.objects.len() as u32;
        self.objects.push(gpu_object(
            object,
            row,
            &mut self.map_uvs,
            &[],
            camera_mirrored,
        ));
        let vertices = self.pose(object, index, posed);
        let mesh = TriangleMesh {
            posed: vertices.is_some(),
            vertices: vertices.unwrap_or(object.mesh.vertices),
            indices: object.mesh.indices,
            first_index: object.first_index,
            index_count: object.index_count,
            stride: size_of::<lumen_3d::Vertex>() as u32,
        };
        let textures = &mut self.textures;
        let mut map = |map: &Option<Map<TexRef>>| {
            map.map(|map| textures.at(map.texture) | sampling(&map.sampler))
        };
        let maps = &surface.maps;
        let glossy = map(&maps.metallic_roughness);
        let normal = map(&maps.normal);
        let [base, emissive, sheen_color, sheen_roughness] = [
            &maps.base_color,
            &maps.emissive,
            &maps.sheen_color,
            &maps.sheen_roughness,
        ]
        .map(map);
        let mut raster = |raster: Option<TexRef>| raster.map(|raster| textures.at(raster));
        let nearest = u32::from(surface.nearest) * SAMPLE_NEAREST;
        let slots = [
            raster(surface.texture).map(|raster| raster | nearest),
            base,
            glossy.or(raster(surface.raster_maps.roughness)),
            normal.or(raster(surface.raster_maps.normal)),
            emissive,
            raster(surface.raster_maps.metallic),
            sheen_color,
            sheen_roughness,
        ];
        let template = GpuTraced {
            tint: [1.0; 3],
            object: index,
            vertices: self.buffers.at(mesh.vertices),
            indices: self.buffers.at(mesh.indices),
            data: object.mesh.data.map_or(0, |data| self.buffers.at(data)),
            double_sided: u32::from(surface.double_sided),
            maps: slots.map(|slot| slot.unwrap_or(NO_MAP)),
        };
        let mask = if surface.shadow_catcher {
            MASK_CATCHER
        } else if !surface.cast_shadows {
            MASK_SURFACE
        } else if surface.blending == Blending::Opaque {
            MASK_SURFACE | MASK_SOLID_CASTER
        } else {
            self.clear_casters = true;
            MASK_SURFACE | MASK_CLEAR_CASTER
        };
        let own = object.world * object.part.map_or(Mat4::IDENTITY, part_of_quad);
        let mut place = |world: Mat4, tint: [f32; 3]| {
            let Some(world) = with_thickness(world) else {
                return;
            };
            let rows = world.transpose().to_cols_array();
            self.instances.push(MeshInstance {
                mesh,
                rows: rows[..12].try_into().expect("three rows"),
                mask,
            });
            self.rows.push(GpuTraced { tint, ..template });
        };
        let Some(copies) = object.instanced else {
            return place(own, [1.0; 3]);
        };
        let CopySource::Placements(list) = &collected.lists[copies.list as usize].source else {
            unreachable!("`unsupported` leaves out particles");
        };
        for copy in copies.first as usize..(copies.first + copies.count) as usize {
            place(copies.parent * list.matrices()[copy] * own, list.tint(copy));
        }
    }
}

/// Reads a map's full-size texels unfiltered, in [`GpuTraced::maps`]; keep these in sync with
/// `path.wgsl`. Bits 16 and 18 hold how the map wraps along U and V.
const SAMPLE_NEAREST: u32 = 1 << 20;
/// Reads only a map's full-size level.
const SAMPLE_FULL_SIZE: u32 = 1 << 21;

fn sampling(sampler: &Sampler) -> u32 {
    let wrap = |wrap: Wrap| match wrap {
        Wrap::Repeat => 0,
        Wrap::MirroredRepeat => 1,
        Wrap::ClampToEdge => 2,
    };
    let mut bits = wrap(sampler.wrap_u) << 16 | wrap(sampler.wrap_v) << 18;
    if sampler.mag == Filter::Nearest {
        bits |= SAMPLE_NEAREST;
    }
    if sampler.mipmap.is_none() {
        bits |= SAMPLE_FULL_SIZE;
    }
    bits
}

/// The thinnest an instance may be, over its length.
const THINNEST: f64 = 1e-6;

/// `world`, given a little thickness where it flattens what it places, as rays only meet what they
/// can be taken into the space of. `None` where it leaves nothing but a line.
fn with_thickness(world: Mat4) -> Option<Mat4> {
    let turn = Mat3::from_mat4(world).as_dmat3();
    let longest = turn.x_axis.length().max(turn.y_axis.length());
    let longest = longest.max(turn.z_axis.length());
    // The directions, before `world` and after it, in which it is the thinnest.
    let across = |m: DMat3| {
        [
            m.x_axis.cross(m.y_axis),
            m.y_axis.cross(m.z_axis),
            m.z_axis.cross(m.x_axis),
        ]
        .into_iter()
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .unwrap_or(DVec3::ZERO)
    };
    let after = across(turn);
    let area = after.length();
    if area <= 1e-3 * THINNEST * longest * longest {
        return None;
    }
    let determinant = turn.determinant();
    if determinant.abs() >= THINNEST * longest * area {
        return Some(world);
    }
    let before = across(turn.transpose()).normalize();
    let thicken = |sign: f64| {
        let push = after / area * (sign * THINNEST * longest);
        let axis = |at: f64| push * at;
        turn + DMat3::from_cols(axis(before.x), axis(before.y), axis(before.z))
    };
    let mut thick = thicken(1.0);
    if (thick.determinant() < 0.0) != (determinant < 0.0) {
        thick = thicken(-1.0);
    }
    let thick = Mat4::from_mat3(thick.as_mat3());
    Some(Mat4::from_translation(world.w_axis.truncate()) * thick)
}

/// What takes the quad of image planes to the part of it that [`Object::part`] shows.
fn part_of_quad([left, top, right, bottom]: [f32; 4]) -> Mat4 {
    let (width, height) = (right - left, bottom - top);
    Mat4::from_translation(Vec3::new(
        left + 0.5 * width - 0.5,
        0.5 - top - 0.5 * height,
        0.0,
    )) * Mat4::from_scale(Vec3::new(width, height, 1.0))
}

/// Draws the colour of `collected`, which [`unsupported`] finds nothing against, at `size`.
pub(super) fn record(
    cx: &mut FrameCx<'_>,
    node: &Render3d,
    params: &super::super::Render3dParams,
    mut collected: Collected,
    size: Size,
) -> crate::Result<Raster> {
    let background = params.environment_background && !params.environment_map.is_empty();
    let environment =
        super::super::environment::environment(cx, node.id, &params.environment_map, background)?;
    let environment = environment.as_ref();
    let camera = collected.scene.camera.unwrap_or_default();
    let aspect = size.width as f32 / size.height.max(1) as f32;
    mip_rasters(cx, &mut collected, &camera, aspect, size)?;
    let draws = Draws::new(&collected.scene.objects, &camera.view())
        .map_err(|error| render_error(node.id, error.to_string()))?;
    let tick = cx.tick();
    let (rec, cache) = cx.scene_cache();
    cache.traced.retire(rec, tick);
    let camera_mirrored = lumen_3d::mirrors(&camera.world);
    let mut traced = TracedScene::of(&collected, &draws, camera_mirrored, |source, taken| {
        let size = rec.buffer_size(source);
        cache.traced.posed(rec, tick, size, taken)
    });
    if traced.instances.is_empty() && !background {
        return Ok(cx.transparent(size));
    }
    if traced.buffers.list.len() > MAX_BUFFERS as usize
        || traced.textures.list.len() > MAX_TEXTURES as usize
    {
        return Err(render_error(
            node.id,
            format!(
                "path tracing reads at most {} meshes and {MAX_TEXTURES} textures in a scene",
                MAX_BUFFERS / 2
            ),
        ));
    }

    let lighting = scene_lighting(&collected.scene, environment.is_some());
    let (rects, mut lights): (Vec<GpuLight>, Vec<GpuLight>) = lighting
        .direct
        .iter()
        .map(|light| gpu_light(light, light.shadow.map(|_| 0)))
        .partition(|light| light.kind == LIGHT_RECT);
    let light_count = [lights.len() as u32, rects.len() as u32];
    lights.extend(rects);
    if lights.is_empty() {
        lights.push(GpuLight::zeroed());
    }
    let lights = cx.rec.storage_parts(&[bytemuck::cast_slice(&lights)]);
    let fog = linear_color(params.fog_color);
    let globals = globals(&camera, aspect, light_count, &lighting, params, fog, 1);
    let view_proj = camera.projection_matrix(aspect) * camera.view();
    let seen = gpu_environment(environment, view_proj, params);

    // Arrays and tables hold something even when the scene reads nothing from them.
    let unread = cx.transparent(size).tex;
    if traced.textures.list.is_empty() {
        traced.textures.list.push(unread);
    }
    if traced.map_uvs.is_empty() {
        traced.map_uvs.push(GpuMapUv::zeroed());
    }
    if traced.objects.is_empty() {
        traced.objects.push(GpuObject::zeroed());
    }
    if traced.rows.is_empty() {
        traced.rows.push(GpuTraced::zeroed());
    }
    if traced.buffers.list.is_empty() {
        let (rec, cache) = cx.scene_cache();
        traced.buffers.list.push(cache.environments.brdf(rec));
    }

    let sheen = draws.runs.iter().any(|run| run.key.sheen);
    let bound = bind_environment(cx, environment, &seen, unread, lights, sheen);
    let repeat = Sampler::default();
    let map_sampler = cx
        .rec
        .sampler(sampler_key(&repeat), || sampler_descriptor(&repeat));
    let raster_sampler = cx.rec.sampler(
        super::super::mips::RASTER_SAMPLER,
        super::super::mips::raster_sampler,
    );
    let objects = cx
        .rec
        .storage_parts(&[bytemuck::cast_slice(&traced.objects)]);
    pose(cx, &collected.scene, &traced.poses, objects)?;
    let (rec, cache) = cx.scene_cache();
    let (pixels, denoised) = cache
        .traced
        .frame(rec, tick, size, params.path_denoise)
        .map_err(gpu_error)?;
    let shared = [
        (0, cx.rec.storage_parts(&[bytemuck::bytes_of(&globals)])),
        (1, objects),
        (4, lights),
        (23, cx.rec.storage_parts(&[bytemuck::bytes_of(&seen)])),
        (24, Res::Tex(bound.map)),
        (
            25,
            Res::Tex(environment.and_then(|map| map.background).unwrap_or(unread)),
        ),
        (26, Res::Sampler(bound.sampler)),
        (27, bound.brdf),
        (
            29,
            cx.rec
                .storage_parts(&[bytemuck::cast_slice(&traced.map_uvs)]),
        ),
        (40, cx.rec.ray_scene(&traced.instances)),
        (
            42,
            cx.rec.storage_parts(&[bytemuck::cast_slice(&traced.rows)]),
        ),
        (45, Res::Sampler(map_sampler)),
        (46, Res::Sampler(raster_sampler)),
        (47, Res::Buffer(pixels)),
    ];

    let perspective = match camera.projection {
        Projection::Perspective { fov_y } => Some(fov_y),
        Projection::Orthographic { .. } => None,
    };
    let (batches, samples) = batches(params.path_samples.clamp(1, 4096) as u32, size);
    let path = GpuPath {
        first_sample: 0,
        samples,
        bounces: params.path_bounces.clamp(0, 16) as u32,
        background: u32::from(background),
        lens_radius: perspective.map_or(0.0, |_| 0.5 * camera.lens.aperture),
        focus: camera.lens.focus_distance,
        blades: camera.lens.blades,
        lens_turn: camera.lens.rotation,
        brightest: BRIGHTEST_BOUNCE / globals.exposure.max(1e-6),
        clear_casters: u32::from(traced.clear_casters),
        spread: perspective.map_or(0.0, |fov_y| {
            2.0 * (0.5 * fov_y).tan() / size.height.max(1) as f32
        }),
        scale: 1.0,
        size: [size.width, size.height],
        near: camera.near,
        far: camera.far,
        perspective: u32::from(perspective.is_some()),
        _pad: 0,
    };
    let program = cx.program(&program())?;
    for batch in 0..batches {
        if batch > 0 {
            cx.rec.split_submission();
        }
        let path = GpuPath {
            first_sample: batch * samples,
            scale: match batch + 1 == batches {
                true => 1.0 / (batches * samples) as f32,
                false => 1.0,
            },
            ..path
        };
        let mut bindings = shared.to_vec();
        bindings.extend([
            (41, cx.rec.storage_parts(&[bytemuck::bytes_of(&path)])),
            (43, cx.rec.buffer_list(traced.buffers.list.clone())),
            (44, cx.rec.texture_list(traced.textures.list.clone())),
        ]);
        cx.dispatch(program, &bindings, dispatch_for(size));
    }
    match denoised {
        Some(Ok(frame)) => {
            let clean_guides = path.lens_radius == 0.0;
            let shade = collected
                .scene
                .objects
                .iter()
                .any(|object| object.surface.shadow_catcher);
            cx.rec.host_work(Box::new(move |device, queue| {
                frame
                    .denoise(device, queue, clean_guides, shade)
                    .map_err(|error| {
                        let details = format!("a path traced frame couldn't be denoised: {error}");
                        match error {
                            FrameError::OutOfMemory(_) => FrameError::OutOfMemory(details),
                            _ => FrameError::Device(details),
                        }
                    })
            }));
        }
        Some(Err(reason)) => cx.warn(
            node.id,
            crate::error::WarningKind::DenoiserUnavailable { reason },
        ),
        None => {}
    }
    let output = cx.storage_target(size);
    let shown = cx.rec.uniform(&ResolveParams {
        first: u32::from(path.lens_radius == 0.0),
        tone_mapping: params.tone_mapping as u32,
        ..ResolveParams::pinhole(1, false)
    });
    let bindings = [(1, shown), (2, Res::Tex(output)), (12, Res::Buffer(pixels))];
    let program = cx.program(&SHOW)?;
    cx.dispatch(program, &bindings, dispatch_for(size));
    Ok(Raster {
        tex: output,
        domain: TextureDomain::full_frame(size),
        bounds: None,
        reduced: None,
    })
}

/// Records the passes that write `poses`, of rows of `objects`.
fn pose(
    cx: &mut FrameCx<'_>,
    scene: &lumen_3d::Scene<GpuMesh, TexRef>,
    poses: &[Pose],
    objects: Res,
) -> crate::Result<()> {
    if poses.is_empty() {
        return Ok(());
    }
    let program = cx.program(&POSE)?;
    let (weights, joints) = pose_tables(cx, scene);
    for pose in poses {
        let run = cx.rec.uniform(&GpuRun {
            first: pose.object,
            count: pose.index_count,
            ..GpuRun::zeroed()
        });
        let bindings = [
            (1, objects),
            (2, Res::Buffer(pose.mesh.vertices)),
            (3, Res::Buffer(pose.mesh.indices)),
            (5, run),
            (8, joints),
            (9, Res::Buffer(pose.mesh.data.unwrap_or(pose.mesh.vertices))),
            (28, weights),
            (48, Res::Buffer(pose.vertices)),
        ];
        let groups = pose.index_count.div_ceil(64);
        let dispatch = lumen_gpu::Dispatch {
            x: groups.min(POSE_ROW),
            y: groups.div_ceil(POSE_ROW),
            z: 1,
        };
        cx.dispatch(program, &bindings, dispatch);
    }
    Ok(())
}

/// How many submissions trace `samples` paths through each pixel, and how many each traces, the
/// same in all of them.
fn batches(samples: u32, size: Size) -> (u32, u32) {
    let pixels = u64::from(size.width) * u64::from(size.height);
    let most = (BATCH_PATHS / pixels.max(1)).clamp(1, 4096) as u32;
    let batches = samples.div_ceil(most);
    (batches, samples.div_ceil(batches))
}
