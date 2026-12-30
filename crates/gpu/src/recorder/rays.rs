//! What rays are traced through: a structure for each mesh, kept until its buffers are let go of,
//! and one for each scene, built for the frame that traces it.

use super::{BufRef, RecordedPass, Recorder, Res};

/// The triangles of a mesh from `first_index` on, in adopted buffers of `u32` indices and of
/// vertices `stride` bytes apart that start with their position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TriangleMesh {
    pub vertices: BufRef,
    pub indices: BufRef,
    pub first_index: u32,
    pub index_count: u32,
    pub stride: u32,
    /// Whether passes of the frame write the vertices, so that each scene builds the mesh again
    /// from what those before it left there.
    pub posed: bool,
}

/// A mesh placed in a scene.
#[derive(Debug, Clone, Copy)]
pub struct MeshInstance {
    pub mesh: TriangleMesh,
    /// The first three rows of the matrix placing it.
    pub rows: [f32; 12],
    /// Rays whose mask shares no bit with it pass through.
    pub mask: u8,
}

#[derive(Default)]
pub(super) struct Structures {
    pub(super) meshes: foldhash::HashMap<TriangleMesh, MeshStructure>,
    pub(super) scenes: Vec<RayScene>,
    /// Whether the frame begun last was submitted, with `scenes` or without.
    pub(super) submitted: bool,
}

pub(super) struct RayScene {
    pub(super) structure: wgpu::Tlas,
    /// The meshes to build before it.
    meshes: Vec<TriangleMesh>,
}

pub(super) struct MeshStructure {
    blas: wgpu::Blas,
    size: wgpu::BlasTriangleGeometrySizeDescriptor,
    /// Whether a frame has built it, or will once it is submitted.
    built: bool,
}

impl Recorder {
    /// Whether the device can trace rays.
    pub fn traces_rays(&self) -> bool {
        self.device.features().contains(crate::RAY_TRACING)
    }

    /// The usage of a buffer holding a mesh.
    pub fn mesh_usage(&self) -> wgpu::BufferUsages {
        match self.traces_rays() {
            true => wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::BLAS_INPUT,
            false => wgpu::BufferUsages::STORAGE,
        }
    }

    /// A scene of `instances` for the passes recorded after it to trace rays through, on a device
    /// that [traces rays](Self::traces_rays). A hit's instance index counts them in order.
    pub fn ray_scene(&mut self, instances: &[MeshInstance]) -> Res {
        let mut scene = self.device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("lumen ray scene"),
            max_instances: instances.len() as u32,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let mut meshes = Vec::new();
        let mut posed = foldhash::HashSet::default();
        for (slot, instance) in instances.iter().enumerate() {
            let mesh = instance.mesh;
            let structure = self.mesh_structure(mesh);
            let build = match mesh.posed {
                true => posed.insert(mesh),
                false => !structure.built,
            };
            if build {
                structure.built = true;
                meshes.push(mesh);
            }
            scene[slot] = Some(wgpu::TlasInstance::new(
                &structure.blas,
                instance.rows,
                0,
                instance.mask,
            ));
        }
        self.rays.scenes.push(RayScene {
            structure: scene,
            meshes,
        });
        let scene = self.rays.scenes.len() as u32 - 1;
        self.passes.push(RecordedPass::RayScene(scene));
        Res::RayScene(scene)
    }

    fn mesh_structure(&mut self, mesh: TriangleMesh) -> &mut MeshStructure {
        self.rays.meshes.entry(mesh).or_insert_with(|| {
            let vertices = self.buffers[mesh.vertices.0 as usize]
                .as_ref()
                .expect("adopted buffer");
            let size = wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: (vertices.size() / u64::from(mesh.stride)) as u32,
                index_format: Some(wgpu::IndexFormat::Uint32),
                index_count: Some(mesh.index_count),
                flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
            };
            let blas = self.device.create_blas(
                &wgpu::CreateBlasDescriptor {
                    label: Some("lumen mesh"),
                    flags: match mesh.posed {
                        true => wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD,
                        false => wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                    },
                    update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                },
                wgpu::BlasGeometrySizeDescriptors::Triangles {
                    descriptors: vec![size.clone()],
                },
            );
            MeshStructure {
                blas,
                size,
                built: false,
            }
        })
    }

    /// Forgets the scenes of the frame before, and that it built meshes if it wasn't submitted.
    pub(super) fn forget_ray_scenes(&mut self) {
        if !std::mem::take(&mut self.rays.submitted) {
            for mesh in self.rays.scenes.iter().flat_map(|scene| &scene.meshes) {
                if let Some(structure) = self.rays.meshes.get_mut(mesh) {
                    structure.built = false;
                }
            }
        }
        self.rays.scenes.clear();
    }

    /// Builds a scene and the meshes to build before it.
    pub(super) fn build_ray_scene(&self, encoder: &mut wgpu::CommandEncoder, scene: u32) {
        let scene = &self.rays.scenes[scene as usize];
        let buffer = |id: BufRef| {
            self.buffers[id.0 as usize]
                .as_deref()
                .expect("adopted buffer")
        };
        let meshes: Vec<_> = scene
            .meshes
            .iter()
            .map(|mesh| (mesh, &self.rays.meshes[mesh]))
            .map(|(mesh, structure)| wgpu::BlasBuildEntry {
                blas: &structure.blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                    wgpu::BlasTriangleGeometry {
                        size: &structure.size,
                        vertex_buffer: buffer(mesh.vertices),
                        first_vertex: 0,
                        vertex_stride: u64::from(mesh.stride),
                        index_buffer: Some(buffer(mesh.indices)),
                        first_index: Some(mesh.first_index),
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    },
                ]),
            })
            .collect();
        encoder.build_acceleration_structures(&meshes, [&scene.structure]);
    }
}
