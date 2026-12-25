//! What rays are traced through: a structure for each mesh, built once from its buffers and kept
//! until they are let go of, and one for each scene, built for the frame that traces it.

use super::{BufRef, Recorder, Res};

/// The triangles of a mesh from `first_index` on, in adopted buffers of `u32` indices and of
/// vertices `stride` bytes apart that start with their position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TriangleMesh {
    pub vertices: BufRef,
    pub indices: BufRef,
    pub first_index: u32,
    pub index_count: u32,
    pub stride: u32,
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
    pub(super) scenes: Vec<wgpu::Tlas>,
}

pub(super) struct MeshStructure {
    blas: wgpu::Blas,
    size: wgpu::BlasTriangleGeometrySizeDescriptor,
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

    /// A scene of `instances` for the frame's passes to trace rays through, on a device that
    /// [traces rays](Self::traces_rays). A hit's instance index counts them in order.
    pub fn ray_scene(&mut self, instances: &[MeshInstance]) -> Res {
        let mut scene = self.device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("lumen ray scene"),
            max_instances: instances.len() as u32,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        for (slot, instance) in instances.iter().enumerate() {
            let blas = self.mesh_structure(instance.mesh);
            scene[slot] = Some(wgpu::TlasInstance::new(
                blas,
                instance.rows,
                0,
                instance.mask,
            ));
        }
        self.rays.scenes.push(scene);
        Res::RayScene(self.rays.scenes.len() as u32 - 1)
    }

    fn mesh_structure(&mut self, mesh: TriangleMesh) -> &wgpu::Blas {
        let structure = self.rays.meshes.entry(mesh).or_insert_with(|| {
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
                    flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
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
        });
        &structure.blas
    }

    /// Builds the frame's scenes, and the meshes not built yet.
    pub(super) fn build_ray_scenes(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.rays.scenes.is_empty() {
            return;
        }
        let buffer = |id: BufRef| {
            self.buffers[id.0 as usize]
                .as_deref()
                .expect("adopted buffer")
        };
        let meshes: Vec<_> = self
            .rays
            .meshes
            .iter_mut()
            .filter_map(|(mesh, structure)| {
                (!std::mem::replace(&mut structure.built, true)).then_some((mesh, &*structure))
            })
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
        encoder.build_acceleration_structures(&meshes, &self.rays.scenes);
    }
}
