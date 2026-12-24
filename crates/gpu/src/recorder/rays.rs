use super::{BufRef, Recorder, Res};
use wgpu::{AccelerationStructureFlags as Flags, AccelerationStructureUpdateMode};

#[derive(Default)]
pub(super) struct Structures {
    pub meshes: foldhash::HashMap<(BufRef, BufRef, u32, u32), Mesh>,
    pub scenes: Vec<wgpu::Tlas>,
}

pub(super) struct Mesh {
    blas: wgpu::Blas,
    size: wgpu::BlasTriangleGeometrySizeDescriptor,
    stride: u64,
    built: bool,
}

impl Recorder {
    pub fn triangle_mesh(
        &mut self,
        vertices: BufRef,
        indices: BufRef,
        first: u32,
        count: u32,
        stride: u64,
    ) -> &wgpu::Blas {
        &self
            .rays
            .meshes
            .entry((vertices, indices, first, count))
            .or_insert_with(|| {
                let buffer = self.buffers[vertices.0 as usize].as_ref().unwrap();
                let size = wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count: (buffer.size() / stride) as u32,
                    index_format: Some(wgpu::IndexFormat::Uint32),
                    index_count: Some(count),
                    flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
                };
                let blas = self.device.create_blas(
                    &wgpu::CreateBlasDescriptor {
                        label: Some("mesh"),
                        flags: Flags::PREFER_FAST_TRACE,
                        update_mode: AccelerationStructureUpdateMode::Build,
                    },
                    wgpu::BlasGeometrySizeDescriptors::Triangles {
                        descriptors: vec![size.clone()],
                    },
                );
                Mesh {
                    blas,
                    size,
                    stride,
                    built: false,
                }
            })
            .blas
    }

    pub fn trace_scene(&mut self, instances: Vec<wgpu::TlasInstance>) -> Res {
        let mut scene = self.device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("render_3d"),
            max_instances: instances.len() as u32,
            flags: Flags::PREFER_FAST_BUILD,
            update_mode: AccelerationStructureUpdateMode::Build,
        });
        for (i, instance) in instances.into_iter().enumerate() {
            scene[i] = Some(instance);
        }
        self.rays.scenes.push(scene);
        Res::Tlas(self.rays.scenes.len() - 1)
    }

    pub(super) fn build_structures(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Option<wgpu::QuerySet> {
        let times = (self
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
            && std::env::var_os("LUMEN_RAY_TIMINGS").is_some())
        .then(|| {
            let times = self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count: 3,
            });
            encoder.write_timestamp(&times, 0);
            times
        });
        if !self.rays.scenes.is_empty() {
            let buffer = |id: BufRef| self.buffers[id.0 as usize].as_deref().unwrap();
            let builds: Vec<_> = self
                .rays
                .meshes
                .iter_mut()
                .filter(|(_, mesh)| !mesh.built)
                .map(|(&(v, i, first, _), mesh)| {
                    mesh.built = true;
                    wgpu::BlasBuildEntry {
                        blas: &mesh.blas,
                        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                            wgpu::BlasTriangleGeometry {
                                size: &mesh.size,
                                vertex_buffer: buffer(v),
                                first_vertex: 0,
                                vertex_stride: mesh.stride,
                                index_buffer: Some(buffer(i)),
                                first_index: Some(first),
                                transform_buffer: None,
                                transform_buffer_offset: None,
                            },
                        ]),
                    }
                })
                .collect();
            encoder.build_acceleration_structures(&builds, &self.rays.scenes);
        }
        if let Some(times) = &times {
            encoder.write_timestamp(times, 1);
        }
        times
    }

    pub(super) fn report_times(&self, encoder: &mut wgpu::CommandEncoder, times: wgpu::QuerySet) {
        encoder.write_timestamp(&times, 2);
        let buffer = |usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 24,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        let resolve = buffer(U::QUERY_RESOLVE | U::COPY_SRC);
        let read = buffer(U::MAP_READ | U::COPY_DST);
        encoder.resolve_query_set(&times, 0..3, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &read, 0, 24);
        let ms = f64::from(self.queue.get_timestamp_period()) / 1e6;
        let scenes = self.rays.scenes.len();
        encoder.map_buffer_on_submit(&read.clone(), wgpu::MapMode::Read, .., move |result| {
            result.unwrap();
            let data = read.get_mapped_range(..).unwrap();
            let t: &[u64] = bytemuck::cast_slice(&data);
            eprintln!(
                "tlas={scenes} build_ms={:.5} gpu_ms={:.5}",
                (t[1] - t[0]) as f64 * ms,
                (t[2] - t[0]) as f64 * ms
            );
        });
    }
}
