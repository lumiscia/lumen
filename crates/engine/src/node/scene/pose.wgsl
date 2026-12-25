// Poses a mesh's vertices as `posed` in `scene.wgsl` does, for rays to be traced through: the
// `run.count` vertices that `run.first`, an object, draws. The rest are left as they are.

@group(0) @binding(48) var<storage, read_write> posed_vertices: array<Vertex>;

// Workgroups in a row of them, as `POSE_ROW` in `path.rs`.
const POSE_ROW: u32 = 1024u;

@compute @workgroup_size(64)
fn cs_pose(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) index: u32) {
    let slot = (group.y * POSE_ROW + group.x) * 64u + index;
    if (slot >= run.count) {
        return;
    }
    let o = objects[run.first];
    let vertex_index = indices[o.first_index + slot];
    var vertex = vertices[vertex_index];
    let shape = shaped(
        o,
        vertex_index,
        vec4<f32>(vertex.position[0], vertex.position[1], vertex.position[2], 1.0),
        vec3<f32>(vertex.normal[0], vertex.normal[1], vertex.normal[2]),
    );
    let normal = unit(shape.normal);
    vertex.position = array<f32, 3>(shape.position.x, shape.position.y, shape.position.z);
    vertex.normal = array<f32, 3>(normal.x, normal.y, normal.z);
    posed_vertices[vertex_index] = vertex;
}
