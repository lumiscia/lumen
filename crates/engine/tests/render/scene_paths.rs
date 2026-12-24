//! What `render_3d` draws with `path_tracing`. Those tracing rays pass on a device that can't.

use lumen_engine::composition::Composition;
use serde_json::json;

use crate::support::scene::{
    SIZE, every_pixel, flat, fox, fox_media, gradient, light, material, merge, plane, plate,
    render_3d_with, with_material,
};
use crate::support::{Frame, Scene, TestMedia, gpu, render};

fn traces_rays() -> bool {
    let supported = gpu()
        .renderer()
        .gpu_renderer()
        .device
        .features()
        .contains(lumen_gpu::RAY_TRACING);
    if !supported {
        eprintln!("skipped: this device can't trace rays");
    }
    supported
}

fn drawn(scene: Scene, media: &TestMedia) -> Frame {
    gpu().with_renderer(|renderer| render(renderer, &scene.into(), 0.0, media))
}

#[test]
fn direct_light_is_traced_as_it_is_rasterized() {
    if !traces_rays() {
        return;
    }
    // Part of an image in front of a wall, a metallic sphere, tinted copies, a clear box and an
    // unlit one, in fog.
    let mut nodes = vec![
        plate(10),
        material(20, json!({ "color": "#c0c0c0", "roughness": 0.4 })),
        with_material(
            json!({ "id": 1, "type": "shape_3d", "params": {
                "shape": "plane", "size": [8, 1, 8], "rotation": [90, 0, 0], "position": [0, 0, -1] } }),
            20,
        ),
        plane(
            2,
            10,
            json!({ "width": 1.5, "position": [-1.2, 0.8, 0],
                             "region": [16, 8, 32, 32] }),
        ),
        material(
            21,
            json!({ "color": "#802020", "roughness": 0.6, "metallic": 0.3 }),
        ),
        with_material(
            json!({ "id": 3, "type": "shape_3d", "params": {
                "shape": "sphere", "size": [1, 1, 1], "position": [1.1, 0.8, 0] } }),
            21,
        ),
        json!({ "id": 4, "type": "shape_3d", "params": { "size": [0.3, 0.3, 0.3] } }),
        json!({ "id": 5, "type": "instance_3d", "params": {
            "count": 3, "position": "=vec3((instance - 1) * 0.6, -0.4, 0.2)", "rotation": [20, 30, 0],
            "tint": "#ffd040" }, "in": { "scene": 4 } }),
        material(
            22,
            json!({ "color": [40, 90, 220, 128], "cast_shadows": false }),
        ),
        with_material(
            json!({ "id": 6, "type": "shape_3d", "params": {
                "size": [0.8, 0.5, 0.2], "position": [-1.2, -1.2, 0] } }),
            22,
        ),
        light(
            7,
            json!({ "light": "directional", "rotation": [-40, 25, 0], "intensity": 2,
                         "cast_shadows": true, "shadow_softness": 0 }),
        ),
        light(
            8,
            json!({ "light": "point", "position": [0.5, 0, 2], "intensity": 3 }),
        ),
        json!({ "id": 9, "type": "camera_3d", "params": { "position": [0, 0, 6] } }),
    ];
    nodes.extend(flat(
        11,
        23,
        json!({ "size": [0.8, 0.5, 0.2], "position": [1.2, -1.2, 0] }),
        json!({ "color": "#20c060" }),
    ));
    let objects: Vec<u32> = [1, 2, 3, 5, 6, 7, 8, 9, 11].into();
    nodes.push(merge(12, &objects, json!({})));
    let params = |traced: bool| {
        json!({ "environment": 0, "supersample": 4, "fog_density": 0.03, "fog_color": "#8090a0",
                "path_tracing": traced, "path_bounces": 0, "path_samples": 256 })
    };
    let media = gradient();
    let [rasterized, traced] =
        [false, true].map(|traced| drawn(render_3d_with(params(traced), nodes.clone()), &media));
    let mut off = 0;
    for (x, y) in every_pixel() {
        let [a, b] = [&rasterized, &traced].map(|frame| frame.pixel(x, y));
        off += u32::from((0..4).any(|channel| a[channel].abs_diff(b[channel]) > 6));
    }
    // Shadow edges and those of shapes are filtered differently.
    assert!(
        off < SIZE.0 * SIZE.1 / 40,
        "{off} pixels aren't as rasterized"
    );
}

#[test]
fn a_mirror_shows_what_stands_beside_it() {
    if !traces_rays() {
        return;
    }
    // A mirror facing the camera, and a red wall without thickness behind the camera.
    let mut nodes = vec![
        material(
            20,
            json!({ "color": "#ffffff", "metallic": 1, "roughness": 0 }),
        ),
        with_material(
            json!({ "id": 1, "type": "shape_3d", "params": {
                "shape": "plane", "size": [8, 1, 8], "rotation": [90, 0, 0] } }),
            20,
        ),
        json!({ "id": 2, "type": "camera_3d", "params": { "position": [0, 0, 4] } }),
    ];
    nodes.extend(flat(
        3,
        21,
        json!({ "size": [40, 40, 0], "position": [0, 0, 8] }),
        json!({ "color": "#ff0000" }),
    ));
    nodes.push(merge(4, &[1, 2, 3], json!({})));
    let params = json!({ "environment": 0, "path_tracing": true, "path_samples": 4 });
    let composition = Composition::from(render_3d_with(params, nodes));
    let mut renderer = gpu().renderer();
    renderer.compile(&composition).expect("the scene compiles");
    let compiled = renderer.created_program_count();
    let frame = render(&mut renderer, &composition, 0.0, &TestMedia::default());
    assert_eq!(renderer.created_program_count(), compiled);
    for (x, y) in every_pixel() {
        let [r, g, b, a] = frame.pixel(x, y);
        assert!(
            r > 235 && g < 5 && b < 5 && a == 255,
            "({x}, {y}): {r} {g} {b}"
        );
    }
}

#[test]
fn a_scene_that_cannot_be_traced_is_rasterized_with_a_warning() {
    let scene = |traced: bool| {
        let nodes = vec![fox(1, json!({}))];
        render_3d_with(json!({ "path_tracing": traced }), nodes)
    };
    let media = fox_media();
    let rasterized = drawn(scene(false), &media);
    let mut renderer = gpu().renderer();
    let traced = render(&mut renderer, &scene(true).into(), 0.0, &media);
    let warnings = renderer.take_diagnostics();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert_eq!(warnings[0].code, "scene.path_tracing_unavailable");
    for (x, y) in every_pixel() {
        assert_eq!(traced.pixel(x, y), rasterized.pixel(x, y), "({x}, {y})");
    }
}
