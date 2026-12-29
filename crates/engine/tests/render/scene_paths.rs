//! What `render_3d` draws with `path_tracing`. Those tracing rays pass on a device that can't.

use lumen_engine::composition::Composition;
use serde_json::{Value, json};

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
                "path_tracing": traced, "path_bounces": 0, "path_samples": 256,
                "path_denoise": false })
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
fn neutral_tone_mapping_rolls_off_highlights_and_keeps_unlit_colours() {
    // An unlit card in a full colour on the left, and one glowing past white on the right.
    let mut nodes = flat(
        1,
        21,
        json!({ "size": [1, 2, 0], "position": [-0.6, 0, 0] }),
        json!({ "color": "#ff2060" }),
    )
    .to_vec();
    nodes.extend([
        material(22, json!({ "color": "#ff8000", "emissive": 3 })),
        with_material(
            json!({ "id": 2, "type": "shape_3d", "params": {
                "size": [1, 2, 0], "position": [0.6, 0, 0] } }),
            22,
        ),
    ]);
    let scene = |f_stop: f64, traced: bool| {
        let mut nodes = nodes.clone();
        nodes.push(json!({ "id": 3, "type": "camera_3d", "params": {
            "position": [0, 0, 4], "focus_distance": 4, "f_stop": f_stop } }));
        nodes.push(merge(4, &[1, 2, 3], json!({})));
        render_3d_with(
            json!({ "environment": 0, "path_tracing": traced, "path_samples": 16,
                    "path_denoise": false }),
            nodes,
        )
    };
    let mut views = vec![(0.0, false), (2.8, false)];
    if traces_rays() {
        views.push((0.0, true));
    }
    for (f_stop, traced) in views {
        let frame = drawn(scene(f_stop, traced), &TestMedia::default());
        let flat = frame.pixel(SIZE.0 * 3 / 10, SIZE.1 / 2);
        assert!(
            flat.iter()
                .zip([255, 32, 96, 255])
                .all(|(a, b)| a.abs_diff(b) <= 1),
            "f/{f_stop}, traced {traced}: the unlit card is {flat:?}"
        );
        // Clipped, it would be [255, 255, 0].
        let [r, g, b, _] = frame.pixel(SIZE.0 * 7 / 10, SIZE.1 / 2);
        assert!(
            r > 245 && (150..240).contains(&g) && b > 60,
            "f/{f_stop}, traced {traced}: the glowing card is {:?}",
            [r, g, b]
        );
    }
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
    let params = json!({ "environment": 0, "path_tracing": true, "path_samples": 4,
                         "path_denoise": false, "tone_mapping": "none" });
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
fn a_rect_light_lights_a_floor_the_same_however_its_paths_meet_it() {
    if !traces_rays() {
        return;
    }
    let scene = |render: Value, card: Value| {
        let mut render = render;
        render["environment"] = json!(0);
        render["path_samples"] = json!(64);
        render["path_denoise"] = json!(false);
        let mut card_material = json!({ "color": "#000000", "cast_shadows": false });
        card_material["opacity"] = card;
        render_3d_with(
            render,
            vec![
                material(20, json!({ "color": "#808080", "roughness": 0.3 })),
                with_material(
                    json!({ "id": 1, "type": "shape_3d", "params": { "size": [4, 4, 0.1] } }),
                    20,
                ),
                // Between the floor and the light, and out of the camera's sight of the middle.
                material(21, card_material),
                with_material(
                    json!({ "id": 2, "type": "shape_3d", "params": {
                        "size": [1, 1, 0.001], "position": [0, 0.9, 1.2], "rotation": [-37, 0, 0] } }),
                    21,
                ),
                light(
                    3,
                    json!({ "light": "rect", "position": [0, 1.5, 2], "rotation": [-37, 0, 0],
                             "intensity": 10, "cast_shadows": true }),
                ),
                json!({ "id": 4, "type": "camera_3d", "params": { "far": 6 } }),
                merge(5, &[1, 2, 3, 4], json!({})),
            ],
        )
    };
    let middle = |render: Value, card: f64| {
        drawn(scene(render, json!(card)), &TestMedia::default()).pixel(32, 32)[0]
    };
    let rasterized = middle(json!({}), 1.0);
    for bounces in [0, 1] {
        for card in [0.01, 1.0] {
            let traced = middle(
                json!({ "path_tracing": true, "path_bounces": bounces }),
                card,
            );
            assert!(
                traced.abs_diff(rasterized) <= 4,
                "{traced} with {bounces} bounces past a card of opacity {card}, not {rasterized}"
            );
        }
    }
}

#[test]
fn denoising_brings_few_samples_near_many() {
    if !traces_rays() {
        return;
    }
    let scene = |samples: u32, denoise: bool| {
        let params = json!({ "path_tracing": true, "path_samples": samples, "path_denoise": denoise, "tone_mapping": "none" });
        render_3d_with(
            params,
            vec![
                json!({ "id": 1, "type": "shape_3d", "params": {
                    "shape": "plane", "size": [12, 1, 12], "position": [0, -0.5, 0] } }),
                json!({ "id": 2, "type": "shape_3d", "params": { "rotation": [0, 30, 0] } }),
                json!({ "id": 3, "type": "camera_3d", "params": {
                    "position": [0, 1.5, 4], "look_at": true } }),
                merge(4, &[1, 2, 3], json!({})),
            ],
        )
    };
    let media = TestMedia::default();
    let mut renderer = gpu().renderer();
    let denoised = render(&mut renderer, &scene(8, true).into(), 0.0, &media);
    if let Some(warning) = renderer.take_diagnostics().first() {
        assert_eq!(warning.code, "scene.denoiser_unavailable");
        let message = warning.message.to_lowercase();
        // What Unix and Windows say where the library isn't installed.
        let missing = ["no such file", "loadlibraryexw"]
            .iter()
            .any(|reason| message.contains(reason));
        let named = std::env::var_os("LUMEN_OIDN_DIR").is_some();
        assert!(missing && !named, "{message}");
        eprintln!("skipped: {message}");
        return;
    }
    let noisy = drawn(scene(8, false), &media);
    let clean = drawn(scene(1024, false), &media);
    let error = |frame: &Frame| -> u32 {
        every_pixel()
            .map(|(x, y)| u32::from(frame.pixel(x, y)[0].abs_diff(clean.pixel(x, y)[0])).pow(2))
            .sum()
    };
    let (before, after) = (error(&noisy), error(&denoised));
    assert!(after * 3 < before, "{before} noisy, {after} denoised");
}

#[test]
fn a_model_is_traced_as_it_is_posed_at_each_frame() {
    if !traces_rays() {
        return;
    }
    // Two of one model, posed apart. Their edges and textures are filtered differently.
    let nodes = [("Walk", -0.6), ("Run", 0.8)].iter().zip([1, 2]);
    let mut nodes: Vec<Value> = nodes
        .map(|(&(clip, y), id)| fox(id, json!({ "animation": clip, "position": [0, y - 0.6, 0], "scale": [0.013, 0.013, 0.013] })))
        .collect();
    nodes.push(light(
        3,
        json!({ "light": "directional", "rotation": [-40, 25, 0], "intensity": 3 }),
    ));
    nodes.push(merge(4, &[1, 2, 3], json!({})));
    let media = fox_media();
    let at = |frame: f64, traced: bool| {
        let params = json!({ "environment": 0, "supersample": 4, "path_tracing": traced, "path_bounces": 0,
            "path_denoise": false });
        let scene = render_3d_with(params, nodes.clone()).frames(30).fps(30.0);
        gpu().with_renderer(|renderer| render(renderer, &scene.into(), frame, &media))
    };
    let differing = |a: &Frame, b: &Frame| {
        every_pixel()
            .filter(|&(x, y)| (0..4).any(|c| a.pixel(x, y)[c].abs_diff(b.pixel(x, y)[c]) > 40))
            .count()
    };
    let [first, later] = [0.0, 9.0].map(|frame| [false, true].map(|traced| at(frame, traced)));
    let moved = differing(&first[0], &later[0]);
    for [rasterized, traced] in [first, later] {
        let off = differing(&rasterized, &traced);
        assert!(
            off * 4 < moved,
            "{off} pixels aren't as rasterized, where {moved} move"
        );
    }
}

#[test]
fn a_scene_that_cannot_be_traced_is_rasterized_with_a_warning() {
    let scene = |traced: bool| {
        let nodes = vec![
            json!({ "id": 1, "type": "shape_3d", "params": { "size": [0.2, 0.2, 0.2] } }),
            json!({ "id": 2, "type": "particles_3d", "params": { "count": 8, "speed": 1 },
                "in": { "object": 1 } }),
        ];
        render_3d_with(json!({ "path_tracing": traced }), nodes)
    };
    let media = TestMedia::default();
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
