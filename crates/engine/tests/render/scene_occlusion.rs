//! What `render_3d` draws with `ambient_occlusion`.

use lumen_engine::composition::Composition;
use serde_json::json;

use crate::support::scene::{SIZE, light, material, merge, render_3d_with, with_material};
use crate::support::{Frame, TestMedia, gpu, render};

/// A floor meeting a wall at the middle of the view, lit only from all around, with `strength` of
/// ambient occlusion within `radius`, through a lens of `f_stop`.
fn corner(strength: f64, radius: f64, f_stop: f64) -> Composition {
    let sheet = |id: u32, params| {
        with_material(
            json!({ "id": id, "type": "shape_3d", "params": params }),
            10,
        )
    };
    let nodes = vec![
        material(10, json!({ "color": "#ffffff", "roughness": 1 })),
        sheet(
            1,
            json!({ "shape": "plane", "size": [20, 1, 20], "position": [0, 0, 10] }),
        ),
        sheet(
            2,
            json!({ "shape": "plane", "size": [20, 1, 20], "rotation": [90, 0, 0],
                    "position": [0, 10, 0] }),
        ),
        light(3, json!({ "light": "ambient", "intensity": 0.5 })),
        json!({ "id": 4, "type": "camera_3d", "params": {
            "position": [0, 4, 4], "look_at": true, "fov": 40,
            "focus_distance": 5.66, "f_stop": f_stop } }),
        merge(5, &[1, 2, 3, 4], json!({})),
    ];
    let params = json!({ "environment": 0, "tone_mapping": "none",
                         "ambient_occlusion": strength, "ambient_occlusion_radius": radius });
    render_3d_with(params, nodes).into()
}

#[test]
fn ambient_occlusion_darkens_a_corner_and_leaves_open_surfaces() {
    let media = TestMedia::default();
    let mut renderer = gpu().renderer();
    let mut draw = |strength, radius, f_stop| -> Frame {
        let composition = corner(strength, radius, f_stop);
        renderer.compile(&composition).expect("the scene compiles");
        let compiled = renderer.created_program_count();
        let frame = render(&mut renderer, &composition, 0.0, &media);
        assert_eq!(renderer.created_program_count(), compiled);
        frame
    };
    let open = draw(0.0, 0.5, 0.0);
    // The fraction of its light a row keeps.
    let kept = |frame: &Frame, y: u32| {
        let linear = |frame: &Frame| {
            let value = f64::from(frame.pixel(SIZE.0 / 2, y)[0]) / 255.0;
            ((value + 0.055) / 1.055).powf(2.4)
        };
        linear(frame) / linear(&open)
    };
    let (wall, floor) = (SIZE.1 / 2 - 1, SIZE.1 / 2);
    // Half of what lights a surface comes from behind a tall wall it meets.
    let wide = draw(1.0, 8.0, 0.0);
    for y in [wall, floor] {
        let share = kept(&wide, y);
        assert!((0.48..0.6).contains(&share), "row {y} keeps {share}");
    }
    for f_stop in [0.0, 8.0] {
        let near = draw(1.0, 0.5, f_stop);
        for y in [wall, floor] {
            let share = kept(&near, y);
            assert!(
                (0.7..0.85).contains(&share),
                "f/{f_stop}: row {y} keeps {share}"
            );
        }
        for y in [4, 16, 48, 60] {
            let share = kept(&near, y);
            assert!(
                share > 0.98,
                "f/{f_stop}: row {y}, past the radius, keeps {share}"
            );
        }
    }
}
