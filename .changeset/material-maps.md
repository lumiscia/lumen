---
"@lumiscia/lumen-preview": minor
"@lumiscia/lumen-types": minor
---

`material_3d` takes `roughness_map`, `metallic_map` and `normal_map` rasters, and a `normal_scale` param, so a built-in shape, or a model with a wired material, can look like brushed metal or grained wood without exporting it as a glTF model. Each map reads its channels as a hex colour writes them, and the roughness and metallic maps' red multiplies `roughness` and `metallic`.
