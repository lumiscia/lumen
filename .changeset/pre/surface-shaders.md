---
"@lumiscia/lumen-preview": minor
"@lumiscia/lumen-shared": minor
"@lumiscia/lumen-types": minor
---

`material_3d` takes a WGSL surface `shader` and its `uniforms`. The shader's `fn surface(in: SurfaceInput, material: Surface) -> Surface` changes the base colour, alpha, metallic, roughness, normal and emission after the params and maps are read and before lighting, in colour, mattes, shadows and data outputs, on every object a material is wired into. `surfaceShader` in `@lumiscia/lumen-shared` appends the uniform struct from typed `uniforms` and makes the material.
