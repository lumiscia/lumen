---
"@lumiscia/lumen-preview": minor
"@lumiscia/lumen-types": minor
---

Add `path_tracing` to `render_3d`, with `path_samples` and `path_bounces`: reflections between objects, light bouncing between surfaces and shadows that soften with distance, from the same scene nodes. On a GPU without hardware ray tracing, on AMD GPUs, and in the browser preview, the scene is rasterized as before.
