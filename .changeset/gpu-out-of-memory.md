---
"@lumiscia/lumen-preview": minor
"@lumiscia/lumen-cli": minor
---

A render the GPU has no memory for now fails with `render.out_of_memory` instead of crashing `lumen` or `lumen-server`, also when it is the denoiser that runs out. `LUMEN_GPU_MEMORY_LIMIT_PERCENT` makes renders fail that way before they take all of the GPU's memory.
