---
"@lumiscia/lumen-preview": minor
"@lumiscia/lumen-types": minor
---

Keep the output of a `wgsl_shader` whose source can't read `lumen.time` or `lumen.frame` across frames, as for any node whose params and inputs hold still, instead of running it on every frame. A shader that reads either, or copies `lumen` whole, or is chosen by an expression, still runs every frame.
