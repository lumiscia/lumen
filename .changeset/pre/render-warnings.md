---
"@lumiscia/lumen-sdk": minor
"@lumiscia/lumen-types": minor
---

A succeeded render has `diagnostics`, the warnings it rendered with, each with its code, so a missing font or a scene drawn without path tracing no longer looks like a clean render. `lumen-server` sends them as `render.diagnostics`.
