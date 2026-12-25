---
"@lumiscia/lumen-cli": minor
---

`render` and `preview` resolve with the render's warnings in `diagnostics`, each with its code, so a script can act on a missing font or a skipped effect instead of reading stderr. `lumen render` and `lumen preview` take `--report <path>` to write the same warnings to a file as JSON.
