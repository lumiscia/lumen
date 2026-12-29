---
"@lumiscia/lumen-preview": minor
"@lumiscia/lumen-cli": minor
---

`lumen render` and `lumen preview` download Open Image Denoise the first time a path traced render needs it, about 67 MB, and keep it in the user's cache folder. `LUMEN_OIDN_DOWNLOAD=0` turns that off.
