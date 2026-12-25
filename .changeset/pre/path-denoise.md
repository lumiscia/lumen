---
"@lumiscia/lumen-preview": minor
"@lumiscia/lumen-types": minor
---

Path traced renders are denoised with Intel Open Image Denoise where it is installed, so 16 to 64 `path_samples` are often enough. `LUMEN_OIDN_DIR` names the folder holding it. Without it, the noise stays, with a `scene.denoiser_unavailable` warning; `path_denoise: false` turns denoising off.
