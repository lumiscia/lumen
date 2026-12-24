---
"@lumiscia/lumen-preview": minor
"@lumiscia/lumen-shared": minor
"@lumiscia/lumen-types": minor
---

Add the `audio_level(source, time, low_hz, high_hz)` expression, which follows how loud an audio or video asset is at a time in it, overall or in a frequency band, so a param can pulse with a kick drum. Each source is analysed once before the first frame, renders and the browser preview read the same levels, and the SDK takes a typed asset: `e.audio_level(assets.music, e.time, 30, 150)`.
