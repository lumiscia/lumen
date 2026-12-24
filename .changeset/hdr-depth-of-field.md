---
"@lumiscia/lumen-preview": minor
"@lumiscia/lumen-types": minor
---

Depth of field blurs highlights at their full brightness. `render_3d` averages the views through an open lens as light and tone maps them once averaged, so a lamp or a glint brighter than white blurs into a bright disc rather than a grey one, and still glows over a transparent background. Rasters shown unlit, such as video on an `image_plane_3d`, and the `fog_color` keep their exact colours, and what is in focus looks as it does through a pinhole. Renders without an open lens don't change.
