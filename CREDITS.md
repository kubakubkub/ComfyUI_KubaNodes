# Credits

- Crop sampling with the crop latent as reference, and the two-band blend idea:
  GianlucaMancuso/ComfyUI-TiledUpscale (github.com/GianlucaMancuso/ComfyUI-TiledUpscale).
- Clamped mean/std colour match, consistent noise idea: Gavr728/ComfyUI_KleinTiledUpscaler.
- Differential diffusion step (`kubakub/seams.py`): adapted from ComfyUI core
  comfy_extras/nodes_differential_diffusion.py, originally github.com/exx8/differential-diffusion. The change map
  of a region's material (`kubakub/adapters.py`, change_by_steps) uses the same idea, counted in steps.
- Pixel drift of whole-picture edits as a thing to correct (`kubakub/align.py`; the method is our own):
  github.com/Mozer/ComfyUI-PixelDriftFix (Mozer).
- Pruna 8-step sigmas (`kubakub/schedules.py`): model card of
  huggingface.co/PrunaAI/Pruna-Qwen-Image-2.1 (PrunaAI).
- Flux 2 schedule (`kubakub/adapters.py`): copied from ComfyUI core
  comfy_extras/nodes_flux.py (github.com/comfyanonymous/ComfyUI, Comfy Org).
- Video layers (`kubakub/director/media.py`): stream parsing, the two-step seek, the raw frame pipe and the
  audio read adapted from ComfyUI-VideoHelperSuite (github.com/Kosinkadink/ComfyUI-VideoHelperSuite,
  Kosinkadink / AustinMroz).
- A sound as a held audio latent in the region video sampler (`nodes/motion/nodes_video.py`): the wiring of
  RuneXX's custom-audio LTX workflows (huggingface.co/RuneXX/LTX-2.3-Workflows).
- The buildings of kubakub scene surroundings: map data (c) OpenStreetMap contributors, under the Open Database
  License (openstreetmap.org/copyright), fetched through the Overpass API (overpass-api.de). Its real ground:
  the Mapzen / Tilezen terrain tiles on AWS Open Data (SRTM, EU-DEM and other open sources; attribution list at
  github.com/tilezen/joerd/blob/master/docs/attribution.md).
- The shader presets *vhs tape* and *composite video* (`kubakub/shaders/`): the steps and their order follow the
  signal chain of ntsc-rs (github.com/valadaptive/ntsc-rs, valadaptive), found through olegchomp's TouchDesigner
  version (github.com/olegchomp/ntsc-td). *scan modulation*: the idea of olegchomp's td-modulation
  (github.com/olegchomp/td-rnd). All three are written new as single shader passes.
- The shader presets of the type *grade and lens* (`kubakub/shaders/60_*` - `71_*`): which effects belong in such
  a set follows GIPS by Martin J. Fiedler (github.com/kajott/GIPS), found through theRealAi's ComfyUI-GLSL
  (github.com/theRealAi/ComfyUI-GLSL). All are written new for this pack.
- A colour as a control of a shader, and the idea of a picker for it: comfyui_glslnodes by Patricio Gonzalez Vivo
  (github.com/patriciogonzalezvivo/comfyui_glslnodes). Written new (`kubakub/shadertoy.py`, `web/kubakub_shader.js`).
- The distance functions and smooth joins a kubakub shader can use for a 3D scene (`kubakub/shadertoy.py`, SDF):
  Inigo Quilez, iquilezles.org/articles/distfunctions.
- MKL colour transfer: Pitie & Kokaram 2007, as in the color-matcher library
  (github.com/hahnec/color-matcher); reimplemented in torch in `kubakub/ops.py`.
- The Hanken Grotesk font in `web/fonts` keeps its own SIL Open Font License.
- Splat flight (`kubakub/splat.py`, `web/kubakub_splat.js`): the projection, the low-pass and the colours by direction follow
  "3D Gaussian Splatting for Real-Time Radiance Field Rendering" (Kerbl, Kopanas, Leimkuehler, Drettakis 2023,
  repo-sam.inria.fr/fungraph/3d-gaussian-splatting). The splats' and cameras' frames follow ComfyUI core
  comfy_extras/nodes_gaussian_splat.py (Comfy Org). The path's slopes: PCHIP (Fritsch and Butland 1984; in Python SciPy's). The rest is written new.
- Image to splat (`kubakub/splat_lift.py`): takes the depth of MoGe (Microsoft) from ComfyUI core's MoGe nodes; the
  axes of its panoramas follow ComfyUI core comfy_extras/nodes_moge.py (Comfy Org). Two layers of splats from one
  picture: the idea is also in Apple's SHARP (arXiv 2512.10685); no code or weights from it. Written new.
