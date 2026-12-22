# Setup

## What each part needs

Most of the pack runs on a plain ComfyUI. Add the rest when you get there:

- **Nothing extra:** regions, the region plan, masks, shader, sound, sketch, post and the director with still
  layers. Workflows 01 and 03, mask_animate, shader, shader_mix, region_materials and sound.
- **Image models** (Klein 4B is the smallest, see [docs/MODELS.md](MODELS.md)): region sampler, seam pass,
  versions, frame in frame, sketch to render. Workflows 02, 05 and region_materials_klein.
- **Video models** (any LTX 2.x or MiniMax H3: dev or distilled, fl2va or ref2va, fp8 / nvfp4 / int8 / GGUF, with or without a speed LoRA; tested on a 12 GB GPU): region video sampler, motion guide, keyframe clips. Plug in the model you have: the nodes see which one it is and sample it the way it needs. Workflows 04 and motion_guide.
- **Blender (4.2 or newer, 5.x included):** everything under 3d / scene and 3d / pieces, and light layers in the director. Workflows 07 and
  08 use the sample model; your own file needs no camera (kubakub projector). Workflow clay_to_final.
- **Your own files**, for the nodes that read them: an Illustrator file, render passes, ID renders or a cryptomatte
  EXR, a video clip for 06.

**An empty file field is the sample.** Every node that reads a file or folder of yours (scene render, render
passes, regions from id renders, regions from cryptomatte, regions from illustrator, the mask folder of regions
from matrix / masks) runs on a built-in sample when the field is empty, and says so in its report. Pasting a path
is the only step to your own file. So the example workflows run without any file of yours. Packages, Blender and ffmpeg are listed under [Requirements](#requirements).

## Show only what you use

Copy `kubakub.ini.example` to `kubakub.ini` (same folder) and switch groups off, then restart ComfyUI:

```ini
[menu]
3d = off            # everything under kubakub/3d
lab = off
2d/motion = off     # no LTX / H3
```

Switched-off nodes are not loaded at all, so workflows that use them show them as missing until you switch them on
again. The console says what is hidden: `[Kub] kubakub.ini: 3d, lab off (21 nodes hidden)`.

Search the node menu for `kubakub`, or for words like *projection mapping*, *facade*, *sam*, *ltx*, *h3*, *blender*.

## Speed and caches

Unchanged work is never done twice, also across queues and (for the 3D scene) across ComfyUI restarts. The sizes
are settings in `kubakub.ini` (section `[settings]`, see `kubakub.ini.example`); the defaults suit a 12 GB GPU:

| what | cache | setting |
|---|---|---|
| region sampler | every region's result (keyed on its pixels, prompt, seed, settings, model) and every prompt encoding: one changed prompt re-samples one region | `region_cache_mb = 4096`, `cond_cache_mb = 2048` (0 = off). When the regions of one run do not all fit, the report says so: raise `region_cache_mb` |
| director sequence | the frames: moving the playhead or changing window-only settings reuses them; an identical export is not written twice | `director_seq_cache = 2` (results, 0 = off) |
| ltx region video / h3 clips | every clip; H3's enhanced prompt separately (steps or LoRA changes do not re-run the enhancer); models load once for all clips, and not at all while the director holds or nothing is animated | - |
| scene render / relight / walkthrough / tracker | ID passes, every relit frame, every walkthrough view, the tracks, on disk in the user folder (`kubakub_cache`), least recently used first above the cap | `cache_folder =` (empty = user/kubakub_cache), `cache_gb = 20` |
| Blender | one worker process stays loaded between jobs | `blender_idle = 600` (seconds), `blender_worker = off` to start it for every job |

## Requirements

**Tested with:** ComfyUI 0.38.2, torch 2.10 cu130, Python 3.12, Blender 5.2 (and 4.5), Windows 11, RTX 5070 Ti 12 GB.
Other systems are untested.

| needs | for | without it |
|---|---|---|
| ComfyUI **0.37.0** or newer | every node (V3 node API, advanced inputs; core SAM3, background removal, H3 guide) | modules fail to load (each one alone; the console says which) |
| torch, numpy, scipy, Pillow | everything | come with ComfyUI; no torch / CUDA version of its own |
| **OpenCV** (`opencv-python-headless`, in requirements.txt) | almost everything | the pack does not load; keep an OpenCV build you already have |
| shapely | regions to vector: outlines | that feature only |
| scikit-image | regions to vector: centerlines | that feature only |
| PyMuPDF | regions from illustrator, vector PDF | that feature only |
| imageio | EXR ID maps in regions from id maps | PNG ID maps still work |
| trimesh | mesh to field | that node only |
| onnxruntime | onnx style transfer | that node only |
| ultralytics (tested with 8.4.189) and torch 2.6 or newer | tracker: people and things (yolo), outlines | those finders only; the other finders still work |
| mediapipe | tracker: body, hands and face points | those finders only |
| **Blender 4.2 or newer** (found in Program Files or on PATH; else `blender = ...` in kubakub.ini) | scene render, light layers, relight | the 3D scene nodes and light layers |
| **ffmpeg** (imageio-ffmpeg or on PATH) | video layers, director sequence export, kubakub export | video in the director and exports |

At startup the console prints `[Kub] N nodes from M modules` and, only when something is missing, one line per
problem (`kub_env.py`), e.g. `[Kub] not installed (only these features are off): regions to vector (outlines) -> pip
install shapely`. The models used by the example workflows (Klein, Qwen Image 2.1, LTX 2.5, MiniMax H3) are listed in
each workflow's read-me note; the nodes themselves need none.

## Tests

Every group has a model-free test in `tests/`, e.g. `python_embeded\python.exe ComfyUI\custom_nodes\ComfyUI_KubaNodes\tests\test_plan.py`.
