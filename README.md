# kubakub nodes

ComfyUI nodes for working on an image part by part. Split a picture into named regions, give each one its own
prompt, material or movement, and put the result together in a compositor and on a timeline inside ComfyUI.

They were made for projection mapping on facades, so the examples use a building. The regions can come from masks
of anything else too. You can run the first examples without a model or any files of your own.

![Projection footage with tracked shapes joined by lines, and projection footage as a flowing point cloud](docs/images/hero.gif)

*Projection mapping footage with track draw (left) and pointclouder (right).*

[Install](#install) · [First steps](#first-steps) · [All nodes](docs/nodes.md) · [Documentation](#documentation)

## What you can do

### Split a facade into named regions

![A facade on the left, its numbered regions on the right](docs/images/facade_to_regions.jpg)

Use a colour matrix, a folder of After Effects masks, an Illustrator file, a sketch, SAM 3, a cryptomatte or a 3D
model. Each window, door or cornice becomes a region you can pick from a list. Named masks keep their names, so
`W_F1_*` can mean all the windows on floor 1. The other nodes use the same regions.

Start with **01 regions in 30 seconds** (no model). [More about regions](docs/regions.md)

### Paint each region with its own prompt

![The sample facade before, and after its walls, windows and door were painted from separate prompts](docs/images/region_prompts.jpg)

*The sample facade before and after, with Klein 4B. The walls, windows, door and trim have their own prompts.*

*region prompt* sets the prompt and how much may change. *region sampler* then paints the regions one by one with
Flux 2 Klein or Qwen Image 2.1. Regions you don't choose keep their original pixels. If you change one prompt, only
the regions it affects are sampled again. For many looks at once, *versions* makes a numbered sheet of drafts and
renders your picks at full size.

Start with **02 one prompt per region** (Klein 4B). [More about generating](docs/generate.md)

### Animate the windows, keep the building still

![Light moving in the windows of a painted facade while the walls stay still](docs/images/windows_ltx.gif)

*region video sampler* moves the regions you choose with LTX or MiniMax H3. *motion guide* turns a rough moving
clip from the director, a shader or a previz into a finished video that keeps its motion.

Start with **04 animate the windows** (LTX). [More about video](docs/director.md)

### Compose a scene in the director

![Layers clipped to windows and moved by behaviours in the director](docs/images/director.gif)

The director is a layer-based compositor in its own window. Add images, video, shapes, paint and lights, clip them
to parts of the building, and animate them with keyframes, behaviours or sound. You can also diffuse a layer again
without leaving the window. Export stills, video or ProRes.

Start with **03 director playground** (no model). [More about the director](docs/director.md)

### Draw moving material with shaders

![Six shader presets: clouds, grid flight, endless zoom, wireframe, eight bit and datamosh](docs/images/shader.gif)

Choose one of 74 presets by its moving preview and adjust it with sliders and colours, or paste a shader from
shadertoy.com. Use the result as it is, inside your regions, or as the material the region samplers paint from. In
the director, presets that work on a picture also become effects on the layers below:

![An eight bit effect moving across a facade in the director](docs/images/shader_effect.gif)

Start with **shader** or **region_materials** (no model). [More about shaders](docs/shader.md)

### Run masks and music across the building

![Animated window masks on the left, the same masks on the facade on the right](docs/images/masks.gif)

*mask field* and *mask animate* make reveals, bands and rings that follow your regions. You draw the timing as a
curve on the node. *sound* finds the beats, loudness and hits in your music and sends them to every node that
listens, so they all follow the same track.

Start with **mask_animate** or **sound** (no model). [More about masks](docs/masks.md) ·
[More about sound](docs/director.md)

### Work from the 3D model

![Stones of a facade model pushed out by a moving wave](docs/images/pieces.gif)

*scene render* opens an fbx, glb or blend file with Blender and renders clay, depth and ID passes from the
projector's view. Its objects become regions. You can place projectors in metres, make blend masks, see the show
from where the audience stands, and move single stones. The scene can also come live from Blender or Houdini.

Start with **07 3d model to regions** or **08 moving pieces** (Blender, no model).
[More about 3D](docs/scene3d.md) · [Live link](docs/live-link.md)

### Track a video, or turn it into a point cloud

*tracker* follows people, faces, lights, colours or things you name. *track draw* turns the tracks into moving
diagrams, and tracks can also steer shaders and director layers.

![Two facade clips with tracked parts, labels, connecting lines and depth contours](docs/images/tracker.gif)

*pointclouder* uses a depth node to lift a picture
or video into up to two million points. Set a camera move and push the points with wind, drawn forces or sound.

![Points pulled into the windows of a facade, and points flowing along drawn curves](docs/images/pointclouder.gif)

Start with **tracker_diagram** or **point_cloud**. [More about tracking](docs/tracking.md) ·
[More about pointclouder](docs/pointcloud.md)

### Cut the show and deliver it

![One show in ComfyUI: the node graph, the timeline below it, and a scene opened in the director](docs/images/three_levels.gif)

*Workflow 10: the graph, the timeline and the director. Waiting times are sped up.*

The *kubakub timeline* tab in the bottom panel holds the whole show. Each director is a block that you can arrange
with rendered clips, pictures and sound. *timeline render* outputs the frames and sound. There are also nodes for
colour matching, deflicker, retiming, brightness compensation and export.

Start with **10 facade show timeline** (Klein and LTX). [More about the timeline](docs/master.md) ·
[More about finishing](docs/post.md)

The *shelf* slides out from the screen edge (or press **Alt+S**) and keeps files, prompts and colours at hand. Its
library finds the renders you add to it by prompt, model or LoRA. [More about the shelf](docs/shelf.md)

## Install

In **ComfyUI Manager**, search for *kubakub nodes*, install and restart. You can also run
`comfy node install comfyui-kubanodes`, or install by hand:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/kubakubkub/ComfyUI_KubaNodes
python -m pip install -r ComfyUI_KubaNodes/requirements.txt     # the portable build: python_embeded\python.exe -m pip ...
```

You need ComfyUI 0.37.0 or newer. The only package this adds is OpenCV, if you don't have it yet. The 3D scene
nodes and light layers also need [Blender 4.2 or newer](https://www.blender.org/download/lts/). Video layers and
video export need ffmpeg. A few other nodes have [optional packages](docs/setup.md#requirements).

The pack is tested on Windows 11 with a 12 GB NVIDIA GPU (RTX 5070 Ti). Other systems are untested.

To try it without a GPU of your own,
[open it in Colab](https://colab.research.google.com/github/kubakubkub/ComfyUI_KubaNodes/blob/main/colab/try_kubakub.ipynb).
Read the notebook's warning before you share its link.

## First steps

1. Open **Workflow → Browse templates → ComfyUI_KubaNodes → 01 regions in 30 seconds** and queue it.
2. Open **03 director playground**. Add a layer, clip it to a floor, give it a behaviour and press play.
3. Download the Klein 4B files listed in [models](docs/MODELS.md), then run **02 one prompt per region**.
4. Go back to 01 and replace the sample with your own matrix and mask folder.

Nodes that read a file or folder use a built-in sample when that field is empty. [Setup](docs/setup.md) lists what
each part needs, plus the cache and menu settings.

## What's new

**0.7.6** is a security update; please update. Models, Blender and the shelf's library are now stricter about which
files a workflow or another computer can reach. YOLO tracking needs a recent ultralytics (tested with 8.4.189) and
torch 2.6 or newer. If yours is too old, the tracker says what to update.

New: **regions to mask files** saves your regions as named PNG masks and ID maps for After Effects,
Houdini or TouchDesigner. Start with
[`regions_to_mask_files.json`](example_workflows/regions_to_mask_files.json).

Tracker, track draw, compare, pointclouder and crop now tell you when their input has changed and they still show the
last run. All but crop can load the new one with a click (inside a subgraph, press Run). Panels on the nodes keep
the width of their node.

**0.7.5**: you can drop whole folders on the shelf and search its library by prompt, file name, model, LoRA or tag.
Click a file to see its settings or load its workflow. The shelf can also collect what you rendered this session.

Older versions are in the [changelog](CHANGELOG.md).

## Documentation

- **Start:** [all nodes](docs/nodes.md), [setup, requirements and caches](docs/setup.md), [models](docs/MODELS.md)
- **Images:** [regions](docs/regions.md), [generate](docs/generate.md), [shader](docs/shader.md),
  [masks](docs/masks.md), [sketch](docs/sketch.md), [crop and compare](docs/utils.md)
- **Video and show:** [director and sound](docs/director.md), [timeline](docs/master.md),
  [facade show app](docs/facade_show_app.md), [tracking](docs/tracking.md), [pointclouder](docs/pointcloud.md),
  [splat flight](docs/splat.md),
  [finishing](docs/post.md), [shelf](docs/shelf.md)
- **3D:** [scenes and pieces](docs/scene3d.md), [Blender and Houdini live link](docs/live-link.md),
  [render passes and cryptomatte](docs/from-renders.md), [relief panels](docs/fabricate.md)

Found a problem or missing something? [Open an issue](https://github.com/kubakubkub/ComfyUI_KubaNodes/issues).

## License

[GPL-3.0](LICENSE). The pictures and videos you make are yours. Sources, map data and adapted code are listed in
[CREDITS.md](CREDITS.md).
