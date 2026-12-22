# 3D scene (3d / scene)

The festival's 3D file, read by Blender in the background: the projection view with ID passes and real distances, previz from the audience, and even brightness on the building.

## kubakub scene render

A festival's 3D file -> the projection view, metric depth and ID passes that the region tools
already read. Example: `example_workflows/scene3d_to_regions.json`.

- **`file` empty** = the built-in sample building (kubakub sample model with its default size), so the node
  runs as it is; paste the path of your own file to replace it.
- **Files**: .blend .fbx .obj .abc .glb .gltf .stl .ply .usd(a/c/z). Blender (4.2 or newer, 5.x included) runs headless as a
  subprocess (found in `C:\Program Files\Blender Foundation`, or `blender = ...` in kubakub.ini; the `blender_path` input picks one of the installed ones);
  it is not imported into ComfyUI's Python. **.c4d** cannot be read outside Cinema 4D: ask for FBX or
  Alembic. The source file is only read, never saved.
- **Camera**: a connected **kubakub projector** (below), else `camera` by name, else the file's active camera,
  else the first one, else a front camera framing the model: it stands in front of the side the model is widest
  across (a facade is wide and shallow), level with its middle. Resolution 0 = the file's render size; FBX / OBJ / Alembic carry none, so a size
  in the camera name (`RENDER_CAM_3200_2160PX`) is used, else 1920x1080 with a note. FBX round trips
  can flip the lens shift: when the imported camera sees almost none of the model and the flipped shift
  frames it, the flipped one is used and the report says so.
- **What Blender does** (one call, cached per file / camera / size / frame in `ComfyUI/temp/kuba_scene3d`):
  flattens everything render-visible into world-space meshes (modifiers applied, instances real),
  renders a Workbench clay view, and one Cycles sample without AA that stores, per pixel, the face it
  sees, its world position and normal. The test facade (20k faces, 3200x2160): 4.5 s on the GPU (OptiX).
- **ID passes** are computed in numpy from that (no re-render when a threshold changes):
  | pass | what |
  |---|---|
  | `shelves` | the facade's depth steps found from the depth histogram along the facade normal, named by their offset from the main wall: `shelf_+0.35m` = 35 cm in front |
  | `layers` | fixed depth bands around the main plane: deep_recess / recess / facade / relief / projection (`layer_bands_m`) |
  | `facing` | front / top / underside / side / back (relative to the facade normal and world up) |
  | `planes` | connected coplanar face patches (`plane_angle_deg`, `plane_offset_m`) |
  | `parts` | loose parts: every separately modelled stone, frame, cornice ... |
  | `objects` / `materials` / `collections` | from the file, written when more than one is visible |
  The main plane = the dominant direction of the camera-facing pixels at the depth where most of them lie.
- **Outputs**: clay, the `preview_pass` ID map, depth (near = bright), normals, a coverage mask (scope for
  the region nodes), the ID-map folder (-> **kubakub regions from id maps**, same format as the Houdini
  renders), `scene_json` (camera matrices, lens, shift, bbox, shelves) and a report. `save_folder` copies
  ID maps, legends, clay and scene.json for Houdini / After Effects.
- Tested on a 3200x2160 station facade: the .blend and the .fbx give the same result (camera
  RENDER_CAM_3200_2160PX, 16 shelves from -0.46 to +0.81 m, 450 parts); `parts` as regions gives 423
  regions (every stone, voussoir, frame, pediment). From ID Maps needs ~2 min for that many parts,
  ~9 s for shelves.
- Model free test: `tests/test_scene3d.py` (synthetic facade through the passes and From ID Maps; with
  Blender installed also a real OBJ export).
- `unit_scale` (optional): **0 = auto** (the default): a model over 300 units across is read as centimetres
  (a 2470 unit scan = 24.7 m), a very big one as millimetres, else as metres; the report says what it took. Any
  other value is used as it is (e.g. 0.01 for cm, or for FBX exports that come in ~0.5 m wide); the report warns
  when a model is under 2 m or over 2 km.
- The last output `scene` feeds the two nodes below.

### Live from Blender or Houdini: model, press refresh

Instead of a file path, the scene that is open in Blender or Houdini right now: you model, move the view, press
**refresh from blender** / **refresh from houdini** on the node: only the scene render runs and its preview shows the
new state. Press Run for the rest of the workflow; the render then comes from the cache.

**Install** the Blender add-on or the Houdini package once: step by step in [live link](live-link.md) (also how to check it works, update and remove it).

- **Blender**: `source` = **live blender**, press **refresh from blender**. Blender saves a copy of the scene into
  the live folder (your .blend is not saved, renamed or changed) and answers; the node renders that copy.
- **Houdini**: press **comfy link** on the kubakub shelf once per session, then `source` = **live houdini**, press
  **refresh from houdini**. Houdini writes what /obj displays at the current frame as Alembic (hidden objects are
  left out; your .hip is not saved) and sends the view.
- **Camera**: the **camera: … ▾** button lists the cameras of the open scene (the link sends their names every
  few seconds) plus **what you look through**: the viewport view (perspective or orthographic, with the viewport's
  field of view along the render's long side), or the camera you look through (Blender: Numpad 0; Houdini: the
  viewport's camera menu, with its focal length, aperture, resolution and screen window offset). A picked camera
  is used whatever the viewport shows, so you can keep modelling in another view; a camera that was deleted or
  renamed since = what you look through, and the report says so. A connected projector wins over all of them.
  Houdini only exports the scene again when it changed: another camera or view reuses the last Alembic. After an
  update of the pack: install the Blender add-on again / restart Houdini (the report says when the link is older).
- **Frame size**: Blender = the scene's render resolution; Houdini = the camera's resolution, or for a viewport view
  the viewport's shape at 1920 across (the report says it). `width` / `height` on the node win.
- **Nothing changed** since the last refresh (no edit, same view, frame and size) = the app answers with the same
  copy, so the node and everything after it come from the cache. A change = a new copy (the last 3 are kept).
- **App closed** (or the link off): the scene as it was last sent, said in the report; nothing sent yet = the
  sample building with a note. The app busy for longer than `live_wait` seconds (e.g. rendering): the last copy,
  with a note. Blender and Houdini can be open at the same time: each answers only its own refresh.
- The link is files in one local folder, no network and no port: `live_folder` in kubakub.ini (default
  `~/kubakub_live`, i.e. your user folder); Blender's add-on preferences name the same folder, the Houdini
  installer copies the setting into the package. The report's first line says where the scene came from (app,
  file, viewport or camera, time of sending).
- Cinema 4D: not yet (it can answer the same files, see `kubakub/scene3d/live.py`).
- Model free test: `tests/test_live.py` (fake apps answer through the folder).

### Architecture passes: windows, columns, left / centre / right, floors

Three passes of kubakub scene render group the facade the way you talk about it (no AI model, from the 3D
position / depth / normal of every pixel; `kubakub/scene3d/architecture.py`):
- **elements**: windows (openings behind the wall, and blind windows a frame closes in; an arcade is split into
  one region per arch), window_frames (what stands out around them), columns (tall narrow protrusions: pilasters,
  quoins), cornices (long horizontal ones), relief (other protrusions), wall, roof (above the top cornice belt where
  the facade narrows: dormers, attic, pediment).
- **sections**: left / centre / right … where the wall steps forward or back (the most common front-facing depth
  over 1.5 m; steps over 15 cm, sections at least 3 m wide), else thirds.
- **floors**: ground_floor, floor_1 … from the rows of windows and the cornice belts, roof above.

Use **elements** as the regions pass of From ID Maps (split "*": every window, column … its own region, grouped
by class) and **sections floors** (plus shelves / facing / layers if wanted) as tag passes. Selectors everywhere
(clip to, holes, glow, plan rules): `group:windows`, `tag:left`, `tag:left group:windows` (space = and),
`tag:floor_1 group:windows`, `group:windows, group:columns` (comma = or). The director's clip to picker lists the
groups, the tags and these combinations. What "shelf_+0.30m" means: a depth slice 30 cm in front of the main wall
(the shelves pass; -0.46 m = 46 cm behind it). 3200x2160 test facade: 27 windows (7 arches, 7 + 7 upper, 2 attic, 4 dormers),
left / centre / right at the avant-corps, ground floor / floor 1 / floor 2 / roof.

## kubakub projector: where the projector stands

For a file without a camera, and for trying another spot or lens on a file that has one. Connect it to
`projector` of scene render; the file's camera is then not used. Set scene render's `width` / `height` to the
projector's resolution.

| input | |
|---|---|
| distance_m | metres from the wall. 0 = as far as the throw ratio needs to cover the model |
| offset_m | metres along the wall from the middle of the facade, + = to the right as the audience sees it |
| height_m | metres above the ground (the lowest point of the model): a tower, a balcony, a roof |
| throw_ratio | distance / picture width, as on a lens data sheet. 0 = the picture just covers the model |
| aim | **lens shift**: square to the wall, the picture shifted onto the model, verticals stay vertical. **tilt**: turned to the middle of the model (keystone). **straight**: square to the wall, no shift |
| side (advanced) | which side of the model is the facade: auto, or front / back / left / right (Blender's axes) |
| turn_deg (advanced) | the projector's direction turned around the building, for a spot at an angle to the facade |
| margin (advanced) | free border around the model when the picture is fitted |

The wall is the depth where most of the surface facing that side lies. The scene report says where the projector
ended up, its picture on the wall in metres, the lens, and how much of the model the picture covers when a given
throw ratio is too long. Everything after scene render (measure, preview, relight, pieces, compensation) uses
that projector. Logic and test: `kubakub/scene3d/autocam.py`, `tests/test_autocam.py`.

## kubakub projector blend: several projectors

One **kubakub projector** and one **kubakub scene render** per projector, all on the same file; connect their
`scene` outputs (2 to 4). Where two or more projectors reach the same surface, each one's share falls off towards
the border of its own picture over `ramp` (a share of the picture's short side), and the shares add up to 1 in
light; `gamma` (2.2) turns that into pixel values. A surface only one projector reaches (the side of a window
reveal) keeps that projector's full picture. Outputs: one mask per projector in its own picture size (multiply
your frames with it, or load it as the blend mask in the media server), a preview per projector (orange = shared)
and a report with the shares. With only 2 or 3 projectors the masks of the missing ones (`mask_3`, `mask_4`) are
all white at the size of projector 1, so multiplying with them changes nothing. The regions, plan and sampler run
once per projector, on its own scene render.
Example: `example_workflows/projector_blend.json`.

## kubakub sample model

In the project menu: the sample facade as a 3D file in metres (an .obj in ComfyUI's temp folder), to try all of
this without a file. Stones in courses, arches with voussoirs, framed windows with glass behind the wall,
pilasters, sill bands, cornices and a door: about 640 loose parts, objects named by element (`wall_F1`,
`window_F2_C03`, `pilaster_04`), four materials. It has no camera. Scene render uses it by itself when its
`file` is empty (starters `07_3d_model_to_regions` and `08_moving_pieces`); the node is for other sizes. Test: `tests/test_sample_model.py`.

## kubakub scene measure: real distances

From the projection view's per-pixel world positions and normals:
| value | meaning |
|---|---|
| distance_m | projector to surface |
| incidence_deg | angle between the projector ray and the surface normal (0 = square on) |
| pixel_mm | size of one matrix pixel on the building (square on) |
| brightness | cos(incidence) / distance^2, relative to the typical square-on facade (1.0) |
| offset_m | offset from the main wall, + towards the audience |
| area_m2 | per region: real surface area |
| viewer_distance_m | per region: distance to the audience spot |

Outputs a colour map of one value, the **regions** with a `scene` entry per region (and the tag
`grazing` above `grazing_deg`, usable in plan rules), a tab-separated **table**, and a **viewer**
built from the projector frame on the main wall (real facade width and bottom edge) and your audience
spot (`viewer_x_m` from the frame centre, `viewer_distance_m`, `eye_height_m`) for frame guide / Frame
Compose. The uniform-scale viewer model is exact for a projector aimed square at the facade (lens shift,
no tilt), as in a festival template.

| output | |
|---|---|
| regions | the regions with their measurements. Empty when no regions are connected to the node: leave it unconnected then |
| viewer | the audience spot; connect it to `viewer` of scene preview, scene relight and pieces render to use the same spot everywhere |
| map | the chosen measurement in colours |
| table | the measurements per region, tab separated |
| report | frame on the wall, medians, the viewer, the colour range and what 0 and 1 of `raw` stand for |
| raw | the chosen measurement as a grey mask, not colourised: 0 = the lowest value of the colour range, 1 = the highest (distance: white = far), 0 outside the building |

The test facade (file camera at ground level, 33 m from the wall): frame 33.35 x 22.51 m, ~11 mm per matrix pixel,
incidence 3-83 deg; sills and ledge tops get ~40 % of the wall's brightness; 1048 regions in 6 s.

## kubakub scene preview: previz from the audience

The matrix (one image or a batch of video frames) is projected from the file's camera onto the model
and rendered from audience spots. Place them on the **map on the node**: click = a new spot, drag = move it
along and away from the wall, wheel over it = eye height, double click (or Delete) = remove. Before the first run
the map is a plain grid with the wall as a line; after one run it is the real top view with your model, the
buildings around and the projector. The `spots` text says the same in numbers, one spot per line: `x from the
frame centre, distance from the wall, eye height` (m), and changes with the map. Each spot is one Blender render (cached); every pixel of that view is projected
into the projector image and depth tested against the projection view, so surfaces the projector cannot
reach stay at `ambient` (projection shadow, also a MASK per spot). `physical` darkens steep / far
surfaces like a real projector. The lookup is computed once per spot, so frames cost one remap each.
Output batch: per spot all frames. 3200x2160 test facade: ~3 s per new spot; from 12-15 m to the side about 10-16 % of
the visible building is in projection shadow. Optional `background` (image or frames, looping) fills
everything behind the building, scaled to cover the view.

| input | |
|---|---|
| matrix (optional) | the picture or frames to project. Nothing connected: the clay views alone, at full brightness, without a picture |
| viewer (optional) | the audience spot of scene measure / project settings. Connected: it replaces the typed `spots` (one view from there) |

`clay_color` (a colour picker, almost white by default) is the colour of the model and its surroundings where no
picture lands. `look` draws them as `clay`, as `wireframe` (the edges as lines in the clay colour on black, not
dimmed by `ambient`) or as `clay + wireframe`. The lines come from the passes the view already has (a new face, a
turn of the surface, a step in depth), so changing the shader or the colour renders nothing again. Scene
walkthrough has the same two inputs; scene relight and pieces render have `clay_color` (white = the neutral clay).

## kubakub scene walkthrough: previz video

The same previz along a camera path. Draw the walk on the **map on the node**, as on scene preview: click = the
next point, drag = move it, wheel = eye height, double click = remove; the dashed line is the walk in the order of
the points. The `path` text says the same in numbers, one keyframe per line, `x, distance, eye[, look_x,
look_height]` (m, x / look_x along the wall from the frame centre; a look point is typed, the map shows it as a
thin line to the wall); the keys are spread evenly over
`seconds` and joined by a smooth spline, the camera looks at the frame centre unless a look point is
given. Frame i of the walk shows matrix frame i (looping), so an animated matrix plays in sync; the
optional `background` (still or frames) sits behind the building. Output: IMAGE frames -> core Create
Video -> Save Video. Blender renders 25 camera positions per session (then the chunk is deleted from
temp). The 3200x2160 test facade at 960x540: 0.64 s per frame (150 frames in 96 s). Note: a loader that outputs a *list*
(Load Images From Dir With Names) needs core Rebatch Images before the matrix input, otherwise ComfyUI
runs the walkthrough once per image.

| input / output | |
|---|---|
| matrix (input, optional) | the picture or frames to project. Nothing connected: the walk past the clay model, without a picture |
| fps (input) | frames per second, a whole number typed on the node; the decimal fps output of other nodes does not connect to it |
| frames | the walk as video frames |
| report | frame count, time, views rendered or from the cache, the projection shadow share |
| fps (output) | the frames per second of the walk as a decimal number, for Create Video |
| shadow | per frame a mask: 1 where the audience sees the building but the projector does not reach it |

A walk has many spots, so this node has no `viewer` input.

## kubakub scene relight: lamps, HDRI, the lit place

The model lit in Blender Cycles: an HDRI `environment` (Blender's built-in ones or your own `hdri_file`), lamps,
masks that glow, and your picture (input `matrix`) cast as light from the projector. Lamps are one line each in `lights`, in metres
from the facade: `point | area | spot  x  height  distance  watts  [#colour]  [size | angle]` (x along the wall
from the middle, height above the ground, distance from the wall towards the audience) or
`sun  azimuth  elevation  strength  [#colour]`.

- **The plan on the node.** Below its inputs the node shows the place from above, the audience at the bottom
  (after the first run: the real model, projector, audience camera and surroundings; before it a plain grid). Drag
  a lamp to move it along and away from the wall (Shift = whole metres), turn the mouse wheel over it for its
  height, click it for its watts, colour, size or angle; a sun is dragged around the rim to where it shines from.
  `+ point / area / spot / sun` add lamps, `remove` or Delete takes the selected one out. The plan writes the
  `lights` text and follows it when you type there, so the text stays the one truth. The node no longer shows its
  render on itself: connect a preview to `image`.
- **`camera = projector`** (default): the matrix view, the building alone: content, or a base for the director.
- **`camera = previz`**: the very viewpoint of kubakub scene preview: connect the `scene` output of scene preview
  to this node. Same spot, lens and picture size; `previz_spot` picks which line of its `spots`.
- **`camera = audience`**: from a spot in front of the building (`audience_distance_m`, `audience_offset_m`,
  `eye_height_m`, `lens_mm`), with its surroundings when kubakub scene surroundings is connected: the lit place as
  a visitor sees it. A high `eye_height_m` (20-60) gives the view from above. The numbers mean what a scene
  preview spot means (x along the wall, distance, eye height). On the node's plan the camera is the violet ring
  with its angle of view: drag the ring to move it, drag the dot in front of it to turn it (`audience_turn_deg`,
  0 = looking at the middle of the facade). With real ground (`terrain = real heights`) the eye height counts
  from the ground under the camera.
- **`live`** (the pill under the plan): every time you drop a lamp or the camera, or change one of the plan's
  fields, the workflow is queued again, so walking the camera around the square gives one picture after the
  other. Only what changed runs. For quick looks lower `resolution_scale` (0.3) and `samples` (16); set
  `plan_width_m` to keep the plan's scale fixed while you move far.
- **`view`** is the tone mapping. `Neutral` (default) keeps the projected picture's colours, also when it is
  bright; `AgX` is filmic and good for lamp moods, but it bleaches a projection towards white however bright
  you make it; `Standard` shows exact colours until they clip.
- **`projector_mode`**: `light` casts the picture like a projector (it shines by itself); `paint` makes it the
  wall's colour, only as bright as the lamps make it.
- **Too bright?** `projector_brightness` 1 lands the picture at about its own brightness, as in the previz;
  lamps add to it. Lower `exposure`, the lamps' watts or `env_strength`; the report says when a large part is
  burnt out to white. A projection only shows where the lamps leave the wall dark.
- **`matrix`** takes one picture: of a batch only the first frame is used (for moving pictures use the director
  or pieces render).
- **`environment = file`** with an empty `hdri_file`: the built-in night environment is used and the report says so.
- **`viewer`** (optional): the audience spot of scene measure / project settings. With
  `camera = audience` it replaces `audience_distance_m`, `audience_offset_m` and `eye_height_m` of this node;
  dragging the ring on the plan then does not move the camera.
- **`plan`** (output): the light plan from above, the audience at the bottom. Every lamp in its colour with its
  number (its line in `lights`) and height, a spot with its aim, a sun as an arrow from where it shines; the model
  in orange, the projector as a dot, the audience camera as a ring, the surroundings in grey. Change a lamp's x or
  distance and watch it move on the plan.

## kubakub scene surroundings: the street around the building

A festival file is the building alone, so every previz shows it in the void. This node adds the neighbourhood as
plain boxes: put it between **scene render** and **scene preview / scene walkthrough / pieces render / scene
relight**. Example: `example_workflows/scene_surroundings.json`.

- **`location`**: the middle of your facade on a map, as `latitude, longitude` (Google Maps: right click on the
  wall, click the numbers to copy them; a link with `@lat,lon` works too). The buildings within `radius_m` come from
  OpenStreetMap. **Empty** = a sample square, so the node runs as it is and nothing is downloaded.
- **One download per place.** The node sends the coordinates and the radius to the OpenStreetMap server
  (overpass-api.de) once and keeps the answer in `ComfyUI/user/kubakub_cache/surroundings`; after that the place
  works offline, also for a smaller radius or a spot a few metres away. The map server is busy at times: the
  node asks three times, and if it still gets no answer it uses what is on this computer for that place and
  says so in the report. Downloads are **off by default**: write `surroundings_download = on` under `[settings]` in kubakub.ini to allow them (the node's error says so when a place is not on disk yet). Nothing else in the
  pack uses the network.
- **The fit is found on the map.** The footprint nearest to the location is the building itself: its wall there
  gives the compass direction of the facade, which is turned onto your model's facade, with the location on the
  middle of the model at ground level. `own_building = remove` leaves that footprint out (your model stands
  there); `keep` is for a model that is only the facade. If the fit is a little off: `turn_deg`, `along_m`,
  `out_m`, `lift_m`, or `facing_deg` to set the direction by hand.
- **Heights**: the map's height where it has one, else its level count x 3 m, else `default_height_m` (0 = the
  median of the buildings around that have one). In many towns most heights are unknown and every block gets
  the same height: good for sight lines and shadows, not for a skyline. For true roofs use your own file.
- **`terrain = real heights`**: the real ground of the place instead of a flat disc: hills, slopes, river banks.
  The heights come from the open terrain tiles on AWS (one more download per place, kept like the map), the
  buildings are set down on the ground and the audience cameras of the previz stand on it. The data is coarse
  (about 10-30 m between real measurements, and in a dense town it partly follows the roofs), so it shows the
  lie of the land, not kerbs or steps. That is why the ground stays level within `level_m` (40 m) of the facade
  and blends into the real heights beyond: your model stands on even ground. For a truer ground bring it in your
  own `file`.
- **`file`**: your own surroundings model instead of the map (.glb .fbx .obj .abc .usd ...), in the same space as
  the building: a city model, a Houdini export, a scan. `file_scale` brings it into metres. Not .blend.
- **Outputs**: `scene` (the same scene, now with surroundings), `plan` (top view, the audience at the bottom:
  surroundings grey, your model orange, the left-out footprint as a violet line, the projector as a dot), `view`
  (the clay model in its street, from above or from the street) and a report that warns when the projector
  stands inside a neighbouring building.

The surroundings are context only. They never become regions, IDs, pieces or glow, and the projection never lands
on them. In **scene relight** from the projector they stay out of the picture (it remains the matrix of the
building alone) but shade the building and bounce light; from an audience view (pieces render, `view = audience`)
they are in the picture, in the same clay as the building. A dense old town (about 280 buildings within 250 m): 3.5 s to download, under 1 s per
view more than without.

## kubakub brightness compensation: even light on the building

A projector lights the parts of the building that are near and face it brighter than far or turned-away parts
(light falls off with the square of the distance and with the angle). Put this node last, before the export: it
takes your finished frames and the scene from **kubakub scene render**, and darkens the bright parts so the content
reads equally bright everywhere. Works in linear light, 3200x2160 x 25 frames in about 4 s.

- `match`: **dim areas** = as even as the dimmer parts (most even), **average** = only the brightest parts come down.
- `strength`: 1 = fully even, 0.6 keeps a little of the natural falloff.
- `lift_dim_up_to`: 1 = never brighter than your content. Above 1 the dim parts are lifted as well; the report says
  how many pixels clip.
- `regions` (optional): one gain per region, so a window never gets a gradient inside.
- Side faces of mouldings hit at a grazing angle (`grazing_deg`, 60) are dim by nature and don't set the level;
  otherwise they would darken the whole building.

The `gain_map` output shows what changes, in colours. The `gain` output (last) is the real gain as a mask at the
size of your frames, in linear light: white = a gain of 1.0 (unchanged), darker = darkened more; with
`lift_dim_up_to` above 1, white is the highest gain. The report says the range. Example: the last group in `example_workflows/scene3d_to_regions.json`.

### Minimum piece size

`min_size_m` on kubakub scene render (default 0.5 m): every connected piece of every ID pass is measured
  across the wall (largest of its width along the wall and its height, depth ignored); pieces below the
  limit take the label of the neighbour they share the longest border with (pieces without a neighbour
  stay). 3200x2160 test facade: planes 3018 -> 1352 at 0.5 m / 535 at 1 m, parts 450 -> 389 / 226; at 1 m the arched
  windows become one surface each while the >1 m rusticated stones stay separate. ~3 s per pass.

## Moving pieces (kubakub/3d/pieces): a small MOPS

The facade model's own parts move: every loose part of the model (a stone, a window frame, a cornice block, a
dormer) is a piece. Build a chain like in MOPS for Houdini:

- **kubakub scene pieces**: the pieces of a scene render. `min_size_m` keeps small parts still, `max_size_m` big ones
  (whole wall panels), `keep_largest` the wall they sit on. The preview shows every piece in its own colour; the
  `mask` output (last) is 1 on the pieces that can move, at the scene's size.
  With **regions** connected (regions from id maps, masks, cryptomatte ...) every part belongs to the region most
  of it is in: `regions: one piece each` moves every region as one block (a floor, a bay, all windows),
  `regions: parts inside` moves only the parts in the regions of `which regions` (names, `group:windows`, `tag:left`).
- **kubakub pieces falloff**: how strongly a transform acts on each piece over time.
  *wave*: a front runs across the facade (`direction`, `speed` in m/s, a soft edge of `width` m) and the pieces it
  passed stay moved. *pulse*: a band of `width` m runs across; pieces move and come back. *stagger*: one piece after
  the other in an order (`direction`: left to right, bottom to top, from the centre, random) over `spread` seconds, each taking
  `duration`; `hold` sends them back. *noise*: every piece drifts on its own. `loop` repeats a wave or pulse.
  `start` is when a wave, pulse or stagger begins, in seconds from the first frame.
  *beat*: a kick on the beats, bars or markers of the director's timeline (connect the director's `document`,
  choose them in `trigger`): every piece jumps (`attack`) and settles (`decay`); `ripple` (seconds) lets the kick run
  across the facade in the order of `direction`, 0 = all at once. (A node of its own before 0.4.0,
  kubakub pieces beat falloff. Saved workflows with it still run.)
- **kubakub pieces transform**: push (out of the wall: along a flat piece's own face, out of the facade for closed
  stones), across / up / out (metres along the facade), tilt / turn / roll (degrees about each piece's centre),
  random rotate, scale, jitter. Weighted by the falloff; chain several, they add up.
- **kubakub pieces render**: the frames from the projection camera in Cycles (one Blender session, every frame kept:
  a change renders only what changed). *clay* = the model in light: the content to project. *projected matrix* =
  the matrix (one image or its frames) cast from the projector onto the moving pieces. Seen from the projector
  itself the picture stays in place and the movement shows as shadows and gaps; that is what the building does to it.
  `view = audience` renders from a spot in front of the building instead (`audience_distance_m`, `audience_offset_m`,
  `eye_height_m`, `lens_mm`, advanced): the depth of the moving pieces shows, the projector stays where it is.
  A connected `viewer` (scene measure / project settings) replaces these three numbers of the
  spot. `exposure` (advanced, in stops, 0 = as before) makes the frames brighter or darker.

The motion is computed in numpy (`kubakub/scene3d/pieces.py`, one matrix per piece and frame); Blender only
moves the vertices. On the 12 GB laptop: 451 pieces of a festival facade, 24 frames at 960x648 and 16 samples in
about 10 s (0.4 s per frame).

## A generated model onto the real one

An image-to-3D workflow (Trellis, Hunyuan3D ...) gives a model that sits somewhere in space, at some size, often
turned, so it lands anywhere when you open it in Blender or Houdini. **kubakub align 3d model** moves, turns and
scales it onto the real model of the building (the template), so it is where your projector and camera expect it.

- **model** / **model_file**: the generated model, from an image-to-3D node or as a file (.glb, .gltf, .obj, .ply,
  .stl; a file keeps its materials and textures). The material and texture files a model names are read only from its
  own folder, the folders below it and a folder beside it (`../textures/`); the report names what was not found there.
- **template** / **template_file**: the real model, at the place and size your scene uses. From Blender or Houdini
  export it as .glb.
- **fit**: *the facade front* is for a model made from a picture of a facade. Image to 3D does not give a
  relief then: it invents a whole building (back wall, sides, roof), and what the picture shows in front of the
  wall stands in front of it. Laid surface on surface, that building is pressed flat into the template. So only
  what is seen from the front is fitted, the outline first and then the wall, and the depth is scaled like width
  and height, so the things in front of the wall keep their depth. The model must be upright and seen from the
  front, as image to 3D writes it; the template may face any way. *the whole model* lays surface onto surface, for
  a model that shows the same as the template, turned any way. *auto* takes the facade front when the template is
  a thin relief and the model is far deeper, and says so in the report.
- **cut_the_back** (with the facade front): everything behind the template's back is cut away, so the file holds
  the facade and what stands in front of it, not the invented building. Off keeps the whole model.
- **scale**: *per axis* also corrects a length the generator misread (a model made from one picture is often too
  deep or too high) and the report names it ("z was 24 % too long"); *one scale* keeps the proportions; *keep the
  size* only moves and turns.
- **mirror**: also tries mirrored fits, for a result that sits right but has left and right swapped (the whole
  model only).

- **file_format**: how the aligned model is written, for more work in other software. *.glb* is one file with the
  textures inside: Blender reads it with File > Import > glTF, Houdini with File > Import > glTF Scene or a glTF
  Hierarchy node. *.obj* writes the .obj, its .mtl and the colour texture as a PNG beside it, all named after the
  file, which any 3D software reads; the roughness / metal and normal maps are written beside it as PNGs too (an
  .obj material cannot name them, so connect them by hand). Either way the model is written in the template's
  coordinates and size, with the fit in its points: import it without a transform, into the scene the template
  came from, and it is in place. A model from the wire keeps its texture or colours in the file as well.

Outputs: the aligned **model**, the **file** it wrote (output/3d/<save_name>_00001.glb or .obj), the 4x4
**matrix** and a **report**: how far off it was, how close it is now, what was turned and scaled, which files
were written.

How exact: on the sample building, moved, turned 37°, shrunk to a thirtieth and made a quarter too deep, every
vertex came back within 0.02 % of the building's size; with a floor read a third too high, within 0.2 to 1 %
depending on how it was turned (6 to 30 cm on a 24 m facade), so check a model that needed a correction per axis. A real generated model differs in shape from the template, so it will sit less tightly: read the
report (it says so when more than 2 % stays off) and look at it in the viewer. A building that looks the same from
left and right can be fitted either way round; `mirror` and the textures tell them apart, the shape alone cannot.
On a real one (a Trellis 2 model made from a picture of a 30 m station facade with forms on it, 688,000 faces,
4 s): the whole-model fit pressed the depth to an eleventh and turned the model round, and its report says to use
the facade front; the front fit put the outline within about 10 cm and the wall 0.2 m off (median), with some
windows visibly beside the template's, because the generator draws them where it likes. Half the faces were the
invented back and were cut. `points` (advanced) trades time for exactness. Nothing connected runs a sample. Example:
`example_workflows/align_3d_model.json`.

## The forms of a generated model as a height map

A generated model is one merged mesh: wall, windows and forms in one piece, so nothing in it can be moved on its
own. But once it lies on the real building, the two can be compared, and what stands in front of the real wall is
the forms. **kubakub form height** gives that as a picture in the projection view: black on the wall, white where
a form stands furthest out. The wall stays your real one, so windows the generator drew beside the real ones do
not show.

- **scene**: from kubakub scene render of the real model. Its camera is the view, so the height map lines up with
  the clay, the depth and the ID passes.
- **model** / **model_file**: the model that lies on the building: `model` or `file` of kubakub align 3d model.
  Give align 3d model the same model file as `template_file` that scene render reads, then both are in the same
  place. Nothing given = a sample form on the wall.
- **wall_m**: what stands out of the real surface less than this is the wall. A generated wall never lies exactly
  on the real one (0.2 to 0.3 m off on a 30 m facade); raise it until the wall is black, lower it to keep flat
  forms. The height is counted from here.
- **smallest_form_m**: what is thinner than this is dropped: specks, and the lines along cornices and window
  edges where the generated wall sits a little off.
- **counted_from**: *the wall's plane* counts the height from the flat main wall, so the real wall's own
  cornices and niches do not show inside the forms: the clean picture. *the real surface* counts from the real
  model under each pixel, which is what a displacement of the real model needs.
- **white_at_m**: the height that is white; 0 = the highest point of this model. The report says how many metres
  white is.
- **up** (advanced): .glb and .obj files count y as up, the scene counts z; *auto* tries both and says which one
  lies on the building.
- **colours**: on = the `colour` output shows the forms in the model's own colours (its texture, or the colours on
  its points), seen from the same camera, on the clay render of the real building. No light is put on them: they
  are the model's plain colours. Off = `colour` is the clay render alone.

Outputs: the **height** map, **forms** (a mask of where a form stands), **depth** (the real building with the
forms on it as grey depth, near = white), **colour** (see `colours`) and a **report** (how much of the building the model lies on, how far
the forms stand out, how much of the picture they cover; it warns when the model does not lie on the building).

What it is for: the height is a picture, so everything that works on pictures and masks works on it. Brought up
from black, the forms grow out of the wall; kubakub mask field and mask animate or the sound say where and when;
in the kubakub director it is a layer or a mask like any other. `depth` goes into the depth presets of kubakub
shader (hard shadow, sheet of light, contour lines) and into kubakub motion guide as the moving clip, and both
pictures are displacement maps for the real model in Houdini or Blender.

The model is drawn on the graphics card from the scene's camera (the GL that comes with ComfyUI, no Blender run of
its own): a model of 350,000 faces at 2048x1536 takes about 2 s. On a real one (the Trellis 2 model of a 30 m
station facade): at `wall_m` 0.3 parts of the cornice still showed, at 0.6 only the forms were left, standing up
to 4 m out. Example: `example_workflows/form_height.json`.

### Letting the height grow

**kubakub height animate** (menu **2d / motion**) takes a height map and gives one per frame: the forms come out of
the wall. It is not bound to form height: any grey picture where white stands out works, so a depth map from
Depth Anything or Marigold grows the same way.

- **height**: the grey picture. Black = the wall, white = furthest out. Nothing connected = a sample.
- **wall**: the grey that counts as the wall. 0 for form height; for a depth map of a whole picture raise it to
  the grey of the wall, so only what stands in front of it grows.
- **grow**: *all together* (every form rises at once), *peaks first* (the forms are pushed out through the wall,
  the highest points come first), *built up in layers* (from the wall up, cut flat at the level reached), *along
  the field* (the forms rise where a field from kubakub mask field has been passed: a direction, from a point,
  region by region; `soft` is the width of the rising edge; without a field left to right).
- **curve**, **cycle**, **value_from**, **value_to**, **easing**: as on kubakub mask animate. A ramp grows once
  and stays, sine breathes, beats and hits come up with the sound on `audio`, sound level follows its loudness.
  0 is the bare wall, 1 the whole height.
- **image**, **light_angle**, **relief**: for the `lit` output: the picture on the relief (the facade, the clay,
  the picture the depth map came from; empty = clay grey), where the light comes from and how deep it reads.
- **wall_image**: the picture of the bare wall. With it, `image` shows only where a form has come out, so the
  forms bring their colours with them: `colour` of kubakub form height on `image`, the clay render on `wall_image`.
- **fps**, **seconds**, **scale**: the clip. 100 frames at 1920x1080 take about 6 GB of RAM; `scale` makes them
  smaller.

Outputs: **height** (the grey frames: the depth input of the kubakub shader presets such as hard shadow, or a
displacement sequence), **lit** (the growth as a clip, lit from the side with no thrown shadows; it is also a
guide clip for kubakub motion guide), **masks** (the same as masks), fps, the sound and a report. 100 frames at
1024x768 take about 5 s. Example: `example_workflows/height_animate.json`.

In the **kubakub director** the same growth is a setting of an image layer (inspector → height), with keyframes
and behaviours on how far it has grown: see [director](director.md).
