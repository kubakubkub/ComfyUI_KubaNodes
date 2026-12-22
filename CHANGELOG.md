# Changelog

Newest first. The numbered versions (0.1.1 and later) are the published ones, written for people who use the nodes.
The dated entries below them are working notes from before the first release: file names and node names in them
may have changed since.

## 0.7.8 (2026-12-23)

- **kubakub motion guide, too few steps:** a speed LoRA has only a few steps, most of them at high noise. Starting from
  a guide skips those: a 3-step H3 LoRA at repaint 0.85 was left with one step, and details turned to mush without a
  word. The report and the console now warn and say what to change.
- **kubakub motion guide, second stage for MiniMax H3:** connect the MiniMax H3 latent upscaler to `upscale_model`. An
  upscaler of the other model family is left out, with a note in the report.

Safety and files:

- **Workflows, pictures, models and media made by others are handled more strictly:** what they contain is checked
  before it is used, and files on network addresses are not opened from them. Update if you open files from other people.
- A model uses textures from its own folder, the folders below it, and a folder beside it (`../textures`). Others are
  left out; align 3d model and form height say so.
- Behind a tunnel (Colab) or another host name, files by path are off in the director and render passes. Turn them on
  with `remote_paths = on` in kubakub.ini.
- `cache_gb` counts the 3D scenes and the tracks together, so old entries may go sooner.
- With ComfyUI's `--disable-metadata`, versions writes its recipe into a .json beside the picture.

Director and timeline:

- **Undo covers everything:** clips, prompts, sound, beats, diffusion settings. Opening another file can be undone too.
- **Sharper preview for big matrices.** The scale is shown bottom left. Diffuse gets its picture at full size.
- **file -> clean up** lists unused paint and crop files and asks before it deletes them.
- **Timeline render: `export` and `export_name`** write the show to a file block by block, without holding it in RAM.
- Long light sequences are rendered in parts: Stop or an error loses at most the last 50 frames, the rest is reused.
  Stop also ends Blender while it renders.
- Frames in which nothing moves are rendered once. Hidden layers cost nothing.
- A render that does not fit into the RAM says so before it starts.
- An export has `.part` in its name until it is complete.
- A held clip shows its last frame, not the first one behind the cut. A layer keyed off is silent too.
- `layer_masks` has one mask per layer, also for a repeated layer (it was one per copy). **Check workflows that pick a
  mask by its number after a repeated layer.**
- Beat detection was 0.2 % slow; press it again to get the right beats.

Regions, video and pictures:

- Keyframe clips (H3, LTX) end on their end picture. The movement is a little faster; the report gives the factor.
- A region as large as the picture is animated up to its borders.
- Much faster: tracker effects, mask grow, seam band, LUTs, colour match, mask folders, EXR files.
- One mask per region has a RAM limit now; `output_masks` turns these masks off.
- The region plan says that `lora` and `z` do nothing per region.
- Versions, shader mix and apply LUT notice when a file they use was saved again.
- Load images from dir stops with a message when `start_index` is past the last picture.
- The live views of crop, point cloud and splat flight show what the run does.
- A node file that cannot load no longer takes other nodes with it.

Shelf and library: two browser tabs no longer overwrite each other's shelf, a list that could not be read is never
replaced, and a frame sequence is one entry in the library.

## 0.7.7 (2026-12-13)

New:

- **kubakub splat flight:** films a smooth camera flight through a gaussian splat, also from inside (through a door,
  into a room). Look around and save views on the node (each with its own pause and speed) or record a
  flight as you fly it, play it live, then render the pictures, a depth
  video with one range for the whole flight, the alpha and the cameras. *go inside* starts in a room,
  *level the floor* sets a tilted scan straight and keeps its colours. Works with ComfyUI's own splats (*Get Splat*
  and others). With nothing connected it shows a sample room. Example `splat_flight.json`, described in
  [docs/splat.md](docs/splat.md). Tests in `test_splat.py`.
  **land_on_photo**: with a splat made from a facade photo, the film starts and / or ends exactly on that photo (its
  lens, its proportions, the photo itself fading in), so a projected film lands on the real building: the wall opens
  into depth and closes again.
  **The splat hears the song**: connect a song (or kubakub sound) and the splats pop out, grow and light up with it;
  with regions on the facade photo (kubakub regions, masks from After Effects) each group hears its own voice - the
  windows the beat, the next groups the highs, the mids, the bass. The sound goes on to the new `audio` output.
  **dream**: flocks of splats come loose, drift on slow swirls and settle again, live on the node too; with
  land_on_photo the wall is back in its place when the film lands.
- **kubakub splatter:** one 360 panorama or one photo, with the depth of ComfyUI's MoGe nodes, becomes a gaussian
  splat for splat flight; the flight starts where the picture was taken. A second layer behind the edges closes the gaps
  when the camera moves. For small moves near that place: it does not make up the next room. The sky does not count for the size of the
  place, so outdoors the speeds fit the street around the camera. With nothing connected it
  shows a sample. Examples `image_to_splat.json` and `splat_to_video.json` (the flight goes into kubakub motion guide,
  where a video model repaints it), described in [docs/splat.md](docs/splat.md). Tests in `test_splat_lift.py`.
- **splatter grows:** connect Flux 2 Klein and the MoGe model to splatter and it flies further into a photo than
  one photo carries: around the corner, down the street,
  an orbit around the square. Step by step, Klein paints what the flight would see beyond the splat, MoGe gives it a
  depth, and the splat is trained on it together with the photo. Painted ground lies on the photo's own ground (no
  seam at the photo's edge); the
  photo's own view is checked every step and kept; the same seed grows the same splat. When the graphics card is
  full it stops and keeps what has grown. Example `splat_grow.json`, described in [docs/splat.md](docs/splat.md).
  Tests in `test_splat_grow.py`.

## 0.7.6 (2026-12-01)

A security update. Please update, above all if you run workflows from other people or open ComfyUI to other computers.

- **Tracker:** a model is picked only by its file name in the model folders. YOLO models are opened with ultralytics'
  restricted loader (tested with 8.4.189, needs torch 2.6 or newer; if it is missing, the tracker says what to
  update). Some custom YOLO models may be refused. Grounding DINO weights are loaded as plain weights, with the
  config of the installed package.
- **Library:** with `--listen` or through a tunnel or proxy, only files in ComfyUI's input, output and temp folders
  are shown, without their paths. Adding or removing a folder and *show in folder* work only on this computer.
- **Scene render:** `blender.exe` picks one of the installed Blenders (Program Files or PATH), or the one set in
  kubakub.ini. Set `blender = ...` there for a Blender in another folder. Blender always starts with its scripts off.
- **Load images from a folder:** `skip_existing_in` takes no network path, like the other path fields (map the share
  to a drive letter).
- **Regions to svg / pdf / dxf:** the file name always stays inside the output folder. Characters that do not work
  in a file name become `_`.
- **Panels on the nodes** (tracker, shader, point cloud, crop, compare, light plan and others): they keep the width of
  their node. With ComfyUI's right side panel open they became too narrow when the node was selected. The tracker
  grows with the finders you turn on, so its controls no longer run out of the node.
- **Tracker, *try this frame*:** an error stays readable on the node. When the video input has changed since the last
  run, the node says so and the button becomes *load the new video* (runs only the tracker and what feeds it). A
  result is only shown on the frame and the video it was made for.
- **Compare, pointclouder, track draw and crop** show the files of the last run. When their input has changed since
  then, they say so. On the first three the note is a button that loads the new input: it runs only that node (for
  track draw: the tracker) and what feeds it. Crop asks you to press Run, and so do all of them inside a subgraph.
- Tests for all of this in `test_tracking.py`, `test_library.py`, `test_save_paths.py` and `test_mask_files.py`.

New:

- **kubakub regions to mask files:** saves regions as named PNG masks (one per region or per group), two ID maps
  with their lists of colours, and a `regions.json`, for After Effects, Houdini or TouchDesigner. Every run writes
  a new numbered folder. Regions from matrix / masks and regions from id renders read the files back. Example
  `regions_to_mask_files.json`, described in [docs/regions.md](docs/regions.md).

## 0.7.5 (2026-11-30)

The shelf takes folders and gets a library.

- **Shelf:** a folder dropped on it works (it did nothing): its pictures, videos and sounds, also in sub folders (up
  to 500 a drop), are copied into `input/kuba_director/<folder>` and become one card (click: its files in the
  library); `.txt` / `.md` become prompts; the status says what was taken and skipped. The library pill sits next to
  *+ text*.
- **Library** (new, `web/kubakub_library.js`, `kubakub/library.py`, routes in `nodes/utils/nodes_library.py`): a
  sqlite store (`user/default/kubakub/library.db`) of everything that reaches the shelf, this session's runs (*last
  generations*, *keep adding new ones*) and indexed folders (read in place; empty field = the output folder). Reads
  prompts, negative, seed, steps, cfg, sampler, scheduler, models and LoRAs from ComfyUI PNG / WEBP / video files and
  A1111 pictures. Search (sqlite FTS5), filters by kind, model, LoRA and tag; inspect with preview, copy or drag a
  prompt, load workflow, to shelf, show in folder, tags.
- **Timeline upload route:** an optional `folder` field puts the file into `input/kuba_director/<folder>`.
- Tests: `tests/test_library.py` (new), `tests/test_shelf_js.py` (folder walk, batches, history).
- **README:** rewritten around what you can do, with new pictures. The node list, the shelf guide, and the setup,
  requirements and cache tables are now in `docs/nodes.md`, `docs/shelf.md` and `docs/setup.md`, the credits in
  `CREDITS.md`.

## 0.7.4 (2026-11-09)

Blender 5 support.

- **Scene render (and walkthrough, pieces):** the face-ID, position and normal passes are written through Blender 5's
  compositor (a compositor node group, the File Output node's new directory / items); Blender 4.2 or newer still
  works the old way. The compositor is switched with *render > compositing* instead of the scene's *use nodes*.
- **EXR reader:** multipart EXRs (Blender 5 writes multilayer files as one part per pass) are read by the built-in
  reader (no, RLE, ZIPS, ZIP) and through Blender's OpenImageIO or the OpenEXR module (PIZ, DWA ...), every part.
  A channel of a later part without a layer prefix gets the part's name in front (`masks.R`).
- **Render passes:** the layers of every part of a multipart EXR can be the picture, depth, normal or a mask (they
  were listed as not read). **Cryptomatte** finds the ID mattes of Blender 5 renders.
- **Live link:** the Blender add-on is checked in Blender 5.2 (snapshot, camera pick, viewport). Install it again in a
  newly installed Blender.
- **Code:** shader render sessions for repeated draws (`open_session`, `release_sessions`); `run_blender_script` in
  the scene bridge.
- Docs and messages say "Blender 4.2 or newer"; tested with Blender 5.2.

## 0.7.3 (2026-11-02)

Review of the shelf (0.7.2), no new features.

- **Shelf:** takes the focus only when opened with Alt+S (pointer at the edge no longer takes the keys of a text box)
  and gives it back when it closes, so Ctrl+V and shortcuts reach the graph again; Esc in *+ text* cancels (the text
  was added on blur); keeps only previews of this ComfyUI (a link of another server is never fetched); a wiped temp
  preview says so instead of keeping an error page as a picture; drags carry no `text/uri-list` (ComfyUI's own drop
  handler fetched it and could open a render's embedded workflow); a prompt drops into any text box; names never
  show `file:` / `output:`; the list is saved once per burst of changes and its cards are built only when it changes.
- **Director:** takes any `{source}` drag (the shelf and the timeline's renders); a picture or video in `input/` is
  used as it is, a render in `output/` is copied in once through the streamed upload (no 95 MB limit); the file kind
  comes from the name, not the server's MIME type; keys, pastes and drops inside an overlay marked
  `data-kk-own-events` (the shelf) are left to it.
- **Timeline:** a clip that could not be read is asked for again after a run finished, not every 4 s; its card shows
  the server's reason when it is not just "not rendered yet".
- **Setup:** ultralytics and mediapipe are reported at startup but not offered for install (`kub_env.NOT_OFFERED`).
- **Code:** the timeline, the shelf and the director share `web/kubakub_media.js` (file kinds, source links, drag
  type, upload); the JavaScript tests load it through `tests/_js.py`.

## 0.7.2 (2026-11-02)

- **kubakub shelf** (new, `web/kubakub_shelf.js`): a strip that slides out of the screen edge (hover, a drag reaching
  the edge, or Alt+S, also above a director window). In: files, node previews, timeline renders, text, colours, paste,
  "+ text", and right-click a node → *put on the kubakub shelf*. Out: onto the timeline (a clip), into a director (a
  layer), onto a Load Image / Load Video / Load Audio node or a node's text field, onto empty canvas (a new loader or
  text node), into any text box. Pins, filters, last 200 kept; files in `input/kuba_director`, the list in
  `user/default/kubakub/shelf.json`; setting *kubakub shelf: screen edge* (right / left / off). Idea after Edge-Drop.
- **Director:** takes pictures, videos and sounds dragged from the shelf as layers.
- **Timeline:** a clip whose file is not there yet (a render before its first run, as in workflow 10) shows a "not
  rendered yet" card instead of an uncaught error, is asked for again every 4 s instead of every frame, and appears
  once the render is done.
- **Startup check and README:** ultralytics and mediapipe (tracker finders) listed as optional; Colab notebook linked
  under Install; *timeline render* in the node table.

## 0.7.1 (2026-10-30)

Fixes, no new features.

- **Setup:** the LTX set downloads `ltx-2.5-video-vae-conv-bf16`, the VAE the workflows and docs name (it fetched
  another one, so 04, 09, 10, motion_guide and director_video_ltx could not find theirs).
- **Colab notebook:** ComfyUI starts with `--listen 0.0.0.0`, so the pack sees it is reachable from outside and closes
  its routes that read file paths; before, they stayed open behind the public link. Stops with the log when ComfyUI or
  the link fails, can be run again, resumes broken downloads, clones the newest pack.
- **Tracker:** the face finder no longer crashes the node; SAM 2 motifs always read this run's frames; the depth clip
  is built without copies; the cache purge stays in the tracker's own folder (it could delete other caches); 'try this
  frame' is quicker and only the two newest clips stay in memory for it; long clips report their RAM need first; the
  near mask is built without a full-size grid per frame.
- **Director:** tracks stay out of the document output, and a disconnected tracker is off in a pasted document too.
- **Timeline:** its preview has its own style (a director window can't move it); a director with nothing applied holds
  for its block; documents are parsed once per text.
- **Compare:** the cache key looks at every frame, so two similar clips no longer share a folder.
- **Sample facade:** masks with transparency (After Effects) give the right silhouette.
- **Paths with non-ASCII letters:** compare, crop, SAM 2 frames and point cloud basis write correctly.

## 0.7.0 (2026-10-29)

The show on one line: a master timeline above the directors, and two ready apps that go from a facade to a moving
show (pictures with Flux 2 Klein, clips with LTX, scenes in the director, all on the timeline).

**The master timeline** (*kubakub timeline* in ComfyUI's bottom panel): the whole show on one line, above the
directors. Every director of the workflow is a block on it; rendered clips (output/) and files dropped from Explorer
go around and over them, cut, trimmed and sped up like a video layer in the director, with a small preview that plays
the arrangement and its sound (sound files too, waveforms on the clips). Length, fps and size of the show are set there or on project settings, and the directors follow the
fps. See [docs/master.md](docs/master.md).

**kubakub timeline render**: the whole show as frames, fps and sound at the project size (times a scale) and fps,
with the directors connected to it; into kubakub export video / frames for a file. A report says what was left out.

**Keys on the timeline**: opacity, x, y and size of every piece can be animated (smooth / linear / hold, like the
director's keys); they move with the piece and survive cuts and trims.

**kubakub timeline render: clips**: connect the output of the Save Video that writes a clip on the timeline (an
LTX clip made in the same workflow); the show is drawn after that clip is saved, so the first run already has it.

**Apps** (open in App Mode):
- **09 facade show** (example_workflows/09_facade_show.app.json): a facade picture and its mask folder in, a prompt
  per region; Flux 2 Klein 4B paints every region, LTX 2.5 moves the ones marked to move. Six fields, two results.
  See [docs/facade_show_app.md](docs/facade_show_app.md).
- **10 facade show + timeline** (example_workflows/10_facade_show_timeline.json): the same, with two director scenes
  (a light sweep with door rays; caustics and flow lines) and the LTX clip on the timeline, rendered into one video.

**kubakub sample facade**: optional **facade_file** and **masks_folder**: your own matrix and mask folder; left
empty, the built-in sample.

**Fixed:**
- **A video with a dropped frame got a wrong fps.** A 24 fps file missing one frame was read as 23.75 fps, so the
  director and the timeline drifted against it. Its clean rate is used now.
- **Two identical directors shared one result.** Two directors with the same settings in one workflow gave the
  same picture; each renders its own now.
- **Timeline keys went to the graph.** Del, Ctrl Z / Y and Ctrl K in the timeline panel also acted on ComfyUI's
  nodes; they stay in the panel now. Shift + right grip sets the length; a render before the first edit uses the
  show the panel shows.
- **Video layers in the director were one frame late after a seek.** In a video file with sound, a piece that does
  not start at the beginning of the file showed its first frame twice and every frame after it one frame late, in the
  director's render. The timing is exact now.

**Behaves differently than in 0.6.0:**
- **project settings: fps is a whole number**, as in the director (25, 30 ...). A workflow saved with 29.97 now gives
  30.

## 0.6.0 (2026-10-27)

Crop by drawing, compare anything with anything, track what moves in a video to draw it as a diagram, and film a
picture or a video as a point cloud that follows the sound.

- **kubakub crop** (utils): crop on the picture as in Photoshop, nothing to type. Drag a box, move it, size it
  by its handles (Shift keeps the shape, Alt from the centre); ratio pills (original, the shape of a connected
  picture such as the matrix, 1:1, 4:5, 3:2, 16:9, 9:16, 21:9, turn), the size that comes out (as cut, 1024 to
  3840, in 16 px steps for the models). Drag past the edge to add canvas, filled with edge, mirror, black, white or
  grey, and get the added area as a mask for an outpaint. Works on every frame of a video, and keeps the same part
  of the picture at any size.
- **kubakub uncrop** (utils): the edited crop back into the picture it came from, with a soft edge; an original at
  another size works too.
- **kubakub compare** (utils): two pictures or two videos (or one of each) on the node, always on the same frame:
  swipe, side by side, difference, blink, onion; play, scrub, step; a big window with zoom and pan.
- **kubakub tracker** (2d / motion): finds what moves in a video and follows it with ids: motion, a colour picked
  on the video, lights, people and things (YOLO, with body points or outlines from a pose / seg file), anything you
  name in words (Grounding DINO), body, hands and face points (MediaPipe), a motif you click (SAM 2) and exact
  outlines (SAM 2), several at once, all from files already on your disk. The node shows what it found; *try this
  frame* checks a change of settings on one frame in a second. With a depth node (Depth Anything 3, DA3 Streaming,
  Marigold ...) on `depth`, every tracked thing gets its depth.
- **kubakub track draw** (2d / motion): the tracks as a diagram, played live on the node before anything is queued:
  presets diagnostic, constellation and stamp trail, then marks (box, brackets, outline, circle, cross, dot, labels
  with live values or your own state words, skeleton), lines in nine ways (nearest, within a distance, network,
  tree, hull, hub, chain, trail, to the corners), reveal / pixels / freeze / invert inside, a stamp trail that
  leaves each thing's pixels along its path, and with depth: depth layers, depth contour lines, far = earlier frames,
  fog and a depth slice. Every part has its own blend mode (multiply, screen, overlay, difference ...) and its own
  time: a slider with two dots for where in the clip it starts and ends, with a fade.
- **Track once, play with the look:** the tracker keeps its tracks on disk, so a long video is tracked once (also
  after a restart); trackers chain (one adds its finds to another's, each with its own settings: two colours, two
  sensitivities, YOLO + a SAM 2 motif); *render the look* on track draw renders only the drawing and what saves it.
- **Tracks steer other nodes:** kubakub shader takes `tracks` (its arrow follows the biggest thing, its field glows
  around everything tracked), and the director's new behaviours *follow a tracked thing* / *grow with a tracked
  thing* move a layer with it.
- **kubakub pointclouder** (2d / motion): a picture or a video lifted into up to two million points by the depth of
  any depth node, filmed with a camera move. It plays live on the node: drag to look around, *start = view* /
  *end = view* set the move, or pick one (push in, pull out, pan, tilt, orbit, crane, handheld shake), or press
  *record* and steer the camera with the mouse while the clip plays. Colours (true, mono, tint, negative), glow /
  ink / solid, depth, far cut and point size change while it plays. The points move subtly, each on its own like
  a scanner's points: *shiver* (each trembles along its line of sight), *dropout* (points blink out), *scan lines*.
  A sound plays with the cloud on the node and moves it: *spectrum → depth* (far = the bass, near = the highs,
  each slice comes forward with its band), *beat → sweep* (a bright plane through the depth on every beat), the
  highs shiver, the loud parts fill in, the bass swells. Bigger motion when you want it: drift, breathe, wind,
  curl, a scan, a flow along smooth swirls with *trails*, and forces: draw curves on the picture with the mouse
  (wind, attract, repel, curl + / -) or connect `regions` (a kubakub regions node or a mask) and set each group to
  attract, repel or curl, so all windows can pull the points in. The settings fold away under *settings*. A batch of pictures
  morphs (every point travels to the point of the next picture with the same brightness); a mask on `field` (the
  tracker's `near`) pushes points out; the tracker's tracks sit in the cloud at their depth as rings joined by
  lines. Writes a .ply for Blender, Houdini or TouchDesigner. With nothing connected: a sample facade.
- **The tracker hears:** a sound on its `audio` travels with the tracks (loudness and beats per frame) and plays on
  the node; track draw's marks pulse and its lines flash with it (*sound* in the look).
- **The director crops and compares too.** The crop tool (C) crops an image or video layer on the canvas with the
  same pills; compare (\\) swipes the composition against itself without the selected layer, the base picture, or
  as it was when the window opened.

## 0.5.0 (2026-10-18)

Flux 3 Klein, and your 3D app live: paint the whole facade in one pass that knows where each material goes, and
take the scene open in Blender or Houdini straight into scene render.

**Behaves differently than in 0.4.0:**
- **A typo in `which regions` stops the node in every node.** The region sampler, versions, the region video
  sampler and regions to svg / pdf / dxf read the field like all the others now: a text that cannot be read or
  matches no region stops with a message listing the regions there are. Before, some of them silently painted
  nothing. The video sampler still runs when the regions are found but none of them is animated, and says so.

**Known limits:**
- The live link is for Blender (4.2 or newer) and Houdini; Cinema 4D is not done yet. Houdini may mark the .hip as
  changed after a refresh (a temporary Alembic node is added and removed in /out).
- The boxes of the first pass are a Flux 3 feature: Flux 2 Klein and Qwen Image get the plan's prompts as one list.
- The prompt upsampler words its instructions differently from run to run, so the same settings can give paler or
  richer results; keep the run you like (the instruction is in the report).

- **Flux 3 Klein in the region sampler.** Detected from the model, with the crop and a style picture as
  references. BFL's step distilled file `flux3_image_klein_sd_int8_convrot` is the one to start with (8-20
  steps); the base file works alone (50 steps, more atmosphere) or with a distill LoRA. About 9 s a region on a
  12 GB laptop GPU. The director has a *flux 3 klein* preset.
- **One pass for the whole facade, each material in its place.** `first_pass` on the region sampler edits the
  whole picture once from the plan's prompts. With Flux 3 every prompt is tied to the boxes of its regions, so the
  glass goes into the windows and the copper onto the pilasters, and the boxes come from your regions (nothing to
  type). The new input **after first pass** either lets every region refine it (the detail) or stops there:
  *whole picture only* paints a 75 region facade in under a minute instead of twenty. Only the painted regions
  change; `keep` regions and the black stay exact.
- **A prompt upsampler.** Connect `qwen3.5_9b_flux3_prompt_upsampler` (Load CLIP, type flux3) to the region
  sampler: every short region prompt becomes a full instruction written while looking at the region's crop.
  "make the windows stained glass" left Flux 3 cold, the upsampled instruction changed every window.
- **Live from Blender or Houdini.** On kubakub scene render, `source` = *live blender* / *live houdini* and a
  **refresh** button: the scene as it is open right now, seen through your viewport or a camera you pick from a
  list. Only the scene render runs on refresh; nothing changed = from the cache. Centimetre and millimetre scenes
  are found (`unit_scale` 0 = auto). Install the Blender add-on or the Houdini package once:
  [docs/live-link.md](docs/live-link.md), step by step. Nothing goes over the network: the link is files in one
  folder.
- **Paste an OSL shader.** kubakub shader takes a pattern shader written for Cycles, Houdini, Arnold or RenderMan:
  its inputs become sliders and colours, and a mistake names the line of your OSL text.
- **Video with any LTX or H3 model.** The region video sampler, motion guide and keyframe clips see the family
  from the model and the schedule from the file names (dev or distilled LTX, H3 fl2va / ref2va, step LoRAs), with
  schedule and steps as widgets.
- **Tidier nodes: fine-tuning folds away.** On the classic canvas every kubakub node folds its fine-tuning inputs
  (sampler names, seed offsets, scales ...) behind one **more settings (n)** row; click it to open them. An input
  you changed from its default, or one with a cable, always stays visible, so nothing that changes the result is
  hidden; open or closed is saved per node in the workflow. Nodes 2.0 (Vue nodes) use their own *Show advanced
  inputs* instead.
- **`which regions`: one reading everywhere.** Comma or Enter = or in every field, and a name or tag with spaces
  (`ground door`, `tag:floor 1`) is found as a whole in every node.
- **Fixes.** The spot plan keeps its notes; a sound start past the sound's end no longer fails; one still image
  works as video material; the pick regions list is per workflow and sees into subgraphs; the live link no longer
  trips over a file the other side is reading at that moment (Windows); a flat wall no longer breaks the ID passes
  of scene render.

## 0.4.0 (2026-10-13)

Shaders, and less to type: moving pictures drawn by a shader, as a mask, a fill or the material your regions are
painted from; a prompt per region from fields; regions picked from a list.

**Behaves differently than in 0.3.0:**
- **Network paths are not opened.** A file or folder field with `\\server\share\...` now stops with a message.
  A workflow from someone else could name any server there, and Windows would contact it. Give the share a drive
  letter (Map network drive) and use that path.
- **Six nodes became part of another** (list below). Saved workflows with the old nodes still run; the old
  nodes are no longer in the menu.

**Known limits:**
- **pick regions** remembers the names per node. After opening another workflow, queue once and the list is the
  right one. It does not see into subgraphs.
- A mask on `change` of the region sampler does not hold back frame in frame regions.

- **Video: a clip on `material` is followed more closely.** `material_repaint` is 0.8 by default: every region
  follows its clip. 0.91 is freer, with more of the model's own look.
- **Qwen Image 2.1 turbo.** `facade_regions_diffusion.json` now loads the 8 step turbo model
  (`qwen_image_2.1_turbo_int8_convrot`, 8 steps, cfg 1, `schedule = auto`) in place of the base model with a
  step LoRA: one file less, about 14 s per frame in frame window. The nodes needed no change. The model list and
  the generate page say how to get the same from a base file plus the turbo LoRA.
- **kubakub region prompt: a plan with nothing to type but the prompt.** A new node (2d / generate) for what
  kubakub region plan does with rule text. Choose the regions with **pick regions**, write the prompt, set
  `strategy` and `denoise` as fields. The regions it does not name stay as they are. For another prompt on other
  regions, put a second one behind it (`plan` -> `plan`); the later node wins where both name a region. Its
  `which regions` output feeds the same field of a kubakub shader, so the regions are chosen once.
  `region_materials_klein.json` uses it. kubakub region plan stays for written rules and reads a new line
  `[then]`: the sections after it win over the ones before.
- **pick regions: choose from a list, no names to type.** Every `which regions` field (shader, region sampler,
  region video sampler, versions, mask field, regions to mask, scene pieces, regions to svg / pdf / dxf) has a
  button under it. It opens what your regions hold: the groups, the floors and sections, single regions by name,
  each with its number of regions. A click writes the text into the field: within a row any choice counts
  (windows or columns), across rows all of them (windows on floor 1). In kubakub region plan the same button adds
  a `[section]` for the chosen regions to the rules. The names are known once the regions node has run in the
  session. kubakub regions to mask now shows the chosen regions lit up, and its new output `which regions`
  carries the choice to other nodes by cable.
- **Fewer nodes: six became part of another.** Saved workflows with the old
  nodes still run; the old ones are no longer in the menu.
  - kubakub pieces beat falloff is `type` = beat of **kubakub pieces falloff**.
  - kubakub audience viewpoint is **kubakub project settings**, which now has the `preview` with the eye point.
  - kubakub apply lut is `lut` / `lut_path` of **kubakub colour match**: a reference picture, a `.cube`, or both.
    A `.cube` saved again under the same name is read again.
  - kubakub relief anti perch is the switch `anti_perch` of **kubakub relief mould prep / anti perch**.
  - kubakub relief export prow is `shape` = prow of **kubakub relief export**.
  - kubakub mosaic grid from camera is `tile_width_m` + `facade_width_m` of **kubakub mosaic illusion**.
- **Fixes from a review of the new parts.**
  - Region sampler, `change`: places the map leaves black now stay pixel exact (before, they were pasted back
    recoloured and softened), they are no longer in `changed`, and a region that is black all over is not
    sampled.
  - Scene preview / walkthrough: the map on the node came back empty after a restart of ComfyUI until the page
    was reloaded.
  - Region video sampler: a `material` clip of another size is scaled per clip crop, not as a whole (a 121 frame
    clip on a 4K facade took about 12 GB of RAM).
  - Sound mask swap: with `step_on` = signal, `threshold` and `gap` stay the node's own (they belong to the
    control signal), also with a `sound` cable.
  - Shader mix: `seconds` stays visible with `a` / `b` connected (two stills need it), and a connected `image`
    that is not used is said in the report.
  - Regions from id renders: the `scene_json` cable in `folder` gives a plain message, not a page of JSON.

- **Shaders know your regions.** kubakub shader has a new input `regions`. Three new presets under *on your
  regions* treat every region on its own: **region colours** (each its own colour, breathing at its own pace),
  **region fill** (each fills up with light, one after another) and **region weave** (stripes that fit each
  region's box, at its own angle). Every other shader shows on the regions only, and one that runs along a field
  runs from each region's edge to its middle. Your own code reads `kRegion`, `kRegionUV`, `kRegionEdge`,
  `kRegionRand` and `kRegions`. 74 presets. In the kubakub director a fill takes the regions its layer is clipped
  to, and **+ shader on top** stacks a second shader on the same regions.
- **A shader as the material of your regions.** A kubakub shader is now what the region samplers paint from,
  with two cables and nothing to type. Connect your regions to the shader (new field `which regions` picks which of them it
  draws in), its `images` to the new `material` input of kubakub region sampler, and the model paints from the
  shader's picture. Its `masks` on the new `change` input say how much each place may change. `reference =
  material` in the plan shows the picture to the model as a reference instead. For two shaders on top of each
  other, put a second kubakub shader behind the first (`on_picture` is the blend). In kubakub region video sampler
  a clip on the new `material` input moves the animated regions as it moves (plan: `material_repaint`, 0.8).
  Example `region_materials.json`, page [docs/generate.md](docs/generate.md). Tried with Flux 2 Klein 4B, Qwen
  Image 2.1 and LTX 2.5: Klein paints best from a material laid in, Qwen from a material as its reference, and
  small regions in video follow their shader at `material_repaint = 0.8` (the table is in the docs).
- **kubakub shader mix is a small node now.** It has two inputs, `a` and `b`: connect the images of two kubakub
  shaders (or any two clips) and set `how` and `mix`. Everything about a shader is set on its own shader node.
  The node's own preset lists, controls and size show only for a side with nothing connected, so saved workflows
  run as before.

- **kubakub sound: one sound for every node that listens.** A new node (2d / motion) holds your sound and how it
  is heard: the tempo, how loud (gain), how fast a level falls (release), which frequencies, how strong a hit has to
  be (threshold, gap), and where the sound starts. After a run it draws the sound on itself: the loudness as a line,
  the beats as bars, the hits in the low, mid and high frequencies as dots (bright = counts). Its `sound` output
  goes into the new `sound` input of kubakub shader, mask animate, height animate, motion guide, shader mix and
  sound mask swap. The tempo is found once, so all of them step on the same beat, and a node with the cable hides
  its own sound settings. Height animate, motion guide and shader mix had no sound settings before: with the cable
  they follow gain, release, the band and the threshold too. A plain `audio` cable works as before. Example
  `sound.json`.
- **Audience spots and the walk are placed on a map.** kubakub scene preview and kubakub scene walkthrough draw a
  top view on the node: click = a new spot (or the next point of the walk), drag = move it along and away from the
  wall, wheel over it = eye height, double click = remove. After one run the map is the real one, with your model,
  the buildings around and the projector. The `spots` and `path` text stay and say the same thing in numbers.
  Both nodes are taller for it; the example layouts are moved apart.
- **One way of doing a thing.** The same thing now looks and works the same on every node:
  - *Picking regions.* The field is called **which regions** on every node that has one (region sampler,
    versions, region video sampler, shader, mask field, regions to mask, regions to svg / pdf / dxf, scene
    pieces; before: `only`, `select`, `selection`). All read the text the same way, and a text that matches
    nothing names the regions there are. Saved workflows keep their values.
  - *A value over time.* The curve drawn on kubakub mask animate (curve types as buttons, drag = faster / slower)
    is now also on kubakub height animate, kubakub motion guide and kubakub shader mix. The ends of the curve are
    `value_from` and `value_to` on motion guide too (before: `curve_from`, `curve_to`). A node with the curve gets
    taller, so in an old layout it can cover the node under it: move that one down.
  - *Colours.* `colour` on kubakub line overlay is a colour picker.
  - kubakub scene preview and scene walkthrough: the choice between clay and wireframe is labelled **look**
    (before: `shader`, which means something else in this pack).

- **kubakub shader.** New menu group **2d / shader** with one node: moving pictures and masks drawn by a shader on
  the graphics card, with no AI model. 53 presets, all looping: clouds, fire, plasma, starfield, aurora, rings,
  a brick wave, sound bars; for mapping a line-up grid, contours that follow your regions, and the building's own
  shapes as contour lines, a wire mesh, a blueprint, a point cloud or a sheet of light through its depth (from
  a render and its depth pass); endless travel (tunnel, grid flight, endless zoom, corridor); pixels (eight bit
  with old console palettes, characters, halftone, mosaic, old screen, pixel smear); analog video (a worn VHS tape
  with bleeding colours, snow, a tracking band and the head switch at the bottom, a composite cable with crawling
  colour fringes, scan lines pushed by the brightness; *wear* turns the whole tape up or down); high contrast for
  architecture (*cartoon*: flat tones, ink outlines, drifting hatching; *hard shadow*: a circling light and
  everything that stands out throws a shadow, from a depth pass); and slit scan, datamosh and
  trails, which build each frame on the one before. **pick a preset by its picture** on the node shows them all as small
  pictures. Or paste a shader from shadertoy.com (click into its code, Ctrl+A, Ctrl+C, paste) or your own GLSL
  fragment shader. You do not need to understand the code: a shader that expects a noise picture gets a built-in
  one, a shader that cannot run here (buffer tabs, cubemaps, sound shaders) is named, a pasted link says how to
  copy the code instead, and a mistake is reported with its line. The shader gets a loop, a clock, the sound (level, low / mid / high, beats), a
  field and a mask from kubakub mask field, and up to four pictures or clips. Every `uniform float name; // default
  min max` line is a control, set in `controls`. About 14 ms per frame at 1920x1080. Nothing connected runs a
  preset. Example `shader.json`, page [docs/shader.md](docs/shader.md). No new packages: it draws in the GL context
  that comes with ComfyUI.
- **The same in the kubakub director.** A shape layer has a new **fill**: its colour, a shader preset (with the
  same picture picker) or your own code. The shader is seen through the shape, so feather, clip to regions, masks, blend modes, effects and
  behaviours work as before. It plays live in the window and the node renders the same picture. The shader's
  controls are sliders in the inspector and take keyframes and behaviours; with a sound on the timeline the shader
  hears its level, its bands and its beats. A preset that works on a picture (eight bit, mosaic, contour lines,
  wireframe, edge glow, glass ...) is an effect on everything under the layer: a solid turns the whole
  composition, a feathered ellipse or a layer clipped to regions only that part; two of them stack. Saved
  compositions without a shader are unchanged.
- **kubakub align 3d model.** New node in **3d / scene**: a model from an image-to-3D workflow (Trellis,
  Hunyuan3D ...) is moved, turned and scaled onto the real model of the building, so it opens in Blender or
  Houdini where the projector and the camera expect it. `per axis` also corrects a length the generator misread
  and the report names it. A model made from a picture of a facade comes back as a whole invented building:
  `fit` = *the facade front* (chosen by *auto* when the template is a thin relief) fits only what is seen from the
  front and keeps the depth of what stands in front of the wall, and `cut_the_back` removes the invented back
  wall, sides and roof. Takes MESH inputs or files (.glb, .obj, .ply, .stl) and gives the matrix. `file_format`
  writes the aligned model as .glb (textures inside) or as .obj with its .mtl and textures beside it, in the
  template's coordinates and size, so it imports in place in Blender, Houdini or any other 3D software; a model
  from the wire keeps its texture or colours in the file. Example `align_3d_model.json`, section in [docs/scene3d.md](docs/scene3d.md).
- **kubakub form height.** New node in **3d / scene**: how far a generated model stands out of the real wall,
  as a height map in the projection view. Give the scene of your real building (kubakub scene render) and the
  model after kubakub align 3d model: black is the wall, white is where a form stands furthest out, and the wall
  stays your real one. A generated model is one merged mesh that cannot be taken apart; as a height map its forms
  can grow out of the wall, follow a mask field or the sound, throw shadows in the depth shaders, or displace the
  real model in Houdini or Blender. With `colours` on, a fifth output shows the forms in the model's own
  colours on the clay render. `wall_m` says what still counts as wall, `smallest_form_m` drops thin lines
  and specks, `counted_from` chooses the flat wall or the real surface. Also gives the forms as a mask and the
  depth of the building with the forms on it. Drawn on the graphics card in about 2 s, no extra packages. No
  model connected runs a sample. Example `form_height.json`, section in [docs/scene3d.md](docs/scene3d.md).
- **kubakub height animate.** New node in **2d / motion**: a height map that grows, so forms come out of the
  wall frame by frame. It takes the height of kubakub form height or any depth map (Depth Anything, Marigold;
  `wall` sets the grey that counts as the wall). `grow` = all together, peaks first, built up in layers, or
  along a field from kubakub mask field; the curve is the one of kubakub mask animate (ramp, sine, beats, hits,
  sound level). Gives the height per frame (for the depth presets of kubakub shader, or as displacement), the
  same as a relief lit from the side on your picture, and it as masks. With a picture of the bare wall on
  `wall_image` the forms bring their colours with them as they come out. Nothing connected runs a sample.
  Example `height_animate.json`.
- **The same in the kubakub director.** An image layer can be read as a height map: inspector â†’ **height** â†’
  grows all together, peaks first or built up in layers. *grown* takes keyframes and behaviours, so the forms
  come out of the wall on the timeline or with the sound. Look: the height as grey, a relief lit from the side,
  or shading (white on the flat wall, for blend multiply over the picture under it). The window and the render
  agree per pixel.
- **3D scenes in kubakub shader (raymarching).** A shader can now be a 3D scene. Five new presets:
  *melting forms* (soft forms that flow into each other and out of a wall, with real shadows), *colonnade* (an
  endless walk between two rows of columns, the sun laying their shadows across the floor), *facade relief* (your
  picture as a real relief from its depth pass: the view leans, near parts hide far ones, a circling light throws
  true shadows), *extrude* (the regions of a field rise out of the wall as blocks and throw shadows on it) and
  *fog light* (a beam swinging through drifting fog). Each has a `steps` control that trades clean edges for
  speed; about 100 ms per frame at 1920x1080. For your own code the node brings the usual parts, added when a
  shader uses their names: distance functions (`sdSphere`, `sdBox`, `sdRoundBox`, `sdTorus`, `sdCylinder`,
  `sdCapsule`, `sdPlane`), smooth joins (`opSmoothUnion` ...), `opRep`, `kRot`, and `kCamera`, `kMarch`, `kNormal`,
  `kShadow`, `kAO` that walk your `float map(vec3 p)`. A pasted Shadertoy that brings its own keeps its own.
- **A depth output on kubakub shader.** New output `depth` (near = white) from a shader that is a 3D scene: the
  four solid presets write it, your own code writes `kDepth`. It goes into `image1` of another kubakub shader
  (wireframe, point cloud, depth scan, hard shadow), into kubakub height animate or a depth ControlNet. Other
  shaders give one black picture there. Saved workflows keep their links (the output is added at the end).
  The report now says when a frame takes longer than a quarter of a second, and what to lower. Example
  `shader_3d.json`, section "3D scenes" in [docs/shader.md](docs/shader.md).
- **The same in the kubakub director.** The 3D presets are in the fill menu of a shape and play live; facade
  relief works on the layers below.
- **Shadertoys with Buffer tabs.** A Shadertoy that has Buffer A - D tabs (simulations, trails, feedback) now
  runs on kubakub shader: paste every tab under a line that names it (`// Buffer A`, `// Image`). The node assumes
  the usual wiring (iChannel0 = Buffer A ...) and the tab's line can say otherwise (`// Buffer A: 1 = noise`); the
  report lists what every tab reads. New preset **growth** uses it: a pattern that grows from seeds into spots,
  worms and mazes, like lichen over the wall, inside your mask, with a depth (59 presets). Node only, like slit
  scan: not a fill in the director, not in shader mix.
- **The shape as the field in the director.** A shader fill that runs along a field has a new **field** row:
  left to right, or the shape's edges. With the edges, a layer clipped to regions has every region as its own
  piece, so region contours draws around every window and extrude lifts every window as a block. extrude uses
  the edges by itself; other fills keep left to right, so saved compositions look as before.
- **Presets by type, with moving pictures.** The 59 presets are sorted into seven types: patterns, 3d scenes, on
  your regions, picture looks, screen and tape, picture with depth, over time. The `preset` list of kubakub shader
  and the `fill` menu of the director follow that order, and the picker (the button under `preset`, **pictures**
  in the director) shows them under these headings with a line on what the type is and what it needs. A tile
  plays one loop when the pointer rests on it, a box finds by a word (`fire`, `vhs`, `depth`), small marks say
  what a preset reads (picture, clip) or gives (depth), and the line at the bottom says what it draws. The names
  are the same, so saved workflows and compositions open as before. A preset file names its type in a
  `// type:` line.
- **A drawn arrow works on every pattern and 3d scene.** On kubakub shader (and on a shader fill in the director)
  an arrow used to do nothing with fire, starfield, clouds and 22 other presets. Now what rises runs along the
  arrow (fire, aurora, sound bars), what drifts or lies sideways turns to it (clouds, warped noise, flow lines ...),
  and what has a middle moves it to the arrow's start (starfield, tunnel, spiral, the 3d scenes); light rays start
  at its start. A mask stays where it is. Your own code can say `// arrow: up`, `right` or `centre`.
- **The code in a big window.** `open the code in a big window` under the `code` field of kubakub shader (and
  **show the code** in adjust): a large, resizable editor with line numbers, a picture of what the code draws as
  you type, and the line that says what is wrong.
- **Colours to pick.** A shader can have colours as controls: `uniform vec3 ink; // #f18a58`. In **adjust** and in
  the director's inspector a colour is a swatch; in `controls` it is `ink = #2040ff`. 43 presets that were drawn
  in the pack's lavender and orange now have these two as `colour_a` and `colour_b`, so their look is yours.
- **Twelve new presets, type "grade and lens"** (71 in all): blur, motion blur, zoom blur, grade (exposure,
  contrast, saturation, warmth, black and white point), duotone (two colours of your choice), vignette (with film
  grain), lens bend (fish eye and colour fringes), swirl, under water, little planet, glow, mirrors. They work on
  your picture, hold still unless a control asks them to move, and follow a sound or a drawn arrow where that
  makes sense.
- **Adjust a preset with sliders, see its code, save your own.** New button **adjust** on kubakub shader: every
  control of the shader as a slider with a line on what it does, next to a picture that the node redraws as you
  move (one frame while dragging, the loop when you stop). The sliders write the `controls` field. **show the
  code** puts the preset's code into `code` to change it; **save as my preset** stores the shader with the
  sliders as its new defaults under a name of yours. Saved presets are `.glsl` files in ComfyUI's user folder
  (`kubakub/shaders`), are listed first as **my presets** in the list and the picker, and can be replaced or
  deleted from the same panel. A preset that was saved again runs again on the next queue.
- **Whatever you connect does something.** A picture on `image0` of kubakub shader used to do nothing with a
  pattern or a 3d scene. Now every shader that does not read the picture is laid over it: new input
  **on_picture** (screen, add, multiply = the shader as light on the picture, overlay, difference, displace, off)
  and `picture_amount`; with a mask the picture stays as it is outside it, and `masks` and `depth` stay the
  shader's own. Connecting a sound makes a preset follow it (its `sound` / `beat` control goes from 0 to 1 unless
  you type a value). An input a shader has no use for (image1 - image3, a field, a sound) is named in the report.
- **Fixes from a review of the whole pack (2026-10-11).**
  - Director: a layer with a stagger or in a swap no longer lights up the places that belong to no region; a
    glow that names a shape layer no longer stops the render; numbers that are no numbers in a hand-edited
    composition fall back to their defaults; frame counts are rounded as the window rounds them, and the export
    box no longer names one frame too many; a sound gain of 0 is silent; an export whose sound is shorter than
    its frames is filled with silence instead of being cut; Stop now works during a sequence and a walkthrough.
  - Director window: Esc in the shader pictures closes the pictures, not the window; a dropdown that keeps the
    focus no longer swallows the shortcuts (and Ctrl+S / O / J in a text field no longer open the browser's
    dialogs); Space pans also right after a button was clicked; text typed into *clip to* is kept when another
    layer is clicked; the timeline can be scrubbed with a pen; length is held to 0.5 s and more.
  - Shader: a `void main(` in a comment, `#extension` lines, `uniform highp float iTime;` and
    `float map(const in vec3 p)` no longer break a pasted shader; a compile message with a line break in it is
    shown whole; stripes loops with an odd speed (it moves by an even count now); the sound and kSeconds are as
    long as the frames; a still 4K field no longer costs 30 ms at every frame; an empty picture batch is ignored.
  - Masks: with no sound connected, mask animate and sound mask swap keep moving after 8 s; a trigger curve in
    steps starts at 0; a mask with four dimensions is read.
  - Safety: `blender_path` on a node must be a full path, is never taken from ComfyUI's input, output, temp or
    user folders, and is not used at all while ComfyUI answers other computers (`--listen`): set `blender = ...`
    in kubakub.ini there. A path with a `%VARIABLE%` may not lead to a network share, and kubakub render passes
    reads a network folder only on a click, not when a workflow is opened. The shader text has a size limit and
    is checked off the server's own thread. `filename_prefix` of regions to vector cannot leave the output
    folder through a drive letter. A lamp colour in a composition must be a hex colour.
- **kubakub mask animate** no longer grows taller with every session.
- **kubakub shader mix.** New node in **2d / shader**: two shaders and one mix value, 0 = shader A, 1 = shader
  B. In between they meet in the shaders, not as two pictures laid over each other: **b works on a** (B is an
  effect on A's picture), **a bends b** (A pushes the places B draws at, B melts out of A), **a cuts b** (a wipe
  in the shape of A's pattern), or a plain blend. The mix runs on a curve or with the sound, and a picture or a
  clip on `image` is what both work on. Example `shader_mix.json`.
- **Draw the direction.** An arrow instead of angles and pixel positions. On **kubakub mask field** and **kubakub
  shader** drag it on the node, on the picture under *draw the direction* (or type it into the new `vector`
  input); in the **kubakub director** a field behaviour (along = direction or from a point) and a shader fill
  have an *arrow* row: press draw and drag on the picture. A wipe then starts at the arrow's start and ends at
  its end (draw it from one window corner to the other), an iris opens from its start and reaches as far as it
  is long. Shaders follow it too: presets that run along the field run from its start to its end, stripes, rain
  and pixel smear take its direction, rings, ripples and radar start at its start; your own code reads `kFrom`,
  `kTo`, `kDir` and `kVector`. Window and render agree per pixel. Nothing changes without an arrow.
- **kubakub motion guide (ltx).** New node in **2d / motion**: a rough moving clip becomes a finished video that
  keeps its motion. Connect the frames of a director sequence, a kubakub shader, a 3D previz or any clip as
  `guide` and say in `prompt` what it should look like: LTX 2.5 repaints it, and what moves, where and when stays
  yours. `repaint` sets how far it goes (0.91 repaints everything and still follows; lower keeps more of the
  guide's own look; 1 ignores the guide). Optional sharper second stage with the x2 upscaler, a sound can be held
  while sampling. 49 frames in about 20 s on a 12 GB card. Nothing connected to `guide` runs a sample. Example
  `motion_guide.json`, section in [docs/director.md](docs/director.md). **Where and when:** `repaint_mask` says
  where the repaint shows (white) and where your guide stays exactly (black); one mask per frame, from kubakub
  mask animate or a shader, makes the repaint travel. `curve` says when: a ramp from your guide to fully
  repainted, a repeating wave, or with the sound. `mask_does` = limits the change uses LTX's own noise mask
  instead: only the masked part may change and the guide's look stays.
- **A pasted Shadertoy's alpha is ignored**, as on shadertoy.com: many of them write 0 there and were invisible
  as a director fill and gave an empty mask on the node. Their mask is their brightness. A plain fragment shader
  (`void main`) can still write an alpha.
- **align to source keeps a clip on the building.** `frames` has two new choices: **steady over time** fits every
  frame of a clip that drifts while it plays and smooths the correction so nothing trembles (a frame that cannot
  be fitted takes its neighbours' correction), and **measure only** moves nothing and reports how far the clip
  sits off. A new `still` mask says where a clip is meant to stay on the source, for clips with parts that move
  on purpose. New output `drift` (pixels at the corners). The old choices work as before.

## 0.3.0 (2026-10-09)

Masks that move: along a field, on a curve, with the sound. And a review of the inputs and outputs of every node.

- **Masks that move.** New menu group **2d / masks** with two nodes. **kubakub mask field** turns regions (or any
  mask) into a grey ramp: the distance from each region's edge, a direction, the distance from a point, one step per
  region in an order, or noise; per region or over all of them together. **kubakub mask animate** makes one mask per
  frame from it: a reveal, a band or rings along the field, or the mask itself moving, rotating, scaling or
  flashing, with a fading trail if you like. How it runs is a curve: ramp, saw, triangle, sine, square, random,
  noise, the level of a sound, or a ramp on every beat, bar or low / mid / high hit. The curve is drawn on the node
  (buttons for the type, drag on it for the speed) and the node plays the result after a run. Chain two for two
  moves at once. Nothing connected runs a sample. Example `mask_animate.json`, page [docs/masks.md](docs/masks.md).
  No new packages.
- **The same in the kubakub director.** New behaviour **field** for a layer clipped to regions: the clip appears
  along a grey ramp, per pixel. Presets: wipe across, iris from the middle, outlines close in, region by region,
  dissolve, running band, rings, band on beats, opens with the sound. The timeline draws its curve. Same engine as
  the two nodes, so the preview is what renders.

- **A sound from the graph in the kubakub director.** New `audio` input on the director: connect Load Audio and
  it is the timeline's sound. After a run the window shows its waveform, tempo and beats; the sound behaviours
  follow it and it goes out on `audio`. It replaces a sound picked in the window.
- **render passes reads one multilayer EXR.** Paste the .exr (or its folder) into `folder` and the node shows a
  button for every layer inside, with a guess of what it is (picture, depth, normal, mask). Click the layers you
  want as masks. They land as lines in the new field `exr_layers`, which can also be typed, with wildcards
  (`wall*`); where a guess is wrong write `picture = C`, `depth = Z_render`, `normal = N_world`, `mask = diffuse`
  or `skip = name`. The report lists every layer of the file and what it was used as.
- **export alpha is refused for a format without alpha** (director and director sequence), before anything
  renders, with the formats that work: PNG sequences and ProRes 4444. It used to write the layers without the base.
- **versions**: `keep` regions of the plan are the input image in a final, as the docs say, not the scaled-up
  draft.

Inputs and outputs, after a review of every node. Nothing was renamed or removed; new outputs are at the end and
new inputs are optional, so saved workflows keep their links.

Fixed:
- **pieces falloff**: `start` and `speed` did nothing and stagger ignored `direction`. They work now, so a saved
  workflow that had other values than start 0 / speed 5 / left to right moves differently.
- **export video / frames**: an alpha of another size than the frames (the full-size projection mask on half-size
  frames) was cut to the top-left corner; it is resized now, and a smaller one no longer crashes. The report says
  when the chosen format cannot carry alpha (only PNG sequences and ProRes 4444 can).
- **region video sampler (ltx)**: `only` understands the selectors of the region plan (`group:Windows`,
  `tag:front`, `!x`), and the report says when it matches nothing. Before, `group:` silently rendered no clip.
- **Empty field = sample** now also holds for mesh to relief field, mesh turntable rule check and load images
  from dir.
- **load images from dir** loads numbered files in number order (`frame_2` before `frame_10`). Folders with
  names that are not zero padded load in another order than before.
- **relief export prow**: a second wing made at another pixel size keeps its real size in mm.

New outputs:
- **regions to mask**: `region_masks`, one mask per selected region (switch on `per_region_masks`).
- **region video sampler**: `fps`, `audio`, `mask`. **keyframe clips (h3)**: `fps`. **scene walkthrough**: `fps`,
  `shadow`.
- **export video / frames** and **director sequence**: `folder` and `files`. Director sequence also gives
  `frame_count`, `projection_mask` and `document`, so keyframe clips can be fed from it alone.
- **versions**: `save_path` and `names`. **frame in frame**: `regions`. **canvas plan**: `k`, `target_width`,
  `target_height`. **project settings**: `facade_width_m`, `mm_per_px`. **retime**: `fps`, `seconds`.
  **load images from dir**: `loaded_count`.
- **Raw data instead of only a coloured picture**: scene measure `raw`, brightness compensation `gain`, scene
  pieces `mask`, line overlay `mask`, and `height` on the relief nodes; mesh turntable rule check `flagged`.
- **Reports**: regions from masks, regions from matrix / masks, regions from sketch (also `closed_lines`: where
  gaps were bridged), scan to line (one line per photo). Regions from masks also gives its `scope`.

New inputs:
- **One audience spot**: connect `viewer` (from scene measure, audience viewpoint or project settings) to scene
  preview, scene relight and pieces render instead of typing the spot again.
- **mask** on colour match, apply lut and deflicker: the change happens only inside it.
- **style** image on the region sampler, so `reference = style` in the plan works there too. **versions**: `only`
  and `cfg`.
- **scope** on regions from cryptomatte and regions from sketch; **matrix** on regions from sketch and on render
  passes (a render of another size is fitted). Render passes reads **EXR** passes.
- **boxes** on regions from sam3 takes the boxes of core SAM3 Detect directly.
- **regions to svg / pdf / dxf**: `select` is the same selector as in regions to mask.
- Scene preview and scene walkthrough run without a matrix (clay views); the region video sampler runs without a
  still when a background video is connected; scene relight without an HDRI file uses the night environment;
  pieces render has `exposure`; retime takes `fps`; mesh turntable rule check has `clearance_mm`.
- Moved to the advanced inputs: steps, cfg, sampler and scheduler on seam pass; corner, spur and kerf on regions
  to svg / pdf / dxf. Projector blend gives white instead of a small black mask for projectors that are not used.
- **Layers trade their masks with the sound.** New behaviour **swap masks** in the kubakub director: several layers,
  each clipped to its own regions, swap places at every step, so each picture shows through the next layer's mask.
  The pictures stay where they are on the facade. A step on beats, bars, markers, a fixed time, or on a hit in the
  low (kick, bass), mid or high (hats, clicks) frequencies; in a loop, there and back, or shuffled; as a cut, a
  crossfade, or out, then in. Tick the layers that take part in the behaviour's card.
- **kubakub sound mask swap** (2d / motion): the same as one node, without the director. Sound, a background, a mask
  batch and (if you like) a picture per layer in; frames, the moving mask of one layer, fps and sound out. It can
  also step on a control wav (gate, trigger, LFO, CV from a synth) or on a list of times, and has a `feather` for
  soft mask edges. Nothing connected runs a sample. Example `sound_mask_swap.json`.
- **clip feather** in the director: a slider under `clip to` gives the clip of a layer a soft edge.
- **sound level listens to a band.** `listen to` on the sound level behaviour: everything, low, mid or high.
- No new packages: the sound analysis is numpy (kubakub/sound.py).

- **The example workflows say where their models are.** Open one without its models and ComfyUI's missing-models
  dialog can offer the files (Klein, Qwen Image 2.1, LTX 2.5, SAM 3.1 and most of the MiniMax H3 set). The nodes
  themselves still download nothing. Without a link so far: the LTX video VAE and the H3 model and LoRA files; see
  [docs/MODELS.md](docs/MODELS.md). For maintainers: `python tools/add_model_links.py` writes the links.

## 0.2.0 (2026-10-06)

The building in its street, and the lit place seen from where the audience stands.

The street:
- **kubakub scene surroundings** (3d / scene): the neighbouring buildings around your model as plain boxes, from a
  place on the map (`latitude, longitude` pasted from a map; OpenStreetMap) or from your own surroundings model.
  It goes between scene render and scene preview / scene walkthrough / pieces render / scene relight. The node
  finds which way your facade faces, leaves the building's own footprint out, and shows the fit on a plan and in a
  clay view. An empty location is a sample square. No new packages: the geometry is built in Blender. Example
  `scene_surroundings.json`.
- **Real ground.** `terrain = real heights` on scene surroundings: the terrain of the place (hills, slopes, river
  banks, from the open terrain tiles), the buildings standing on it and the audience cameras standing on the
  ground. It stays level around the facade (`level_m`), because the height data is too coarse for a square.
- **Downloads are off until you allow them.** This is the first node that can use the network: one request per
  new place to overpass-api.de (and, for real ground, the terrain tiles on AWS), with the coordinates and the
  radius. Write `surroundings_download = on` under `[settings]` in kubakub.ini to allow it. A place is fetched
  once and kept; the sample square, places already on disk and your own surroundings files need no network.

The lit place:
- **scene relight from the audience.** `camera = audience` renders the lit building in its street from a spot in
  front of it; `camera = previz` takes the very viewpoint of scene preview (connect its new `scene` output): same
  spot, lens and picture size. Your projection picture goes into `matrix` (the input was called `projector`).
- **A plan on the node.** scene relight shows the place from above: drag the lamps, turn the mouse wheel over one
  for its height, click it for watts, colour and size, add and remove lamps. Drag the violet ring to move the
  audience camera and the dot in front of it to turn it. `live` renders again after every change. The plan edits
  the `lights` text and keeps your comments in it. The node shows this plan where it used to show its render:
  connect a preview to `image`. The `plan` output is the same picture as an image.
- **A projection keeps its colours.** New tone mapping `view = Neutral`, the default of scene relight and of
  pieces render with the matrix projected. The old default (AgX) bleached a projected picture towards white, the
  more the brighter. AgX and Standard are still there.
- `projector_mode = paint` now puts the picture on the facade from an audience camera too (it was pasted over the
  screen). The report says that paint gives no light of its own, and when a relight is burnt out to white.

The look of the previz:
- **Clay colour and shaders.** scene preview and scene walkthrough: `clay_color` (a colour picker, almost white by
  default, a little lighter than the grey before) and `shader` = clay / wireframe / clay + wireframe. scene relight
  and pieces render: `clay_color` (white = as before). The surroundings take the same clay.

Also:
- Fix: a model that is one flat wall (a single quad) no longer stops scene measure / preview with an index error.
- Scene caches are rebuilt once after this update (the Blender script changed).
- `kubakub/scene3d/surroundings.py`, `nodes/scene3d/nodes_surroundings.py`, `web/kubakub_light_plan.js`,
  `tests/test_surroundings.py`.

## 0.1.2 (2026-10-05)

For 3D artists:
- **kubakub sample model** (project): the sample facade as a 3D file in metres, written by a node (no file to
  download): about 640 loose parts, named objects, materials. Starters **07 3d model to regions** and
  **08 moving pieces** run on it with Blender and nothing else. `kubakub/sample_model.py`, `tests/test_sample_model.py`.
- **kubakub projector** (3d / scene): where the projector stands, in metres from the wall, along it and above the
  ground, with a throw ratio and lens shift / tilt / straight. Connected to scene render it replaces the file's
  camera, so files without a camera work and another spot or lens is one number. Relight, pieces, measure, preview
  and compensation follow it. `kubakub/scene3d/autocam.py`, `tests/test_autocam.py`.
- **A file without a camera** is framed from the side the model is widest across, not always from Blender's front
  view. A model that faces -y gets the same camera as before.
- **kubakub projector blend** (3d / scene): soft-edge blend masks for 2 to 4 projectors on one model, from what
  each one really reaches on the surface. Example `projector_blend.json`.
- **kubakub render passes** (3d / from renders): a folder of passes from any renderer (`name_beauty.png`,
  `name_depth.png`, `name_cut.png` ...) as picture, depth, normals and named masks for regions from masks. Example
  `render_passes_to_final.json`. `kubakub/render_passes.py`, `tests/test_render_passes.py`.
- Scene caches are rebuilt once after this update (the Blender script changed).

Registration:
- **kubakub align to source** (2d / post): an edited picture back onto the picture it was made from. Whole-picture
  edits come back a few pixels moved and one to two percent scaled; the node finds that on the edges both pictures
  share and undoes it, and refuses when the fit is not certain. `kubakub/align.py`, `tests/test_align.py`.
- kubakub versions, `generate = whole picture`: the draft is put back onto its starting image in the same way.

Easier to start:
- **An empty file or folder field is the sample.** scene render, render passes, regions from id renders, regions
  from cryptomatte, regions from illustrator and the mask folder of regions from matrix / masks run on a built-in
  sample of the sample facade when nothing is pasted (a 3D file, render passes, ID renders, a cryptomatte EXR, a
  layered PDF, mask PNGs), and the report says so. Before, an empty field was an error. The field's placeholder says
  what to paste. `kubakub/samples.py`, `tests/test_samples.py`.
- The 3D starters have no sample node to unplug: the path field of scene render is empty.

## 0.1.1 (2026-10-04)

Security, after a review of the published code:
- **Director window:** values from a workflow or a composition file (layer kind, blend mode, shape type, number
  fields, view names) are escaped before they become HTML. A file from someone else could run script in the ComfyUI
  page before.
- **scene render `blender_path`:** only `blender.exe` (or the folder that holds it) on a local drive is started.
  Another program is only taken from `blender = ...` in kubakub.ini.
- **save folders** (region video sampler, scene render, regions from sam3, versions, regions to svg / pdf / dxf): a
  folder typed into a node stays inside ComfyUI's output folder; `save_anywhere = on` in kubakub.ini allows any
  folder again. The video sampler's `filename_prefix` is a file name only. `kubakub/save_paths.py`,
  `tests/test_save_paths.py`.
- **Director routes:** with ComfyUI started with `--listen`, the window's routes no longer read videos, images or
  HDRIs by path (`remote_paths = on` allows it); an HDRI on a network share is never opened from a route; the
  projection mask preview has a size limit; errors return their first line only.
- **Saved workflows** no longer carry the LoRA folder listing in the director node (it comes back with the next run).
- **.blend files** are opened with their scripts off, explicitly.
- **Setup tool:** the Hugging Face token is not sent along when a download is redirected to another host; an
  incomplete download is kept as `.part` instead of being renamed.
- **Publish action:** pinned to a commit, read-only permissions.

Fixes:
- Folders with characters outside the Windows code page (a user name like ZaÅ¼Ã³Å‚Ä‡): scene render stopped, the
  director showed no pictures, ID passes were not written. All image files go through `kubakub/imio.py` now.
- The director's `regions` output keeps the scope of the regions it got.
- regions from sam3: an object under `min_area` no longer removes every other object with the same name.
- keyframe clips: `crossfade` uses at most 12 frames, the number the director keeps with skip_h3_frames.
- relief field: an alpha channel is not averaged into the depth.
- 16-bit greyscale files (depth passes, After Effects masks) keep their range in load images from a folder and as a
  versions start / style image; the folder loader's name filter treats only `*` and `?` as wildcards.
- onnx style transfer: overlap as large as the tile size, a side shorter than the overlap, RGBA input.
- regions to mask: a `select` that matches nothing is an error instead of an empty mask.

## 2026-10-04
- New layout: the node files are in `nodes/<group>/`, one folder per menu group (project, regions, sketch,
  generate, director, motion, post, scene3d, from_renders, fabricate, lab, utils); the logic they call is in
  `kubakub/` (was `kuba_regions/`, now with `facade_core.py` and `relief_core.py`). Node ids, display names and
  categories are unchanged, saved workflows load as before. File paths in older entries below name the old places.
  Tests import a node module as `kubapack.nodes.<group>.<module>` (`tests/_pack.py`).
- `.comfyignore`: `tests/` and `.github/` stay out of the Comfy Registry package.
- kubakub region video sampler: **loop**. Every clip returns to the still and ends exactly on its first frame, so
  the video can repeat (a still only, not into a background video). The last latent frame is held like the first;
  its 8 decoded frames are faded onto frame 0, because the LTX VAE drifts while decoding them.
- kubakub region video sampler: **audio**. A sound becomes each clip's audio latent, held through both stages, so
  the regions are sampled together with it; with an audio-reactive LoRA on the model the regions move with the
  sound while the facade stays pixel exact. The clip's stretch of the sound is part of its cache key; a short
  sound is padded with silence. New inputs are last, so saved workflows keep their values.
  `kuba_regions/video.py` (`latent_mask(loop=)`, `close_loop`, `audio_range`), `tests/test_video.py`, docs/director.md.
- First steps for a new install:
  - starter 01 needs nothing any more: its vector node (regions as svg) needed the optional package shapely and
    stopped the workflow on a clean ComfyUI; the note now points to the node instead;
  - a missing optional package (shapely, scikit-image, PyMuPDF, onnxruntime) says what to install and how
    (`kuba_regions/optional.py`), and an unreadable EXR ID mask says what it needs;
  - README: install by hand or by Git URL (the pack is not in the Manager list yet), the templates are listed under
    the folder name; a table of what each part needs (nothing, a package, models, Blender, your own files);
  - the older example workflows (facade_regions_diffusion, frame_in_frame, regions_from_masks_patch,
    regions_sam3_masks, regions_to_vector) start from the sample facade instead of a matrix file and a mask folder,
    and name model files without subfolders;
  - rarely needed inputs of the large nodes are advanced inputs now (region video sampler, versions, keyframe
    clips, scene relight, scene render, regions from matrix / masks, regions from sam3, region sampler); order and
    names are unchanged;
  - tooltips and docs use the current node names.

## 2026-10-01
- kubakub versions: **[image]** in the sheet, the picture a version starts from (a file, a folder, or `input`
  for the connected image), so versions can rotate between the clay render, a wireframe, a canny map, a
  cryptomatte. A batch of several images on the `image` input gives the same list. Same view as the regions;
  another size is scaled, another shape is refused.
- kubakub versions: **generate = whole picture**. One free sample of the whole picture from an empty latent,
  the starting image as reference image 1 and the style image as image 2, no masks (regions: every region
  inside its own mask, as before). For large forms that cross the facade's elements; about 33 s per draft at
  1.5 MP with Klein 9B, a 3200x2160 final from it 5.5 min (12 tiles).
- kubakub versions: **unify**, one more pass over the whole picture after the regions (a denoise, 0 = off):
  ties regions with different prompts, e.g. a random idea per region with `{a|b|c}`, into one structure.
- kubakub versions: **picks_folder**. The node now saves its versions itself (`save_folder`, default
  `output/kubakub/versions`; drafts `r<run>_v<number>_<label>.png`, finals in `final/`), and every file holds its
  version (rules, LoRA chain, style image, seed). Copy the drafts you like into a folder, paste the path into
  `picks_folder`, quality final: each image becomes a final with what it was made with, independent of the sheet
  and of `pick`. Older drafts written by Save Image are recognised as long as the run's files are still where
  they were saved and the copy keeps its name. New inputs are last, so saved workflows keep their values; remove
  the Save Image node of the versions from older workflows (the example workflow has none any more).
- New node **kubakub versions** (2d / generate): many versions of one facade from one queue. A versions sheet
  lists what changes, one option per line: `[look]`, `[region <selector>]`, `[rotate a | b | c]` (prompt
  rotation), `[lora]` (name : strength : words), `[reference]` (style images, a file or a folder), `[set <setting>]`,
  `[seed]`; modes rotate / combine / one by one. Draft = a numbered contact sheet (canvas scaled down, regions
  with the same treatment sampled together: 6-8 s per version on a 3200x2160 facade with Klein 4B, the region
  sampler needs 32 s); final = the picked numbers: the draft scaled up and resampled tile by tile at 1:1
  (about 95 s each), so a final is its draft with full-size detail. Unchanged versions come from the region
  cache. `kuba_regions/versions.py`, `kuba_regions/nodes_versions.py`, `tests/test_versions.py`,
  `example_workflows/versions.json`, docs/generate.md.
- kubakub versions: `scheduler` = auto (the model's own schedule: Flux 2 uses core's Flux2Scheduler), any core
  scheduler (simple, beta, sgm_uniform ...) as in KSampler, or the Qwen turbo LoRA schedules. LoRA chains in the
  sheet: `a : 1.0 + b : 0.5`, with a short name `pair = a : 1.0 + b : 0.5`. A reference folder can give a few
  images spread over it: `folder | 12`, `folder | 12 | 5`. For a negative prompt set `cfg = 2` and `negative = ...`
  in the plan.
- Region plan: `reference = style` (the region's crop plus a style image as a second reference; used by kubakub
  versions); the plan keeps its rules text. Regions can be scaled to another canvas size (`Regions.resized`).
  `seams.refine_tiles`: the whole canvas tile by tile with blended tile borders.

## 2026-09-29
- Settings with plain names in `kubakub.ini`, section `[settings]` (`region_cache_mb`, `cond_cache_mb`,
  `director_seq_cache`, `cache_folder`, `cache_gb`, `blender`, `blender_worker`, `blender_idle`; see
  `kubakub.ini.example`). The old environment variables still work. `settings.py`, `tests/test_settings.py`.
- README, docs and changelog describe nodes and connections by their names instead of internal ids / type names.
- The optional setup tool saves the Blender path in kubakub.ini instead of a user environment variable.
- Director window: Alt + drag moves a copy of the layer (the original stays).
- New menu group **3d / pieces** (a small MOPS): kubakub scene pieces, kubakub pieces falloff (wave, pulse,
  stagger, noise), kubakub pieces transform (push, move, tilt / turn / roll, random rotate, scale, jitter) and
  kubakub pieces render (Cycles, clay or the matrix projected on the moving pieces, every frame cached).
  `kuba_regions/scene3d/pieces.py`, `kuba_regions/nodes_pieces.py`, the relight job moves piece vertices per frame
  (`blender_export.py`), `tests/test_pieces.py`.
- Pieces: regions as the source (every part votes for its region: one block per region, or only the parts inside
  the selected regions), kubakub pieces beat falloff (beats / bars / markers of the director timeline, ripple by
  order), and the audience view in pieces render (a camera in front of the building; the projector stays).
- Review fixes (pieces): every frame is cached on its own (a longer clip renders only the new frames; identical
  frames render once); renders go to Blender in chunks of 40 (kept as they finish, Stop works between chunks, no
  15-minute limit for long clips); radial wave / pulse at the set speed; a looped wave waits for its start; random
  direction = a random ripple; region pieces keep the size filter and cap; seeds stay fixed (a random seed after
  every run re-rendered everything); the audience inputs moved to the end and are optional (older saves and API
  graphs keep working); Blender puts the scene back after an error; a pieces cache purge no longer breaks a render;
  tooltips on every input. Director window: a plain Alt click copies nothing, Alt drag = one undo step.
- Fix: kubakub keyframe clips (H3) and the region video sampler with the prompt enhancer and two or more clips
  crashed ComfyUI on the second enhance (CUDA 'scatter gather index out of bounds'): core's between-node cleanup is
  now run after every enhance inside the node (`kuba_regions/runtime.py`). GPU-checked: two H3 clips, enhancer on.

## 2026-09-28
- Simpler install: `setup_kubakub.bat` removed; README says ComfyUI Manager or git clone + requirements.txt (OpenCV
  only) + Blender for the 3D nodes. The model downloader stays as an optional `tools/setup_kubakub.py` (docs/MODELS.md).
- Display names of TrimToExactDuration and TimecodeFilenamePrefix now start with "kubakub " (node ids unchanged).
- README split: a short front page (quick start, groups, install, requirements, documentation table, credits,
  license) and one page per menu group in `docs/` (regions, sketch, generate, director, post, scene3d,
  from-renders, fabricate). Dev status, dates and single-machine notes removed; timings say "12 GB laptop GPU".
- Removed two private lab experiments (their nodes, workflows and test) from the pack; 55 nodes.
- `setup_kubakub.bat` + `tools/setup_kubakub.py`: guided setup (packages after a pip dry run, ffmpeg, Blender path
  -> the blender setting, model sets downloaded into ComfyUI/models, resumable, Hugging Face token for gated files);
  `--check` only reports. Finds models through extra_model_paths.yaml. `docs/MODELS.md`, `tests/test_setup.py`.
- License: GPL-3.0 (`LICENSE`, the text shipped with ComfyUI), README "License", `pyproject.toml` license field.
- Merged the two nodes of the old Comfy_KubakubNodes pack (node ids unchanged, saved workflows keep working):
  **Trim To Exact Duration (LTXV-safe)** (TrimToExactDuration, kubakub/2d/motion, `ltxv_trim_exact_Kub.py`): audio
  of a constant sample count whatever the start (loop / silence_pad / clamp), so the LTX AV guide mask never sees a
  shorter clip; **Timecode Filename Prefix** (TimecodeFilenamePrefix, kubakub/utils, `timecode_filename_Kub.py`):
  clip start in seconds -> `name_mm-ss-ff` for sortable files. `tests/test_trim_timecode.py` (model free).
- Node menu regrouped into 2d and 3d: kubakub/project, 2d/{regions, generate, director, motion, post},
  3d/{scene, from renders, fabricate}, lab, utils. Only categories changed; node ids are the same, saved workflows
  keep working.
- New **kubakub project settings** (kubakub/project): name, matrix size (presets or a connected matrix),
  fps, facade width and the audience in metres -> width / height / fps / name / viewer outputs to link into the other
  nodes. Logic in `kuba_regions/project.py`.
- `kubakub.ini` (see `kubakub.ini.example`) switches menu groups off, e.g. `3d = off` (`menu_switches.py`).
- Removed the unused old `nodes.py` (ReliefForge copy; `relief_forge_Kub.py` is the loaded one).
- `tests/test_project.py` (model free).
- New **kubakub brightness compensation** (kubakub/3d/scene): evens the projector's
  light over the building (brightness map of scene measure -> gain in linear light, grazing faces ignored for the
  level, optional one gain per region, lift for dim parts). `kuba_regions/scene3d/compensate.py`,
  `tests/test_compensate.py`; added to the scene3d example workflow.
- Sketch tools (kubakub/2d/sketch, `kuba_regions/sketch.py`, `nodes_sketch.py`): **scan to line** (paper
  search, perspective, paper / shadow / grain removal, pencil or ink, batches), **regions from sketch** (gap bridging
  of hand strokes, coloured marker dots as tags / names), **line overlay**. Sample facade got a `sketch_photo`
  output (a synthetic phone photo of a pencil sketch); starter 05 sketch to render; `tests/test_sketch.py`.
  Marker dots (compact colour blobs) are names: left out of the line output (`dots_in_line` keeps them).
- New **kubakub regions from cryptomatte** (kubakub/3d/from renders): objects by
  their scene names, groups from the names, material layer as tags, the render picture. Own numpy EXR reader
  (`kuba_regions/exr.py`: scanline / tiled, NONE / RLE / ZIPS / ZIP, all header attributes, plus a writer), other
  compressions through Blender's OpenImageIO; `kuba_regions/cryptomatte.py`; `tests/test_cryptomatte.py`.
- Post nodes (kubakub/2d/post, `kuba_regions/post.py`, `nodes_post.py`): **colour match** (mkl / mean_std, one
  transform for all frames, bake to .cube), **apply lut** (.cube 1D / 3D, trilinear), **deflicker** (zone means
  smoothed over time in linear light), **retime** (DIS optical flow in-betweens, blend, nearest), **burn in**
  (name / frame / timecode). `tests/test_post.py`.

## 2026-09-23
- Repo created; baseline commit of the existing Kub nodes.
- Added kubakub facade mask atlas (kubakub/facade): color_regions, line_drawing and
  mask_folder modes, small region merge/drop, shape and colour-name grouping,
  JSON region table and labelled preview. Pure logic in `facade_core.py`.
- Added `tests/test_facade_masks.py` (model free).
- Kuba Regions M1 step 1, geometry: `kuba_regions/geometry.py` (canvas plan per model
  family, uniform downscale + grid padding, restore with exact crop, frame rules) and
  nodes kubakub canvas plan, kubakub canvas to work, kubakub canvas restore (kubakub/regions).
  `tests/test_geometry.py` (67 checks, model free).
- M1 step 2, atlas for mask folders: kubakub facade mask atlas reads subfolders (`recursive`),
  takes `scope_masks` (not regions, limit all regions), `split_masks` (one region per
  separate shape, `<stem>_01..`), `tag_only_masks`, `group_by` stem/folder, an optional
  `scope` MASK in any mode; regions get `tags` (covering masks). New outputs `scope` and
  `regions` (label map, `kuba_regions/types.py`); `output_masks` switch.
  Existing inputs, outputs and defaults unchanged except recursive (on; same result on flat
  folders). New test `test_mask_folder_groups`.
- M1 step 3, kubakub region plan (kubakub/regions): INI-like rules with name / group / tag /
  region selectors (wildcards, AND, OR, NOT), priority by specificity, `+=` and `{prompt}`
  composition, `{a|b}` seeded choices, optional rules_file, report and preview. Logic in
  `kuba_regions/plan.py`, plan type (`RegionPlan`). `tests/test_plan.py` (32 checks).
  `docs/rules_example.txt`.
- M1 step 4, kubakub region sampler (kubakub/regions): model adapters (`kuba_regions/adapters.py`:
  Flux 2 with reference latents and core Flux2Scheduler sigmas, generic KSampler fallback),
  S1 sequential inpaint (`strategies.py`) with exact uniform crop scaling on the 16 px grid,
  scope-limited masks, mean_std / mkl colour match, feathered paste (`ops.py`).
  `tests/test_sequential.py` (26 checks, fake adapter). Tested with Klein 9B fp8 on the
  a 3840x2160 matrix: ~10 s per region.
- M1 step 5, S4 frame in frame (stills) in kubakub region sampler: own scene per region from an
  empty latent at the region's aspect, uniform cover + centre crop, placed through the exact
  mask, optional harmonize ring (fif_harmonize, fif_border_px). `strategies.run_plan` now
  dispatches inpaint / frame_in_frame in plan order; `Adapter.empty_latent`. Tests extended
  (fake adapter). Tested with Klein 9B on two floor 1 windows (~14 s each).
- M1 step 6, kubakub seam pass (S5): soft linear band along changed region borders (blend on, keep
  and scope respected), 1:1 tiles only where seams are, low denoise with reference, optional
  differential diffusion (core function copied). `kuba_regions/seams.py`, `tests/test_seams.py`.
  Tested with Klein 9B on a 3840x2160 matrix (~14 s per tile). Known limit: one prompt per tile.
- Qwen Image 2.1 adapter (`QwenImage21Adapter`): per-region conditioning with the crop through the
  Qwen3-VL vision tower plus reference latent, grid 32, 25 steps. `Adapter.conds_for` replaces the
  separate cond / add_reference calls in the strategies. Region Sampler and Seam Pass `steps` / `cfg`
  now default to 0 = the model's default. `qwen_image21` geometry for Canvas Plan. Warning when the
  Qwen cache is on auto. Tested on facade windows (int8 model, w4a8 encoder, cache gpu).
- `schedule` option on Region Sampler and Seam Pass: `qwen21_turbo_5` for the Viggle Qwen-Image-2.1
  turbo LoRA (fixed 5 trained timesteps, dynamic shift, partial denoise from the matching step).
  `kuba_regions/schedules.py`, `tests/test_schedules.py`. LoRA key mapping checked offline against
  the int8 checkpoint (227/227). GPU test 2026-09-24: fif ~25 s (was ~130 s), inpaint ~20 s (was ~75 s).
- Region Sampler report shows the schedule.

## 2026-09-24
- **M1 finished.** Example workflow `example_workflows/facade_regions_diffusion.json`: Mask Atlas -> Region Plan ->
  Region Sampler Klein 9B (`only = !W_F1_*`, 67 regions) -> Region Sampler Qwen 2.1 + turbo LoRA
  (`only = W_F1_*`, 7 frame-in-frame windows) -> Seam Pass (Klein) -> Save. A full run with the same
  graph: 1025 s (Klein 9.8 s/region, Qwen 27 s/window, seams 12 tiles x 12 s), registration exact.
- M2 step 1, **kubakub regions from masks** (kubakub/regions, `kuba_regions/nodes_sources.py`): MASK batch +
  names -> regions, or patched into `base_regions` (`on_top` cuts out, `underneath` fills gaps);
  new regions inherit the tags of the region they were cut from. `facade_core.label_masks()` now
  holds the mask labelling shared with the mask folder atlas (atlas results unchanged, 9/9 tests);
  `atlas_from_masks()` and `parse_mask_names()` are new. `tests/test_regions_from_masks.py` (8 tests;
  60 masks into a 4K base in 1.6 s). Example `example_workflows/regions_from_masks_patch.json`.
- M2 step 2, **kubakub regions sam3 masks** (kubakub/regions): named masks from core SAM3 Detect with
  SAM 3.1. Text lines `name = text : N` (default 50 hits, every hit its own mask, whole-row hits
  dropped), KJNodes Points Editor points (one object per point) and boxes, square full-resolution
  detail pass for points and boxes, scope, min_area, optional save of `<name>.png` into a project
  folder. Outputs masks + names for Regions From Masks. Helpers in `kuba_regions/sam_prompts.py`,
  `tests/test_sam_prompts.py` (7 tests). Test facade: 41 windows, 5 balustrades, 3 clicks, 1 box in 24 s.
  Example `example_workflows/regions_sam3_masks.json`.
- M2 step 3, **kubakub regions from illustrator** (kubakub/regions): regions from the layers of a festival
  .ai (PDF compatible) or .pdf via PyMuPDF. All layers read (hidden too, switched on in memory), each
  rasterised by replaying its paths; roles lines / shapes / outside / scope / tag / reference / ignore
  guessed from content or set per layer; artboard mapped with one uniform scale; outputs regions, line
  image, placed photo, layer masks, report. Logic in `kuba_regions/illustrator.py`,
  `tests/test_illustrator.py` (6 tests on a generated layered PDF). A 3200x2160 festival .ai: 795 regions
  in 4 s, MASK layer = the festival's MASK export to 99.96 %. Example `example_workflows/regions_from_illustrator.json`.
- M2 step 4, **kubakub regions from id maps** (kubakub/regions): regions from 3D ID renders with legends
  (`ids_<pass>.png/.txt`, optional `mask_<name>.exr/png`, clay render). One pass gives regions, the
  others tags; linear legend vs sRGB file detected; exact colours only, AA edges filled from neighbours;
  depth order of overlapping object masks learned from the ID map (or smaller_wins); parts split and
  numbered in reading order. EXR via imageio/FreeImage (OpenCV's EXR stays off inside ComfyUI), PNG copies
  as fallback. Logic in `kuba_regions/idmaps.py`, `tests/test_idmaps.py` (4 tests). Houdini test renders:
  365 regions in 12 s. Example `example_workflows/regions_from_id_maps.json`.
- **Frame in frame 2, step F1** (plan section "Frame in frame 2"): viewer camera geometry
  (`kuba_regions/viewer.py`: s = d / (d + D), rooms behind frames, parasites in front, window hull with
  mullions in front, corner-pin placement), nodes kubakub audience viewpoint and kubakub frame guide
  (`kuba_regions/nodes_frames.py`, a viewer socket), `tests/test_viewer.py` (6 tests). Test:
  guide + Region Sampler (Klein, denoise 0.95, reference self) gives rooms in the viewer's perspective.
- **Frame in frame 2, step F2**: Region Plan keys `fif_depth_m`, `fif_source` (generate / media / world),
  `fif_media`; `viewer.compose()` and node kubakub frame compose (media corner-pinned onto back walls, a shared
  world behind the facade, walls tinted with the content); `test_viewer.py` now 7 tests. Example workflow
  `example_workflows/frame_in_frame.json` (courtyard: 40 m facade, viewer 15 m).
- **Frame in frame 2, step F3** (parasites): cast shadow on the facade (`viewer.cast_shadow`, Frame Compose
  inputs shadow_strength / angle / length), hidden window pixels of a parasite count as wall, `extend_plan`
  adds a region `<name>_out` per parasite with the frame's settings; Frame Compose outputs this plan and a
  shadow mask. `test_viewer.py` 8 tests.
- **M2 step 5, kubakub regions to vector** (M2 finished): outline mode (pixel-edge tracing with holes,
  corners kept, Catmull-Rom Beziers, parts touching at a corner kept) and centerline mode (skeleton lines,
  spur removal, KD-tree nearest-neighbour order); SVG (groups / ids), PDF (one layer per group), DXF R12;
  mm scale and kerf. `kuba_regions/vector.py`, `nodes_vector.py`, `tests/test_vector.py` (6 tests), example
  `example_workflows/regions_to_vector.json`. Tested on a 3840x2160 facade (75 regions) and a festival line drawing
  (42 000 centerlines).
- **Video V1 + V2 (work in progress), kubakub region video sampler**: plan keys `animate`, `video_prompt`
  (`+=` works), `t_start`, `t_end`, `motion`; animated regions are grouped into clips, sampled with LTX 2.5
  (masked still video, optional x2 latent upscaler stage, tiled VAE decode) and pasted back into the
  untouched still frame; PNG sequence output. `kuba_regions/video.py`, `nodes_video.py`, `tests/test_video.py`.
  Model-free tests pass; the first GPU run crashed the laptop at the start of stage 2 (1.8 MP x 121 frames),
  so the resolution still has to come down.

## 2026-09-25
- Region Sampler / Seam Pass: new `schedule = pruna_qwen21_8` for the Pruna Qwen-Image-2.1 8-step
  LoRA (fixed card sigmas, denoise on the same axis as `qwen21_turbo_5`); the sampler input stays
  active (euler, res_2s, deis_2m ...). `schedules.pruna_qwen21_8_sigmas`, tests in `test_schedules.py`.
- Example workflow example_workflows/facade_regions_diffusion.json now loads the texture-fix Qwen 2.1
  VAE (decoder-only finetune, removes the checkerboard speckle). README: test results of both VAEs.
- 3D-1: new kubakub scene render (kubakub/scene3d): .blend / .fbx / .obj / .abc / .glb / .usd -> projection view
  from the file's camera (clay, metric depth, normals, coverage) and ID passes shelves / layers / facing /
  planes / parts / objects / materials / collections, written in the From ID Maps folder format. Headless
  Blender subprocess (`scene3d/bridge.py`, `scene3d/blender_export.py`), passes in numpy
  (`scene3d/scene_ids.py`), FBX camera fixes (render size from the camera name, flipped lens shift).
  `tests/test_scene3d.py`, workflow `example_workflows/scene3d_to_regions.json`, plan section "3D plan".
- 3D-2 kubakub scene measure: per pixel / per region distance to the projector, incidence angle, mm per matrix
  pixel, relative brightness, offset from the wall, area; `grazing` tag; a viewer from the real projector
  frame on the wall and an audience spot. 3D-4 kubakub scene preview: matrix (image or frames) projected onto
  the model and seen from audience spots, projection-shadow masks. `scene3d/scene_view.py`.
  kubakub scene render: optional `unit_scale`, units warning, new last output `scene`.
  Blender export: audience 'view' cameras, unit scale. Tests extended; example workflow extended.
- kubakub scene walkthrough: previz video along a keyframed camera path, matrix frames in sync, optional
  background; kubakub scene preview got the background input. Blender export renders many views per session.
- kubakub scene render `min_size_m` (default 0.5 m): pieces the crowd cannot read merge into neighbours
  (`scene_ids.merge_small`). kubakub regions from id maps 127 s -> 5.5 s on 450 parts (per-colour decode,
  ID-map-only fast path, bounding-box slices), identical output.
- kubakub director (W1, part 1): `kuba_regions/director/` - `blend.py` (W3C blend modes incl. hue / saturation /
  color / luminosity and the CSS filter colour grade, exactly as the browser canvas does them) and `render.py`
  (document format v1, full-resolution render: placement with rotation / flips, front / back order with facade
  holes, layer masks by shape / brightness / cut out, clipping to the layer below, region clips, adjustment layers;
  outputs per-layer seen masks, changed mask with edge band, regions with placed layers cut in, plan rules).
  `tests/test_director.py`. The node and the window follow.
- kubakub director (W1, part 2): node (`kuba_regions/nodes_director.py`, category kubakub/director)
  and the window `web/kubakub_director.js` (plain ES module, pack WEB_DIRECTORY, Hanken Grotesk shipped in
  `web/fonts`, OFL): base image + layer images / masks + regions + scene views as preview copies in temp, the
  document in the node's hidden 'document' widget, imports and paint layers uploaded to input/kuba_director,
  apply = save + queue. Outputs image, layer masks, changed, regions, plan rules, document, report.
- Scene export fixes: FBX cameras with a 1e-5 near clip made the Workbench clay lose recessed details (clip
  range now clamped, noted in the report); imported meshes are flat shaded without custom normals; the bridge
  makes the cache path absolute (Blender runs in its own working directory).
- Review fixes (2026-09-25, two reviews): director rules and regions share one naming (a layer named like an
  existing region no longer re-diffuses that region), prompts go into the rules on one line without '//',
  clip / holes match exact region names first (spaces, ':' ...), input region ids and fields are kept (placed
  layers appended), invalid documents raise instead of silently rendering the base, subgraph node ids are made
  safe for Windows paths, preview files are cleaned after an hour, paint layers are named by content.
- Load Images From Dir + Names: new outputs image_batch / mask_batch (one batch, optional batch_fit) next to the
  unchanged list outputs; reruns when files in the folder change. ONNX Style Transfer: no black border
  (tile weights never 0), no 8 bit round trip for tiles, model_path relative to models/onnx (no drive default),
  keep_loaded (off frees VRAM). kubakub save trimesh glb: 'sub/name' filenames work. kubakub scene render: depth_gray
  output (linear grey depth). New kubakub regions mask (regions + plan selector -> MASK).
  `tests/test_legacy_nodes.py`, director regression tests.
- All display names are now "kubakub <name>" and all categories "kubakub/<area>" (regions, scene3d, director,
  facade, relief, mosaic, io, style, 3d); node ids are unchanged, saved workflows keep working. The
  naming rule in CLAUDE.md was updated with Kuba.
- kubakub director for large matrices: every layer lives in its own bounding box, full-canvas work (base,
  colour grades) runs in 256-row strips, region statistics are counted strip by strip. 10240x5760 with 8
  layers, grade, holes and a mask: peak 2.5 GB instead of 17.9 GB, 14 s instead of 54 s; the node on a 10k
  matrix +5.4 GB for the whole ComfyUI process including loading and full-size outputs. The window's working
  copies are 2048 px on the long side (was 1600).
- 3D-3: new kubakub scene relight: the model rendered in Blender Cycles from the projection
  camera with Blender's built-in HDRIs (night, city, courtyard, sunset, sunrise, forest, studio, interior) or an
  own .hdr/.exr, point / area / spot / sun lights written in facade metres, and masks that turn the faces they
  cover into emissive material (glowing windows that light the stone around them); shadows and bounces, OIDN
  denoise, AgX. The test facade at 3200x2160, 64 samples: ~20 s on the GPU. `scene_view.parse_lights / lights_to_world /
  emissive_faces`, relight mode in blender_export.py, tests in test_scene3d.py. The example
  example_workflows/director_scene.json now starts from a relit night view (glowing arcade glass).
- kubakub director window: snapping (canvas edges / centre, other layers, region borders; lavender guides; S
  toggles, Ctrl suspends), side handles for one-direction scaling, corners scale proportionally from the opposite
  corner (Shift free, Alt from the centre, also on rotated layers), background removal per image layer with
  ComfyUI core's BiRefNet (preview through POST /kubakub/director/remove_bg, full-size cutout in the node,
  cached). `kuba_regions/director/bg.py`.
- kubakub director window: a 'regions' view (every region in its own colour) with the region names drawn on the
  canvas (also on the ids view, N toggles them anywhere; small regions get their label when zoomed in); clip to
  and holes are text fields with suggestions (names, group:NAME, wildcards) instead of dropdowns.
- kubakub director window: autosave (a draft 2.5 s after each change, paint layers uploaded, in ComfyUI's user data
  user/default/kubakub_director/drafts and in the node); on opening a newer, unapplied draft is offered
  ("continue where you left off?"); apply clears it. 'file' menu: save asâ€¦ (Ctrl S) / openâ€¦ named compositions
  (user/default/kubakub_director/compositions), export / import as a .kubakub.json file.
- Robustness: kubakub scene render and kubakub director run again when their cache in ComfyUI/temp is gone (every
  ComfyUI start empties temp - a second instance started on the same install deleted a running session's scene
  cache), instead of passing on a folder that no longer exists; clearer error in From ID Maps.
- Director: clip to / holes use an own region picker. The browser suggestion list only offered entries matching the
  current value, so once a region was set no other could be chosen. The picker lists every group and region (current
  one highlighted), filters as you type, arrow keys + Enter pick, Escape restores; typed patterns (W_F1_*) still work.
- kubakub director: light layers (+ layer â†’ light, Shift L). A Cycles relight of the connected scene as a layer:
  HDRI environment, point / area / spot / sun lamps dragged on the facade (double click adds one), glow from layers
  or regions, clay / roughness, outside black / environment / transparent. Previews render in the window through
  POST /kubakub/director/relight (~3 s at 800 px); apply renders at full size. Relight core shared with kubakub scene
  relight (`nodes_scene3d.relight_scene`, `scene_view.rig_from_doc`, `render.glow_masks`); tests in test_director.
- Director fixes from a frontend review: the preview scale in the manifest was overwritten by a loop variable
  (large matrices got full-size or oversized canvases); dialogs get their keys (Esc no longer closes the window
  behind them, Enter saves); a paste without an image no longer pastes nodes into the graph; hover highlights no
  longer fill memory; undo shares unchanged paint pixels; drawing coalesced per frame and layer thumbnails cached;
  duplicated director nodes no longer share a draft; deleted node inputs stay deleted (+ layer â†’ bring back);
  late background removal answers are dropped; selectors in the window follow the plan syntax (',' or, space and,
  '!', tag:, region:3-7); region boxes scaled when the regions have another size; pointer cancel ends drags;
  sliders no longer swallow shortcuts; a pending draft is saved on close; the remove_bg route reuses its mask.
- Light layers: projector. The layers below (or the base, or one layer, even hidden) cast from the projection
  camera, either as light (textured spot at the camera, radius 0, frame mapped via view_frame incl. lens shift;
  power from the projector distance so brightness 1 = the image's own brightness) or as paint (the image as the
  model's colour through window coordinates, lit by the lamps / HDRI with shadows). Tone AgX / Standard. The window
  sends its own composite of what is cast with each preview; apply composes it at full size. kubakub scene relight
  got the same as inputs (projector image, projector_brightness, projector_mode, view).
- Director: diffuse from the window. The diffuse button (D) on an image / paint layer queues a small graph of its own
  (UNETLoader, CLIPLoader flux2, VAELoader, up to 3 LoraLoaderModelOnly, new node kubakub director diffuse): the
  layer's area from the window's composite + its shape as mask (rediffuse = shape + band, edges = band), layer prompt
  and denoise; the result lands in input/kuba_director and comes back as a new layer above with a soft edge.
  'diffusion' popover: klein 4b (default) / 9b presets resolved against the installed files, LoRA slots (matching
  model first), steps, size, context, edge band, seed, reference; saved in the document. Prefers the
  flux2_full_encoder_small_decoder VAE. Progress / errors from the queue's websocket events.
- Director timeline (T1): keyframes per value path ('x', 'adjust.hue', 'light.lights.#p1.power'; lamps and glows got
  stable ids) with smooth / linear / hold, colours mixed in RGB. Timeline strip under the canvas: play, scrub, length,
  fps, record (auto-key), key, keyframe rows of the selected layer (drag, Alt click ease, Del). The layers always hold
  the values at the current time; apply renders that frame.
- Director sequence (T2): render_sequence / sequence_scale inputs, frames / fps outputs (appended). render.animate /
  key_value evaluate keyframes exactly like the window (tested with the same numbers). Light layers render per frame
  in one Blender session (blender_export apply_rig per frame, fixed Cycles seed = no sampling flicker), identical
  frames once; frames are read from disk on demand (nodes_scene3d.relight_sequence).
- Director timeline T4, sound: load / drop an audio file (input/kuba_director), waveform row, playback in sync
  (Web Audio is the clock), beat detection in the window (onset envelope, autocorrelation tempo with octave check,
  least-squares phase; tested 90-174 bpm within 1.5 bpm / 10 ms), bpm field, Ã·2 / Ã—2, "beat here", bar.beat readout;
  markers (M, drag, rename, delete); snapping of scrub / keyframes / markers to beats, markers and keys (Ctrl =
  free). New director output 'audio' (core AUDIO, trimmed / padded to the timeline, offset and gain; silence
  without a sound), appended after frames / fps.
- Timeline T3, LTX in the director: layers get 'video' (on, prompt, t_start, t_end, motion) -> plan rules
  animate / video_prompt / t_start / t_end / motion (render.rules_text; tests). Window: 'animate (ltx)' section with
  from / to (here = playhead), motion, the range drawn in the timeline, ' Â· ltx' in the layer list.
- kubakub region video sampler: 12 GB safe - stage1_mp default 0.2, new stage2_max_mp (0.6) caps the x2 second
  stage, VRAM freed between stages / before decoding; new optional 'background' video (e.g. the director's frames):
  each clip covers its t_start..t_end, starts from that background frame, is pasted into those frames only.
  GPU-tested on the laptop: stage 1 49 frames 73 s; two stages 121 frames 130 s (peak 11.8 GB, no crash);
  director sequence + LTX 215 s.
- Example workflow example_workflows/director_video_ltx.json (director timeline -> plan -> LTX sampler -> Create Video + sound -> Save).
- Scene render: architecture passes elements (windows, window_frames, columns, cornices, relief, wall, roof),
  sections (left / centre / right at the wall steps) and floors (ground_floor, floor_1 â€¦, roof), from the pixels'
  3D data (scene3d/architecture.py, synthetic test in test_scene3d). Default passes start with them. 3200x2160 test facade: 27
  windows (arcade split per arch), left / centre / right exactly at the avant-corps, 3 floors + roof.
- Director: the clip to / holes picker lists groups, tags (sections, floors, other tag passes) and combinations
  ('tag:left group:windows', 'tag:floor_1 group:windows').
- The director example workflows use elements as regions (354 instead of 904 regions, 7 groups) with sections / floors /
  shelves / facing / layers as tags; the relight glow is 'tag:ground_floor group:windows'.
- Performance (from a performance review): core Model Attention Backend = comfy kitchen INT8
  attention in the director's diffuse graph, example_workflows/director_video_ltx.json, the M1 and frame in frame
  workflows (after every UNETLoader). Relight: a Blender that stays open for relight jobs (blender_export.py
  --serve, bridge._Worker; the scene stays loaded while the file is the same, quits after 2 idle minutes, falls
  back to one process per job): previews 2.2 s -> 0.6 s. Cycles persistent data + GPU denoising for sequences;
  sequence frames composited in parallel threads, thread-safe frame reader. Prompt encodings cached in the diffuse
  node (second diffuse 8 s -> 6 s with kitchen attention) and encoded once per run in the region video sampler.
- Director diffuse presets: klein 4b nvfp4 (official BFL NVFP4 + Comfy-Org qwen_3_4b_fp4) is the default when
  installed (measured: 3.0 s vs 6.0 s per diffuse loaded, same composition, LoRAs work), klein 9b nvfp4 when
  installed; the bf16 / fp8 presets exclude fp4 files (name matching picked the nvfp4 file otherwise).
- Region Sampler with Qwen Image 2.1: every region's crop is encoded (text + vision) before any sampling, so the
  text encoder loads once; at cfg 1 (turbo LoRAs) the negative is not image-encoded (never evaluated). 3
  regions: encoding 10 -> 5 s, run 35-37 -> 32 s. The encoder sees the crops before earlier regions are pasted
  (differs only where regions overlap). Measured: Qwen 2.1 NVFP4 DiT ~ int8 speed here, the NVFP4 text encoder is
  slower than w4a8 (more swapping on 12 GB) - keep int8 / w4a8 for Qwen.
- H3 clips (MiniMax H3, local): timeline.clips in the director (h3 clips popover, + clip from the markers around
  the playhead, bars on the ruler) and the node kubakub keyframe clips (h3): keyframe clips (fl2va, start / end frame
  of the director sequence) and reference clips (ref2va: the sequence stretch as reference video, the timeline music,
  director layers), crossfaded joins, H3 sound mixed into the timeline sound. H3 prompt format built automatically
  (look, anchors / tags, timeline with named markers as beats, locked-off camera, Audio, avoid); prompts output; raw
  mode. keyframes.py + tests/test_keyframes.py (clip parsing, 17k+5 lengths, 24 fps mapping, audio mix, prompt
  builder, plausibility check). GPU-tested: keyframe clip 56 s, reference clip 263 s (1120x768).
- Prompt enhance (local, core Generate Text) for H3 clips and the LTX region video sampler via enhance_clip: the
  Qwen 3.5 9B prompt-enhancer encoders write well; the Gemma 4 LTX int8 encoder returns garbage (detected, the draft
  is used instead).

## 2026-09-26
- H3 prompt enhance: the draft's anchor / reference lines are restored word for word when the enhancer rewords them
  (the Qwen 3.5 9B turned "image 1" into "<Picture 1>", so the whole rewrite was thrown away before);
  `keyframes.restore_anchors`, stricter system prompt (never add tags), enhance time logged. Tests added.
- Enhancer comparison on a keyframe clip: qwen3.5 9B pe_i2i 9 s, Qwen3.8 27B w4a8 81 s and a weaker rewrite.
  9B stays the recommended enhance_clip.
- Speed (director + H3, keyframe clip, 100 frames): cold run 165 -> 142 s, re-run after a clip change 60+ -> 5 s.
  - kubakub director: new input skip_h3_frames (on): frames that H3 keyframe clips replace completely are not
    relit / composited (a dissolve stands in; 12 frames kept at each clip end for crossfades). Sequence 56 -> 36 s.
  - Relight frames written as uncompressed PNG (temp files): ~0.07 s less per frame.
  - kubakub keyframe clips (h3): rendered clips are cached (content hash of anchors / references, prompt draft,
    size, steps, seed; same model objects). Changing one clip no longer renders (and enhances) the others.
  - Fingerprint fixes, every queue used to re-run these: Regions From ID Maps with a linked folder hashed
    ComfyUI's working directory (ComfyUI passes only constants to fingerprints); scene render and director
    flipped 'cache missing' -> 'present' after the first run. New bridge.folder_token (tests added).
- Fix: director sequence and region video output sizes are rounded to even numbers (H.264 / yuv420 refused
  737x1140 on a portrait festival template). That template (.blend scan, 855k faces, 2048x3168) runs end to end:
  scene render 18 s, 195 regions, H3 keyframe clip.
- Director video layers, step 1 (backend): an image layer whose source is a video file plays on the timeline.
  `media` = segments (start, in / out trim, speed, length with loop / hold fill, per-segment file = cuts),
  volume, blend_frames (smooth slow motion / fps conform). Frames decoded with the bundled ffmpeg (ProRes, HAP,
  DNxHD, H.264/5, VP9, alpha) at the layer's size, once per needed frame; the still shows the timeline's current
  time; the sequence gets every frame; hidden outside its segments. All image-layer features apply per frame
  (clip to regions, masks, blend modes, opacity, keyframes, grade). Video sound is mixed into the audio output
  (speed 1 segments). kuba_regions/director/media.py (adapted in part from VideoHelperSuite, see Credits),
  tests/test_media.py (synthetic videos, 28 checks). Window support comes in step 2.
- Director video layers, step 2 (window): import videos (menu / Ctrl O / drop; over 100 MB: "video from a path",
  source 'path:' read in place, never copied). Route /kubakub/director/media makes a small proxy once per file
  version (H.264, keyframe every 5 frames; VP9 with alpha for alpha sources). The proxy plays in a <video> synced to
  the timeline: exact frame when scrubbing, native playback at the segment's speed (with its sound) when playing,
  corrected on drift. Timeline clip row for the selected video: drag to move, left grip trims in, right grip trims
  out, Alt = speed (stretch), Shift = length (loop / hold fill); Ctrl K cuts at the playhead; Del removes a piece.
  Inspector video panel: pieces (at, speed, in, out, length, then hold / loop), cut, timeline = video, fit to
  canvas / clip regions / native, sound volume, frame blending. Region masks stay cached during playback (they were
  rebuilt every frame): a composite takes ~0.3 ms at preview size. window.kubakubDirector() for tests.
  Headless UI test (Playwright + Chrome): ui_test_video_layers.py, 15 checks.
- Bug hunt (ultracode workflow: 4 reviewers + 3 Fable UI testers, 59 findings, all verified). Backend fixes:
  - media.py: rotated phone clips (displaymatrix) probed in displayed size (decode was sheared, proxy squashed);
    23.98/29.97 read as the exact NTSC rate; variable-frame-rate clips decoded on the k/fps grid (fps filter);
    missing container Duration measured from the stream; frames counted from the video when the sound is longer;
    decode always returns every requested index (the still crashed with KeyError); zero-span loop guard;
    proxies written to <key>.tmp.<ext> and renamed (never a half-written or failed proxy).
  - nodes_director.py: MediaFrames plans once and decodes per 50-frame window (bounded RAM at delivery size);
    hidden video layers used as mattes / projector / glow sources are decoded, a matte outside its segments is an
    empty picture (as in the window); light previews see video layers; proxy route re-checks inside its lock and
    only serves finished files (PROXY_VERSION in the key); 'path:' refuses UNC / device paths; sequence renders at
    the exact scaled size and crops the parity pixel (no resampling at scale 1).
  - render.py: image_only mode (sequence frames, projector composites skip masks / bands / regions: ~30 % faster
    per frame with rediffuse layers); mask_cache for region selections across a sequence; director regions' bbox
    now x, y, w, h like every regions table. blend.py: float32 colour matrices (no float64 upcast).
  - Tests: test_media +12 (rotation, NTSC, VFR, no duration, long sound, past-the-end, proxy temp), test_director +3.
- Bug hunt, window fixes (kubakub_director.js; 42 of the testers' / verifiers' repro scripts now print NOT REPRODUCED,
  the rest check old code text or were measurements):
  - video: frame-exact seeks (the frame the render picks, no off-by-one at frame boundaries); no seek storm while a
    clip holds its last frame; playback nudged towards the playhead (lag 0.1 s -> 0.01 s); >16x speeds shown frame by
    frame; sound through a gain node (0-200 % like the render); hidden videos used as mattes / projector / glow still
    play; videos sync on open, open composition, duplicate; deleted / undone / replaced video layers go silent at once,
    every element released on close; proxies cached by the browser, video layers load in parallel.
  - timeline: one play loop only (P P P no longer doubles speed / work; auto-repeat ignored); markers before H3 clip
    bars in hit testing; at a cut the left piece's end and the right piece's start both grabbable; right grip of a
    clip running past the timeline end works; a cut inside a hold keeps holding; Del acts only on the timeline when it
    has focus and on what was clicked last; undo covers markers, length and fps; clicks that only select no longer
    cost an undo step (canvas and timeline); the timeline scrolls instead of being squashed (hit testing was off).
  - window: region boxes read as x, y, w, h (fit regions, region names and snapping were broken); brightness masks
    as a GPU filter (no getImageData per frame); region masks stay cached across refreshes (LRU); Esc in a field only
    leaves the field; Home / End on a slider stay with the slider; keys ignored while loading; Space-pan released on
    window blur; 'clip to' typing survives re-renders and commits to its own layer; diffusion jobs follow the layer by
    id through undo; nothing is saved or inserted after close; newest sound load wins; the path dialog has its text
    field; a glow on regions shows its pattern field; dangling mask / glow / projector references are cleared; a bad
    composition file no longer leaves 'loading' up; apply runs once (double click / Ctrl Enter twice).
- Director projection mask slot: the building's silhouette at the delivery size, always on top. Source = the 3D
  scene's silhouette, a template mask file (upload) or a path; the usual template forms are read automatically
  (opaque-black overlay with a transparent building as festivals deliver it, a cutout, or white on black), invert,
  grow / shrink and feather in delivery pixels. Window views black / dim / off (one cached drawImage per frame);
  the still, every sequence frame and the new 'projection_mask' output (MASK, last output) apply it. Route
  /kubakub/director/pmask reads the mask exactly as the render does. kuba_regions/director/projmask.py,
  tests/test_projmask.py (13 checks); headless UI test ui_test_projmask.py (11 checks).
- Director shape layers (kind "shape"): solid colour (a rect over the canvas), rectangle, ellipse, polygon (click the
  corners, Enter / double click finishes, Esc cancels); colour and feather (a soft edge that spreads outside, sigma in
  delivery px) in the inspector; they move / scale / rotate / keyframe like images (plus colour and feather keys),
  clip to regions, blend, and a hidden shape is a shape mask for other layers. render.py shape_source rasterises
  the same shape with OpenCV (window vs render within 1/255 in the UI test). Tests: test_director +6,
  ui_test_shapes.py (8 checks).
- Director layer effects: blur, sharpen (unsharp mask + radius), glow (threshold, radius, strength) and grain (amount,
  size, new every frame) on image / video / paint / shape / base layers (after the region clip, before masks by other
  layers) and on colour-grade layers (then on everything below). All keyframeable (fx.* paths). Window: one SVG filter
  per layer for blur / sharpen / glow, grain as cached noise frames blended with the canvas overlay mode (an SVG
  feTurbulence was cached by Chrome and cost 40 ms). Render: kuba_regions/director/fx.py (premultiplied like SVG;
  window vs render within 1/255 for blur, sharpen and glow; grain matches in strength and size, seeded per frame).
  scale_doc now also scales effect distances and shape feathers for the smaller sequence render (the feather was not
  scaled before). Tests: tests/test_fx.py (11 checks), ui_test_fx.py (7 checks).
- Director video: reverse per piece (panel switch, â—€ on the clip bar): plays from out to in (a hold keeps 'in', a loop
  replays backwards, the sound backwards too); the window steps frame by frame for backwards pieces (browsers cannot
  play backwards); cutting a backwards piece keeps both halves backwards. media.py source_time / layer_audio,
  window mediaTime twin; test_media +4, ui_test_video_layers 16 checks.
- Director colour management. Working space: display-referred sRGB / Rec.709, float end to end, blends in that
  space like the browser and After Effects. director/colour.py: imported images with an embedded ICC profile (Adobe
  RGB, P3, ProPhoto, CMYK ...) are converted to sRGB with LittleCMS (relative colorimetric, as the browser shows them;
  e.g. Adobe RGB (100,150,200) -> sRGB (66,151,203), ComfyUI's loaders read it raw); the report names the profile.
  media.py: untagged HD YUV is read as Rec.709 like every player (bars within 3 levels; ffmpeg's Rec.601 default was
  20 off), untagged SD as Rec.601; 10 / 12-bit sources decode at 16 bits (880 levels in a 10-bit ProRes gradient
  instead of 256); proxies are converted and tagged Rec.709 (PROXY_VERSION 3). tests/test_colour.py (11 checks,
  Windows' own AdobeRGB1998 / FOGRA39 profiles).
- Director lamp reaction: image / video / paint / shape layers can be 'shaded by' a light layer: x (the lamps' light on
  the clay / the clay albedo), brighter where the lamps hit, darker in shadow, tinted by coloured lamps, with an amount
  (keyframeable). The light layer may stay hidden (it still renders, in the still, the sequence and the window
  preview). Window: canvas multiply + brightness(1 / albedo); render: render.py light_react (window vs render
  within 3/255 in the UI test). 'Projected and lit' = the light layer's projector in paint mode with a video as its
  source (per frame in the sequence; the window previews the playhead's frame). test_director +3,
  ui_test_react.py (6 checks).
- Director delivery export: director inputs export (png8, png16, prores4444, prores422hq, h264, h264_444, h265,
  preview), export_scale (1 = delivery size), export_alpha (layers without the base, alpha = coverage x projection
  mask), export_name. The timeline is rendered window by window and streamed into the writer (no RAM limit), into
  output/kubakub_director/<name>_<time>/; Rec.709 conversion and tags explicit (MOV colr atom written), the timeline
  sound muxed (a .wav next to PNG sequences). New node kubakub export writes any IMAGE batch the same
  way (after the H3 clip node). render.py with_alpha (coverage). director/export.py; tests/test_export.py (all
  formats read back: sizes, frames, tags, alpha, sound, colour error 0.1-1.5/255); end-to-end
  run_export_test.py (4K H.264: 50 frames in 18 s; ProRes 4444 alpha correct). README section.
- H3 pinned frames: a timeline marker inside a keyframe clip can pin its frame ("pin frames" in the H3 clips popup,
  a diamond on the marker); kubakub keyframe clips guides H3 through the director's picture there (core
  MiniMaxH3AddGuide), the pins are part of the clip cache key, skip_h3_frames still renders pinned frames.
  keyframes.clip_anchors + tests. (GPU run still to do.)
- example_workflows/director_h3_clips.json: scene -> regions -> director (render_sequence, skip_h3_frames) -> keyframe clips
  (fl2va + 4-step LoRA, ref2va + 8-step LoRA, 9B enhancer) -> Create Video, plus a bypassed kubakub export.
- Director window: export button. Format / size / alpha / name, then only the director node runs
  (partial_execution_targets) with those settings in the queued prompt; the node's widgets stay as they are and
  the window stays open, a status line follows the job. ui_test_export_button.py (12 checks).
- Behaviours (step 1 of the motion engine): layer "motion" list, procedural motion on top of the keyframes.
  wiggle, oscillate (sine / triangle / square / saw / circle orbit), drift / spin, random steps, loop keyframes
  (cycle / pingpong / continue); any numeric animatable value plus position (x y) and scale (% about the centre);
  range, fade, on / off, several add up. kuba_regions/director/motion.py and its twin in the window (integer hash
  noise, bit-identical); render.animate applies them per frame, the still render at the playhead. Window: inspector
  "behaviours" section with presets (wiggle, breathe, orbit, sway, spin, drift, flicker, pulse â€¦), timeline rows
  with a wave over each behaviour's range, dashed loops; the saved document keeps the rest values (a drag moves the
  rest), undo / duplicate copy them. tests/test_motion.py runs the same 56 cases through Python and the window's
  code (node.js); ui_test_motion.py (11 checks, node render = window within 1.5 px).
- Behaviours step 2, beat and sound drivers: pulse (a kick on beats / bars / markers / every n s, every nth,
  attack, decay) and audio (the loudness of the timeline sound, 100 Hz RMS curve normalised to its 98th
  percentile, peak with a release; past the file's end the tail still releases). The node rebuilds beats from the
  saved tempo and loads the curve once per file (motion_context, cached). Presets: pulse on beats (scale), kick on
  markers (up), flash on bars (glow), sound -> scale / opacity. Timeline: spikes at the triggers, the level curve.
  test_motion: 28 more twin cases, beat times and the loudness curve identical in both;
  ui_test_motion_audio.py (6 checks, click track; node = window within 1.6 px).
- Behaviours step 3, mograph over the building: stagger (a layer clipped to regions lights them one after another:
  sequence in / out, chase, wave, random flicker; order left / right / top / bottom / centre / outside / size /
  random; step, fade, hold, period, density) and repeat (copies of a box layer in a line / grid / ring, rotation /
  scale / opacity per copy, a delay per copy replays the layer's animation later: echo trails). The node orders
  regions by the same rounded canvas boxes the window gets (table canvas_bbox) and weights the clip mask per region;
  animate() expands the copies (ids "<id>~k", below the layer). Window: weighted clip mask rewrites only the
  clipped pixels per frame, presets, staircase row. test_motion: 257 stagger + 144 repeat twin cases;
  test vectors now go to the temp folder (tests/motion_vectors.json removed). ui_test_motion_step3.py
  (14 checks: 354 regions, window = node IoU 0.98-0.99, composite 4-7 ms).
- Behaviours review (ultracode: 5 reviewers + 5 adversarial verifiers, 21 confirmed findings, all fixed):
  keys / K / deleted keys never bake a behaviour's offset in (L._off per value); delayed copies no longer write
  into the layer (light_react, mask copied); a loaded / opened document shows its behaviours at once; mask "below"
  with repeat copies masks by the real layer below (as in the window); the projector cast and the light preview
  use the playhead (stagger, behaviours); the window's sound level is the node's own curve (/kubakub/director/level);
  type switching gives a valid path / mode / defaults, fields show the engine's defaults, loop offers only keyed
  values, effect presets create the effect values, Space works on focused checkboxes, the projector preview
  follows cast layers' behaviours.
- Performance: stagger mask per frame only rewrites regions whose weight changed and uploads the changed rectangle,
  shared by all copies (50 clipped staggered copies 269 -> 3 ms per composite, a staggered layer 6 -> 0.3 ms);
  node: stagger LUT once per render, per-frame documents without keys (sequence memory ~5 MB -> 0.13 MB per frame),
  keys sorted once per frame and one-level copies for repeats (200 delayed copies: 4.3 -> 2.2 ms per frame).

## 2026-09-27
- Director performance pass (all changes pixel-identical to before, checked per step):
  window: composite only redraws each layer's bounding box, playback capped at the timeline fps, grain noise cached
  per size and prefilled when idle, panels rebuilt only when their inputs change, deferred panel updates while
  scrubbing, stagger data kept across undo, paint dirty-flag race fixed;
  node: premultiplied sources cached per render, fast fx path for opaque layers (glow r30 at 3200x2160 2.6 -> 1.2 s),
  in-place composite and soft light (soft light strip 134 -> 85 ms), still rendered in parallel strips (4.5 -> 3.6 s),
  cached full-size paint / shape pixels, grade via cv2.transform (up to 3x faster);
  export: rendering and encoding overlap (bounded queue, encoder errors raised instead of hanging), scene views and
  base / label proxies reused between runs (base-only re-run 2.0 -> 1.0 s).
- Director window: menus, popups and hover helpers were see-through (colour variables only on the window root, the
  popups live on document.body) - white text on the image; now they have their panel colours in light and dark.
  The shortcuts popup scrolls instead of running off the screen.
- Director window design pass (review with screenshots at 1280 / 1600 / 1920, light and dark): the layer's own
  controls (shape, brush, grade, light) come right after name / blend / opacity / clip / mask; the layer list scrolls
  on its own (drag the handle below it for more / fewer rows) and keeps the selected layer in view; the side panel
  is wider on big screens and can be dragged wider / narrower; the timeline can be dragged taller (double click a
  handle resets it; sizes are kept per browser); undo / redo are icons and the draft stamp hides below 1440 px, so
  the top bar fits one line at 1280; effects show only the ones in use, "+ effect" adds blur / sharpen / glow /
  grain as groups with clear labels (strength, radius, threshold â€¦) and Ã— removes one; behaviour fields accept 0,5
  and 0.5; only "behind" layers get a tag; the projection mask is one line until opened; no hover helper over an
  open menu; lighter slider tracks with an orange fill, lavender checkboxes; the layer drop line is right in a
  scrolled list.
- New node **kubakub director sequence**: the video side of the director. kubakub director
  gets a 12th output **director** (appended, older links keep their slots); the sequence node renders every frame
  (frames / fps / audio), the delivery export, frames off = export only. Runs only when it is in the graph, and
  changing its settings re-runs only it (the director comes from the cache). The director's render_sequence /
  export / sequence_scale / skip_h3_frames inputs stay for older workflows (advanced section) and the window's export
  button. Identical frames, sound and export files (tests/test_director_sequence.py). Example workflows
  example_workflows/director_video_ltx.json and example_workflows/director_h3_clips.json now use it.
- Fix: kubakub director with an empty document (a fresh node) failed in render() since 53e310e (json.loads("")).
- Compatibility: requirements.txt (OpenCV, which ComfyUI does not ship), pyproject.toml (registry metadata,
  requires-comfyui >= 0.37.0, license still open), README "Requirements" (tested-with line, a table of every package /
  program, what needs it, what happens without it; replaces the stale ReliefForge install note), and a startup
  self-check kub_env.py: silent when everything is there, else one [Kub] line per missing piece (ComfyUI too old,
  required / optional packages with the pip name, Blender, ffmpeg). Looks things up only, never imports or starts them.
- Director **flow** (new last input, and a hold / auto pill in the window next to apply): "hold until apply" (default)
  holds every node after the director while no composition is applied (ComfyUI ExecutionBlocker, silent): the
  director still shows its preview and a "waiting for apply" report, nothing heavy runs on an empty composition;
  "always" = the old behaviour. The example video / H3 workflows no longer need node 5 bypassed.

## 2026-09-27 (review round: flow bugs, speed, ease of use)
- Nothing heavy runs for nothing:
  - The LTX region video sampler and the H3 keyframe clips take their models as lazy inputs: models load only when
    there is a clip to render. They never load while the director holds, or when nothing is animated / no clip is
    set; then the frames pass through ("no LTX / H3 model loaded").
  - The LTX sampler no longer fails with "no region to animate".
  - Seeds of both default to fixed.
  - The director sequence skips frames for H3 only when a keyframe clips node takes them, and that option now
    defaults to off.
  - Director previews are kept per workflow (two tabs with director node 3 no longer mix scenes).
  - regions to svg / pdf / dxf runs on its own (output node); a subfolder in its filename_prefix works.
  - The batch loader's "next image per queue" loop moves on again; an edited mesh re-runs mesh to relief field;
    an edited HDRI re-runs the director and the relight.
- Caches (details and settings in README "Speed and caches"):
  - region sampler: per region and per prompt encoding;
  - director sequence: its frames and identical exports;
  - LTX / H3: per clip and the enhanced prompt, each model loaded once for all clips;
  - 3D: scene render ID passes, relight per frame and walkthrough views in a persistent cache in the user folder
    with a size cap; one Blender worker stays loaded;
  - the sequence node has a light_scale option.
- Speed, same output:
  - scene ID build 25.8 -> 8.2 s, architecture analysis 9.5 -> 2.1 s, ID-map regions 26.9 -> 12.1 s
    (bounding-box crops, bincount instead of unique, threads);
  - region sampler CPU per region 37 -> 2 ms;
  - LTX frame writing in threads;
  - director: imports decoded once, previews written only when changed, video decoded ahead.
- Fixed on the way:
  - the walkthrough waited for a file Blender never writes;
  - the Blender worker's idle timer could kill a long relight;
  - LTX with enhance_prompt on crashed after the first clip.
- Ease of use:
  - Node menu in numbered groups: 1 regions, 2 diffusion, 3 director, 4 video, 5 3d scene, 6 fabrication,
    7 projects, tools. Clearer display names (node ids unchanged) and search aliases. The old frame guide is marked
    deprecated; the window-only diffuse node is hidden.
  - New node kubakub sample facade (a synthetic facade, its colour matrix, silhouette and mask folder) and four
    starter workflows that need no files: 01 regions in 30 seconds, 02 one prompt per region (Klein 4B),
    03 director playground, 04 animate the windows (LTX).
  - Workflows moved to example_workflows/ (the Templates menu lists and opens them) with neutral names and empty
    path fields that the notes explain.
  - README: a new front page with quick start, node groups and caches.
- Privacy: tests/check_private.py flags machine paths, user folders and e-mail addresses (plus a git-ignored list of
  private words); git pre-commit / pre-push hooks run it.
