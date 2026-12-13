# Splat flight

**kubakub splat flight** films a smooth camera flight through a gaussian splat, also from inside: up to a building,
through the door, into the room. It gives the pictures, a depth video and the cameras.

Start with [`splat_flight.json`](../example_workflows/splat_flight.json). With nothing connected you get a sample room
and a ready flight through its door.

## Your own splat

*Load 3D & Animation* (its `model_3d` output) -> *Get Splat* -> `splat`. It reads `.ply`, `.splat`, `.spz` and
`.ksplat`. A splat only shows what it was made from: to fly into a room, the splat needs the inside too.

ComfyUI uploads files of up to 100 MB. Put a larger file into ComfyUI's `input/3d` folder yourself, press **R** and
choose it in `model_file`.

## A splat from one picture

**kubakub splatter** makes a splat from one 360 panorama or one photo, with the depth of ComfyUI's MoGe nodes. Connect
Flux 2 Klein too and it grows the splat further than the picture carries ([below](#fly-further-grow-the-splat)).
Start with [`image_to_splat.json`](../example_workflows/image_to_splat.json): choose any photo in *Load Image* and
press Run. With nothing connected, **kubakub splatter** shows a sample with two rooms.

- **Photo:** *Load Image* and *Load MoGe Model* -> *Run MoGe Inference* -> **kubakub splatter** ->
  **kubakub splat flight**. It only shows what is ahead.
- **360 panorama** (twice as wide as high): the same with *Run MoGe Panorama Inference*. You can look all around.
  A normal photo in the panorama node gives a broken splat.

The example has two switches (ComfyUI's *If/Else Switch*):

- **upscale the picture first** (on): SeedVR2 7B makes the picture twice as big before MoGe. Splatter makes one
  splat per pixel, so a bigger picture gives more splats and stays sharp when the camera comes close. In a test, a
  1024 px photo gave 1.5 million splats, upscaled 6 million (about 1 minute more). For a picture over about 2000 px,
  set its **scale_multiplier** to 1 or switch it off.
- **upscale the film** (off): RelayVSR X2 makes the finished film twice as big and sharper, about 1.5 minutes for
  5 seconds at 1280x720. It adds fine detail of its own. Upscaling the video with SeedVR2 instead is far too slow on a
  12 GB card.

Both use ComfyUI's own nodes and templates; the models are `seedvr2_7b_int8_convrot` + `seedvr2_ema_vae_fp16` and
`relayvsr_x2_lightx2v_int8_convrot` + `relayvsr_flash_vae_x2_fp32`.

Connected directly, the flight's own views start where the picture was taken.

| Setting | What it does |
|---|---|
| `detail` | the longer side in splats, never more than the picture has; a panorama at 2048 makes about 1.6 million splats |
| `behind_edges` | how far surfaces go on behind the things in front of them, in degrees; closes the gaps when the camera moves; 0 = off |
| `quality` | `tuned` (a photo): splats of every size, trained against the photo, about one minute; see below. `fast`: one splat per pixel, in seconds |

### quality tuned

`fast` makes one small splat per pixel: sharp from where the picture was taken, but up close it looks like a point
cloud. `tuned` makes a splat as a trained one looks: large soft splats on calm surfaces (sky, plaster, floors), small
ones on detail and edges, with opacity and size of their own. It splits the picture wherever colour or depth change,
lays one flat splat on the surface MoGe measured there, and then trains them against the photo on the graphics card
(120 steps), as 3D gaussian splatting does. MoGe's depth keeps the splats on the surface, and two slightly turned
cameras keep them from turning into flat cut-outs that only work from the photo.

- About one minute on a 12 GB card, using up to about 8 GB; it shows a progress bar and can be cancelled.
- Half the splats of `fast`, closer to the photo, no blocks or grain in calm areas; it holds when the camera moves a
  little or flies forward.
- The picture is made at most 1024 px on the longer side for it (time and memory grow with the size), so with
  `tuned` the upscale before MoGe matters less.
- A photo only: a 360 panorama is made with `fast`, and the report says so.
- What the photo does not show stays missing, as with `fast`. Fine branches against the sky tear apart from the side
  with both: MoGe cannot give every twig its own depth.

**Stay near the place of the picture.** The splat only has what the picture shows; behind things there is a soft guess.
In a test with a real panorama of a house, half a metre towards a doorway looked good, one metre was blurred beside
the door frame, and in the doorway large parts were missing. The distances of a panorama have no real unit. Where MoGe
finds no depth (sky, windows) the picture is put far behind everything; it does not count for the size of the place,
so outdoors the speeds of the flight fit the street around the camera.

On the processor, start ComfyUI with `--fp32-text-enc`: in half precision MoGe can give no usable depth there, and
*Run MoGe Panorama Inference* can then run for hours.

## Fly further: grow the splat

With Flux 2 Klein connected (`model`, `clip`, `vae`) and the MoGe model (`moge_model`), **kubakub splatter** lets the
camera go much further than one photo carries: around the corner, a long way down the street, an orbit around the
square. Start with [`splat_grow.json`](../example_workflows/splat_grow.json).

*Run MoGe Inference* (a photo) -> **kubakub splatter** (quality `tuned`, Klein connected) -> **kubakub splat flight**
(motion `ahead`: it flies the grown path). A panorama does not grow.

Along the flight you choose, it looks at the splat frame by frame. At the first frame with enough holes it stops and:

1. renders the splat from there, a film frame wide and a little wider than the flight sees;
2. Klein paints the holes (4 steps), its colours are matched to the splat's;
3. MoGe gives the painted view a depth, tied smoothly to the depth the splat already has there (no step at the edge);
   painted ground is laid onto the photo's own ground, so it does not rise or sink away from it;
4. new splats fill only the holes; long smears behind edges are squashed and the guessed layer behind edges goes
   where the painted view shows what is really there;
5. the photo and every painted view are trained together. What the photo shows clearly stays the photo's.
   If the photo's own view suddenly gets much worse (new splats landed in front of it), those splats are dropped
   and the report says so.

Where the camera comes much closer than the photo was (walking into a street), the splats there are drawn blurry:
that part is painted again lightly, for detail, and the splats there are split into smaller ones.

| Setting | What it does |
|---|---|
| `prompt` | what the camera will find around: the surroundings, not the thing in the middle (it would be painted a second time). Empty: "the rest of the same place" |
| `motion` | the flight to grow for, as in splat flight: ahead, wiggle, turn, orbit, rise |
| `how_far` | in times splat flight's own move: 2 = an orbit of 40 degrees, a turn of 60, twice as far ahead |
| `seed` | Klein's seed and the training's: the same seed grows the same splat |
| `max_steps` (more) | at most this many grow steps; the report says when the rest of the flight still has holes |
| `paint_steps` (more) | Klein's sampling steps: 4 for the distilled Klein, about 30 for a base model |

Outputs: the grown `splat` (its own flight is the grown path), `painted` (every painted view, to check) and a
`report` (what each step did, and how well the photo's own view held). A second splatter can go on from the first:
connect its `splat` output to the next one's `splat` input, with Klein connected and another motion.

- About one minute a step on a 12 GB card (Klein's painting, MoGe and the training); an orbit of 40 degrees takes
  about 4 steps, about 4 minutes, plus the tuned splat at the start.
- Klein and the training take turns on the card: Klein is unloaded before each training.
- Open places (squares, streets, facades) grow best. Close columns and thin things in front (an arcade from inside)
  get torn once the camera goes far around them: keep `how_far` low there.

## From the flight to the final video

| Connect | To | What for |
|---|---|---|
| `images` and `fps` | **kubakub motion guide** (`guide`, `fps`) | a video model (LTX, H3) repaints the flight and follows the camera; the prompt says what the place looks like |
| `images`, `fps`, `alpha` | **kubakub export video / frames** | a delivery file; ProRes 4444 and PNG keep the holes transparent |

Example: [`splat_to_video.json`](../example_workflows/splat_to_video.json) (it needs the LTX 2.5 models).

- **negative** of motion guide avoids "camera movement, zoom, pan" by default. Take these words out for a flight, as the
  example does, and describe the camera move in the prompt.
- **Only fill the holes:** `alpha` -> *Invert Mask* -> `repaint_mask`. `alpha` is white where the splat is,
  `repaint_mask` is white where the model's picture is shown.
- motion guide uses at most 121 frames (`max_frames`): about 4.8 seconds at 25 fps.

## A scan of a room

From outside, a scan of a room is only a cloud. **go inside** puts the camera in an open place with something around
it on nearly every side. When there is none it says so and the camera stays. It can also pick the inside of a building
that was only scanned from outside, if that is closed all around.

Scans are often tilted. **level the floor** looks for the floor (tilted up to 50 degrees) and sets it level, or says
that it found none. The two **tilt** numbers do it by hand: for a scan on its side or upside down, type 90 or 180
first, then press **level the floor**. **reset** goes back. Saved views and the recording keep their place in the splat
and look the same way; only a sideways lean of the camera changes. The tilt turns the cameras and not the splat, so
colours that change with the direction stay right (*Transform Splat* does not turn those colours with the splat). The
`cameras` output is for the splat as it came in.

## The flight

Run the node once, then fly on the node:

| What | How |
|---|---|
| Look around | drag |
| Move sideways, up, down | Shift-drag (or drag with the middle mouse button) |
| Fly | mouse wheel, or click the picture and use W A S D, Q (down), E (up) |
| Save where you are | **add view** (after the chosen view, else at the end) |
| Go to a view, choose it | its number (again: not chosen) |
| Change or remove the chosen view | **set to here**, **remove** |
| Stay at the chosen view | **pause** (0 to 10 seconds) |
| Come to the chosen view slower or faster | **speed to here** (0.25 to 4 times, compared to the other stretches) |
| Fly slower or faster yourself | **fly speed** |
| Start in a room | **go inside** |
| See everything | **whole splat** |
| Watch the flight | **play**, or drag the slider |
| Make the film | **render**: this node and what saves it |

The camera goes through all views in order. Between two views it never goes further to a side, up or down than
those two views, so it does not swing into a door frame. Put one view in front of a door and one behind it. The views
are saved with the workflow. With no view, the node flies its own flight, chosen in `motion` (slowly towards the
splat, a wiggle, a turn, an orbit or a rise); with one, the camera stands still.

`seconds` is the whole flight, pauses included: a slower stretch or a pause takes its time from the rest. The camera
slows down by itself before a pause. Pauses take at most 90 % of the flight; the node says when they are too long.

## Record a flight

Press **● record** and fly. The clock starts with your first move. **■ stop** ends it (or 120 seconds); the wait
after your last move is cut to half a second. The length becomes `seconds`: change that number to make the same
flight faster or slower. **steady** takes the shake of the hand out (0 = exactly as you flew it).

The recording and the views are both kept. **my views** and **my recording** choose which one is played and
rendered, **forget the recording** removes it. Adding or changing a view goes back to the views. A new recording
replaces the old one. A low **fly speed** helps with slow, calm recordings.

## What the node shows

The picture on the node has the shape and the field of view of the render. Very large splats are shown with their
400,000 most visible parts and their base colours; the render uses all parts and, where the file has them, the colours
that change with the direction.

## Settings

| Setting | What it does |
|---|---|
| `seconds` | how long the flight takes, pauses included; recording sets it |
| `width`, `height` | the size of the film |
| `fov` | how wide the camera sees, in degrees over the shorter side; 70 to 90 helps inside a room |
| `ease` | `smooth` starts and stops softly, with `linear` the camera moves from the first to the last frame |
| `fps` | frames per second |
| `splat_size` (more settings) | larger closes small holes, smaller is crisper; 1 = as it is |
| `background` (more settings) | what shows where the splat has nothing |
| `motion` | the node's own flight when no view is saved: `ahead` slowly forwards, `wiggle` a small step to each side and back, `turn left` / `turn right` stands and turns, `orbit left` / `orbit right` goes around what is ahead, `rise` goes up and looks down at it. Saved views or a recording are flown instead (the report says so) |
| `land_on_photo` | a splat from **kubakub splatter** made from a photo: the film starts (`start`), ends (`end`) or starts and ends (`start and end`) exactly on that photo, see below |
| `photo` | with `land_on_photo`: the photo at full size, to land on it sharp; not connected, the smaller picture the splat was made from |
| `dream` | flocks of splats drift on slow swirls, 0 = off, see [below](#the-splat-dreams) |
| `audio`, `sound` | a song the splat hears, see below |
| `regions` | with a sound: regions on the photo, each group with its own voice, see below |

### Land on the photo: the wall opens

For projection mapping: made from a photo of the facade, the film can start and end exactly on that photo. Projected
onto the building, the first frame lies on the real facade; then the wall opens into depth, the camera flies in (or
around, with a grown splat) and comes back to land on it again.

- The camera takes the photo's lens and the film its proportions (`height` follows `width`); `fov` is not used.
- Over half a second at each landing the photo itself fades in (or out), so the landing frame is the photo,
  pixel for pixel. Connect the facade picture at full size (for example 3840x2160) to `photo` for a sharp landing.
- It works with the node's own flight and with saved views (the photo's place is added in front when the first view
  is somewhere else); not with a recording. The live view on the node shows the flight without the landing.
- `end` flies the views backwards, so it arrives on the photo; `start and end` flies out and the same way back.

## Outputs

| Output | What it is |
|---|---|
| `images` | the film, for *Create Video* |
| `depth` | near = white, far or nothing = black; one range for the whole flight, so it does not pump, and short close-ups do not make the rest black |
| `alpha` | white where the splat is, black where it has holes |
| `fps` | for *Create Video* |
| `cameras` | one camera per frame, for ComfyUI's camera nodes; `fov` over the shorter side (as Render Splat reads it) and `aspect` |
| `report` | how many splats and frames, how long it took, and what to look at |
| `audio` | the sound cut to the film, for *Create Video* (silence without one) |

## The splat hears the song

Connect a song to `audio` (or **kubakub sound** to `sound`, as for the pointclouder and the shader): with every frame
the splats pop out towards you, grow and light up with it, and the highs make a few of them sparkle.

- **Without regions** the depth hears the song, as in the pointclouder: far = the bass ... near = the highs.
- **With regions** (`regions`: any kubakub regions node, for example regions from matrix or masks from After Effects,
  or a mask): they lie on the photo of a splat from **kubakub splatter**, and every group of regions hears its own
  voice. The group with the most regions (the windows) takes the beat, the next ones the highs, the mids and the bass;
  the splats outside every region stay calm. The report says which group hears what.
- Grown parts of a splat lie outside the photo, so they stay calm with regions.
- The live view on the node does not play it yet; the render does.

## The splat dreams

**dream** (0 to 1) lets the place come loose: whole flocks of splats drift on slow swirls and settle again, walls bend, and
single splats fly off them like dust. 0 is off, 0.3 moves a few flocks, 1 lets the whole place float.

- The live view plays it: press **play** or drag the slider.
- With `land_on_photo` the dream is gone while the film lands, so the first or last frame still is the photo: the wall
  comes loose, dreams, and is a wall again.
- It works together with a sound: the splats drift and hear the song.
- It also opens the place: at high values holes show behind walls and beside the photo's edge. Use `background`, or a
  lower value.

## How it draws

Every pixel is blended front to back in the order of the splats' depth, a splat is only cut by the edge of the
picture, and drawing stops early only when every pixel is covered. Splats almost touching the camera fade out.
The method follows *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (Kerbl et al. 2023).
