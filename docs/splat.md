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
are saved with the workflow. With no view, the node flies slowly towards the splat; with one, the camera stands still.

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

## Outputs

| Output | What it is |
|---|---|
| `images` | the film, for *Create Video* |
| `depth` | near = white, far or nothing = black; one range for the whole flight, so it does not pump, and short close-ups do not make the rest black |
| `alpha` | white where the splat is, black where it has holes |
| `fps` | for *Create Video* |
| `cameras` | one camera per frame, for ComfyUI's camera nodes |
| `report` | how many splats and frames, how long it took, and what to look at |

## How it draws

Every pixel is blended front to back in the order of the splats' depth, a splat is only cut by the edge of the
picture, and drawing stops early only when every pixel is covered. Splats almost touching the camera fade out.
The method follows *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (Kerbl et al. 2023).
