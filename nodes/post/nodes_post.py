"""kubakub post nodes: align to source (align.py), colour match, apply lut, deflicker, retime, burn in (post.py)."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import folder_paths
from comfy_api.latest import io

from ...kubakub import align as al
from ...kubakub import post as pp
from ...kubakub import save_paths

log = logging.getLogger("KUBA.regions")

CATEGORY = "kubakub/2d/post"


def _frames(images):
    return [images[i, ..., :3].cpu().float().numpy() for i in range(int(images.shape[0]))]


def _each(fn, n) -> list:
    """[fn(i) for every frame] (threads: numpy / opencv release the GIL)."""
    with ThreadPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 4) - 2, n))) as pool:
        return list(pool.map(fn, range(n)))


def _map(fn, n):
    """fn(i) for every frame into one numpy batch."""
    return torch.from_numpy(np.stack(_each(fn, n)).astype(np.float32, copy=False))


def _masked(fn, fr, mask):
    """fn(i) only inside the optional MASK: blended with the frame by it (one mask serves every frame)."""
    if mask is None:
        return fn
    m = mask.reshape((-1,) + tuple(mask.shape[-2:])).cpu().float().numpy()
    return lambda i: pp.mask_blend(fr[i], fn(i), m[min(i, len(m) - 1)])


def lut_dirs():
    return [os.path.join(folder_paths.get_input_directory(), "luts"), os.path.join(folder_paths.models_dir, "luts"),
            os.path.join(folder_paths.get_output_directory(), "kubakub_luts")]


def list_luts():
    names = []
    for d in lut_dirs():
        if os.path.isdir(d):
            names += [f for f in sorted(os.listdir(d)) if f.lower().endswith(".cube") and f not in names]
    return names or ["(none: put .cube files in input/luts)"]


NO_LUT = "none"


def lut_file(lut, lut_path=""):
    """The .cube a node means: the typed path wins over the list; '' = none chosen."""
    path = save_paths.local((lut_path or "").strip().strip('"'))
    if path or not lut or lut == NO_LUT or lut.startswith("("):
        return path
    return next((os.path.join(d, lut) for d in lut_dirs() if os.path.isfile(os.path.join(d, lut))), lut)


def _lut_stamp(lut, lut_path=""):
    """Path and time of the .cube a node means: one that was saved again under the same name is read again."""
    path = lut_file(lut, lut_path)
    try:
        return f"{path}|{os.path.getmtime(path)}" if path else ""
    except OSError:
        return path


def read_lut(path, node):
    if not os.path.isfile(path):
        raise ValueError(f"{node}: no .cube file '{path}'")
    with open(path, encoding="utf-8", errors="replace") as f:
        return pp.parse_cube(f.read())


class KUBA_ColourMatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_ColourMatch",
            display_name="kubakub colour match",
            category="kubakub/2d/post",
            search_aliases=['color match', 'grade', 'look', 'reference', 'lut', 'cube', 'apply lut'],
            description=("Gives your frames a look, from one of two places. A reference picture (a still you like, "
                         "a frame of another scene): the frames get its colours, with one transform for all frames, "
                         "so nothing flickers. Or a .cube file (1D or 3D) from input/luts, models/luts or "
                         "output/kubakub_luts. Both at once: the reference first, the .cube on top. save_lut writes "
                         "the result as a .cube for After Effects, Resolume, MadMapper, Resolve."),
            inputs=[
                io.Image.Input("images", tooltip="The frames to grade."),
                io.Image.Input("reference", optional=True,
                               tooltip="The look to match (any size, any content). Nothing connected: pick a .cube in 'lut'."),
                io.Combo.Input("method", options=["mkl", "mean_std"], default="mkl",
                               tooltip="reference: mkl = colours and their mix (richer); mean_std = per channel "
                                       "brightness and contrast."),
                io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="How much of the look: 1 = all of it, 0 = the frames as they are."),
                io.String.Input("save_lut", default="", placeholder="my_look",
                                tooltip="Name for a .cube file in output/kubakub_luts/ (empty = no file)."),
                io.Mask.Input("mask", optional=True,
                              tooltip="Grades only inside this mask (white = full, grey = partly); outside the frames "
                                      "stay as they are. One mask serves every frame; another size is resized."),
                io.Combo.Input("lut", options=[NO_LUT, *[n for n in list_luts() if not n.startswith("(")]], default=NO_LUT,
                               optional=True,
                               tooltip="A .cube look from input/luts, models/luts or output/kubakub_luts (none = only "
                                       "the reference). New files show after a refresh of the page."),
                io.String.Input("lut_path", default="", optional=True, placeholder="looks/film.cube",
                                tooltip="Any .cube file by its path; wins over the list."),
            ],
            outputs=[io.Image.Output("images"), io.String.Output("lut_file", tooltip="The written .cube (or empty).")],
        )

    @classmethod
    def fingerprint_inputs(cls, lut=NO_LUT, lut_path="", **kw):
        return _lut_stamp(lut, lut_path)

    @classmethod
    def execute(cls, images, reference=None, method="mkl", strength=1.0, save_lut="", mask=None, lut=NO_LUT,
                lut_path="") -> io.NodeOutput:
        fr = _frames(images)
        path_in = lut_file(lut, lut_path)
        if reference is None and not path_in:
            raise ValueError("kubakub colour match: connect a 'reference' picture or pick a .cube in 'lut' (files in "
                             "input/luts, models/luts or output/kubakub_luts, or a path in 'lut_path').")
        steps = []
        if reference is not None:
            pick = sorted({0, len(fr) // 2, len(fr) - 1})
            src = np.concatenate([fr[i].reshape(-1, 3) for i in pick])[None]
            fit = pp.colour_fit(src, reference[0, ..., :3].cpu().float().numpy(), method)
            steps.append(lambda g: pp.colour_apply(g, fit, strength))
        if path_in:
            table = read_lut(path_in, "kubakub colour match")
            steps.append(lambda g: pp.apply_lut(g, table, strength))

        def look(g):
            for step in steps:
                g = step(g)
            return g
        out = _map(_masked(lambda i: look(fr[i]), fr, mask), len(fr))
        path = ""
        name = re.sub(r"[^\w\-]+", "_", (save_lut or "").strip())
        if name:
            path = pp.write_cube(os.path.join(folder_paths.get_output_directory(), "kubakub_luts", name + ".cube"),
                                 look, title=name)
        return io.NodeOutput(out, path)


class KUBA_ApplyLUT(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_ApplyLUT",
            display_name="kubakub apply lut (old)",
            category="kubakub/2d/post",
            is_deprecated=True,                              # now 'lut' of kubakub colour match; kept for saved workflows
            search_aliases=['lut', 'cube', 'grade', 'look'],
            description="A .cube look (1D or 3D) on the frames. Files from input/luts, models/luts or output/kubakub_luts, or a path.",
            inputs=[
                io.Image.Input("images"),
                io.Combo.Input("lut", options=list_luts(), tooltip="A .cube from input/luts, models/luts, output/kubakub_luts."),
                io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="How much of the look: 1 = all of it, 0 = the frames as they are."),
                io.String.Input("lut_path", default="", optional=True, placeholder="looks/film.cube",
                                tooltip="Any .cube file; wins over the list."),
                io.Mask.Input("mask", optional=True,
                              tooltip="The look only inside this mask (white = full, grey = partly); outside the frames "
                                      "stay as they are. One mask serves every frame; another size is resized."),
            ],
            outputs=[io.Image.Output("images")],
        )

    @classmethod
    def fingerprint_inputs(cls, lut="", lut_path="", **kw):
        return _lut_stamp(lut, lut_path)

    @classmethod
    def execute(cls, images, lut, strength, lut_path="", mask=None) -> io.NodeOutput:
        table = read_lut(lut_file(lut, lut_path) or lut, "kubakub apply lut")
        fr = _frames(images)
        return io.NodeOutput(_map(_masked(lambda i: pp.apply_lut(fr[i], table, strength), fr, mask), len(fr)))


class KUBA_Deflicker(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_Deflicker",
            display_name="kubakub deflicker",
            category="kubakub/2d/post",
            search_aliases=['flicker', 'temporal', 'stabilize brightness', 'smooth'],
            description=("Calms brightness and colour jumps between frames (diffusion video, timelapse): each part "
                         "of the frame is moved to its average over the neighbouring frames. Movement stays sharp."),
            inputs=[
                io.Image.Input("images", tooltip="The frames (at least 3)."),
                io.Int.Input("window", default=9, min=3, max=121, tooltip="Frames to average over; more = calmer, slower changes survive."),
                io.Int.Input("grid", default=8, min=1, max=64, tooltip="1 = the whole frame at once; 8 = local flicker in 8 x 8 zones."),
                io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="How much of the jumps is taken out: 1 = all, 0 = the frames as they are."),
                io.Mask.Input("mask", optional=True,
                              tooltip="Calms the flicker only inside this mask (white = full, grey = partly); outside the frames "
                                      "stay as they are. One mask serves every frame; another size is resized."),
            ],
            outputs=[io.Image.Output("images")],
        )

    @classmethod
    def execute(cls, images, window, grid, strength, mask=None) -> io.NodeOutput:
        fr = _frames(images)
        if len(fr) < 3:
            log.info("[KUBA post] deflicker: %d frame(s) given, it needs at least 3; returned unchanged", len(fr))
            return io.NodeOutput(images)
        gains = pp.deflicker_gains(fr, int(window), int(grid), float(strength))
        return io.NodeOutput(_map(_masked(lambda i: pp.apply_gain(fr[i], gains[i]), fr, mask), len(fr)))


class KUBA_Retime(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_Retime",
            display_name="kubakub retime",
            category="kubakub/2d/post",
            search_aliases=['slow motion', 'speed', 'interpolate', 'frame rate', 'optical flow'],
            description=("Changes the speed of frames with in-between frames from optical flow (or a blend): 0.5 = "
                         "half speed, twice the frames; 2 = double speed. Or give the exact number of frames."),
            inputs=[
                io.Image.Input("images", tooltip="The frames to retime (at least 2)."),
                io.Float.Input("speed", default=0.5, min=0.05, max=16.0, step=0.05, tooltip="Below 1 = slow motion."),
                io.Int.Input("frames", default=0, min=0, max=100000, tooltip="Exact output length instead of speed (0 = use speed)."),
                io.Combo.Input("mode", options=["flow", "blend", "nearest"], default="flow",
                               tooltip="flow = moving in-betweens (optical flow); blend = cross-fade; nearest = repeat / drop frames."),
                io.Float.Input("fps", default=0.0, min=0.0, max=1000.0, step=0.001, optional=True,
                               tooltip="Frames per second of the frames you give (0 = unknown). Only for the fps "
                                       "and seconds outputs."),
            ],
            outputs=[io.Image.Output("images"), io.Int.Output("frame_count"),
                     io.Float.Output("fps", tooltip="The fps to play the result at (0 = no fps given). By speed: the "
                                                    "same fps, the slow or fast motion is in the frames. By an exact "
                                                    "frames count: fps x frames out / frames in, so the clip lasts "
                                                    "as long as before."),
                     io.Float.Output("seconds", tooltip="Length of the result in seconds at that fps (0 = no fps given).")],
        )

    @classmethod
    def execute(cls, images, speed, frames, mode, fps=0.0) -> io.NodeOutput:
        t0 = time.perf_counter()
        fr = _frames(images)
        ts = pp.retime_times(len(fr), float(speed), int(frames))
        # the flows of two frames serve all their in-betweens: made by the first that asks, gone after the last
        left = Counter(int(np.floor(t)) for t in ts if 1e-6 < t % 1 < 1 - 1e-6)
        got, locks = {}, {i: threading.Lock() for i in left}

        def flows(i):
            with locks[i]:
                both = got.pop(i, None) or pp.pair_flows(fr[i], fr[i + 1])
                left[i] -= 1
                if left[i] > 0:
                    got[i] = both
            return both

        def one(k):
            t = float(ts[k])
            i = int(np.floor(t))
            if mode == "nearest" or i >= len(fr) - 1:
                return fr[min(int(round(t)), len(fr) - 1)]
            return pp.between(fr[i], fr[i + 1], t - i, mode, flows=lambda: flows(i))
        out = _map(one, len(ts))
        log.info("[KUBA post] retime %d -> %d frames (%s), %.1f s", len(fr), len(ts), mode, time.perf_counter() - t0)
        play, seconds = pp.retime_fps(len(fr), len(ts), float(fps or 0.0), int(frames) > 0)
        return io.NodeOutput(out, len(ts), play, seconds)


class KUBA_BurnIn(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_BurnIn",
            display_name="kubakub burn in",
            category="kubakub/2d/post",
            search_aliases=['timecode', 'frame number', 'slate', 'review', 'watermark'],
            description="Frame number, timecode and a name on every frame, for review copies. {name} {frame} {timecode} {total}.",
            inputs=[
                io.Image.Input("images", tooltip="The frames to write on."),
                io.String.Input("text", default="{name}   {frame}   {timecode}", multiline=True,
                                tooltip="{name}, {frame} (from start_frame), {timecode} (hh:mm:ss:ff), {total} = frame count."),
                io.String.Input("name", default="", tooltip="Link it from project settings."),
                io.Float.Input("fps", default=25.0, min=1.0, max=120.0, step=0.001,
                               tooltip="Frames per second, for {timecode} (rounded to whole frames per second)."),
                io.Int.Input("start_frame", default=0, min=0, max=10_000_000,
                             tooltip="The frame number of the first frame; {frame} and {timecode} count from it."),
                io.Combo.Input("position", options=["bottom left", "bottom right", "bottom centre", "top left", "top right", "top centre"],
                               default="bottom left", tooltip="Where on the frame the text box sits."),
                io.Float.Input("size", default=0.03, min=0.005, max=0.2, step=0.005, tooltip="Text height as a share of the frame height."),
                io.Float.Input("opacity", default=0.8, min=0.1, max=1.0, step=0.05,
                               tooltip="How solid the text and its dark box are: 1 = solid, 0.1 = faint."),
            ],
            outputs=[io.Image.Output("images")],
        )

    @classmethod
    def execute(cls, images, text, name, fps, start_frame, position, size, opacity) -> io.NodeOutput:
        fr = _frames(images)
        n = len(fr)

        def one(i):
            f = int(start_frame) + i
            t = (text or "").replace("{name}", name or "").replace("{frame}", f"{f:05d}") \
                .replace("{timecode}", pp.timecode(f, float(fps))).replace("{total}", str(n))
            return pp.burn_text(fr[i], t, position, float(size), float(opacity))
        return io.NodeOutput(_map(one, n))


class KUBA_AlignToSource(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_AlignToSource",
            display_name="kubakub align to source",
            category="kubakub/2d/post",
            search_aliases=['pixel drift', 'registration', 'shift', 'align', 'qwen edit', 'kontext', 'klein'],
            description=("Puts an edited picture back onto the picture it was made from. An image model that repaints "
                         "a whole facade returns it a few pixels moved or scaled; on a building that shows. Finds the "
                         "small shift and scale on the edges both pictures share and undoes it. When the two have too "
                         "little in common, or the fit is not certain, the picture is returned as it is and the "
                         "report says why. Not needed after the region sampler (it pastes inside masks)."),
            inputs=[
                io.Image.Input("images", tooltip="The edited pictures (one, or the frames of a clip)."),
                io.Image.Input("source", tooltip="What they were made from: the clay, the matrix, the render. One "
                                                 "picture for all, or one per image. Another size is fine: the result "
                                                 "has the size of the source."),
                io.Combo.Input("fit", options=["move and scale", "move only"], default="move and scale",
                               tooltip="move and scale: shift, scale and a little shear (what image models do). "
                                       "move only: a shift, when the size is known to be right."),
                io.Combo.Input("frames", options=["each on its own", "one fit for all", "steady over time", "measure only"],
                               default="each on its own", optional=True, advanced=True,
                               tooltip="For a batch. one fit for all: the first picture is fitted and every frame gets "
                                       "the same correction (a clip that drifted as a whole stays steady). steady over "
                                       "time: for a clip that drifts while it plays; every frame is fitted, a frame "
                                       "whose fit is refused takes the correction of its neighbours, and the track is "
                                       "smoothed so nothing trembles. measure only: nothing is moved, the report and "
                                       "'drift' say how far the clip sits off."),
                io.Mask.Input("still", optional=True,
                              tooltip="For a clip with parts that move on purpose: white where the clip is meant to "
                                      "stay on the source (the walls, not the animated windows). The fit looks only "
                                      "there. One mask for all frames."),
                io.Int.Input("smooth", default=9, min=1, max=99, step=2, optional=True, advanced=True,
                             tooltip="steady over time: how many frames the correction is smoothed over."),
            ],
            outputs=[io.Image.Output("images", tooltip="The pictures on the source, at its size."),
                     io.String.Output("report", tooltip="Per picture: how far it sat off, or why it was left as it is."),
                     io.Float.Output("drift", tooltip="The largest distance a picture sat off the source, in pixels at "
                                                      "its corners, before the correction.")],
        )

    @classmethod
    def execute(cls, images, source, fit, frames="each on its own", still=None, smooth=9) -> io.NodeOutput:
        t0 = time.perf_counter()
        model = "affine" if fit == "move and scale" else "shift"
        srcs, imgs = _frames(source), _frames(images)
        H, W = srcs[0].shape[:2]
        results = [None] * len(imgs)
        keep = still.reshape((-1,) + tuple(still.shape[-2:]))[0].cpu().float().numpy() if still is not None else None

        def src_of(i):
            return srcs[i] if i < len(srcs) else srcs[-1]

        def done(out, lines, drift):                     # the report: a summary, then the first frames one by one
            lines += [f"{i + 1}: {al.describe(r)}" for i, r in enumerate(results[:24])]
            if len(results) > 24:
                lines.append(f"... and {len(results) - 24} more")
            log.info("[KUBA post] align to source: %s", lines[0])
            return io.NodeOutput(out, "\n".join(lines), float(drift))

        if frames in ("steady over time", "measure only"):
            results = _each(lambda i: al.estimate(src_of(i), imgs[i], model, still=keep), len(imgs))
            off = al.drift(results, W, H)
            worst = max(off) if off else 0.0
            refused = sum(1 for r in results if not r["ok"])
            lines = [f"{len(imgs)} frames: they sit up to {worst:.1f} px off the source at the corners (frame "
                     f"{off.index(worst) + 1}), {sum(off) / max(1, len(off)):.1f} px on average"
                     + (f"; {refused} could not be fitted" if refused else "")]
            if frames == "measure only":
                same = images.dim() == 4 and tuple(images.shape[1:3]) == (H, W)      # then the clip goes out as it came in
                out = images if same else _map(lambda i: al.apply(imgs[i], np.eye(2, 3), (W, H)), len(imgs))
                lines.append("measure only: nothing was moved")
            else:
                track, filled = al.steady(results, int(smooth))
                out = _map(lambda i: al.apply(imgs[i], track[i], (W, H)).astype(np.float32), len(imgs))
                left = max(float(np.abs(track[i] - track[i - 1]).max()) for i in range(1, len(track))) if len(track) > 1 else 0.0
                lines.append(f"steady over time: one smooth correction over {int(smooth)} frames"
                             + (f", {filled} frames took theirs from their neighbours" if filled else "")
                             + (": no frame could be fitted, nothing was moved" if refused == len(imgs) else "")
                             + f" ({time.perf_counter() - t0:.1f} s; the correction changes by at most {left:.2f} px from frame to frame)")
            if keep is not None:
                lines.append(f"fitted on the 'still' mask only ({100 * float((keep > 0.5).mean()):.0f} % of the picture)")
            return done(out, lines, worst)

        def one(i):
            if frames == "one fit for all" and i > 0:
                r = results[0]
            else:
                r = al.estimate(src_of(i), imgs[i], model, still=keep)
            results[i] = r
            return al.apply(imgs[i], r["matrix"], (W, H)).astype(np.float32)

        first = one(0)                                   # the first one alone: 'one fit for all' needs its result
        rest = _map(lambda k: one(k + 1), len(imgs) - 1) if len(imgs) > 1 else None
        out = torch.from_numpy(first)[None] if rest is None else torch.cat([torch.from_numpy(first)[None], rest])
        moved = sum(1 for r in results if r["ok"] and r["why"] == "aligned")
        lines = [f"{moved} of {len(imgs)} pictures moved back onto the source, {time.perf_counter() - t0:.1f} s"]
        return done(out, lines, max(al.drift(results, W, H) or [0.0]))


NODE_CLASS_MAPPINGS = {"KUBA_AlignToSource": KUBA_AlignToSource, "KUBA_ColourMatch": KUBA_ColourMatch, "KUBA_ApplyLUT": KUBA_ApplyLUT,
                       "KUBA_Deflicker": KUBA_Deflicker, "KUBA_Retime": KUBA_Retime, "KUBA_BurnIn": KUBA_BurnIn}
NODE_DISPLAY_NAME_MAPPINGS = {"KUBA_AlignToSource": "kubakub align to source", "KUBA_ColourMatch": "kubakub colour match", "KUBA_ApplyLUT": "kubakub apply lut (old)",
                              "KUBA_Deflicker": "kubakub deflicker", "KUBA_Retime": "kubakub retime",
                              "KUBA_BurnIn": "kubakub burn in"}
