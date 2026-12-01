"""kubakub splat flight: a smooth camera flight through a gaussian splat, also through a door and into a room.

The node shows the splat live (web/kubakub_splat.js, WebGL2): look around, save views, play the flight. The render
(kubakub/splat.py, torch) flies the same path at full size.
"""

from __future__ import annotations

import hashlib
import logging
import math
import time

import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils
from comfy_api.latest import io

from ...kubakub import splat as sp
from ..shader.nodes_shader import _ram_check
from ..utils.nodes_compare import free_vram, temp_file

log = logging.getLogger("KUBA.regions")

CATEGORY = "kubakub/3d/scene"
SplatType = io.Custom("SPLAT")                     # ComfyUI's own splat (Get Splat, TripoSplat ...)
PREVIEW_SPLATS = 400_000                           # the live view draws at most this many (the ones that show most)
NEAR = 0.003                                       # splats nearer than this part of the scene's size are gone


def splats_of(splat):
    """ComfyUI's SPLAT -> (the renderer's dict on the CPU, notes). Of a batch the first one."""
    notes = []
    if int(splat.positions.shape[0]) > 1:
        notes.append(f"the batch has {int(splat.positions.shape[0])} splats: the first one is used (Merge Splat joins them)")
    n = int(splat.counts[0]) if splat.counts is not None else int(splat.positions.shape[1])
    cut = (lambda a: a[0, :n].detach().float().cpu())
    g = {"xyz": cut(splat.positions), "scale": cut(splat.scales), "rot": cut(splat.rotations),
         "opacity": cut(splat.opacities).reshape(-1), "sh": cut(splat.sh)}
    ok = torch.stack([torch.isfinite(v).reshape(n, -1).all(1) for v in g.values()]).all(0) if n else torch.zeros(0, dtype=torch.bool)
    if int(ok.sum()) < n:
        notes.append(f"{n - int(ok.sum())} broken splats (not a number) left out")
        g = {k: v[ok] for k, v in g.items()}
    return g, notes


def preview_bytes(g, limit=PREVIEW_SPLATS):
    """The splats for the live view: per splat 12 float32 in the world (Y up) = x y z opacity, covariance xx xy xz yy,
    yz zz and the base colour as 2 values (r + 256 g, b)."""
    s = g["scale"].sort(-1).values
    idx = torch.arange(len(s))
    if len(s) > limit:
        idx = torch.topk(g["opacity"] * s[:, 1] * s[:, 2], limit).indices.sort().values
    turn = torch.tensor([1.0, -1.0, -1.0])
    M = turn[None, :, None] * sp.rotations(g["rot"][idx]) * g["scale"][idx][:, None, :]
    S = M @ M.transpose(1, 2)
    rgb = ((g["sh"][idx, 0] * sp.C0 + 0.5).clamp(0, 1) * 255).round()
    out = torch.cat([g["xyz"][idx] * turn, g["opacity"][idx][:, None],
                     torch.stack([S[:, 0, 0], S[:, 0, 1], S[:, 0, 2], S[:, 1, 1], S[:, 1, 2], S[:, 2, 2]], 1),
                     torch.stack([rgb[:, 0] + 256 * rgb[:, 1], rgb[:, 2]], 1)], 1)
    return np.ascontiguousarray(out.numpy().astype("<f4")).tobytes(), len(idx)


def preview_file(g):
    data, n = preview_bytes(g)

    def write(path):
        with open(path, "wb") as f:
            f.write(data)
    return {**temp_file("kubakub_splat", hashlib.sha1(data).hexdigest()[:20] + ".bin", write), "n": n}


def own_views(first, size):
    """The flight when no view is saved: slowly towards the splat, as long as the way is."""
    p = first["p"]
    return [first, {**first, "p": [p[0], p[1], p[2] - 0.5 * size]}]


class KUBA_SplatFlight(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_SplatFlight",
            display_name="kubakub splat flight",
            category=CATEGORY,
            search_aliases=["gaussian splat", "splat", "3dgs", "camera flight", "fly through", "walkthrough", "camera path",
                            "render splat", "ply", "interior"],
            description=("Films a smooth camera flight through a gaussian splat, also from inside: up to a building, "
                         "through the door, into the room. On the node: drag to look around, Shift-drag to move, the "
                         "wheel (or W A S D, Q E) to fly; 'add view' saves where you are, and the flight goes through "
                         "all views in order, with its own speed and pause for each; or 'record' a flight live. 'go inside' starts in a room, 'level' sets a tilted scan straight. Load a .ply, .splat, .spz or .ksplat with Load 3D & Animation and "
                         "Get Splat. Also gives a depth video with one range for the whole flight, and the cameras. "
                         "Nothing connected: a sample room. No view saved: a slow move towards the splat."),
            is_output_node=True,                       # runs on its own, to see the splat on the node
            inputs=[
                SplatType.Input("splat", optional=True,
                                tooltip="A gaussian splat: from Get Splat, TripoSplat ... Tilted or upside down: set it level on "
                                        "the node (Transform Splat would change its colours a little)."),
                io.String.Input("views", default="", tooltip="Set on the node; never typed."),
                io.Float.Input("seconds", default=5.0, min=0.1, max=120.0, step=0.5, tooltip="How long the flight takes, pauses included. Recording sets it to the length you flew; "
                                       "change it to make that faster or slower."),
                io.Int.Input("width", default=1280, min=64, max=4096, step=8),
                io.Int.Input("height", default=720, min=64, max=4096, step=8),
                io.Float.Input("fov", default=60.0, min=10.0, max=120.0, step=1.0,
                               tooltip="How wide the camera sees, in degrees over the shorter side. Wide (70 to 90) helps "
                                       "inside a room."),
                io.Combo.Input("ease", options=list(sp.EASES), default="smooth",
                               tooltip="smooth = starts and stops softly. linear = it is moving from the first to the last "
                                       "frame."),
                io.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=1.0, advanced=True),
                io.Float.Input("splat_size", default=1.0, min=0.1, max=3.0, step=0.05, advanced=True,
                               tooltip="Makes every splat larger (closes small holes) or smaller. 1 = as it is."),
                io.Color.Input("background", default="#000000", advanced=True,
                               tooltip="What shows where the splat has nothing."),
            ],
            outputs=[
                io.Image.Output("images"),
                io.Image.Output("depth", tooltip="Near = white, far or nothing = black; one range for the whole flight."),
                io.Mask.Output("alpha", tooltip="White where the splat is, black where nothing is: holes to fill."),
                io.Float.Output("fps", tooltip="For Create Video."),
                io.Load3DCamera.Output("cameras", tooltip="One camera per frame, for ComfyUI's camera nodes."),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, splat=None, views="", seconds=5.0, width=1280, height=720, fov=60.0, ease="smooth", fps=24.0,
                splat_size=1.0, background="#000000") -> io.NodeOutput:
        t0 = time.perf_counter()
        own = None
        if splat is None:
            g, own = sp.sample()
            notes = ["nothing connected: the sample room"]
        else:
            g, notes = splats_of(splat)
        level = sp.level_of(views)
        first, size = sp.first_view(g["xyz"])            # as it came in; the live view turns these as below
        meta = {"total": len(g["xyz"]), "size": size, "near": NEAR * size, "first": first,
                "views": own or own_views(first, size), "sample": own is not None}
        own = [sp.relevel(v, (0, 0), level) for v in own] if own else own_views(sp.first_view(g["xyz"], level)[0], size)
        if any(level):
            notes.append(f"level: turned by {level[0]:g} and {level[1]:g} degrees")
        saved, rec = sp.views_of(views), sp.recording_of(views)
        n = max(1, int(round(float(seconds) * float(fps))))
        if rec:
            cams = sp.replay(rec, n, ease)
            notes.append(f"your recorded flight ({rec['seconds']:g} s when you flew it)")
        else:
            cams = sp.path(saved or own, n, ease, size, float(seconds))
            wait = sum(v.get("hold", 0) for v in saved)
            if not saved:
                notes.append("no view saved: the node's own flight (save your views or record on the node)")
            elif len(saved) == 1:
                notes.append("one view: the camera stands still (add a second one to fly)")
            elif wait > sp.MAX_HOLD * float(seconds):
                notes.append(f"the holds ({wait:g} s) are too long for {float(seconds):g} s: they were made shorter (raise 'seconds')")
        W, H = int(width), int(height)
        _ram_check("kubakub splat flight", n, W, H, 32)      # images + depth + alpha + the distances, float32
        near = NEAR * size
        dev = mm.get_torch_device()
        need = sum(v.numel() * 4 for v in g.values()) + len(g["xyz"]) * 400 + sp.FRAGMENTS * 160 + W * H * 40
        mm.free_memory(need, dev)
        bg = tuple(int(background.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
        out = torch.empty((n, H, W, 3))
        alpha = torch.empty((n, H, W))
        dist = torch.empty((n, H, W))
        pbar = comfy.utils.ProgressBar(n)
        gd = None
        try:
            gd = {k: v.to(dev) for k, v in g.items()}
            for f, cam in enumerate(cams):
                im, cov, dep = sp.render(gd, cam, W, H, float(fov), near, bg, float(splat_size),
                                         mm.throw_exception_if_processing_interrupted, level)
                out[f].copy_(im)
                alpha[f].copy_(cov)
                dist[f].copy_(dep)
                pbar.update(1)
        finally:
            del gd
            free_vram()
        for f in range(0, n):                                # holes say where a fill is needed
            if float((alpha[f] > 0.5).float().mean()) < 0.02:
                notes.append(f"frame {f + 1} sees almost nothing (under 2 %): move the view before or after it")
                break
        file = preview_file(g)
        if file["n"] < len(g["xyz"]):
            notes.append(f"the live view shows {file['n']:,} of them, the render all")
        meta["splats"] = file
        depth = sp.depth_pictures(dist)[..., None].repeat(1, 1, 1, 3)
        took = time.perf_counter() - t0
        report = "\n".join([f"{len(g['xyz']):,} splats, {'a recording' if rec else f'{len(saved or own)} view(s)'}, {n} frames {W}x{H} at {fps:g} fps in "
                            f"{took:.1f} s ({took / n:.2f} s a frame)", *notes])
        log.info("[KUBA splat flight] %s", report.replace("\n", " | "))
        return io.NodeOutput(out, depth, alpha, float(fps), [sp.camera_info(c, fov, level) for c in cams], report,
                             ui={"kubakub_splat": [meta]})


NODE_CLASS_MAPPINGS = {"KUBA_SplatFlight": KUBA_SplatFlight}
NODE_DISPLAY_NAME_MAPPINGS = {"KUBA_SplatFlight": "kubakub splat flight"}
