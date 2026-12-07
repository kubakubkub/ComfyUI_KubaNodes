"""kubakub image to splat: a picture or a 360 panorama and its depth (ComfyUI's MoGe nodes) become a gaussian splat."""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from comfy_api.latest import Types, io

from ...kubakub import splat as sp
from ...kubakub import splat_lift as sl
from ...kubakub import splat_tune as st
from ...kubakub.io_types import SplatType

log = logging.getLogger("KUBA.regions")

TUNE_MAX = 1024                                     # tuned: the longer side, in pixels (time and memory grow with it)
Geometry = io.Custom("MOGE_GEOMETRY")              # ComfyUI's own (Run MoGe Inference, Run MoGe Panorama Inference)


def picture_of(geometry, detail):
    """MoGe's geometry -> (picture, distances, where they count, rays, pixel sizes, is a panorama, notes, the
    intrinsics fx fy cx cy in pixels or None). Of a batch the first one. MoGe's panoramas have no intrinsics; their depth is already the distance."""
    notes = []
    if "depth" not in geometry or "image" not in geometry:
        raise ValueError("image to splat: this MoGe geometry has no picture or no depth.")
    if int(geometry["depth"].shape[0]) > 1:
        notes.append(f"the batch has {int(geometry['depth'].shape[0])} pictures: the first one is used")
    rgb = geometry["image"][0, ..., :3].detach().float().cpu().numpy()
    depth = geometry["depth"][0].detach().float().cpu().numpy()
    ok = geometry["mask"][0].detach().cpu().numpy() > 0 if geometry.get("mask") is not None else np.ones(depth.shape, bool)
    pano = geometry.get("intrinsics") is None
    h, w = depth.shape
    k = min(1.0, detail / max(h, w))
    if pano and abs(w / h - 2) > 0.02:
        notes.append(f"a 360 panorama is twice as wide as high, this one is {w}x{h}: it will look stretched")
    size = (max(16, round(w * k)), max(16, round(h * k)))
    if rgb.shape[:2] != size[::-1]:
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    if (w, h) != size:                                  # no mix of near and far at the edges
        depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
        ok = cv2.resize(ok.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    if pano:
        rays, px = sl.pano_rays(*size)
        return rgb, depth, ok, rays, px, True, notes, None
    K = geometry["intrinsics"][0].detach().float().cpu().numpy()
    rays, px, length = sl.photo_rays(*size, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    Kpx = (float(K[0, 0]) * size[0], float(K[1, 1]) * size[1], float(K[0, 2]) * size[0], float(K[1, 2]) * size[1])
    return rgb, depth * length, ok, rays, px, False, notes, Kpx


class KUBA_ImageToSplat(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_ImageToSplat",
            display_name="kubakub image to splat",
            category="kubakub/3d/scene",
            is_deprecated=True,                              # kubakub splatter does this and grows too; kept for saved workflows
            search_aliases=["gaussian splat", "picture to splat", "photo to splat", "panorama to splat", "360", "moge",
                            "depth to splat", "3dgs"],
            description=("Makes a gaussian splat from one picture or one 360 panorama, for kubakub splat flight. Load MoGe "
                         "Model -> Run MoGe Panorama Inference (a photo: Run MoGe Inference) -> this node -> splat flight. "
                         "The flight then starts where the picture was taken. Nothing is made up: it shows what the "
                         "picture shows, so stay near that place; behind things there is only a soft guess. A panorama "
                         "lets you look all around, a photo only ahead. Nothing connected: a sample with two rooms."),
            inputs=[
                Geometry.Input("moge_geometry", optional=True,
                               tooltip="From Run MoGe Panorama Inference (360) or Run MoGe Inference (a photo). The picture "
                                       "comes with it."),
                io.Int.Input("detail", default=2048, min=256, max=4096, step=64,
                             tooltip="The longer side in splats; a picture that is smaller keeps its own size. A panorama: "
                                     "2048 = about 1.6 million splats, 4096 = about 6.5 million (slow); the ones behind "
                                     "edges come on top."),
                io.Float.Input("behind_edges", default=10.0, min=0.0, max=45.0, step=1.0,
                               tooltip="How far surfaces go on behind the things in front of them, in degrees. Closes the "
                                       "black gaps when the camera moves. 0 = off."),
                io.Combo.Input("quality", options=["fast", "tuned"], default="fast",
                               tooltip="fast: one splat per pixel, in seconds; up close it looks like a point cloud. "
                                       "tuned (a photo): splats of every size, trained against the photo for one to two "
                                       "minutes on the graphics card; looks like a real splat. The picture is made at most "
                                       f"{TUNE_MAX} px for it. A panorama always uses fast."),
            ],
            outputs=[
                SplatType.Output("splat", tooltip="For kubakub splat flight, or ComfyUI's splat nodes."),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, moge_geometry=None, detail=2048, behind_edges=10.0, quality="fast") -> io.NodeOutput:
        t0 = time.perf_counter()
        tuned = quality == "tuned"
        if moge_geometry is None:
            rgb, depth = sl.sample(min(int(detail), 1024))
            rays, px = sl.pano_rays(*rgb.shape[1::-1])
            ok, pano, notes, K = np.ones(depth.shape, bool), True, ["nothing connected: the sample with two rooms"], None
        else:
            photo = moge_geometry.get("intrinsics") is not None
            size = min(int(detail), TUNE_MAX) if tuned and photo else int(detail)
            rgb, depth, ok, rays, px, pano, notes, K = picture_of(moge_geometry, size)
            if size < int(detail) and max(moge_geometry["depth"].shape[1:]) > size:
                notes.append(f"tuned: the picture was made {rgb.shape[1]}x{rgb.shape[0]} for the training "
                             f"(at most {TUNE_MAX} px)")
        dist, none, far = sl.clean(depth, ok)
        if none > 0.001:
            notes.append(f"{none * 100:.1f} % has no depth (sky, windows): put far behind everything")
        # for splat flight: it starts where the picture was taken, and the sky (put far away) does not count for the size of
        # the place. Any node that changes the splat makes a new one without these.
        real = dist < 0.5 * far
        middle = float(np.median(dist[real] if real.any() else dist))
        if tuned and K is None:
            notes.append("tuned works for a photo only: this panorama (or the sample) was made with fast")
        if tuned and K is not None:
            g, first = cls._tuned(rgb, dist, ok, rays, px, K, middle, float(behind_edges), notes)
        else:
            g, first = sl.lift(rgb, dist, rays, px, pano, float(behind_edges))
        n = len(g["xyz"])
        splat = Types.SPLAT(g["xyz"][None], g["scale"][None], g["rot"][None], g["opacity"][None, :, None], g["sh"][None])
        splat.kubakub_views = sp.ahead({"p": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0}, 0.15 * middle)
        splat.kubakub_solid = g["xyz"].norm(dim=-1) < 0.5 * far
        splat.kubakub_scale = 6.0 * middle               # the size of the place: speeds and the near limit follow it
        if K is not None:                                # for kubakub splat grow: the photo, its depth and camera
            h, w = dist.shape
            splat.kubakub_photo = {"rgb": rgb, "z": (dist * rays[..., 2]).astype(np.float32), "ok": ok & (dist < 0.5 * far),
                                   "K": (K[0] / w, K[1] / h, K[2] / w, K[3] / h), "middle": middle, "n_front": first,
                                   "tuned": bool(tuned), "far": far}
        report = "\n".join([f"{'a panorama' if pano else 'a photo'} {rgb.shape[1]}x{rgb.shape[0]}: {n:,} splats "
                            f"({n - first:,} of them behind edges) in {time.perf_counter() - t0:.1f} s", *notes])
        log.info("[KUBA image to splat] %s", report.replace("\n", " | "))
        return io.NodeOutput(splat, report)

    @staticmethod
    def _tuned(rgb, dist, ok, rays, px, K, middle, behind_edges, notes):
        """quality tuned: the blocks as flat splats, then trained against the photo on the graphics card."""
        import comfy.model_management as mm
        import comfy.utils
        import torch
        g, front = st.start(rgb, dist, rays, px, behind_edges)
        dev = mm.get_torch_device()
        if dev.type == "cuda":
            mm.free_memory(8 * 1024 ** 3, dev)              # the training needs up to about 8 GB
        else:
            notes.append("tuned: no graphics card, the training on the processor is very slow")
        bar = comfy.utils.ProgressBar(st.STEPS)
        depth = dist * rays[..., 2]                         # along the view, as MoGe gives it
        try:
            out, more = st.tune(g, front, rgb, depth, ok, K, middle, st.STEPS, dev,
                                stop=mm.throw_exception_if_processing_interrupted,
                                progress=lambda done, total: bar.update_absolute(done, total))
        finally:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        notes.extend(more)
        return out, len(out["xyz"]) - (len(g["xyz"]) - front)


NODE_CLASS_MAPPINGS = {"KUBA_ImageToSplat": KUBA_ImageToSplat}
NODE_DISPLAY_NAME_MAPPINGS = {"KUBA_ImageToSplat": "kubakub image to splat"}
