"""kubakub splatter: one picture (or a splat) -> a gaussian splat, grown further with Klein + MoGe when they are
connected. The making is kubakub image to splat's, the growing kubakub splat grow's (both kept for saved workflows)."""

from __future__ import annotations

import numpy as np
import torch

from comfy_api.latest import io
from comfy_extras import nodes_moge as nmg

from ...kubakub import splat as sp
from ...kubakub.io_types import SplatType
from .nodes_splat_grow import KUBA_SplatGrow
from .nodes_splat_lift import TUNE_MAX, Geometry, KUBA_ImageToSplat

GROW = ("model", "clip", "vae", "moge_model")


class KUBA_Splatter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_Splatter",
            display_name="kubakub splatter",
            category="kubakub/3d/scene",
            search_aliases=["gaussian splat", "image to splat", "photo to splat", "panorama to splat", "splat grow",
                            "grow splat", "walk into picture", "world from one picture", "360", "moge", "3dgs"],
            description=("Makes a gaussian splat from one photo or one 360 panorama, for kubakub splat flight; the "
                         "flight starts where the picture was taken. Load MoGe Model -> Run MoGe Inference (a "
                         "panorama: Run MoGe Panorama Inference) -> this node -> splat flight.\n"
                         "To fly further than the photo carries, connect Flux 2 Klein (model, clip, vae) and the MoGe "
                         "model too: along the flight you choose it paints what the photo never saw and adds it to the "
                         "splat, step by step (about a minute a step on a 12 GB card). Nothing connected: a "
                         "sample with two rooms."),
            inputs=[
                Geometry.Input("moge_geometry", optional=True,
                               tooltip="From Run MoGe Inference (a photo) or Run MoGe Panorama Inference (360). The "
                                       "picture comes with it."),
                SplatType.Input("splat", optional=True,
                                tooltip="Instead of a picture: a splat from an earlier splatter, to grow it further "
                                        "(another motion, further away)."),
                io.Int.Input("detail", default=2048, min=256, max=4096, step=64,
                             tooltip="The longer side in splats; a smaller picture keeps its own size. A panorama: 2048 "
                                     "= about 1.6 million splats, 4096 = about 6.5 million (slow)."),
                io.Float.Input("behind_edges", default=10.0, min=0.0, max=45.0, step=1.0,
                               tooltip="How far surfaces go on behind the things in front of them, in degrees. Closes the "
                                       "black gaps when the camera moves. 0 = off."),
                io.Combo.Input("quality", options=["tuned", "fast"], default="tuned",
                               tooltip="tuned (a photo): splats of every size, trained against the photo for one to two "
                                       f"minutes (the picture at most {TUNE_MAX} px); looks like a real splat and grows "
                                       "best. fast: one splat per pixel, in seconds; up close it looks like a point "
                                       "cloud. A panorama always uses fast."),
                io.Model.Input("model", optional=True, tooltip="To grow: Flux 2 Klein (4B or 9B, the distilled one: 4 steps)."),
                io.Clip.Input("clip", optional=True, tooltip="To grow: Klein's text encoder (Qwen 3, type flux2)."),
                io.Vae.Input("vae", optional=True, tooltip="To grow: the Flux 2 VAE."),
                nmg.MoGeModelType.Input("moge_model", optional=True,
                                        tooltip="To grow: Load MoGe Model (the same one as for the picture)."),
                io.String.Input("prompt", multiline=True, default="",
                                tooltip="When growing: what is around, what the camera will find - the surroundings, "
                                        "not the thing in the middle (it would be painted a second time). Empty: 'the "
                                        "rest of the same place'."),
                io.Combo.Input("motion", options=list(sp.MOTIONS), default="orbit left",
                               tooltip="When growing: the flight to grow for, as in splat flight (fly it there with "
                                       "motion 'ahead': it follows the grown path)."),
                io.Float.Input("how_far", default=2.0, min=0.25, max=5.0, step=0.25,
                               tooltip="When growing: in times splat flight's own move (1 = what one photo carries; 2 = "
                                       "an orbit of 40 degrees, a turn of 60). More = more steps, more painted."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True,
                             tooltip="When growing: Klein's painting and the training - the same splat and seed grow "
                                     "the same."),
                io.Int.Input("max_steps", default=6, min=1, max=16, advanced=True,
                             tooltip="When growing: at most this many grow steps (each about a minute)."),
                io.Int.Input("paint_steps", default=4, min=1, max=50, advanced=True,
                             tooltip="When growing: Klein's sampling steps - 4 for the distilled Klein, about 30 for a "
                                     "base model."),
            ],
            outputs=[
                SplatType.Output("splat", tooltip="For kubakub splat flight, or ComfyUI's splat nodes."),
                io.Image.Output("painted", tooltip="Every view Klein painted, to check what was added (not grown: the "
                                                    "picture)."),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, moge_geometry=None, splat=None, detail=2048, behind_edges=10.0, quality="tuned", model=None,
                clip=None, vae=None, moge_model=None, prompt="", motion="orbit left", how_far=2.0, seed=0, max_steps=6,
                paint_steps=4) -> io.NodeOutput:
        if moge_geometry is not None and splat is not None:
            raise ValueError("splatter: connect a picture (moge_geometry) or a splat, not both.")
        given = {k: v is not None for k, v in zip(GROW, (model, clip, vae, moge_model))}
        if any(given.values()) and not all(given.values()):
            raise ValueError("splatter: to grow, connect all of model, clip, vae and moge_model (missing: "
                             + ", ".join(k for k, v in given.items() if not v) + ").")
        report = []
        if splat is None:
            splat, made = KUBA_ImageToSplat.execute(moge_geometry, detail, behind_edges, quality).args
            report.append(made)
        elif moge_geometry is None and any(v != d for v, d in ((detail, 2048), (behind_edges, 10.0), (quality, "tuned"))):
            report.append("a splat came in: detail, behind_edges and quality are for a picture and were not used")
        if not all(given.values()):
            info = getattr(splat, "kubakub_photo", None)
            pic = info["rgb"] if info is not None else np.zeros((64, 64, 3), np.float32)
            report.append("not grown: connect Klein (model, clip, vae) and moge_model to fly further than the picture carries")
            return io.NodeOutput(splat, torch.from_numpy(np.ascontiguousarray(pic, np.float32))[None], "\n".join(report))
        if getattr(splat, "kubakub_photo", None) is None:
            raise ValueError("splatter: only a splat made from a photo can grow (a panorama, the sample or a loaded "
                             "splat has no photo to grow from). Connect Run MoGe Inference with a photo.")
        out, painted, grown = KUBA_SplatGrow.execute(splat, model, clip, vae, moge_model, prompt, motion, how_far, seed,
                                                     max_steps, paint_steps).args
        report.append(grown)
        return io.NodeOutput(out, painted, "\n".join(report))


NODE_CLASS_MAPPINGS = {"KUBA_Splatter": KUBA_Splatter}
NODE_DISPLAY_NAME_MAPPINGS = {"KUBA_Splatter": "kubakub splatter"}
