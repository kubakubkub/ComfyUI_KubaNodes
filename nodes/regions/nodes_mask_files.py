"""
nodes_mask_files.py

kubakub regions to mask files: the regions as named PNG masks and ID maps for After Effects, Houdini and
TouchDesigner. Logic in kubakub/mask_files.py. V3 node schema, registered via ../../__init__.py.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from comfy_api.latest import io, ui

from ...kubakub import mask_files as mf
from ...kubakub import plan as rp
from ...kubakub.io_types import RegionsType

log = logging.getLogger("KUBA.regions")

NAME = "kubakub regions to mask files"


class KUBA_RegionsToMaskFiles(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_RegionsToMaskFiles",
            display_name=NAME,
            category="kubakub/2d/regions",
            search_aliases=["export masks", "id map", "after effects", "houdini", "touchdesigner", "matte"],
            is_output_node=True,        # the written files are the product: runs with its outputs unconnected
            description=(
                "Save your regions for After Effects, Houdini or TouchDesigner: one black and white PNG per region "
                "(or per group), named like the region, plus an ID map where every region has its own flat colour, "
                "with the list of colours. Every run writes a new numbered folder, nothing is overwritten. "
                "kubakub regions from matrix / masks and regions from id renders read the files back."),
            inputs=[
                RegionsType.Input("regions", tooltip="The regions to save (from any kubakub regions node)."),
                io.String.Input("select", display_name=rp.WHICH, default="", optional=True, placeholder=rp.WHICH_HINT,
                                tooltip="The regions that are saved. Empty = all. " + rp.WHICH_TIP),
                io.Combo.Input("one_png_per", options=list(mf.ONE_PER), default="region",
                               tooltip="region: every region is its own PNG, in a subfolder per group. "
                                       "group: one PNG per group, e.g. all windows together. "
                                       "The ID maps always hold both."),
                io.String.Input("folder", default="", optional=True, placeholder="empty = output/kuba_masks",
                                tooltip="Where the numbered folders go: a folder name inside ComfyUI's output folder. "
                                        "Empty = output/kuba_masks."),
            ],
            outputs=[
                io.Image.Output("id_map", tooltip="The ID map: every saved region in its own colour, black elsewhere."),
                io.String.Output("mask_folder", tooltip="The folder with the mask PNGs: connect it to mask_folder of "
                                                        "kubakub regions from matrix / masks."),
                io.String.Output("folder", tooltip="The whole numbered folder: connect it to folder of kubakub "
                                                   "regions from id renders."),
                io.String.Output("report", tooltip="What was written and where."),
            ],
        )

    @classmethod
    def execute(cls, regions, one_png_per="region", select="", folder="") -> io.NodeOutput:
        import folder_paths
        from ...kubakub import save_paths
        ids = rp.pick_or_say(regions.table, select, NAME)
        if not ids:
            raise ValueError(f"{NAME}: there are no regions to save")
        parent = save_paths.save_folder((folder or "").strip().strip('"') or "kuba_masks",
                                        folder_paths.get_output_directory(), "folder")
        r = mf.write(regions.labels[0].cpu().numpy(), regions.table, ids, parent, one_png_per)
        h, w = r["idmap"].shape[:2]
        report = (f"{r['files']} mask PNGs ({r['regions']} regions in {r['groups']} groups), 2 ID maps and "
                  f"regions.json, {w} x {h}\n{r['folder']}")
        if r["empty"]:
            report += f"\nleft out, they have no pixels: {', '.join(r['empty'])}"
        log.info("[KUBA regions] to mask files: %s", report)
        img = torch.from_numpy(r["idmap"].astype(np.float32) / 255.0)[None]
        return io.NodeOutput(img, r["masks"], r["folder"], report, ui=ui.PreviewImage(img, cls=cls))


NODE_CLASS_MAPPINGS = {"KUBA_RegionsToMaskFiles": KUBA_RegionsToMaskFiles}
NODE_DISPLAY_NAME_MAPPINGS = {"KUBA_RegionsToMaskFiles": NAME}
