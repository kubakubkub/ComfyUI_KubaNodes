"""kubakub compare: two pictures or two videos side by side on the node (web/kubakub_compare.js).

Each side is written as JPEG frames into ComfyUI's temp folder; the web file shows them frame by frame, so the two
sides always show the same frame (play, scrub, step), in swipe, side by side, difference, blink or onion skin.
"""

from __future__ import annotations

import logging

from comfy_api.latest import io

from .._shared import frames_of, free_vram, save_json, save_wav, temp_file, write_side  # noqa: F401  (all but two: for older imports)

log = logging.getLogger("KUBA.regions")

CATEGORY = "kubakub/utils"
MODES = ["swipe", "side by side", "difference", "blink", "onion"]
PREVIEWS = ["1280", "1920", "full"]


class KUBA_Compare(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_Compare",
            display_name="kubakub compare",
            category=CATEGORY,
            search_aliases=["compare", "before after", "a b", "ab", "swipe", "difference", "wipe", "video compare"],
            description=("Two pictures or two videos on the node, always on the same frame: swipe (drag the line), "
                         "side by side, difference (what changed lights up), blink and onion skin. Play, scrub and step "
                         "frame by frame; the big window (the corner button) adds zoom: wheel = zoom, drag = pan, "
                         "double click = fit. Sides of another shape are each fitted, never stretched. Any mix works: a still "
                         "against a video, a batch of frames against a video file."),
            is_output_node=True,
            inputs=[
                io.MultiType.Input("a", types=[io.Image, io.Video], optional=True,
                                   tooltip="A (left / under): a picture, a batch of frames or a video."),
                io.MultiType.Input("b", types=[io.Image, io.Video], optional=True,
                                   tooltip="B (right / over): a picture, a batch of frames or a video."),
                io.Combo.Input("mode", options=MODES, default="swipe", tooltip="How the two are shown (the pills on the node)."),
                io.Combo.Input("preview", options=PREVIEWS, default="1280",
                               tooltip="The long side the frames are shown at (full = every pixel; more to load)."),
                io.Float.Input("fps", default=25.0, min=1.0, max=120.0, step=1.0, advanced=True,
                               tooltip="Speed of a batch of frames (a video plays at its own speed)."),
            ],
            outputs=[],
        )

    @classmethod
    def execute(cls, a=None, b=None, mode="swipe", preview="1280", fps=25.0) -> io.NodeOutput:
        if a is None and b is None:
            raise ValueError("kubakub compare: connect a picture or video to 'a' and / or 'b'.")
        side = None if preview == "full" else int(preview)
        shown, rates = {"mode": mode}, []
        for tag, x in (("a", a), ("b", b)):
            frames, rate, kind = frames_of(x)
            if frames is None:
                continue
            s = write_side(frames, tag, side)
            s["kind"], s["fps"] = kind, rate or float(fps)
            shown[tag] = s
            if rate:
                rates.append(rate)
        shown["fps"] = rates[0] if rates else float(fps)
        log.info("[KUBA compare] %s", ", ".join(f"{t}: {shown[t]['n']} frame(s) {shown[t]['w']}x{shown[t]['h']}"
                                                for t in ("a", "b") if t in shown))
        return io.NodeOutput(ui={"kubakub_compare": [shown]})


NODE_CLASS_MAPPINGS = {"KUBA_Compare": KUBA_Compare}
NODE_DISPLAY_NAME_MAPPINGS = {"KUBA_Compare": "kubakub compare"}
