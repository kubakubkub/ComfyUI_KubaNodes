"""kubakub splat grow: a splat from one photo grows past what the photo saw, so the camera can go further.

Along the flight it is grown for, the splat is seen from one camera after the other; where it has holes, a picture model
(Flux 2 Klein) paints them, MoGe gives the painted view a depth, tied to the splat's, and new splats fill the holes. The
photo and every painted view are then trained together; what the photo shows stays the photo's (kubakub/splat_grow.py).
"""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils
import nodes as core
from comfy_api.latest import Types, io
from comfy_extras import nodes_custom_sampler as ncs
from comfy_extras import nodes_edit_model as nem
from comfy_extras import nodes_flux as nfx
from comfy_extras import nodes_moge as nmg

from ...kubakub import splat as sp
from ...kubakub import splat_grow as sg
from ...kubakub.io_types import SplatType
from ..utils.nodes_compare import free_vram
from .nodes_splat import splats_of

log = logging.getLogger("KUBA.regions")

SKIP = 0.03            # a view with less hole than this needs no painting
REFINE = 1.0           # where the camera came close, the view is painted again (1 = fully new, the render as reference keeps the layout)


def paint(model, clip, vae, pre, hole, prompt, seed, steps, strength=1.0, reference=True, cond=None):
    """The holes of a view (pre: (h, w, 3) uint8 with a soft first guess in them) painted by the picture model, from
    scratch (strength 1) or over what is there (less: only the last part of the noise, for detail).
    -> (kept outside the holes, the model's whole picture), both (h, w, 3) float 0..1."""
    h, w = hole.shape
    H, W = -(-h // 16) * 16, -(-w // 16) * 16
    img = np.pad(pre, ((0, H - h), (0, W - w), (0, 0)), mode="edge").astype(np.float32) / 255
    msk = np.pad(hole, ((0, H - h), (0, W - w)), mode="edge").astype(np.float32)
    pixels = torch.from_numpy(img)[None]
    lat = {"samples": vae.encode(pixels)}
    masked = {**lat, "noise_mask": torch.from_numpy(msk).reshape(1, 1, H, W)}
    if cond is None:                                    # the same prompt every step: encode it once (no reload)
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    # reference: the view itself is shown to the model (keeps the layout); without, the holes' smudged first guess is not copied
    pos = nem.ReferenceLatent.execute(cond, lat).args[0] if reference else cond
    neg = core.ConditioningZeroOut().zero_out(cond)[0]
    guider = ncs.CFGGuider.execute(model, pos, neg, 1.0).args[0]
    if strength >= 1:
        sigmas = nfx.Flux2Scheduler.execute(int(steps), W, H).args[0]
    else:                                               # the same number of steps, over the last part of the noise
        total = max(int(steps) + 1, round(int(steps) / max(strength, 0.05)))
        sigmas = nfx.Flux2Scheduler.execute(total, W, H).args[0][total - int(steps):]
    out = ncs.SamplerCustomAdvanced.execute(ncs.RandomNoise.execute(int(seed)).args[0], guider,
                                            ncs.KSamplerSelect.execute("euler").args[0], sigmas, masked).args[0]
    raw = vae.decode(out["samples"])[0, :h, :w, :3].float().cpu().numpy().clip(0, 1)
    keep = np.where(hole[..., None], raw, pre.astype(np.float32) / 255).astype(np.float32)
    return keep, raw


class KUBA_SplatGrow(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_SplatGrow",
            display_name="kubakub splat grow",
            category="kubakub/3d/scene",
            is_deprecated=True,                              # kubakub splatter does this; kept for saved workflows
            search_aliases=["grow splat", "extend splat", "outpaint splat", "fill splat holes", "walk into picture",
                            "longer flight", "gaussian splat", "3dgs", "world from one picture"],
            description=("Lets the camera go much further into a splat made from one photo. Along the flight you choose "
                         "it paints what the photo never saw (Flux 2 Klein), gives it depth (MoGe) and adds it to the "
                         "splat, step by step; the photo's own part stays as it was. image to splat (a photo, quality "
                         "tuned is best) -> this node -> splat flight (motion 'ahead': it flies the grown path). About "
                         "1.5-2 minutes a step on a 12 GB card."),
            inputs=[
                SplatType.Input("splat", tooltip="From kubakub image to splat, made from a photo (not a panorama)."),
                io.Model.Input("model", tooltip="Flux 2 Klein (4B or 9B, the distilled one: 4 steps)."),
                io.Clip.Input("clip", tooltip="Klein's text encoder (Qwen 3, type flux2)."),
                io.Vae.Input("vae", tooltip="The Flux 2 VAE."),
                nmg.MoGeModelType.Input("moge_model", tooltip="Load MoGe Model (the same one as for image to splat)."),
                io.String.Input("prompt", multiline=True, default="",
                                tooltip="What is around, what the camera will find: the surroundings, not the thing in "
                                        "the middle (it would be painted a second time). Empty: 'the rest of the same "
                                        "place'."),
                io.Combo.Input("motion", options=list(sp.MOTIONS), default="orbit left",
                               tooltip="The flight to grow for, as in splat flight: ahead = forwards into the picture; "
                                       "wiggle = a step to each side; turn = stands and turns; orbit = around what is "
                                       "ahead; rise = up, looking down."),
                io.Float.Input("how_far", default=2.0, min=0.25, max=5.0, step=0.25,
                               tooltip="How far, in times the splat flight's own move (1 = what one photo carries; 2 = "
                                       "twice: an orbit of 40 degrees, a turn of 60). More = more steps, more painted."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True,
                             tooltip="Klein's painting and the training: the same seed grows the same splat."),
                io.Int.Input("max_steps", default=6, min=1, max=16, advanced=True,
                             tooltip="At most this many grow steps (each about 1.5-2 minutes); a long flight with few "
                                     "steps paints larger holes at once."),
                io.Int.Input("paint_steps", default=4, min=1, max=50, advanced=True,
                             tooltip="Sampling steps of the picture model: 4 for the distilled Klein, about 30 for a base model."),
            ],
            outputs=[
                SplatType.Output("splat", tooltip="The grown splat, for splat flight; its own flight is the grown path."),
                io.Image.Output("painted", tooltip="Every painted view, to check what was added."),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, splat, model, clip, vae, moge_model, prompt="", motion="orbit left", how_far=2.0, seed=0,
                max_steps=6, paint_steps=4) -> io.NodeOutput:
        t0 = time.perf_counter()
        info = getattr(splat, "kubakub_photo", None)
        if info is None:
            raise ValueError("splat grow: this splat does not come from kubakub image to splat made from a photo "
                             "(a panorama or a loaded splat has no photo to grow from).")
        g, notes = splats_of(splat)
        photo = sg.Photo(info["rgb"], info["z"], info["ok"], info["K"], info["middle"])
        n = int(info["n_front"])
        recs = list(info.get("recs", []))
        photo.refs = [(r["R"], r["eye"]) for r in recs if r.get("full")]
        if not info.get("tuned"):
            notes.append("made with quality fast: tuned gives a cleaner start (and faster growing)")
        home = sp.views_of(getattr(splat, "kubakub_views", None)) or [{"p": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0}]
        views = sg.grow_views(home[0], motion, photo.middle, float(how_far))
        cams = sg.flight_cameras(views, photo.middle)
        text = prompt.strip() or sg.PROMPT
        dev = mm.get_torch_device()
        most = int(max_steps)
        bar = comfy.utils.ProgressBar(most * sg.STEPS)
        stop = mm.throw_exception_if_processing_interrupted
        painted = []
        cond, stopped = None, False                     # the prompt is encoded once, at the first painting
        fov_x = float(np.degrees(2 * np.arctan(photo.vw / 2 / photo.vf)))

        def depth_of(pic):
            with torch.inference_mode():
                geo = nmg.MoGeInference.execute(moge_model, torch.from_numpy(pic)[None], 9, fov_x, 1, True, True, 3).args[0]
            out = geo["depth"][0].float().cpu().numpy(), geo["mask"][0].cpu().numpy() > 0
            del geo
            mm.unload_all_models()                      # the training right after needs the whole card
            free_vram()
            return out

        pos, k = -1, 0                                  # -1: the start itself (wider than the photo) is grown too
        while k < most:
            stop()
            j, share = sg.next_camera(sg.seen_front(g, n, photo), photo, cams, pos, dev)
            if j is None:
                break
            cam = cams[j]
            pre, hole, dep, covered, blur = sg.holes(g, n, photo, cam, dev)
            if hole.mean() + 0.5 * blur.mean() < SKIP:
                pos = j
                continue
            if cond is None:                                # once: no text encoder reload every step
                cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
            if hole.mean() >= SKIP:
                fill, raw = paint(model, clip, vae, pre, hole, text, int(seed) + k, int(paint_steps), cond=cond)
            else:
                fill = raw = pre.astype(np.float32) / 255
            if blur.mean() > 0.01:                          # came close: the blurry splats there are painted sharp
                fill, raw2 = paint(model, clip, vae, (fill * 255).round().astype(np.uint8), blur, text, int(seed) + 1000 + k,
                                   int(paint_steps), REFINE, cond=cond)
                raw = np.where(blur[..., None], raw2, raw).astype(np.float32)
            else:
                blur = None
            painted.append(fill)
            log.info("[KUBA splat grow] step %d at frame %d of %d: holes %.0f %%, blurry %.0f %%, %s splats - training",
                     k + 1, j, len(cams) - 1, hole.mean() * 100, (blur.mean() * 100 if blur is not None else 0.0),
                     f"{len(g['xyz']):,}")
            mm.unload_all_models()                          # the training needs the card
            free_vram()
            done = k * sg.STEPS
            steps = sg.steps_for(hole.mean() + 0.5 * (blur.mean() if blur is not None else 0.0))
            try:
                g, n, rec, more = sg.grow_step(g, n, photo, cam, fill, raw, hole, dep, depth_of, recs, dev, steps, stop,
                                               lambda i, total: bar.update_absolute(done + i * sg.STEPS // total, most * sg.STEPS), blur,
                                               seed=int(seed) + k)
            except sg.NoRoom as e:                          # the card is full: keep what has grown so far
                painted.pop()
                stopped = True
                log.warning("[KUBA splat grow] %s", e)
                notes.append(f"stopped before step {k + 1} (at {j * 100 // (len(cams) - 1)} % of the flight): the graphics card "
                             f"is too small for more ({len(g['xyz']):,} splats) - the splat grown so far is kept; past this "
                             "point the flight shows holes. Lower how_far, or close other programs that use the card.")
                break
            finally:
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            recs.append(rec)
            if rec.get("full"):
                photo.refs.append((rec["R"], rec["eye"]))       # the next refine only where the camera comes closer still
            log.info("[KUBA splat grow] step %d done: %s", k + 1, "; ".join(more))
            k += 1
            sharp = f", refined {blur.mean() * 100:.0f} %" if blur is not None else ""
            notes.append(f"step {k}, at {j * 100 // (len(cams) - 1)} % of the flight: holes {hole.mean() * 100:.0f} %{sharp} - " + "; ".join(more))
            pos = j
        if k == most and pos < len(cams) - 1:
            j, share = sg.next_camera(sg.seen_front(g, n, photo), photo, cams, pos, dev)
            if j is not None:
                notes.append(f"max_steps reached at {pos * 100 // (len(cams) - 1)} % of the flight: the rest still has "
                             f"holes (up to {share * 100:.0f} %) - raise max_steps or lower how_far")
        bar.update_absolute(most * sg.STEPS, most * sg.STEPS)
        out = Types.SPLAT(g["xyz"][None], g["scale"][None], g["rot"][None], g["opacity"][None, :, None], g["sh"][None])
        out.kubakub_views = views                          # splat flight's own flight = the grown path
        out.kubakub_solid = g["xyz"].norm(dim=-1) < 0.5 * float(info["far"])      # not the sky (as image to splat)
        out.kubakub_scale = getattr(splat, "kubakub_scale", 6.0 * photo.middle)
        out.kubakub_photo = {**info, "n_front": n, "recs": recs}     # a second grow node goes on from here
        if not painted:
            painted = [cv2.resize(photo.rgb, (photo.vw, photo.vh), interpolation=cv2.INTER_AREA)]
            if not stopped:
                notes.append("nothing was painted: the flight stays where the splat already has everything")
        images = torch.from_numpy(np.stack(painted).astype(np.float32))
        report = "\n".join([f"{motion}, {float(how_far):g} x as far: {k} grow step(s), {len(g['xyz']):,} splats in "
                            f"{time.perf_counter() - t0:.0f} s", *notes,
                            "fly it: splat flight with motion 'ahead' flies the grown path"])
        log.info("[KUBA splat grow] %s", report.replace("\n", " | "))
        return io.NodeOutput(out, images, report)


NODE_CLASS_MAPPINGS = {"KUBA_SplatGrow": KUBA_SplatGrow}
NODE_DISPLAY_NAME_MAPPINGS = {"KUBA_SplatGrow": "kubakub splat grow"}
