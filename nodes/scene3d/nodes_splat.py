"""kubakub splat flight: a smooth camera flight through a gaussian splat, also through a door and into a room.

The node shows the splat live (web/kubakub_splat.js, WebGL2): look around, save views, play the flight. The render
(kubakub/splat.py, torch) flies the same path at full size.
"""

from __future__ import annotations

import hashlib
import logging
import time

import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils
from comfy_api.latest import io

from ...kubakub import shader_render as sr
from ...kubakub import splat as sp
from ...kubakub import splat_dream as sd
from ...kubakub import splat_sound as ss
from ...kubakub import sound as so
from ...kubakub.io_types import RegionsType, SoundType, SplatType
from ...kubakub.sketch import hex_rgb
from ..shader.nodes_shader import _ram_check
from ..utils.nodes_compare import free_vram, temp_file

log = logging.getLogger("KUBA.regions")

CATEGORY = "kubakub/3d/scene"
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


def preview_file(g, eye=None):
    data, n = sp.preview_bytes(g, eye=eye)

    def write(path):
        with open(path, "wb") as f:
            f.write(data)
    return {**temp_file("kubakub_splat", hashlib.sha1(data).hexdigest()[:20] + ".bin", write), "n": n}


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
                io.Float.Input("fps", default=25.0, min=1.0, max=120.0, step=1.0, advanced=True,
                               tooltip="Frames per second, 25 as in the other kubakub video nodes. Connect the fps output to "
                                       "kubakub motion guide or kubakub export video."),
                io.Float.Input("splat_size", default=1.0, min=0.1, max=3.0, step=0.05, advanced=True,
                               tooltip="Makes every splat larger (closes small holes) or smaller. 1 = as it is."),
                io.Color.Input("background", default="#000000", advanced=True,
                               tooltip="What shows where the splat has nothing."),
                io.Combo.Input("motion", options=list(sp.MOTIONS), default="ahead",
                               tooltip="The node's own flight, when no view is saved: ahead = slowly forwards; wiggle = a "
                                       "small step to each side; turn left / right = stands and turns; orbit left / right = "
                                       "around what is ahead; rise = up, looking down at it. Saved views or a recording "
                                       "are flown instead."),
                io.Combo.Input("land_on_photo", options=list(sp.LANDS), default="off",
                               tooltip="A splat from kubakub splatter made from a photo (a facade): the film starts and / or "
                                       "ends exactly on that photo - with its lens and its proportions, the photo itself "
                                       "fading in on the last half second. start = the wall opens; end = the flight "
                                       "arrives on it; start and end = out and back. Projected on the building, the film "
                                       "lands on the real facade."),
                io.Image.Input("photo", optional=True,
                               tooltip="With land_on_photo: the photo at full size (the facade picture, e.g. 3840x2160), "
                                       "to land on it sharp. Not connected: the smaller picture the splat was made from."),
                io.Audio.Input("audio", optional=True,
                               tooltip="A song the splat hears: its splats pop out towards you, grow and light up with "
                                       "it. Without regions the depth hears it (far = the bass ... near = the highs). It "
                                       "goes on to 'audio' (cut to the film)."),
                SoundType.Input("sound", optional=True,
                                tooltip="From kubakub sound: the sound and how it is heard (tempo, gain, release), set "
                                        "once for every node that listens. Connected, it comes before 'audio'."),
                io.MultiType.Input("regions", types=[RegionsType, io.Mask], optional=True,
                                   tooltip="With a sound and a splat from kubakub splatter: regions on its photo (kubakub "
                                           "regions from matrix / masks ..., or a mask) - each group hears its own voice: "
                                           "the group with the most regions (the windows) the beat, the next ones the "
                                           "highs, the mids, the bass. Splats outside the regions stay calm."),
                io.Float.Input("dream", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Flocks of splats come loose, drift on slow swirls and settle again, as in a dream. 0 = "
                                       "off, 0.3 = a few flocks, 1 = the whole place floats. With land_on_photo everything is "
                                       "back in its place when the film lands."),
            ],
            outputs=[
                io.Image.Output("images"),
                io.Image.Output("depth", tooltip="Near = white, far or nothing = black; one range for the whole flight."),
                io.Mask.Output("alpha", tooltip="White where the splat is, black where nothing is: holes to fill."),
                io.Float.Output("fps", tooltip="For Create Video, kubakub motion guide and kubakub export video."),
                io.Load3DCamera.Output("cameras", tooltip="One camera per frame, for ComfyUI's camera nodes."),
                io.String.Output("report"),
                io.Audio.Output("audio", tooltip="The sound cut to the film (silence without one)."),
            ],
        )

    @classmethod
    def execute(cls, splat=None, views="", seconds=5.0, width=1280, height=720, fov=60.0, ease="smooth", fps=25.0,
                splat_size=1.0, background="#000000", motion="ahead", land_on_photo="off", photo=None, audio=None, sound=None,
                regions=None, dream=0.0) -> io.NodeOutput:
        t0 = time.perf_counter()
        own = None
        if splat is None:
            g, own = sp.sample()
            notes = ["nothing connected: the sample room"]
        else:
            g, notes = splats_of(splat)
        level = sp.level_of(views)
        solid = getattr(splat, "kubakub_solid", None)   # from kubakub image to splat: not the sky
        xyz = g["xyz"][solid] if solid is not None and len(solid) == len(g["xyz"]) and bool(solid.any()) else g["xyz"]
        most = getattr(splat, "kubakub_scale", None)
        first, size = sp.first_view(xyz, most=most)      # as it came in; the live view turns these as below
        home = sp.views_of(getattr(splat, "kubakub_views", None))      # from kubakub image to splat
        if home:
            own = home                                   # `first` stays: it is what 'whole splat' shows
            notes.append("a splat from a picture: the node's own flight starts where it was taken")
        near = NEAR * size
        reach = most / 6 if home and most else 1.3 * size  # what the camera keeps in the middle (a picture: its place)
        moved = (lambda v: sp.motion_views(v, motion, reach)) if splat is not None else (lambda v: v)
        meta = {"total": len(g["xyz"]), "size": size, "near": near, "first": first, "dream": {"waves": sd.WAVES, "size": sd.SWIRL * reach, "far": sd.FAR, "stray": sd.STRAY, "settle": sd.SETTLE},
                "views": moved(own or sp.own_views(first, size)),
                "sample": own is not None or (splat is not None and motion != "ahead")}   # sample = the live view flies these views
        own = moved([sp.relevel(v, (0, 0), level) for v in own] if own else sp.own_views(sp.first_view(xyz, level, most)[0], size))
        if any(level):
            notes.append(f"level: turned by {level[0]:g} and {level[1]:g} degrees")
        saved, rec = sp.views_of(views), sp.recording_of(views)
        n = max(1, int(round(float(seconds) * float(fps))))
        land, info, W, H = land_on_photo, getattr(splat, "kubakub_photo", None), int(width), int(height)
        if land != "off" and info is None:
            notes.append("land_on_photo: not used - the splat was not made from a photo by kubakub splatter")
            land = "off"
        elif land != "off" and rec:
            notes.append("land_on_photo: not used with a recording (it lands with saved views or the node's own flight)")
            land = "off"
        if photo is not None and land == "off":
            notes.append("photo: not used (it is for land_on_photo)")
        if land != "off":
            pic = photo[0, ..., :3].float().cpu().numpy() if photo is not None else info["rgb"]
            ph, pw = pic.shape[:2]
            fov = sp.photo_fov(info["K"], *info["rgb"].shape[1::-1])
            if abs(W / H - pw / ph) > 0.005:
                H = max(64, int(round(W * ph / pw / 8)) * 8)
                notes.append(f"land_on_photo: {W}x{H}, the photo's proportions")
            if any(level):
                notes.append("land_on_photo: the splat is levelled on the node, so the photo's camera is turned too - "
                             "it will not land exactly")
            if saved:
                saved = sp.landed(saved, land)
            else:
                own = sp.landed(own, land)
                meta["views"] = sp.landed(meta["views"], land)
            notes.append(f"lands on the photo ({land}), lens {fov:.1f} degrees")
        meta["land"] = {"asked": land_on_photo, "used": land}       # the live view settles its dream only when the film lands
        if (rec or saved) and motion != "ahead":
            notes.append(f"motion {motion}: not used, your {'recording' if rec else 'views'} are flown")
        if rec:
            cams = sp.replay(rec, n, ease)
            notes.append(f"your recorded flight ({rec['seconds']:g} s when you flew it)")
        else:
            cams = sp.path(saved or own, n, ease, size, float(seconds))
            wait = sum(v.get("hold", 0) for v in saved)
            if not saved:
                notes.append(f"no view saved: the node's own flight, {motion} (save your views or record on the node)"
                             if splat is not None else "no view saved: the node's own flight (save your views or record on the node)")
            elif len(saved) == 1:
                notes.append("one view: the camera stands still (add a second one to fly)")
            elif wait > sp.MAX_HOLD * float(seconds):
                notes.append(f"the holds ({wait:g} s) are too long for {float(seconds):g} s: they were made shorter (raise 'seconds')")
        wave, hz, mono, heard = so.take_wave(sound, audio)
        per = None
        if mono is not None:
            per, lines = sr.frame_sound(mono, hz, heard, float(fps), n)
            from ...kubakub import pointcloud as pc
            per["bands"] = pc.spectrum(mono, hz, float(fps), n)
            notes.append("sound: " + "; ".join(lines))
        elif regions is not None:
            notes.append("regions: not used without a sound (connect audio or kubakub sound)")
        plan = sp._json(views)
        plan = plan if isinstance(plan, dict) else {}
        amounts = ss.amounts_of(plan.get("sound"))
        voice = None
        if per is not None and regions is not None:
            info0 = getattr(splat, "kubakub_photo", None)
            if info0 is None:
                notes.append("regions: not used - they lie on a photo, and this splat was not made from one by kubakub "
                             "splatter (the depth hears the song instead)")
            else:
                from ..motion.nodes_pointcloud import regions_of
                labels, groups = regions_of(regions, notes)
                voices = ss.voices_of(groups, plan.get("voices"))
                region = ss.region_of_splats(g["xyz"].numpy(), info0["K"], np.asarray(labels))
                voice = torch.from_numpy(ss.voice_of_splats(region, groups, voices))
                heard_by = {v: int((voice == ss.VOICES.index(v)).sum()) for v in ss.VOICES[1:]}
                notes.append("regions hear: " + ", ".join(f"{gname} = {v}" for gname, v in voices.items())
                             + " (" + ", ".join(f"{k} {c:,} splats" for k, c in heard_by.items() if c) + ")")
        dream = min(1.0, max(0.0, float(dream or 0)))
        if dream > 0:
            notes.append(f"dream {dream:g}: flocks of splats drift on slow swirls" + (", settled when the film lands" if land != "off" else ""))
        _ram_check("kubakub splat flight", n, W, H, 32)      # images + depth + alpha + the distances, float32
        dev = mm.get_torch_device()
        need = sum(v.numel() * 4 for v in g.values()) + len(g["xyz"]) * 400 + sp.FRAGMENTS * 160 + W * H * 40
        mm.free_memory(need, dev)
        bg = hex_rgb(background)
        out = torch.empty((n, H, W, 3))
        alpha = torch.empty((n, H, W))
        dist = torch.empty((n, H, W))
        pbar = comfy.utils.ProgressBar(n)
        gd = None
        try:
            gd = {k: v.to(dev) for k, v in g.items()}
            if per is not None:
                vdev = voice.to(dev) if voice is not None else None
                dshare = ss.depth_share(gd["xyz"]) if voice is None else None
                listens = (vdev > 0).float() if vdev is not None else None
            for f, cam in enumerate(cams):
                gf = gd
                if per is not None:
                    sn = {k: (per[k][f] if k != "bands" else list(per["bands"][f])) for k in ("level", "low", "mid", "high", "beat", "bands")}
                    gf = ss.apply(gd, ss.energy(sn, vdev, dshare), amounts, float(sn["high"]), float(f % 97), listens)
                if dream > 0:
                    t = f / float(fps)
                    gf = sd.apply(gf, t, dream * sd.envelope(t, n / float(fps), land), reach, gd["xyz"])
                im, cov, dep = sp.render(gf, cam, W, H, float(fov), near, bg, float(splat_size),
                                         mm.throw_exception_if_processing_interrupted, level)
                out[f].copy_(im)
                alpha[f].copy_(cov)
                dist[f].copy_(dep)
                pbar.update(1)
        finally:
            del gd
            free_vram()
        if land != "off":                                    # the photo itself on the frames that land on it
            import cv2
            wts = sp.land_weights(n, fps, land)
            pic_t = torch.from_numpy(cv2.resize(np.ascontiguousarray(pic, np.float32), (W, H), interpolation=cv2.INTER_AREA
                                                if pw > W else cv2.INTER_CUBIC).clip(0, 1))
            for f in np.flatnonzero(wts > 0):
                out[f].lerp_(pic_t, float(wts[f]))
                alpha[f].clamp_(min=float(wts[f]))
        for f in range(0, n):                                # holes say where a fill is needed
            if float((alpha[f] > 0.5).float().mean()) < 0.02:
                notes.append(f"frame {f + 1} sees almost nothing (under 2 %): move the view before or after it")
                break
        file = preview_file(g, sp.flip(meta["views"][0]["p"]) if meta.get("views") else None)  # largest as seen from the start
        if file["n"] < len(g["xyz"]):
            notes.append(f"the live view shows {file['n']:,} of them, the render all")
        meta["splats"] = file
        depth = sp.depth_pictures(dist, out=dist)[..., None].repeat(1, 1, 1, 3)
        took = time.perf_counter() - t0
        report = "\n".join([f"{len(g['xyz']):,} splats, {'a recording' if rec else f'{len(saved or own)} view(s)'}, {n} frames {W}x{H} at {fps:g} fps in "
                            f"{took:.1f} s ({took / n:.2f} s a frame)", *notes])
        log.info("[KUBA splat flight] %s", report.replace("\n", " | "))
        return io.NodeOutput(out, depth, alpha, float(fps), [sp.camera_info(c, fov, level, W / H) for c in cams], report,
                             so.sound_out(wave, hz, n / float(fps)),
                             ui={"kubakub_splat": [meta]})


NODE_CLASS_MAPPINGS = {"KUBA_SplatFlight": KUBA_SplatFlight}
NODE_DISPLAY_NAME_MAPPINGS = {"KUBA_SplatFlight": "kubakub splat flight"}
