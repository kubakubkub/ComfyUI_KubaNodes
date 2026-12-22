"""
What kubakub simulator (its own pack) uses of this one: the names, how they are called and what they give back. A
change here that breaks one of them breaks the simulator; make the change in both, or keep the old name.

Run from the ComfyUI_windows_portable folder:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI_KubaNodes\\tests\\test_simulator_contract.py
"""

import importlib
import inspect
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))     # ComfyUI

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(name)


class A:
    """An argument whose value does not matter."""


a = A()
# module, name, positional arguments, named arguments (None = only the name has to be there)
CALLS = [
    ("director.export", "FORMATS", None, None),
    ("director.export", "Writer", (a, a, a, a, a, a), dict(alpha=False, audio=None, sr=44100)),
    ("director.media", "ffmpeg_exe", (), {}),
    ("facade_core", "atlas_from_masks", (a, a, a), dict(base=a, patch="on_top", min_region_area=0, merge_small_regions=False)),
    ("facade_core", "reading_order", (a,), {}),
    ("facade_core", "render_preview", (a, a, a), {}),
    ("sam_prompts", "container_hits", (a,), {}),
    ("sam_prompts", "mask_bbox", (a,), {}),
    ("sam_prompts", "numbered", (a,), {}),
    ("sample_facade", "layout", (a, a), {}),
    ("sample_facade", "render", (a, a), {}),
    ("scene3d.bridge", "find_blender", ("",), {}),
    ("scene3d.bridge", "run_blender_script", (a, a, a), dict(timeout=60, autoexec=False)),
    ("shader_render", "frame_sound", (a, a, a, a, a), {}),
    ("shader_render", "frame_times", (a, a), {}),
    ("shader_render", "open_session", (a, a, a), {}),
    ("shader_render", "prepared", (a,), {}),
    ("shader_render", "release_sessions", (), {}),
    ("shader_render", "render", (a, a, a, a, a, a, a), {}),
    ("shadertoy", "translate", (a,), {}),
    ("shadertoy", "parse_values", (a, a), {}),
    ("sound", "sound_in", (a,), {}),
    ("sound", "sound_out", (a, a, a), {}),
    ("trackdraw", "look", (a,), {}),
    ("trackdraw", "render_frame", None, None),
    ("tracking", "TRACKS_FORMAT", None, None),
    ("tracking", "Tracks", (a, a, a, a), {}),
    ("tracking", "sam2_model", (a,), dict(video=False)),
    ("tracking", "_sam2_model", (a,), dict(video=False)),
    ("tracking", "main_arrow", None, None),
    ("tracking", "near_field", None, None),
    ("types", "Regions", (a, a), {}),
]
mods = {}
for module, name, args, kw in CALLS:
    mods[module] = m = importlib.import_module("kubakub." + module)
    f, why = getattr(m, name, None), ""
    if f is not None and args is not None:
        try:
            inspect.signature(f).bind(*args, **kw)
        except TypeError as e:
            why = str(e)
    check(f"{module}.{name}", f is not None and not why, why or "not there")

W, H = 320, 180
sf, fc, tk, st = mods["sample_facade"], mods["facade_core"], mods["tracking"], mods["shadertoy"]
pic = sf.render(W, H)
check("sample_facade.render: a picture and named masks", pic["image"].shape == (H, W, 3) and len(pic["masks"]) > 5)
masks = [{"source": n, "name": n, "group": None, "mask": np.zeros((H, W), bool)} for n in ("a", "b")]
masks[0]["mask"][20:60, 20:60] = masks[1]["mask"][20:60, 100:160] = True
labels, atlas = fc.atlas_from_masks(masks, W, H, min_region_area=0, merge_small_regions=False)
regs = mods["types"].Regions.from_numpy(labels, atlas)
check("atlas_from_masks gives (labels, table), Regions.from_numpy takes them", labels.shape == (H, W) and regs.count == 2
      and regs.labels.shape == (1, H, W) and [r["name"] for r in regs.table["regions"]] == ["a", "b"])
check("Tracks: tracks, curves, to_dict", (lambda t: t.to_dict()["format"] == tk.TRACKS_FORMAT and hasattr(t, "tracks") and hasattr(t, "curves"))(tk.Tracks(W, H, 5, 25)))
check("tracking: the old name of the SAM 2 loader is the same function", tk._sam2_model is tk.sam2_model)
t = st.translate("uniform float speed; // 1.0 0.0 2.0\nvoid mainImage(out vec4 c, in vec2 p) { c = vec4(p.x * speed, 0.0, 0.0, 1.0); }")
got = st.parse_values("speed = 0.5", t.controls)
check("a translated shader: source, controls (name, default, lo, hi, colour), values", bool(t.source)
      and [(c.name, c.default, c.lo, c.hi) for c in t.controls] == [("speed", 1.0, 0.0, 2.0)] and hasattr(t.controls[0], "colour") and got[0]["speed"] == 0.5)
for what in ("draw", "close"):
    check(f"a shader session has {what}", any(what in vars(c) for c in vars(mods["shader_render"]).values() if inspect.isclass(c)))
sound = mods["sound"].sound_out(torch.zeros((1, 2, 800)), 8000, 0.1)
check("sound_out gives an AUDIO, sound_in reads it into three", sound["sample_rate"] == 8000 and len(mods["sound"].sound_in(sound)) == 3)

print()
print("all simulator contract tests passed" if not failures else f"{len(failures)} FAILED: " + ", ".join(failures))
sys.exit(1 if failures else 0)
