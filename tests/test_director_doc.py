"""The director's document in the window (web/kubakub_doc.js, web/kubakub_director.js), run in node from the real
modules: what is saved, read and undone, and the parts written twice (Python render / JavaScript preview).
    python_embeded/python.exe -I custom_nodes/ComfyUI_KubaNodes/tests/test_director_doc.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import numpy as np  # noqa: E402

import _js  # noqa: E402
from kubakub import sound  # noqa: E402
from kubakub.director import doc as dd, fx, media  # noqa: E402
from kubakub.scene3d import scene_view as sv  # noqa: E402

fails = []


def check(name, ok, extra=""):
    print("ok  " if ok else "FAIL", name, "" if ok else extra)
    if not ok:
        fails.append(name)


# every kind of setting once, plus some of a later version
DOC = {"version": 1, "made_with": "9.9.9", "mood": "warm", "canvas": [400, 200],
       "layers": [
           {"id": "L3", "kind": "shape", "name": "s", "x": 5, "y": 6, "w": 70, "h": 80, "rotation": 12, "color": "#ff0000", "opacity": 0.5, "blend": "screen",
            "clip": "group:windows", "clip_feather": 3, "shape": {"type": "rect", "feather": 2}, "crop": {"x0": 0.1, "y0": 0, "x1": 1, "y1": 1},
            "fx": {"blur": 4}, "light_react": {"light": "any", "amount": 0.5}, "motion": [{"id": "m1", "type": "drift", "amount": 2, "on": False}], "sparkle": {"a": [1, 2]}},
           {"id": "L4", "kind": "adjust", "name": "g", "adjust": {"brightness": 1.2, "contrast": 1, "saturate": 1, "hue": 0, "sepia": 0}},
           {"id": "base", "kind": "base", "name": "base", "visible": True}],
       "timeline": {"duration": 12, "fps": 30, "time": 2, "swing": 0.3, "markers": [{"t": 1, "name": "a"}], "snap": True, "beat": {"bpm": 98, "phase": 0.2},
                    "audio": {"file": "a.wav", "offset": 1.5, "gain": 0.8}, "clips": [{"id": "c1", "t_start": 0, "t_end": 5, "prompt": "smoke"}], "h3": {"look": "stone"}}}

notes = dd.check(DOC)
check("the node names the settings it does not know", len(notes) == 1 and "sparkle" in notes[0] and "9.9.9" in notes[0], notes)
try:
    dd.check({"version": 2, "made_with": "9.9.9"})
    check("a composition of a later format is refused", False)
except ValueError as e:
    check("a composition of a later format is refused", "newer" in str(e) and "9.9.9" in str(e), e)
check("no document, nothing to say", dd.check({}) == [] and dd.check("") == [] and dd.check({"layers": None}) == [])

SR = 11025
beats = []
for name, bpm, phase, secs in (("120 bpm", 120.0, 0.25, 12), ("93 bpm", 93.0, 0.4, 14), ("too short", 120.0, 0.0, 1)):
    x = np.random.default_rng(3).normal(0, 0.002, SR * secs).astype(np.float32)
    for b in np.arange(phase, secs - 0.05, 60 / bpm):
        i = int(b * SR)
        n = min(400, len(x) - i)
        x[i:i + n] += (np.exp(-np.arange(n) / 60) * np.sin(np.arange(n) * 0.6)).astype(np.float32)
    beats.append({"name": name, "sr": SR, "x": [round(float(v), 5) for v in x], "want": sound.analyze_beats(np.round(x, 5), SR)})

LAYERS = [({}, 4), ({"segments": [{"start": 1, "in": 0.5, "out": 2, "length": 5}]}, 8), ({"segments": [{"in": 1, "out": 3, "length": 7, "fill": "loop", "speed": 1.7}]}, 8),
          ({"segments": [{"in": 0, "out": 2, "reverse": True, "length": 4}, {"start": 3, "in": 4, "speed": 0.5}]}, 6)]
med = [{"media": m, "dur": d, "at": [[t, (lambda q: None if q is None else q[1])(media.source_time(media.segments(m, d), t))] for t in np.round(np.arange(0, 11, 0.29), 3).tolist()]}
       for m, d in LAYERS]

node = shutil.which("node")
if node is None:
    print("skip the window's side (no node.js found)")
else:
    with tempfile.TemporaryDirectory() as tmp:
        pack = _js.web_tree(tmp, {"kubakub_director.js": "export { Director, FX_DEF, analyzeBeats };"})
        fix = os.path.join(tmp, "fixture.json")
        with open(fix, "w", encoding="utf-8") as f:
            json.dump({"doc": DOC, "fx": fx.DEFAULTS, "rig": sv.RIG_DEFAULTS, "beats": beats, "media": med, "layer_keys": sorted(dd.LAYER_KEYS)}, f)
        r = subprocess.run([node, os.path.join(HERE, "js", "director_checks.mjs"), pack, fix], capture_output=True, text=True, encoding="utf-8")
        print(r.stdout.rstrip())
        check("the window's own checks (node)", r.returncode == 0, r.stderr[-1500:])

print("\nall director document tests passed" if not fails else f"\n{len(fails)} FAILED: {', '.join(fails)}")
sys.exit(1 if fails else 0)
