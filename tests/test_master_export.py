"""
Model free test of kubakub timeline render as a node: the show written into a file block by block (export), with its
directors rendered as the show gets to them, against the frames output; the memory check; files changed on disk.

Run from the ComfyUI_windows_portable folder:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI_KubaNodes\\tests\\test_master_export.py
"""

import glob
import json
import os
import shutil
import sys
import tempfile
import threading
import types

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))     # ComfyUI (folder_paths, comfy_api)
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import folder_paths  # noqa: E402

TMP = tempfile.mkdtemp(prefix="kkm_export_")
for kind in ("temp", "output", "input"):
    getattr(folder_paths, f"set_{'temp' if kind == 'temp' else kind}_directory")(os.path.join(TMP, kind))
    os.makedirs(os.path.join(TMP, kind), exist_ok=True)
import _pack  # noqa: E402,F401  (the pack as a package, see tests/_pack.py)

import kubapack.nodes.director.nodes_director as nd  # noqa: E402
import kubapack.nodes.master.nodes_master as nm  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(name)


W, H = 96, 64
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
base = np.stack([xx / W, yy / H, np.full_like(xx, 0.3)], -1)
doc = {"version": 1, "canvas": [W, H], "timeline": {"duration": 2.0, "fps": 10, "time": 0},
       "layers": [{"id": "sq", "name": "square", "kind": "shape", "shape": {"type": "rect"}, "color": "#ff8800", "x": 2, "y": 10, "w": 20, "h": 20,
                   "anim": {"x": [{"t": 0, "v": 2}, {"t": 2, "v": 70}]}}, {"id": "base", "kind": "base", "name": "clay"}]}
S = nd.DirectorState(doc=doc, base=base, sources={}, labels=None, table=None, scene=None, W=W, H=H, pmask=None, audio=None, fps=10.0,
                     still=None, document=json.dumps(doc), uid="7")
red = np.zeros((H, W, 3), np.uint8)
red[..., 2] = 255
cv2.imwrite(os.path.join(TMP, "input", "red.png"), red)
block = lambda **kw: {"type": "director", "node": 7, "start": 0, "in": 0, "length": -1, "props": {}, **kw}      # noqa: E731
SHOW = {"version": 1, "duration": 3.0, "fps": 25, "width": W, "height": H, "media": [{"id": "r", "name": "red.png", "source": "file:red.png", "kind": "image"}],
        "tracks": [{"items": [{"type": "clip", "media": "r", "start": 0.5, "length": 1, "props": {"scale": 0.3, "opacity": 0.6}}]},
                   {"items": [block(length=0.8), block(start=0.8, **{"in": 0.8}), block(start=2.2, length=0.8, **{"in": 0.3})]}]}   # cut in two, then an earlier piece again
nm.KUBA_MasterRender.hidden = types.SimpleNamespace(extra_pnginfo=None, prompt={"9": {"inputs": {"images": ["5", 0]}}}, unique_id="5")
run = lambda show=SHOW, **kw: nm.KUBA_MasterRender.execute(timeline=json.dumps(show), directors={"d": S}, **{"scale": 1.0, **kw}).result  # noqa: E731

full = run()
frames = full[0].numpy()
check("frames output: every frame", frames.shape == (75, H, W, 3) and full[3] == 75, str(frames.shape))
nm.mr.BLOCK_BYTES = 7 * W * H * 12                                 # blocks of 7 frames
seq, calls = nd._render_sequence, []
nd._render_sequence = lambda *a, **kw: calls.append(1) or seq(*a, **kw)
out = run(export="png8", export_name="my show")
pngs = sorted(glob.glob(os.path.join(TMP, "output", "kubakub_director", "my_show_*", "*_png", "*.png")))
got = np.stack([cv2.imread(p)[..., ::-1] for p in pngs]) if pngs else np.zeros((1, H, W, 3))
check("export: every frame of the show, the same picture as the frames output", got.shape == frames.shape
      and np.abs(got.astype(np.float32) - frames * 255).max() <= 0.51, f"{got.shape} {np.abs(got.astype(np.float32) - frames * 255).max() if got.shape == frames.shape else ''}")
check("a director cut in two renders once, the piece from earlier in it once more", len(calls) == 2, str(calls))
check("export: a few pictures go out, the report names the file and says so", out[0].shape[0] == nm.STILLS and out[3] == 75
      and "my_show" in out[4] and "small pictures" in out[4], f"{tuple(out[0].shape)} {out[4]}")
check("no render thread is left", not [t for t in threading.enumerate() if t.name == "kuba-director-stream"])
mp4 = run(export="preview")
files = glob.glob(os.path.join(TMP, "output", "kubakub_director", "show_*", "show.mp4"))
check("export: a video file", len(files) == 1 and os.path.getsize(files[0]) > 500, str(files))

nm._free_ram = lambda: 75 * W * H * 12 * 1.3                       # the show fits, the director's frames beside it do not
n = len(calls)
nd._SEQ_CACHE.clear()
low = run()
check("not enough memory for the director's frames: rendered as the show goes, same picture, said", np.abs(low[0].numpy() - frames).max() < 1e-6
      and "frame by frame" in low[4], low[4])
nm._free_ram = lambda: 1000
try:
    run()
    check("a show that cannot fit is refused before the render, naming the export", False)
except ValueError as e:
    check("a show that cannot fit is refused before the render, naming the export", "export" in str(e) and "GB" in str(e), str(e))
check("... and written by an export all the same", run(export="png8", export_name="tight")[3] == 75)
nm._free_ram = lambda: None

late = nd._render_sequence


def broken(*a, sink=None, **kw):
    return late(*a, sink=lambda i, rgb, al=None: sink(i, rgb, al) if i < 5 else (_ for _ in ()).throw(RuntimeError("lamp fell")), **kw)


nd._render_sequence = broken
try:
    run(export="png8", export_name="broken")
    check("an error inside a director reaches the user", False)
except RuntimeError as e:
    check("an error inside a director reaches the user", "lamp fell" in str(e), str(e))
nd._render_sequence = seq

# ---- files changed on disk, and a node nothing is connected to
fp = lambda: nm.KUBA_MasterRender.fingerprint_inputs(scale=1.0, timeline=json.dumps(SHOW), directors=None, clips=None, export="none")  # noqa: E731
a = fp()
check("same files: nothing to render again", a == fp())
cv2.imwrite(os.path.join(TMP, "input", "red.png"), np.full((H, W, 3), 9, np.uint8))
os.utime(os.path.join(TMP, "input", "red.png"), (1, 1))
b = fp()
check("a clip saved again under its name renders again", a != b)
os.remove(os.path.join(TMP, "input", "red.png"))
check("a clip that is gone renders again", fp() not in (a, b) and "missing" in fp())
nm.KUBA_MasterRender.hidden.prompt = {"5": {"inputs": {"scale": 1.0, "directors.director_0": ["7", 11]}}}
b = fp()
idle = run()
check("nothing connected and no export: not rendered, said, and asked again next time", "not rendered" in idle[4] and fp() != b, idle[4])
b = fp()
check("nothing connected, an export: written", run(export="png8", export_name="alone")[3] == 75 and fp() == b)
try:
    run({**SHOW, "version": 2, "made_with": "9.9.9"}, export="png8")
    check("a show of a later format is refused", False)
except ValueError as e:
    check("a show of a later format is refused", "9.9.9" in str(e))
ids = [i.id for i in nm.KUBA_MasterRender.define_schema().inputs]
check("the new inputs are the last ones", ids == ["directors", "scale", "timeline", "clips", "export", "export_name"], str(ids))

shutil.rmtree(TMP, ignore_errors=True)
print("\nall timeline export tests passed" if not failures else f"\n{len(failures)} FAILED: " + ", ".join(failures))
sys.exit(1 if failures else 0)
