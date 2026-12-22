"""
Model free test of the director's content caches and flow fixes: the sequence / export are kept per content (an apply
that only moves the playhead or changes window state hands the same frames on), skip_h3_frames only with a keyframe
clips (h3) node after the sequence, preview state per node + workflow, imported files decoded once, proxies written
once, the next window of video frames decoded in the background (same frames as decoding each frame on its own).

Run from the ComfyUI_windows_portable folder:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI_KubaNodes\\tests\\test_director_cache.py
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))     # ComfyUI (folder_paths, comfy_api)
sys.path.insert(0, os.path.dirname(HERE))
import folder_paths  # noqa: E402

TMP = tempfile.mkdtemp(prefix="kkd_cache_")
folder_paths.set_temp_directory(os.path.join(TMP, "temp"))
folder_paths.set_output_directory(os.path.join(TMP, "output"))
folder_paths.set_input_directory(os.path.join(TMP, "input"))
UP = os.path.join(TMP, "input", "kuba_director")
os.makedirs(UP, exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # embedded Python leaves the script folder off the path

import _pack  # noqa: E402,F401  (the pack as a package, see tests/_pack.py)

import kubapack.nodes.director.nodes_director as nd  # noqa: E402
from kubakub.director import media as md  # noqa: E402
from kubakub.director import render as rd  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


def hidden(uid="5", wf=None, prompt=None):
    return types.SimpleNamespace(unique_id=uid, prompt=prompt, extra_pnginfo={"workflow": {"id": wf}} if wf else None)


W, H = 240, 150
rng = np.random.default_rng(3)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
base = torch.from_numpy(np.stack([xx / W, yy / H, np.full_like(xx, 0.3)], -1))[None]
imp = (rng.random((60, 80, 4)) * 255).astype(np.uint8)
imp[..., 3] = 220
cv2.imwrite(os.path.join(UP, "imp.png"), imp)
doc = {"version": 1, "canvas": [W, H], "timeline": {"duration": 2.0, "fps": 10, "time": 0.4, "snap": True,
                                                    "clips": [{"id": "c1", "t_start": 0.0, "t_end": 2.0, "prompt": "a"}],
                                                    "h3": {"look": "x"}},
       "diffusion": {"steps": 4}, "dismissed": ["hint"],
       "layers": [{"id": "sq", "name": "square", "kind": "shape", "shape": {"type": "rect"}, "color": "#ff8800",
                   "x": 10, "y": 20, "w": 60, "h": 40, "anim": {"x": [{"t": 0, "v": 10}, {"t": 2, "v": 150}]},
                   "motion": [{"id": "m", "type": "wiggle", "path": "rotation", "amount": 8, "freq": 2, "seed": 1, "on": True}]},
                  {"id": "im", "name": "imp", "kind": "image", "source": "file:kuba_director/imp.png", "x": 90, "y": 30, "w": 80, "h": 60},
                  {"id": "base", "kind": "base", "name": "clay"}]}


def director(d, uid="5", wf=None, **kw):
    nd.KUBA_Director.hidden = hidden(uid, wf)
    return nd.KUBA_Director.execute(image=base, document=json.dumps(d), **kw)


def sequence(state, prompt=None, uid="9", **kw):
    nd.KUBA_DirectorSequence.hidden = hidden(uid, prompt=prompt)
    return nd.KUBA_DirectorSequence.execute(director=state, **kw)


def variant(**tl):
    d = json.loads(json.dumps(doc))
    d["timeline"].update(tl)
    return d


# ------------------------------------------------------------------ what counts as content
k0 = nd.pixel_doc(doc, True)
ui_only = json.loads(json.dumps(doc))
ui_only["timeline"].update(time=1.7, snap=False, h3={"look": "y"})
ui_only["timeline"]["clips"][0]["prompt"] = "another prompt"
ui_only["diffusion"] = {"steps": 8}
ui_only["dismissed"] = []
check("pixel_doc: playhead, snap, H3 texts, clip prompt, diffusion, dismissed do not count",
      nd.pixel_doc(ui_only, True) == k0 and nd.pixel_doc(ui_only, False) == nd.pixel_doc(doc, False))
check("pixel_doc: clip timing counts when skipping, clips do not count without skipping",
      nd.pixel_doc(variant(clips=[{"id": "c1", "t_start": 0.5, "t_end": 2.0}]), True) != k0
      and nd.pixel_doc(variant(clips=[]), False) == nd.pixel_doc(doc, False))
check("pixel_doc: layers, duration, fps, sound count", all(nd.pixel_doc(d_, True) != k0 for d_ in (
    variant(duration=3.0), variant(fps=12), variant(audio={"file": "x.wav"}),
    {**doc, "layers": doc["layers"][1:]})))

# ------------------------------------------------------------------ the sequence cache
nd._SEQ_CACHE.clear()
r1 = director(doc)
s1 = sequence(r1.result[11], frames=True, sequence_scale=0.5)
r2 = director(ui_only)                                      # an apply that only moved the playhead etc.
check("the director re-renders the still at the new playhead", not torch.equal(r1.result[0], r2.result[0]))
t = time.perf_counter()
s2 = sequence(r2.result[11], frames=True, sequence_scale=0.5)
check("unchanged content: the same frames tensor, no render", s2.result[0] is s1.result[0]
      and "sequence unchanged" in s2.result[3], s2.result[3].split("\n")[0])
s3 = sequence(r2.result[11], frames=True, sequence_scale=1.0)
check("another scale renders", s3.result[0] is not s1.result[0] and s3.result[0].shape[1] == H)
nd.SEQ_CACHE_ITEMS, keep = 0, nd.SEQ_CACHE_ITEMS             # cache off: a fresh render gives the same pixels
fresh = sequence(r2.result[11], frames=True, sequence_scale=0.5)
nd.SEQ_CACHE_ITEMS = keep
check("cached frames = a fresh render of the new document", torch.equal(fresh.result[0], s1.result[0]))
moved = json.loads(json.dumps(doc))
moved["layers"][1]["x"] = 100
s4 = sequence(director(moved).result[11], frames=True, sequence_scale=0.5)
check("a moved layer renders again", not torch.equal(s4.result[0], s1.result[0]) and "unchanged" not in s4.result[3])
check("at most SEQ_CACHE_ITEMS results kept", len(nd._SEQ_CACHE) <= nd.SEQ_CACHE_ITEMS)
cv2.imwrite(os.path.join(UP, "imp.png"), 255 - imp)          # the imported file changes on disk, the document not
os.utime(os.path.join(UP, "imp.png"), (time.time() + 5, time.time() + 5))
s5 = sequence(director(doc).result[11], frames=True, sequence_scale=0.5)
check("an edited import renders again", not torch.equal(s5.result[0], s1.result[0]) and "unchanged" not in s5.result[3])
cv2.imwrite(os.path.join(UP, "imp.png"), imp)
os.utime(os.path.join(UP, "imp.png"), (time.time() + 10, time.time() + 10))

# legacy render_sequence path uses the same cache
leg1 = director(doc, render_sequence=True, sequence_scale=0.5)
leg2 = director(ui_only, render_sequence=True, sequence_scale=0.5)
check("legacy render_sequence: unchanged content hands on the same frames", leg2.result[7] is leg1.result[7]
      and "sequence unchanged" in leg2.result[6])

# ------------------------------------------------------------------ export: written once per content + settings
root = os.path.join(TMP, "output", "kubakub_director")
st = director(doc).result[11]
e1 = sequence(st, frames=False, export="png8", export_scale=0.5, export_name="cachetest")
time.sleep(1.1)                                             # export folders are named by the second
e2 = sequence(director(ui_only).result[11], frames=False, export="png8", export_scale=0.5, export_name="cachetest")
dirs = glob.glob(os.path.join(root, "cachetest_*"))
check("export: an unchanged composition is not written again", len(dirs) == 1 and "not written again" in e2.result[3], e2.result[3])
e3 = sequence(st, frames=False, export="png8", export_scale=0.25, export_name="cachetest")
check("export: other settings write a new export", len(glob.glob(os.path.join(root, "cachetest_*"))) == 2, e3.result[3])
shutil.rmtree(dirs[0])
time.sleep(1.1)
e4 = sequence(st, frames=False, export="png8", export_scale=0.5, export_name="cachetest")
check("export: written again when the earlier export was deleted", "not written again" not in e4.result[3]
      and len(glob.glob(os.path.join(root, "cachetest_*"))) == 2)

# ------------------------------------------------------------------ M1: skip_h3_frames only with keyframe clips
schema = nd.KUBA_DirectorSequence.define_schema()
check("skip_h3_frames defaults to off", next(i for i in schema.inputs if i.id == "skip_h3_frames").default is False)
graph_plain = {"3": {"class_type": "KUBA_Director", "inputs": {}},
               "9": {"class_type": "KUBA_DirectorSequence", "inputs": {"director": ["3", 11]}},
               "10": {"class_type": "CreateVideo", "inputs": {"images": ["9", 0]}}}
graph_h3 = {**graph_plain, "11": {"class_type": "KUBA_KeyframeClips", "inputs": {"frames": ["9", 0]}}}
check("h3_after: finds keyframe clips after the node, not before / elsewhere",
      nd.h3_after(graph_h3, "9") is True and nd.h3_after(graph_plain, "9") is False and nd.h3_after(None, "9") is None)
long_doc = variant(duration=4.0, clips=[{"id": "c1", "t_start": 0.0, "t_end": 4.0}])   # 40 frames: 13-26 hidden
st_l = director(long_doc).result[11]
full = sequence(st_l, frames=True, sequence_scale=0.5, skip_h3_frames=False)
no_h3 = sequence(st_l, prompt=graph_plain, frames=True, sequence_scale=0.5, skip_h3_frames=True)
with_h3 = sequence(st_l, prompt=graph_h3, frames=True, sequence_scale=0.5, skip_h3_frames=True)
check("skip on without a keyframe clips node: every frame rendered", torch.equal(no_h3.result[0], full.result[0])
      and "no kubakub keyframe clips" in no_h3.result[3])
check("skip on with a keyframe clips node: placeholders under the clip", not torch.equal(with_h3.result[0], full.result[0])
      and "placeholders" in with_h3.result[3])
no_clip = sequence(director(variant(clips=[])).result[11], prompt=graph_h3, frames=True, sequence_scale=0.5, skip_h3_frames=True)
check("no H3 clips: nothing skipped, no warning", "placeholders" not in no_clip.result[3] and "keyframe clips" not in no_clip.result[3])

# ------------------------------------------------------------------ M3: preview state per node + workflow
check("state_key: node id alone without a workflow id, else node + workflow",
      nd.state_key("3") == "3" and nd.state_key("3", {"workflow": {"id": "a"}}) != nd.state_key("3", {"workflow": {"id": "b"}})
      and nd.state_key("12:3").startswith("12_3"))
ra = director(doc, uid="3", wf="wf-a")
rb = director(variant(time=1.0), uid="3", wf="wf-b")
ka, kb = ra.ui["kuba_director"][0]["node"], rb.ui["kuba_director"][0]["node"]
check("two workflows with director node 3: two keys, two folders, two preview states",
      ka != kb and ka in nd._LAST and kb in nd._LAST and os.path.isdir(os.path.join(TMP, "temp", "kuba_director", ka))
      and os.path.isdir(os.path.join(TMP, "temp", "kuba_director", kb)))
old = os.path.join(TMP, "temp", "kuba_director", ka, "in_0_1.png")
open(old, "wb").write(b"x")
os.utime(old, (time.time() - 7200, time.time() - 7200))
director(doc, uid="3", wf="wf-b")
check("the hourly purge of one workflow leaves the other's files alone", os.path.isfile(old))
director(doc, uid="3", wf="wf-a")
check("... and cleans its own", not os.path.isfile(old))
for i in range(nd.LAST_MAX + 3):
    nd._remember(f"x{i}", {})
check("preview states are bounded", len(nd._LAST) <= nd.LAST_MAX)

# ------------------------------------------------------------------ imports decoded once, proxies written once
a1 = nd._load_input_file("kuba_director/imp.png")
a2 = nd._load_input_file("kuba_director/imp.png")
check("an import is decoded once per file version (shared, read only)", a1 is a2 and not a1.flags.writeable)
cv2.imwrite(os.path.join(UP, "imp.png"), 255 - imp)
os.utime(os.path.join(UP, "imp.png"), (time.time() + 20, time.time() + 20))
a3 = nd._load_input_file("kuba_director/imp.png")
check("an edited import is read again", a3 is not a1 and not np.array_equal(a3, a1))
lay = torch.from_numpy(rng.random((1, 30, 40, 3)).astype(np.float32))
d_in = director(doc, uid="p1", layers=lay)
folder = os.path.join(TMP, "temp", "kuba_director", "p1")
before = sorted(os.listdir(folder))
time.sleep(0.01)
director(doc, uid="p1", layers=lay)
check("unchanged inputs / result: no new proxy files", sorted(os.listdir(folder)) == before, str(sorted(set(os.listdir(folder)) - set(before))))
check("director state tells ComfyUI's cache its size", sum(t_.untyped_storage().nbytes() for t_ in d_in.result[11]._comfy_cache_tensors())
      >= base.numel() * 4)
# two directors with the same inputs: ComfyUI's cache key holds the node id (else node 3 got node 2's state and the
# timeline render left director 3 out although connected)
check("director: the node id is in ComfyUI's cache key (not idempotent)", nd.KUBA_Director.define_schema().not_idempotent is True
      and nd.KUBA_Director.NOT_IDEMPOTENT is True)

# ------------------------------------------------------------------ preview size by area, crops for diffuse, clean up
check("preview size: by area, a wide facade keeps its height", nd.proxy_scale(3840, 2160) > 0.7 and round(nd.proxy_scale(10800, 1080) * 1080) > 600
      and nd.proxy_scale(2048, 2048) == 1 and nd.proxy_scale(1920, 1080) == 1 and round(nd.proxy_scale(60000, 100) * 60000) == 8192)
real, nd.PROXY_PX = nd.PROXY_PX, W * H // 4                       # a window at half size
small = director(doc, uid="c1")
nd.PROXY_PX = real
last = nd._LAST["c1"]
check("a smaller preview is told to the window", small.ui["kuba_director"][0]["proxy_scale"] == 0.5 and last["base"].shape == (H, W, 3))
still = {**doc, "layers": [dict(L) for L in doc["layers"]]}
names = nd._diffuse_crop("c1", last, still, "im", [80, 20, 100, 80])
crop, mask = (nd._load_diffuse_file(n) for n in names)
want = small.result[0][0].numpy()[20:100, 80:180]
check("diffuse: the crop is the composition at the delivery size", all(n.startswith("temp:") for n in names) and crop.shape[:2] == (80, 100)
      and np.abs(crop[..., :3] - want).max() < 0.02, str(np.abs(crop[..., :3] - want).max()))
check("diffuse: the mask is the layer's own shape", mask[15:65, 15:85, 0].min() > 0.1 and mask[:8, :, 0].max() == 0 and mask[:, 92:, 0].max() == 0)
check("diffuse: nothing outside temp / input is read", nd._load_diffuse_file("temp:../input/kuba_director/imp.png") is None)
for what, d, box in (("a visible light layer", {**still, "layers": [{"id": "li", "kind": "light", "light": {}}, *still["layers"]]}, [80, 20, 100, 80]),
                     ("a layer without pixels there", still, [0, 100, 40, 40])):
    try:
        nd._diffuse_crop("c1", last, d, "im", box)
        check(f"diffuse: {what} = back to the preview crop", False)
    except ValueError:
        check(f"diffuse: {what} = back to the preview crop", True)
check("a window at full size keeps no second copy of the base", nd._LAST["p1"]["base"] is None)

folder_paths.set_user_directory(os.path.join(TMP, "user"))
wf = os.path.join(TMP, "user", "default", "workflows")
os.makedirs(wf, exist_ok=True)
made = {k: f"{k.split('-')[0]}_{i:020x}.png" for i, k in enumerate(("paint-saved", "paint-open", "paint-lost", "dcrop-lost", "paint-new", "diff-lost"))}
for k, n in made.items():
    open(os.path.join(UP, n), "wb").write(b"xx")
    age = 10 if k == "paint-new" else 3 * 86400
    os.utime(os.path.join(UP, n), (time.time() - age, time.time() - age))
json.dump({"nodes": [{"widgets_values": [json.dumps({"layers": [{"source": "file:kuba_director/" + made["paint-saved"]}]})]}]}, open(os.path.join(wf, "show.json"), "w"))
got = nd.unused_files("file:kuba_director/" + made["paint-open"])
check("clean up lists only old files of the window that nothing names", got == sorted([(made["paint-lost"], 2), (made["dcrop-lost"], 2)]), str(got))
check("... and deletes nothing by itself", all(os.path.isfile(os.path.join(UP, n)) for n in made.values()))

# ------------------------------------------------------------------ video windows decoded ahead = decoded per frame
try:
    exe = md.ffmpeg_exe()
except Exception as e:  # noqa: BLE001
    exe = None
    print(f"skip video checks (no ffmpeg: {e})")
if exe:
    N = 70
    fr = np.zeros((N, 32, 48, 4), np.uint8)
    for k in range(N):
        fr[k, ..., :3] = [(k * 7) % 256, (k * 3 + 40) % 256, 255 - k]
        fr[k, ..., 3] = 255
    subprocess.run([exe, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "48x32", "-r", "10", "-i", "-",
                    "-c:v", "png", "-pix_fmt", "rgba", os.path.join(UP, "v.mov")], input=fr.tobytes(), check=True)
    subprocess.run([exe, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "48x32", "-r", "10", "-i", "-",
                    "-c:v", "png", "-pix_fmt", "rgba", os.path.join(UP, "w.mov")], input=fr[::-1].copy().tobytes(), check=True)
    vdoc = {"version": 1, "canvas": [W, H], "timeline": {"duration": 6.5, "fps": 10, "time": 0},
            "layers": [{"id": "v", "name": "v", "kind": "image", "source": "file:kuba_director/v.mov", "x": 10, "y": 10, "w": 96, "h": 64},
                       {"id": "w", "name": "w", "kind": "image", "source": "file:kuba_director/w.mov", "x": 120, "y": 60, "w": 96, "h": 64,
                        "blend": "screen"},
                       {"id": "base", "kind": "base", "name": "clay"}]}
    vs = director(vdoc).result[11]
    seq = sequence(vs, frames=True, sequence_scale=1.0).result[0]
    n = rd.timeline(vdoc)["frames"]
    docs = {i: (rd.animate(vdoc, i / 10), i / 10) for i in range(n)}
    mf = nd.MediaFrames(docs, 1.0, [])
    ok = True
    for i in (0, 25, 49, 50, 51, 64):                      # both windows and their border
        mf.load([i])                                        # one frame at a time, decoded in this thread
        ref = rd.render(docs[i][0], vs.base, mf.sources(i, vs.sources), None, None, image_only=True, frame_seed=i)["image"]
        ok = ok and np.array_equal(ref[:seq.shape[1], :seq.shape[2]], seq[i].numpy())
    check("video layers: frames with the next window decoded ahead = each frame decoded on its own", ok and seq.shape[0] == n)
    two = mf.decode([3, 4])
    check("two videos decode in parallel into one window", len(two) == 2 and all(len(v) == 2 for v in two.values()))

# ------------------------------------------------------------------ long sequences: memory, repeated frames, Stop, sound
def composed(d, **kw):
    """The sequence of d and how many frames were really composed."""
    real, ran = nd.rd.render, []
    nd.rd.render = lambda *a, **k: ran.append(1) or real(*a, **k)
    try:
        st = director(d).result[11]
        ran.clear()
        return sequence(st, frames=True, sequence_scale=1.0, **kw).result, len(ran)
    finally:
        nd.rd.render = real


still_ = json.loads(json.dumps(doc))
still_["layers"][0].pop("motion")
still_["layers"][0]["anim"]["x"] = [{"t": 0.5, "v": 10}, {"t": 1.0, "v": 150}]
out_, ran_ = composed(still_)
nd._SEQ_CACHE.clear()
real_key, nd._frame_key = nd._frame_key, lambda *a: None
full_, ran_full = composed(still_)
nd._frame_key = real_key
check("frames in which nothing moves are composed once, same pixels, and the report says so", ran_ < 9 and ran_full == 20
      and torch.equal(out_[0], full_[0]) and f"{20 - ran_} frames look like the one before" in out_[3], f"{ran_} of {ran_full}; {out_[3]}")
grainy = json.loads(json.dumps(still_))
grainy["layers"][0]["fx"] = {"grain": 0.4}
check("grain is new in every frame: every frame is composed", composed(grainy)[1] == 20)

nd._SEQ_CACHE.clear()
st_ = director(variant(duration=2.1)).result[11]
free_, nd._free_ram = nd._free_ram, lambda: 2 * 2 ** 20
try:
    sequence(st_, frames=True, sequence_scale=1.0)
    said = ""
except ValueError as e:
    said = str(e)
ex_ = sequence(st_, frames=False, export="png8", export_scale=0.5, export_name="lowram")
check("frames that cannot fit into the free RAM are refused before rendering, naming the way out; the export still runs",
      "21 frames" in said and "export" in said and len(os.listdir(ex_.result[5].splitlines()[0])) == 21, said)
check("little free RAM: fewer frames at the same time, at least one", nd._workers([doc], 1920, 1080) == 1)
nd._free_ram = lambda: 2 ** 40
check("... and up to 8 with enough", nd._workers([doc], 1920, 1080) == max(1, min(8, (os.cpu_count() or 4) - 2)))
nd._free_ram = free_

seen_docs = []
tracked = variant(duration=1.0)
tracked["tracks"] = {"fps": 10, "frames": 10, "size": [W, H], "objects": []}
real_scale, nd.rd.scale_doc = nd.rd.scale_doc, lambda d, s: seen_docs.append("tracks" in d) or real_scale(d, s)
st_t = director(tracked).result[11]
seen_docs.clear()
sequence(st_t, frames=True, sequence_scale=1.0)
nd.rd.scale_doc = real_scale
check("the tracker's data is not copied into every frame", len(seen_docs) == 10 and not any(seen_docs), str(seen_docs))

out_dir_ = os.path.join(folder_paths.get_output_directory(), "kubakub_director")
real_render, count_ = nd.rd.render, []


def broken_render(*a, **k):
    count_.append(1)
    if len(count_) > 6:
        raise RuntimeError("out of memory")
    return real_render(*a, **k)


for fmt_ in ("h264", "png8"):
    st_ = director(variant(duration=1.9)).result[11]
    count_.clear()
    nd.rd.render = broken_render
    try:
        sequence(st_, frames=False, export=fmt_, export_scale=1.0, export_name="cut" + fmt_)
        failed_ = False
    except RuntimeError:
        failed_ = True
    nd.rd.render = real_render
    left_ = [f for dp, dn, fs in os.walk(out_dir_) if "cut" + fmt_ in dp for f in dn + fs if f.endswith((".mp4", "_png", ".wav"))]
    check(f"an export that fails half way ({fmt_}) leaves nothing that looks finished", failed_ and not left_, str(left_))

null_ = director({"version": 1, "canvas": [W, H], "timeline": {"duration": 1, "fps": 10}, "layers": None})
check('a document with "layers": null is an empty composition, no error', null_.result[0].shape == base.shape)

rep_ = {"version": 1, "canvas": [W, H], "timeline": {"duration": 1, "fps": 10, "time": 0}, "layers": [
    {"id": "im", "name": "imp", "kind": "image", "source": "file:kuba_director/imp.png", "x": 5, "y": 5,
     "motion": [{"id": "r", "type": "repeat", "count": 3, "dx": 70, "dy": 20, "on": True}]}, {"id": "base", "kind": "base", "name": "clay"}]}
rs_ = director(rep_)
sized_ = json.loads(json.dumps(rep_))
sized_["layers"][0].update(w=80, h=60)
check("copies of a picture without a size are as big as the picture, not 1 px", torch.equal(rs_.result[0], director(sized_).result[0])
      and not torch.equal(rs_.result[0][0, 45:65, 150:180], base[0, 45:65, 150:180]))
check("layer_masks: one mask per layer of the document, its copies together in it, and the report says so",
      rs_.result[1].shape[0] == director(dict(rep_, layers=[{k: v for k, v in rep_["layers"][0].items() if k != "motion"}, rep_["layers"][1]])).result[1].shape[0]
      and rs_.result[1].max() <= 1 and (rs_.result[1] > 0).any(0).sum() > 1.5 * 80 * 60 and "one mask per layer" in rs_.result[6], str(tuple(rs_.result[1].shape)))
mb_, nd.MASK_BYTES = nd.MASK_BYTES, 4 * W * H
two_ = json.loads(json.dumps(doc))
two_["layers"].insert(1, dict(two_["layers"][1], id="im2", name="second", x=20))
few_ = director(two_)
nd.MASK_BYTES = mb_
check("layer_masks: over the memory limit only the first ones, and the report names the others",
      few_.result[1].shape[0] == 1 and "left out: " in few_.result[6], few_.result[6])
seqr_ = sequence(rs_.result[11], frames=True, sequence_scale=1.0).result[0]
check("... in the sequence too", torch.equal(seqr_[0], rs_.result[0][0, :seqr_.shape[1], :seqr_.shape[2]]))

keyed_ = {"id": "v", "anim": {"visible": [{"t": 0.5, "v": False}, {"t": 1.0, "v": True}]}}
g_ = nd.visible_gate(keyed_, 2.0, 10, 1000)
check("sound follows a keyed visibility", nd.visible_gate({"id": "v"}, 2.0, 10, 1000) is None and g_.shape == (2000,)
      and g_[600] == 0 and g_[990] == 0 and g_[1010] == 1 and g_[1900] == 1, str((g_[100], g_[600], g_[1100])))

if exe:
    big_ = nd.MediaFrames({i: (rd.animate(vdoc, i / 10), i / 10) for i in range(n)}, 1.0, [])
    check("the window of decoded video frames follows the memory it may use", big_.window(1 << 40) == 50 and big_.window(1) == 4
          and 4 < big_.window(2 * 20 * 2 * 48 * 32 * 4) < 50, str(big_.window(2 * 20 * 2 * 48 * 32 * 4)))
    real_mix, made_ = md.mix, []
    md.mix = lambda *a: made_.append(1) or real_mix(*a)
    lazy_ = big_.sources(3, {}, lazy=True)
    before_ = len(made_)
    ok_ = "media:v" in lazy_ and "media:x" not in lazy_ and len(made_) == before_ and lazy_.get("media:v").shape[2] == 4 and len(made_) == before_ + 1
    md.mix = real_mix
    check("a video picture is made when its layer is placed, not before", ok_)

# hidden and see-through layers are not placed; layers are let go once they are drawn
import tracemalloc  # noqa: E402
bigsrc = {"p": rng.random((40, 60, 4)).astype(np.float32)}
many = lambda k, **kw: {"version": 1, "canvas": [900, 600], "layers": [       # noqa: E731
    *({"id": f"l{j}", "kind": "image", "source": "p", "x": 0, "y": 0, "w": 900, "h": 600, "opacity": 0.5, **kw} for j in range(k)), {"id": "base", "kind": "base"}]}


def peak(d):
    b_ = np.zeros((600, 900, 3), np.float32)
    tracemalloc.start()
    rd.render(d, b_, bigsrc, None, None, image_only=True)
    top = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return top


p2, p12 = peak(many(2)), peak(many(12))
check("12 full size layers need no more memory than 2", p12 < 1.3 * p2, f"{p2 / 1e6:.0f} / {p12 / 1e6:.0f} MB")
check("hidden layers cost nothing", peak(many(12, visible=False)) < 0.7 * p2)

shutil.rmtree(TMP, ignore_errors=True)
print()
print("all director cache tests passed" if not failures else f"{len(failures)} FAILED: " + ", ".join(failures))
sys.exit(1 if failures else 0)
