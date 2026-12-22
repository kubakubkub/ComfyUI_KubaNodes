"""
Model free test of the shelf's library (kubakub/library.py): what it reads from ComfyUI PNG / WEBP / video files and
A1111 pictures (prompts followed from the sampler, seed, steps, models, LoRAs), the search, the filters, tags,
indexed folders and the path guard. No ComfyUI server, no GPU.

Run from the ComfyUI_windows_portable folder:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI_KubaNodes\\tests\\test_library.py
"""

import json
import os
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))     # ComfyUI (folder_paths)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from kubakub import library as lib  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(name)


# a ComfyUI API graph as SaveImage writes it: checkpoint -> lora -> two text encoders -> KSampler
CLASSIC = {
    "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl/juggernaut_v9.safetensors"}},
    "10": {"class_type": "LoraLoader", "inputs": {"lora_name": "kubakub_style.safetensors", "strength_model": 0.8,
                                                 "strength_clip": 1.0, "model": ["4", 0], "clip": ["4", 1]}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "baroque facade at night, warm windows", "clip": ["10", 1]}},
    "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, text", "clip": ["10", 1]}},
    "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 576, "batch_size": 1}},
    "3": {"class_type": "KSampler", "inputs": {"seed": 123456, "steps": 28, "cfg": 5.5, "sampler_name": "dpmpp_2m",
                                              "scheduler": "karras", "denoise": 1.0, "model": ["10", 0],
                                              "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "facade", "images": ["8", 0]}},
}
# Flux 2 style: a string primitive -> text encode -> reference latent -> guidance -> CFGGuider -> SamplerCustomAdvanced
FLUX = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b-fp8.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "flux2"}},
    "20": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "a palace wall made of moss"}},
    "21": {"class_type": "CLIPTextEncode", "inputs": {"text": ["20", 0], "clip": ["2", 0]}},
    "22": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["21", 0], "latent": ["30", 0]}},
    "30": {"class_type": "VAEEncode", "inputs": {"pixels": ["31", 0], "vae": ["32", 0]}},
    "31": {"class_type": "LoadImage", "inputs": {"image": "matrix.png"}},
    "32": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
    "23": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["22", 0], "guidance": 4.0}},
    "24": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["21", 0]}},
    "25": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["23", 0], "negative": ["24", 0], "cfg": 1.0}},
    "26": {"class_type": "RandomNoise", "inputs": {"noise_seed": 777}},
    "27": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
    "28": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["26", 0], "guider": ["25", 0], "sampler": ["27", 0],
                                                            "sigmas": ["29", 0], "latent_image": ["30", 0]}},
    "29": {"class_type": "BasicScheduler", "inputs": {"scheduler": "simple", "steps": 4, "denoise": 1.0, "model": ["1", 0]}},
}
WORKFLOW = {"last_node_id": 9, "nodes": [{"id": 3, "type": "KSampler"}], "links": [], "version": 0.4}
A1111 = ("masterpiece, palace facade <lora:gold_leaf:0.6>\nNegative prompt: lowres, watermark\n"
         "Steps: 30, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 42, Size: 768x512, Model hash: abc, Model: realisticVision")

with tempfile.TemporaryDirectory() as tmp:
    inp, out, tmpd, extra, outside = (os.path.join(tmp, n) for n in ("input", "output", "temp", "renders", "elsewhere"))
    for d in (inp, out, tmpd, extra, outside, os.path.join(out, "show")):
        os.makedirs(d, exist_ok=True)
    pic = Image.fromarray(np.full((64, 96, 3), 120, np.uint8))

    def png(path, **text):
        pi = PngInfo()
        for k, v in text.items():
            pi.add_text(k, v if isinstance(v, str) else json.dumps(v))
        pic.save(path, pnginfo=pi)
        return path

    p_classic = png(os.path.join(out, "show", "facade_00001_.png"), prompt=CLASSIC, workflow=WORKFLOW)
    p_flux = png(os.path.join(out, "klein_00001_.png"), prompt=FLUX)
    p_a1111 = png(os.path.join(inp, "a1111.png"), parameters=A1111)
    p_plain = png(os.path.join(inp, "plain.png"))
    # WEBP as core SaveAnimatedWEBP writes it: exif Model = "prompt:{...}", Make = "workflow:{...}"
    p_webp = os.path.join(out, "anim.webp")
    ex = Image.Exif()
    ex[0x0110] = "prompt:" + json.dumps(CLASSIC)
    ex[0x010F] = "workflow:" + json.dumps(WORKFLOW)
    pic.save(p_webp, exif=ex)

    # ---- reading files
    d = lib.describe(p_classic)
    check("png: positive from the sampler's positive", d["positive"] == "baroque facade at night, warm windows", d["positive"])
    check("png: negative", d["negative"] == "blurry, text", d["negative"])
    check("png: seed, steps, cfg, sampler, scheduler",
          (d["seed"], d["steps"], d["cfg"], d["sampler"], d["scheduler"]) == (123456, 28, 5.5, "dpmpp_2m", "karras"), d)
    check("png: model and lora with its strength", d["models"] == ["sdxl/juggernaut_v9.safetensors"]
          and d["loras"] == [{"name": "kubakub_style.safetensors", "strength": 0.8}], (d["models"], d["loras"]))
    check("png: size from the file", (d["w"], d["h"]) == (96, 64) and d["has_workflow"])
    f = lib.describe(p_flux)
    check("flux: prompt through primitive, reference latent, guidance and guider", f["positive"] == "a palace wall made of moss", f["positive"])
    check("flux: zero-out negative is no text, and the load image name is not a prompt", f["negative"] == "", f["negative"])
    check("flux: seed from RandomNoise, steps from the scheduler, sampler from the select",
          (f["seed"], f["steps"], f["sampler"], f["scheduler"]) == (777, 4, "euler", "simple"), f)
    check("flux: unet, text encoder, vae listed", set(f["models"]) == {"flux-2-klein-4b-fp8.safetensors", "qwen_3_4b.safetensors", "flux2-vae.safetensors"}, f["models"])
    a = lib.describe(p_a1111)
    check("a1111: prompt, negative", a["positive"].startswith("masterpiece, palace facade") and a["negative"] == "lowres, watermark", a)
    check("a1111: settings", (a["steps"], a["cfg"], a["seed"], a["sampler"], a["width"], a["height"]) == (30, 7.0, 42, "DPM++ 2M Karras", 768, 512), a)
    check("a1111: model and lora", a["models"] == ["realisticVision"] and a["loras"] == [{"name": "gold_leaf", "strength": 0.6}], a)
    w = lib.describe(p_webp)
    check("webp: exif prompt read", w["positive"] == "baroque facade at night, warm windows" and w["has_workflow"], w["positive"])
    check("webp: workflow handed out", lib.workflow_of(p_webp) == {"workflow": WORKFLOW})
    check("png: workflow handed out, api prompt when there is no workflow",
          lib.workflow_of(p_classic) == {"workflow": WORKFLOW} and lib.workflow_of(p_flux) == {"prompt": FLUX})
    check("a plain picture: nothing, but no error", lib.describe(p_plain)["positive"] == "" and lib.workflow_of(p_plain) is None)
    check("no sampler: every text of the graph", lib.parse_prompt({"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "only words"}}})["positive"] == "only words")
    check("a broken graph never raises", lib.parse_prompt({"1": "x", "2": {"inputs": {"positive": ["99", 0]}, "class_type": "KSampler"}})["positive"] == "")

    # a video as core SaveVideo writes it (container metadata prompt / workflow)
    p_mp4 = os.path.join(out, "clip.mp4")
    try:
        import av
        with av.open(p_mp4, "w", options={"movflags": "use_metadata_tags"}) as c:
            c.metadata["prompt"] = json.dumps(FLUX)
            c.metadata["workflow"] = json.dumps(WORKFLOW)
            s = c.add_stream("libx264", rate=8)
            s.width, s.height, s.pix_fmt = 96, 64, "yuv420p"
            for i in range(8):
                for pkt in s.encode(av.VideoFrame.from_ndarray(np.full((64, 96, 3), i * 20, np.uint8), format="rgb24")):
                    c.mux(pkt)
            for pkt in s.encode():
                c.mux(pkt)
        v = lib.describe(p_mp4)
        check("video: prompt from the container metadata, size, length",
              v["positive"] == "a palace wall made of moss" and (v["w"], v["h"]) == (96, 64) and 0.5 < (v["duration"] or 0) < 2, v)
    except Exception as e:  # noqa: BLE001
        print("skip the video check:", e)

    # ---- the database
    L = lib.Library(os.path.join(tmp, "user", "library.db"), {"input": inp, "output": out, "temp": tmpd})
    ids = [L.add(p) for p in (p_classic, p_flux, p_a1111, p_plain, p_webp)]
    check("files are indexed", all(i is not None for i in ids), ids)
    check("the same file again keeps its id", L.add(p_classic) == ids[0])
    r = L.row(ids[0])
    check("a row: source the loaders take, lists back as lists", r["source"] == "output:show/facade_00001_.png"
          and r["loras"][0]["name"] == "kubakub_style.safetensors" and r["tags"] == [], r)
    check("input files get file: sources", L.row(ids[2])["source"] == "file:a1111.png")
    s = L.search("warm windows")
    check("search finds words of a prompt (png + webp)", s["total"] == 2, [i["name"] for i in s["items"]])
    check("search by the start of a word", L.search("baroq")["total"] == 2 and L.search("pala")["total"] >= 2)
    check("search by model name parts", L.search("juggernaut")["total"] == 2 and L.search("klein")["total"] == 1)
    check("search by lora", L.search("gold_leaf")["total"] == 1 and L.search("kubakub style")["total"] == 2)
    check("several words = all of them", L.search("palace moss")["total"] == 1)
    check("odd characters in a search never raise", isinstance(L.search('"(*) OR AND -x')["total"], int))
    check("filter by kind", L.search(kind="image")["total"] == 5 and L.search(kind="video")["total"] == 0)
    check("filter by model (exact)", L.search(model="flux-2-klein-4b-fp8.safetensors")["total"] == 1 and L.search(model="flux")["total"] == 0)
    check("filter by lora", L.search(lora="kubakub_style.safetensors")["total"] == 2)
    check("sort by name", [i["name"] for i in L.search(sort="name")["items"]][0] == "a1111.png")
    L.tag(ids[3], "keep")
    check("tags: added, searched, filtered", L.row(ids[3])["tags"] == ["keep"] and L.search(tag="keep")["total"] == 1 and L.search("keep")["total"] == 1)
    L.tag(ids[3], "keep", on=False)
    check("tags: removed", L.search(tag="keep")["total"] == 0)
    fc = L.facets()
    check("facets: models, loras, counts", fc["count"] == 5 and fc["loras"][0] == {"name": "kubakub_style.safetensors", "count": 2}
          and any(m["name"] == "realisticVision" for m in fc["models"]), fc)

    # the path guard
    p_out = png(os.path.join(outside, "secret.png"), prompt=CLASSIC)
    check("a file outside the allowed folders is not indexed", L.add(p_out) is None)
    check("no escape with ..", L.add(os.path.join(out, "..", "elsewhere", "secret.png")) is None)
    check("not a picture, video or sound", L.add(__file__) is None)
    try:
        L.add_root(os.path.join(tmp, "nope"))
        check("a missing folder is refused", False)
    except ValueError:
        check("a missing folder is refused", True)
    try:
        L.add_root(os.path.abspath(os.sep))
        check("a whole drive is refused", False)
    except ValueError:
        check("a whole drive is refused", True)

    # an indexed folder: read in place, named by its tag, again = new and gone files
    for i in range(3):
        png(os.path.join(extra, f"render_{i}.png"), prompt=CLASSIC)
    os.makedirs(os.path.join(extra, "sub"))
    png(os.path.join(extra, "sub", "deep.png"))
    open(os.path.join(extra, "notes.txt"), "w").write("x")
    root = L.add_root(extra)
    res = L.add_folder(root, ["renders"])
    check("folder: every picture, deep, not the text", res["total"] == 4 and L.search(tag="renders")["total"] == 4, res)
    check("folder files have no loader source (outside input/output)", L.search(tag="renders")["items"][0]["source"] is None)
    check("folder files are allowed now", L.allowed(os.path.join(extra, "render_0.png")))
    os.remove(os.path.join(extra, "render_0.png"))
    png(os.path.join(extra, "render_9.png"))
    res = L.add_folder(root, ["renders"])
    check("folder again: gone ones dropped, new ones in", L.search(tag="renders")["total"] == 4
          and not L.search("render_0")["total"] and L.search("render_9")["total"] == 1)
    for i in range(20, 25):
        png(os.path.join(extra, f"late_{i}.png"))
    res = L.add_folder(root, ["renders"], limit=2)
    check("cap on a big folder: says how many are left", res["capped"] and res["left"] == 3, res)
    runs = [L.add_folder(root, ["renders"], limit=2) for _ in range(2)]
    check("again = the next files, not the same ones (indexed ones do not count)",
          runs[0]["left"] == 1 and not runs[1]["capped"] and L.search("late")["total"] == 5, runs)
    for i in range(20, 25):
        os.remove(os.path.join(extra, f"late_{i}.png"))
    # an exported frame sequence is one entry, and frames indexed one by one by an older version make room
    seq = os.path.join(extra, "a_png")
    os.makedirs(seq)
    for i in range(40):
        png(os.path.join(seq, f"show_{i:06d}.png"))
    one, own = L.add(os.path.join(seq, "show_000007.png"), ["renders"]), L.add(os.path.join(seq, "show_000008.png"), ["renders", "best"])
    res = L.add_folder(root, ["renders"], limit=3)
    first = [r for r in L.search("show", sort="name")["items"] if r["frames"]]
    check("a numbered sequence is one entry, its first frame, with its length", res["sequences"] == 1 and not res["capped"]
          and [(r["name"], r["frames"]) for r in first] == [("show_000000.png", 40)], (res, first))
    check("... its other frames go, one with a tag of its own stays", L.row(one) is None and L.row(own) is not None)
    shutil.rmtree(seq)
    # what cannot be read is said, with the reason, and does not stop the rest
    png(os.path.join(extra, "broken.png"))
    real_describe = lib.describe
    lib.describe = lambda p: (_ for _ in ()).throw(OSError("cannot open it")) if p.endswith("broken.png") else real_describe(p)
    try:
        res = L.add_folder(root, ["renders"])
    finally:
        lib.describe = real_describe
    check("a file that cannot be read is named with its reason", res["skipped"] == 1 and res["reasons"] == ["broken.png: cannot open it"], res)
    os.remove(os.path.join(extra, "broken.png"))
    # seeds go to 2^64 - 1, sqlite's integers only to 2^63 - 1
    big = 2 ** 64 - 1
    p_big = png(os.path.join(extra, "big.png"), prompt={**CLASSIC, "3": {**CLASSIC["3"], "inputs": {**CLASSIC["3"]["inputs"], "seed": big}}})
    fid = L.add(p_big)
    check("a very big seed: indexed, exact", fid is not None and L.row(fid)["seed"] == big and "seed_text" not in L.row(fid), fid and L.row(fid)["seed"])
    os.remove(p_big)
    L.add_folder(root, ["renders"])
    # one added folder inside another: forgetting the inner one keeps what the outer one still holds
    sub = L.add_root(os.path.join(extra, "sub"))
    before = L.search()["total"]
    check("forgetting a folder inside another added one keeps its files", L.remove_root(sub) == 0 and L.search()["total"] == before)
    # indexing never looks at the disk for the rows of other folders
    n_norm, real_norm = [0], lib._norm
    lib._norm = lambda p: (n_norm.__setitem__(0, n_norm[0] + 1), real_norm(p))[1]
    with L.lock, L.con:
        L.con.executemany("INSERT INTO files (path, name, kind, tags) VALUES (?, ?, 'image', '')",
                          [(os.path.join(tmp, "gone", f"{i}.png"), f"{i}.png") for i in range(500)])
    L.add_folder(sub, ["renders"])
    lib._norm = real_norm
    check("indexing a small folder of a big library: no real path worked out per row", n_norm[0] < 60, n_norm)
    check("prune works on them all", L.prune() == 500 and L.search()["total"] == before)
    everyone, others = L.search(limit=500), L.search(limit=500, fixed_only=True)
    check("another computer finds only files in ComfyUI's own folders", 0 < others["total"] < everyone["total"]
          and all(L.is_fixed(r["path"]) for r in others["items"]) and others["total"] == len(others["items"]))
    fx = L.facets(True)
    check("... and no added folders, also in the pick lists", fx["roots"] == [] and fx["count"] == others["total"] and L.facets()["roots"])
    check("forgetting a folder drops its files, keeps the rest", L.remove_root(root) == 4 and L.search()["total"] == 5)
    check("after forgetting, the folder is not allowed", not L.allowed(os.path.join(extra, "render_1.png")))
    os.remove(p_plain)
    check("prune drops gone files", L.prune() == 1 and L.search()["total"] == 4)
    L.close()
    L2 = lib.Library(os.path.join(tmp, "user", "library.db"), {"input": inp, "output": out, "temp": tmpd})
    check("the database keeps everything after a restart", L2.search("moss")["total"] == 1)
    check("the format number is written", L2._schema() == lib.SCHEMA)
    with L2.lock, L2.con:
        L2.con.execute("UPDATE meta SET v = '99' WHERE k = 'schema'")
    L2.close()
    try:
        lib.Library(os.path.join(tmp, "user", "library.db"), {"input": inp})
        check("a library of a newer version is refused, untouched", False)
    except ValueError as e:
        check("a library of a newer version is refused, untouched", "newer version" in str(e), e)

    # a library as 0.7.7 made it (format 1): its rows, tags and folders stay
    import sqlite3
    old_db = os.path.join(tmp, "old.db")
    con = sqlite3.connect(old_db)
    con.executescript("""CREATE TABLE files (id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL,
        name TEXT, kind TEXT, size INTEGER, mtime REAL, added REAL, w INTEGER, h INTEGER, duration REAL,
        positive TEXT, negative TEXT, seed INTEGER, steps INTEGER, cfg REAL, sampler TEXT, scheduler TEXT,
        denoise REAL, models TEXT, loras TEXT, tags TEXT, has_workflow INTEGER, source_app TEXT);
        CREATE TABLE roots (path TEXT PRIMARY KEY, added REAL);
        CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
        INSERT INTO meta VALUES ('schema', '1');
        CREATE VIRTUAL TABLE files_fts USING fts5(name, positive, negative, models, tags, tokenize='unicode61 remove_diacritics 2');""")
    con.execute("INSERT INTO files (id, path, name, kind, positive, seed, models, loras, tags) VALUES (7, ?, 'a.png', 'image', 'old moss', 5, '[]', '[]', 'keep\nshow')",
                (os.path.join(inp, "a1111.png"),))
    con.execute("INSERT INTO files_fts (rowid, name, positive, negative, models, tags) VALUES (7, 'a png', 'old moss', '', '', 'keep show')")
    con.execute("INSERT INTO roots VALUES (?, 1)", (extra,))
    con.commit()
    con.close()
    for turn in ("opened", "opened again"):
        L3 = lib.Library(old_db, {"input": inp})
        r = L3.row(7)
        check(f"an old library {turn}: rows, tags, folders kept, format brought up to date", r["seed"] == 5 and r["tags"] == ["keep", "show"]
              and L3.search("moss")["total"] == 1 and L3.roots() == [extra] and L3._schema() == lib.SCHEMA and r["frames"] is None, r)
        L3.close()

# --- "only from this computer": a tunnel (Colab's cloudflared) also connects from 127.0.0.1
import _pack  # noqa: E402,F401
from kubapack import settings as kst  # noqa: E402
from kubapack.nodes.utils import nodes_library as nl  # noqa: E402


class Request:
    def __init__(self, remote, host="127.0.0.1:8188", **headers):
        from multidict import CIMultiDict
        self.remote, self.headers = remote, CIMultiDict({k.replace("_", "-"): v for k, v in headers.items()})
        if host:
            self.headers["Host"] = host


class FakeLibrary:
    def is_fixed(self, path):
        return path.startswith("output")


share, isdir = r"\\server\share\renders", lib.os.path.isdir      # how a folder of a mapped drive is stored
with tempfile.TemporaryDirectory() as d_:
    L_ = lib.Library(os.path.join(d_, "l.db"), {})
    lib.os.path.isdir = lambda p: p == share or isdir(p)
    try:
        try:
            L_.add_root(share)
            check("a server typed into the folder field is refused", False)
        except ValueError as e:
            check("a server typed into the folder field is refused", "drive letter" in str(e))
        with L_.con:
            L_.con.execute("INSERT INTO roots VALUES (?, 0)", (share,))
        check("a stored folder of a mapped drive can be read again and taken out", L_.add_root(share) == share
              and L_.remove_root(share) == 0 and L_.roots() == [])
    finally:
        lib.os.path.isdir = isdir
        L_.close()

keep, nl._library = nl._library, lambda: FakeLibrary()
mine, added = {"path": "output/a.png", "name": "a.png"}, {"path": "private/b.png", "name": "b.png"}
check("this computer sees every file and its path", nl._shown(mine, True) == mine and nl._shown(added, True) == added)
check("another computer sees no added file, and no path", nl._shown(added, False) is None
      and nl._shown(mine, False) == {"path": "a.png", "name": "a.png"} and nl._shown(None, False) is None)
nl._library = keep

check("a big seed reaches the browser as text", nl._shown(dict(mine, seed=2 ** 64 - 1), True)["seed"] == str(2 ** 64 - 1)
      and nl._shown(dict(mine, seed=5), True)["seed"] == 5)

real = kst.reachable_from_outside
try:
    kst.reachable_from_outside = lambda: False
    check("this computer may index a folder", nl._local(Request("127.0.0.1")) and nl._local(Request("::1")))
    check("another computer may not", not nl._local(Request("192.168.1.20")))
    check("a tunnel or proxy on this computer may not", not any(nl._local(Request("127.0.0.1", **{h: "203.0.113.9"}))
          for h in ("cf_connecting_ip", "X_Forwarded_For", "x_real_ip", "Forwarded", "CF_RAY")))
    check("the page may be opened as localhost or by number, with or without a port", all(nl._local(Request(r, h)) for r, h in
          (("127.0.0.1", "localhost"), ("127.0.0.1", "LOCALHOST:8188"), ("::1", "[::1]:8188"), ("::1", "[::1]"))))
    check("a page under another name that points here may not", not any(nl._local(Request("127.0.0.1", h))
          for h in ("pages.example.com", "pages.example.com:8188", "127.0.0.1.example.com", "localhost.example.com", "", None)))
    kst.reachable_from_outside = lambda: True
    check("with --listen nobody may, also not from 127.0.0.1", not nl._local(Request("127.0.0.1")))
finally:
    kst.reachable_from_outside = real

print()
print("all library tests passed" if not failures else f"{len(failures)} FAILED: " + ", ".join(failures))
sys.exit(1 if failures else 0)
