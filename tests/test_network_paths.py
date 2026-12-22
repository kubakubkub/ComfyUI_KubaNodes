"""
No node and no route contacts a server that a workflow, a picture or a 3D file names (kubakub/save_paths.py): every
file call of Python that names the invented server is recorded here and refused, so nothing is sent.
Run: python_embeded\\python.exe custom_nodes\\ComfyUI_KubaNodes\\tests\\test_network_paths.py
"""
import base64
import builtins
import json
import ntpath
import os
import re
import shutil
import struct
import sys
import tempfile

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(PACK)))     # ComfyUI (folder_paths, comfy_api)
sys.path.insert(0, HERE)
sys.path.insert(0, PACK)

import folder_paths  # noqa: E402

TMP = tempfile.mkdtemp(prefix="kkd_net_")
IN, OUT = os.path.join(TMP, "input"), os.path.join(TMP, "output")
for d_ in (IN, OUT, os.path.join(TMP, "model", "tex"), os.path.join(TMP, "temp")):
    os.makedirs(d_)
folder_paths.set_input_directory(IN)
folder_paths.set_output_directory(OUT)
folder_paths.set_temp_directory(os.path.join(TMP, "temp"))

import _pack  # noqa: E402,F401
from kubapack.nodes.director import nodes_director as nd  # noqa: E402
from kubapack.nodes.generate import nodes_versions as nv  # noqa: E402
from kubapack.nodes.scene3d import nodes_align3d as al  # noqa: E402
from kubapack.nodes.utils import batch_image_loader_Kub as bil  # noqa: E402
from kubakub import library as lib, master as ms, model_files, save_paths as sp, versions as vs  # noqa: E402

failed = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        failed.append(name)


HOST, hits = "kuba-test.invalid", []


def guard(mod, name):
    old = getattr(mod, name)

    def f(p, *a, **k):
        if HOST in str(p):
            hits.append(f"{name}({p})")
            if name in ("isfile", "isdir", "exists"):
                return False
            raise OSError(2, "no network in a test", str(p))
        return old(p, *a, **k)
    setattr(mod, name, f)


if os.name == "nt":
    for n_ in ("isfile", "isdir", "exists", "_getfinalpathname"):
        guard(ntpath, n_)
for n_ in ("stat", "lstat", "listdir", "scandir"):
    guard(os, n_)
guard(builtins, "open")

U = r"\\%s\share\a" % HOST
os.path.isfile(U)
check("the recorder of this test works", len(hits) == 1)


def quiet(name, fn):
    hits.clear()
    try:
        fn()
    except Exception as e:  # noqa: BLE001      refusing with a message is fine
        name += f" ({type(e).__name__})"
    check("no contact: " + name, not hits, "; ".join(hits[:2]))


F = U.replace("\\", "/")
L = lib.Library(os.path.join(TMP, "lib.db"), {"input": IN, "output": OUT})
os.environ["KUBA_TEST_SHARE"] = U
for u in (U, F):
    quiet("director video, input", lambda: nd._source_video("file:" + u + ".mp4"))
    quiet("director video, output", lambda: nd._source_video("output:" + u + ".mp4"))
    quiet("director video by path", lambda: nd._source_video("path:" + u + ".mp4"))
    quiet("director picture", lambda: nd._load_input_file(u + ".png"))
    quiet("director loudness", lambda: nd.level_of(u + ".wav"))
    quiet("director sound bands", lambda: nd.sound_of(u + ".wav"))
    quiet("director timeline sound", lambda: nd.timeline_audio({"timeline": {"audio": {"file": u + ".wav"}, "duration": 1}, "layers": []}))
    quiet("director file stamps", lambda: nd.file_stamps({"timeline": {"audio": {"file": u + ".wav"}}, "projection_mask": {"source": "file:" + u},
                                                          "layers": [{"source": "file:" + u + ".png", "media": {"segments": [{"file": u + ".mp4"}]}}]}))
    quiet("director HDRI stamps", lambda: nd._hdri_stamps({"layers": [{"light": {"hdri_file": u + ".hdr"}}]}))
    quiet("master timeline source", lambda: ms.resolve("file:" + u + ".mp4", IN, OUT))
    quiet("versions [reference]", lambda: vs.parse_sheet("[reference]\n" + u + ".png"))
    quiet("versions [image]", lambda: vs.parse_sheet("[image]\n" + u + ".png"))
    quiet("versions LoRA", lambda: nv._with_lora(object(), u + ".safetensors", 1.0))
    quiet("library: add a folder", lambda: L.add_root(u))
    quiet("library: remove a folder", lambda: L.remove_root(u))
    quiet("load images from dir", lambda: bil.LoadImagesFromDirWithNames().load_images(u))
    quiet("load images from dir, state", lambda: bil.LoadImagesFromDirWithNames.IS_CHANGED(directory=u, skip_existing_in=u))
quiet("a network path behind a %VARIABLE%", lambda: sp.typed("%KUBA_TEST_SHARE%"))

picks = os.path.join(TMP, "picks")
os.makedirs(picks)
meta = PngInfo()
meta.add_text("prompt", json.dumps({"1": {"class_type": "KUBA_Versions", "inputs": {}}, "2": {
    "class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": U}}}))
Image.new("RGB", (8, 8)).save(os.path.join(picks, "a_00001_.png"), pnginfo=meta)
quiet("a picked picture whose workflow saved to a server", lambda: vs.read_recipe(os.path.join(picks, "a_00001_.png"), OUT))

# a 3D file that names files elsewhere: neither a server nor another folder of this computer is opened
Image.new("RGB", (4, 4), (255, 0, 0)).save(os.path.join(TMP, "model", "tex", "red.png"))
Image.new("RGB", (4, 4), (0, 255, 0)).save(os.path.join(TMP, "outside.png"))


def obj(texture, mtl="m.mtl"):
    d = os.path.join(TMP, "model")
    with open(os.path.join(d, "m.mtl"), "w") as f:
        f.write(f"newmtl a\nmap_Kd {texture}\n")
    with open(os.path.join(d, "m.obj"), "w") as f:
        f.write(f"mtllib {mtl}\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl a\nf 1/1 2/2 3/3\n")
    return os.path.join(d, "m.obj")


def gltf(uri):
    b = struct.pack("<9f3H", 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 2)
    g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
         "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}], "textures": [{"source": 0}],
         "images": [{"uri": uri}],
         "buffers": [{"byteLength": len(b), "uri": "data:application/octet-stream;base64," + base64.b64encode(b).decode()}],
         "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
         "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
                       {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}]}
    p = os.path.join(TMP, "model", "m.gltf")
    with open(p, "w") as f:
        json.dump(g, f)
    return p


def colour(path):
    """The first pixel of the picture the loaded model wears, or None; and what was left out."""
    scene, _v, f = al._load(path, "model_file")
    mat = getattr(al._parts(scene)[0].visual, "material", None)
    img = getattr(mat, "image", None) or getattr(mat, "baseColorTexture", None)
    return (tuple(img.convert("RGB").getpixel((0, 0))) if img is not None and len(f) == 1 else None), model_files.left_out(scene)


quiet("an .obj with its materials on a server", lambda: al._load(obj("tex/red.png", U + ".mtl"), "model_file"))
quiet("an .obj with a texture on a server", lambda: al._load(obj(U + ".png"), "model_file"))
quiet("a .gltf with a picture on a server", lambda: al._load(gltf(U + ".png"), "model_file"))
got, note = colour(obj("tex/red.png"))
check("a texture in a folder below the model is read", got == (255, 0, 0) and not note, f"{got} {note}")
got, note = colour(gltf("tex/red.png"))
check("a .gltf picture below the model is read", got == (255, 0, 0) and not note, f"{got} {note}")
os.makedirs(os.path.join(TMP, "textures"))
Image.new("RGB", (4, 4), (0, 0, 255)).save(os.path.join(TMP, "textures", "blue.png"))
for make in (obj, gltf):
    got, note = colour(make("../textures/blue.png"))
    check("a texture in a folder beside the model's is read", got == (0, 0, 255) and not note, f"{make.__name__} {got} {note}")
for name in ("../outside.png", os.path.join(TMP, "outside.png"), "../textures/../outside.png", "../textures/../../outside.png"):
    for make in (obj, gltf):
        got, note = colour(make(name))
        check("a texture outside the model's folder is left out, and the report says so",
              got != (0, 255, 0) and len(note) == 1 and "outside.png" in note[0], f"{make.__name__} {got} {note}")
shutil.copy(os.path.join(TMP, "model", "tex", "red.png"), os.path.join(TMP, "model", "beside.png"))
got, note = colour(obj(os.path.join(TMP, "old place", "beside.png")))
check("a texture named by its old place is found beside the model", got == (255, 0, 0) and not note, f"{got} {note}")

# the one helper
with open(os.path.join(IN, "a.png"), "wb") as f:
    f.write(b"x")
os.makedirs(os.path.join(IN, "sub"))
os.makedirs(os.path.join(TMP, "input2"))
shutil.copy(os.path.join(IN, "a.png"), os.path.join(TMP, "input2", "b.png"))
check("inside: a file of the folder", sp.inside(IN, "a.png") == os.path.realpath(os.path.join(IN, "a.png"))
      and sp.inside(IN, "sub/../a.png") == sp.inside(IN, "a.png"))
check("inside: nothing else", all(sp.inside(IN, n) is None for n in
      ("", None, "sub", ".", "gone.png", "../input2/b.png", os.path.join(TMP, "input2", "b.png"), U, F, "a\0.png")))
check("inside: a file still to be written", sp.inside(OUT, "x/y", exists=False) == os.path.join(os.path.realpath(OUT), "x", "y")
      and sp.inside(OUT, "../y", exists=False) is None)

# one place for the rule: nobody compares the starts of paths on their own again
own = re.compile(r"startswith\([^)\n]*os\.sep|startswith\(\"\\\\\\\\")
for top in ("nodes", "kubakub"):
    for root, _, files in os.walk(os.path.join(PACK, top)):
        for fn in files:
            if fn.endswith(".py") and fn != "save_paths.py":
                with open(os.path.join(root, fn), encoding="utf-8") as f:
                    bad = [i for i, ln in enumerate(f, 1) if own.search(ln)]
                if bad:
                    check(f"{fn} uses save_paths for 'inside this folder' / 'network path'", False, f"lines {bad}")

L.close()
shutil.rmtree(TMP, ignore_errors=True)
print("all network path tests passed" if not failed else f"{len(failed)} FAILED: {failed}")
sys.exit(1 if failed else 0)
