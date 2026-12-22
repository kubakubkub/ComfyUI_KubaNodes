"""
The pack's HTTP routes, called with a made-up request (no server runs, nothing listens): what a request from this
computer, from a tunnel and from a page under another name may read, wrong bodies, names that leave ComfyUI's folders.
Run: python_embeded\\python.exe custom_nodes\\ComfyUI_KubaNodes\\tests\\test_routes.py
"""
import asyncio
import json
import os
import shutil
import sys
import tempfile
import types

import numpy as np
from aiohttp import web
from multidict import CIMultiDict

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(PACK)))     # ComfyUI (folder_paths, comfy_api)
sys.path.insert(0, HERE)
sys.path.insert(0, PACK)
for k_ in ("KUBA_REMOTE_PATHS",):
    os.environ.pop(k_, None)

import folder_paths  # noqa: E402

TMP = tempfile.mkdtemp(prefix="kkd_routes_")
DIRS = {k: os.path.join(TMP, k) for k in ("input", "output", "temp", "user", "private")}
for d_ in DIRS.values():
    os.makedirs(d_)
folder_paths.set_input_directory(DIRS["input"])
folder_paths.set_output_directory(DIRS["output"])
folder_paths.set_temp_directory(DIRS["temp"])
folder_paths.set_user_directory(DIRS["user"])

TABLE = web.RouteTableDef()                    # the nodes put their routes here instead of on a running ComfyUI
server = types.ModuleType("server")
server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=TABLE))
sys.modules["server"] = server

import _pack  # noqa: E402,F401
import settings as kst  # noqa: E402
from kubapack.nodes.director import nodes_director as nd  # noqa: E402
from kubapack.nodes.from_renders import nodes_passes  # noqa: E402,F401
from kubapack.nodes.master import nodes_master  # noqa: E402,F401
from kubapack.nodes.motion import nodes_track  # noqa: E402,F401
from kubapack.nodes.shader import nodes_shader as nsh  # noqa: E402
from kubapack.nodes.utils import nodes_library as nl  # noqa: E402
from kubakub import exr, imio  # noqa: E402

failed = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        failed.append(name)


ROUTES = {(r.method, r.path): r.handler for r in TABLE}
HERE_ = {"Host": "127.0.0.1:8188"}
TUNNEL = {"Host": "127.0.0.1:8188", "X-Forwarded-For": "203.0.113.9"}
OTHER_NAME = {"Host": "pages.example.com:8188"}


class Field:
    def __init__(self, name, data, filename=None):
        self.name, self.data, self.filename = name, data, filename

    async def text(self):
        return self.data.decode()

    async def read_chunk(self, n):
        out, self.data = self.data[:n], self.data[n:]
        return out


class Request:
    def __init__(self, body=None, headers=None, query=None, fields=()):
        self.body, self.headers, self.remote = body, CIMultiDict(headers or HERE_), "127.0.0.1"
        self.query = query or {}
        self.rel_url = types.SimpleNamespace(query=self.query)
        self.fields = list(fields)

    async def json(self):
        return json.loads(self.body) if isinstance(self.body, str) else json.loads(json.dumps(self.body))

    async def multipart(self):
        async def following():
            return self.fields.pop(0) if self.fields else None
        return types.SimpleNamespace(next=following)


def call(path, body=None, method="POST", **kw):
    """-> (status, the answer as a dict, or the response when it is a file)"""
    r = asyncio.run(ROUTES[(method, path)](Request(body, **kw)))
    if isinstance(r, web.FileResponse) or r.content_type != "application/json":
        return r.status, r
    return r.status, json.loads(r.text)


def clip(folder, name):
    """A tiny real video (mp4), written with the pack's own ffmpeg."""
    import subprocess
    from kubakub.director import media as md
    p = os.path.join(folder, name)
    subprocess.run([md.ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "32x16", "-r", "10", "-i", "-",
                    "-pix_fmt", "yuv420p", p], input=np.zeros((5, 16, 32, 3), np.uint8).tobytes(), check=True)
    return p


real_outside = kst.reachable_from_outside
kst.reachable_from_outside = lambda: False
try:
    mine, secret = clip(DIRS["input"], "a.mp4"), clip(DIRS["private"], "b.mp4").replace("\\", "/")
    picture = os.path.join(DIRS["private"], "p.png")
    imio.imwrite(picture, np.zeros((8, 8, 3), np.uint8))
    by_path = "path:" + secret

    # ---------------------------------------------------------------------------------------- director: media
    M = "/kubakub/director/media"
    code, got = call(M, {"source": "file:a.mp4"})
    check("media: a clip in input gives its size and a playable copy", code == 200 and got["info"]["w"] == 32
          and os.path.isfile(os.path.join(DIRS["temp"], "kuba_director", "proxies", got["proxy"]["filename"])), str(got))
    check("media: a linked clip, asked from this computer", call(M, {"source": by_path})[0] == 200)
    for who, h in (("a tunnel", TUNNEL), ("a page under another name", OTHER_NAME)):
        code, got = call(M, {"source": by_path}, headers=h)
        check(f"media: {who} may not name a path, and is told how to allow it", code == 403 and "remote_paths" in got["error"], str(got))
        check(f"media: {who} may play a clip of the input folder", call(M, {"source": "file:a.mp4"}, headers=h)[0] == 200)
    os.environ["KUBA_REMOTE_PATHS"] = "on"
    check("media: remote_paths = on allows it", call(M, {"source": by_path}, headers=TUNNEL)[0] == 200)
    os.environ.pop("KUBA_REMOTE_PATHS")
    kst.reachable_from_outside = lambda: True
    check("media: with --listen no path, also not from here", call(M, {"source": by_path})[0] == 403)
    kst.reachable_from_outside = lambda: False
    for bad in ("file:../private/b.mp4", "file:" + secret, "file:gone.mp4", "", "output:../private/b.mp4", r"path:\\server\share\b.mp4"):
        check(f"media: not found: {bad[:24]}", call(M, {"source": bad})[0] == 404)

    # ---------------------------------------------------------------------------------------- director: relight
    RL = "/kubakub/director/relight"
    check("relight: before a run it says what to do", call(RL, {"node": "7"})[0] == 409)
    asked = []
    keep = nd._preview_light
    nd._preview_light = lambda uid, last, doc, *a: (asked.append(doc), ({"filename": "x.png"}, "done"))[1]
    nd._LAST["7"] = {"scene": {"folder": TMP}, "W": 32, "H": 16}
    layer = {"kind": "image", "source": "file:a.mp4"}
    docs = {"a layer source": [dict(layer, source=by_path)],
            "one piece of a video layer": [dict(layer, media={"segments": [{"file": ""}, {"file": by_path}]})],
            "the HDRI of a light": [{"kind": "light", "light": {"hdri_file": picture}}]}
    for what, layers in docs.items():
        check(f"relight: from this computer {what} may be a path", call(RL, {"node": "7", "doc": {"layers": layers}})[0] == 200)
        check(f"relight: from a tunnel {what} may not", call(RL, {"node": "7", "doc": {"layers": layers}}, headers=TUNNEL)[0] == 403)
    n = len(asked)
    check("relight: without paths a tunnel gets its preview", call(RL, {"node": "7", "doc": {"layers": [layer]}}, headers=TUNNEL)[0] == 200
          and len(asked) == n + 1)
    code, got = call(RL, {"node": "7", "doc": {"layers": [{"light": {"hdri_file": r"\\server\share\a.hdr"}}]}})
    check("relight: an HDRI on a server is refused", code == 400 and len(asked) == n + 1, str(got))
    nd._preview_light = keep

    # ------------------------------------------------------------------------ director: projection mask, level, cutout
    PM = "/kubakub/director/pmask"
    imio.imwrite(os.path.join(DIRS["input"], "m.png"), np.full((16, 32), 255, np.uint8))
    check("projection mask: before a run it says what to do", call(PM, {"node": "8"})[0] == 409)
    code, got = call(PM, {"node": "7", "pm": {"source": "file:m.png"}, "pw": 16, "ph": 8})
    check("projection mask: a picture of the input folder", code == 200 and got["image"]["filename"].endswith(".png"), str(got))
    check("projection mask: a path only from this computer", call(PM, {"node": "7", "pm": {"source": "path:" + picture}})[0] == 200
          and call(PM, {"node": "7", "pm": {"source": "path:" + picture}}, headers=TUNNEL)[0] == 403)
    check("level: a sound that is not there", call("/kubakub/director/level", {"file": "../private/b.mp4"})[0] == 404)
    BG = "/kubakub/director/remove_bg"
    for ref in ({"type": "input", "filename": "../private/p.png"}, {"type": "input", "subfolder": DIRS["private"], "filename": "p.png"},
                {"type": "temp", "filename": r"\\server\share\p.png"}, {}):
        check("remove background: only pictures of ComfyUI's folders", call(BG, {"image": ref})[0] == 404, str(ref))

    # ---------------------------------------------------------------------------------------- render passes
    exr.write(os.path.join(DIRS["private"], "r.exr"), {"R": np.zeros((4, 4), np.float32)})
    LY = "/kubakub/render_passes/layers"
    check("render passes: layers of a file on this computer", call(LY, {"path": os.path.join(DIRS["private"], "r.exr")})[1]["layers"] != [])
    got = call(LY, {"path": os.path.join(DIRS["private"], "r.exr")}, headers=TUNNEL)[1]
    check("render passes: not through a tunnel, with a note", got["layers"] == [] and "remote_paths" in got["note"], str(got))

    # ---------------------------------------------------------------------------------------- master timeline
    UP = "/kubakub/master/upload"
    code, got = call(UP, fields=[Field("folder", b"../../private"), Field("file", b"abc", "../../evil.png")])
    check("upload: the file lands in input/kuba_director, whatever its name says", code == 200
          and got["name"] == "kuba_director/private/evil.png" and os.path.isfile(os.path.join(DIRS["input"], *got["name"].split("/"))), str(got))
    check("upload: the same file again is not copied", call(UP, fields=[Field("folder", b"private"), Field("file", b"abc", "evil.png")])[1]["name"]
          == got["name"])
    check("upload: other content gets its own name", call(UP, fields=[Field("folder", b"private"), Field("file", b"abd", "evil.png")])[1]["name"]
          == "kuba_director/private/evil (1).png")
    check("upload: not a type the timeline uses", call(UP, fields=[Field("file", b"abc", "x.exe")])[0] == 400)
    check("upload: no file", call(UP)[0] == 400)
    check("upload: no half files left", not [f for _, _, fs in os.walk(DIRS["input"]) for f in fs if f.endswith(".part")])
    WV = "/kubakub/master/wave"
    check("wave: a clip of the input folder", call(WV, {"source": "file:a.mp4"})[0] == 200)
    check("wave: not outside it", call(WV, {"source": "file:../private/b.mp4"})[0] == 404)
    check("outputs: a list", call("/kubakub/master/outputs", method="GET")[1] == {"files": [], "total": 0})

    # ---------------------------------------------------------------------------------------- library
    FO = "/kubakub/library/folder"
    for h in (TUNNEL, OTHER_NAME):
        check("library: a folder is added only from this computer", call(FO, {"path": DIRS["private"]}, headers=h)[0] == 403)
    check("library: not a folder", call(FO, {"path": os.path.join(TMP, "gone")})[0] == 400)
    code, got = call(FO, {"path": f'"{DIRS["private"]}"'})
    check("library: a folder pasted with quotes", code == 200 and got["added"] == 2, str(got))
    items = call("/kubakub/library/search", method="GET")[1]["items"]
    fid = next(i["id"] for i in items if i["name"] == "p.png")
    check("library: this computer sees the added files", len(items) == 2 and os.path.isfile(items[0]["path"]))
    check("library: a tunnel does not", call("/kubakub/library/search", method="GET", headers=TUNNEL)[1]["items"] == []
          and call("/kubakub/library/file", method="GET", query={"id": str(fid)}, headers=TUNNEL)[0] == 404)
    TI = "/kubakub/library/to_input"
    check("library: nor can it copy one to input", call(TI, {"id": fid}, headers=TUNNEL)[0] == 404)
    code, got = call(TI, {"id": fid})
    check("library: to input", code == 200 and got["source"] == "file:kuba_director/p.png"
          and os.path.isfile(os.path.join(DIRS["input"], "kuba_director", "p.png")), str(got))
    got = call("/kubakub/library/add", {"files": [{"type": "output", "subfolder": "..", "filename": "private/p.png"},
                                                  {"type": "output", "filename": picture}], "sources": ["file:../private/p.png"]})[1]
    check("library: only ComfyUI's own files are added by name", got["ids"] == [], str(got))
    check("library: forgetting a folder leaves the files on disk", call("/kubakub/library/forget", {"path": DIRS["private"]})[1]["removed"] == 2
          and os.path.isfile(picture))
    check("library: reveal only from this computer", call("/kubakub/library/reveal", {"id": fid}, headers=TUNNEL)[0] == 403)

    # ---------------------------------------------------------------------------------------- shader presets
    SV, DE = "/kubakub/shader/save", "/kubakub/shader/delete"
    code_ = "void mainImage(out vec4 c, in vec2 p) { c = vec4(1.0); }"
    got = call(SV, {"name": "../../evil", "code": code_})[1]
    folder = nsh.st.USER_DIR
    files = [os.path.join(r, f) for r, _, fs in os.walk(TMP) for f in fs if f.endswith(".glsl")]
    check("shader: a preset is saved in the user folder only", all(os.path.dirname(f) == folder for f in files)
          and ("error" in got or len(files) == 1), f"{got} {files}")
    got = call(SV, {"name": "my test look", "code": code_})[1]
    check("shader: save as my preset", "name" in got and os.path.isfile(os.path.join(folder, "my_test_look.glsl")), str(got))
    builtin = next(iter(n for n in nsh.st.presets() if n != got.get("name")))
    check("shader: a built-in preset cannot be deleted", "error" in call(DE, {"name": builtin})[1])
    check("shader: delete my preset", call(DE, {"name": got.get("name")})[1] == {"ok": True}
          and not os.path.isfile(os.path.join(folder, "my_test_look.glsl")))
    check("shader: no such preset picture", call("/kubakub/shader/preview", method="GET", query={"name": "../../x"})[0] == 404)

    # ---------------------------------------------------------------------------------------- every POST route
    import logging
    logging.disable(logging.CRITICAL)                 # the routes log what they refuse
    seen = set()
    for (method, path), _h in sorted(ROUTES.items()):
        if method != "POST" or path == UP:
            continue
        for body in ("{", "[]", "null", "{}"):
            try:
                r = asyncio.run(ROUTES[(method, path)](Request(body)))
                ok = r.status in (200, 400, 403, 404, 409, 422, 500)
            except Exception as e:  # noqa: BLE001
                ok = False
                check(f"{path}: an odd body gets an answer", False, f"{body}: {type(e).__name__}: {e}")
        seen.add(path)
    check("every POST route answers odd bodies", len(seen) >= 14, str(len(seen)))
    nl._library().close()
finally:
    kst.reachable_from_outside = real_outside
    shutil.rmtree(TMP, ignore_errors=True)

print("all route tests passed" if not failed else f"{len(failed)} FAILED: {failed}")
sys.stdout.flush()
os._exit(1 if failed else 0)                          # the thread pools of the routes are not waited for
