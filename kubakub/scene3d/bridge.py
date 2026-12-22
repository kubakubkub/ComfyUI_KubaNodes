"""
bridge.py

Runs blender_export.py in a headless Blender (a worker that stays open, or a one-off subprocess) and caches the
result per (file, size, mtime, camera, resolution, frame, script version, files the job reads). Blender is never
imported into ComfyUI's Python. Results are written to a staging folder and renamed into place, so two ComfyUI
processes can share one cache folder. purge() keeps the cache under a size cap (least recently used first).
No ComfyUI imports (tests/test_scene3d.py, tests/test_scene_cache.py).
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
import weakref

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "blender_export.py")
SCRIPTS = (SCRIPT, os.path.join(HERE, "autocam.py"))      # what runs inside Blender: a change is a new cache key
FORMATS = (".blend", ".fbx", ".obj", ".abc", ".glb", ".gltf", ".stl", ".ply", ".usd", ".usda", ".usdc", ".usdz")
STAGE = ".part-"                                      # marks a folder / file that is still being written


def _pack_settings():
    """The pack's settings.py (kubakub.ini [settings]); loaded by path when this module is imported on its own."""
    try:
        from ... import settings
        return settings
    except ImportError:
        import importlib.util
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "settings.py")
        spec = importlib.util.spec_from_file_location("kubakub_pack_settings", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


kst = _pack_settings()


def _save_paths():
    """kubakub/save_paths.py; loaded by path when this module is imported on its own."""
    try:
        from .. import save_paths
        return save_paths
    except ImportError:
        import importlib.util
        p = os.path.join(HERE, "..", "save_paths.py")
        spec = importlib.util.spec_from_file_location("kubakub_save_paths", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


sp = _save_paths()


def _in_comfy_folders(path) -> bool:
    """The path lies in a folder a request can put files into (ComfyUI's input, output, temp, user)."""
    try:
        import folder_paths
        roots = [folder_paths.get_input_directory(), folder_paths.get_output_directory(), folder_paths.get_temp_directory(),
                 folder_paths.get_user_directory()]
    except Exception:  # noqa: BLE001      no ComfyUI here (the tests)
        return False
    return any(sp.within(path, r) for r in roots if r)


def _installed_blender(exe) -> bool:
    """A Blender this computer's owner chose: in Program Files (only an administrator writes there), the one in
    kubakub.ini, or the one on PATH. Links are followed first."""
    real = os.path.normcase(os.path.realpath(exe))
    for root in (os.environ.get("ProgramFiles", ""), os.environ.get("ProgramFiles(x86)", "")) if os.name == "nt" else ():
        if root and sp.within(real, root):
            return True
    own = kst.get("blender", "").strip().strip('"')
    if own and os.path.isdir(own):
        own = os.path.join(own, "blender.exe" if os.name == "nt" else "blender")
    return any(p and os.path.normcase(os.path.realpath(p)) == real for p in (own, shutil.which("blender")))


def find_blender(explicit: str = "") -> str:
    """Explicit path, setting blender (kubakub.ini), the newest 'Blender Foundation' install, or blender on PATH."""
    for i, cand in enumerate((explicit.strip().strip('"'), kst.get("blender", "").strip().strip('"'))):
        if cand:
            if i == 0:          # typed into a node, so it can come from a stranger's workflow: only a local blender
                name = os.path.basename(cand.replace("\\", "/").rstrip("/")).lower()
                if sp.is_network(cand):
                    raise ValueError("blender_path: a network path is not started from a node. "
                                     "Set  blender = ...  in kubakub.ini [settings] instead.")
                if not os.path.isabs(cand):
                    raise ValueError(f"blender_path: '{cand}' is not the full path to blender.exe. "
                                     "Set  blender = ...  in kubakub.ini [settings] instead.")
                if kst.reachable_from_outside() or _in_comfy_folders(cand):
                    raise ValueError("blender_path: a program is not started from a node while ComfyUI answers other "
                                     "computers (--listen), and never from ComfyUI's own input, output, temp or user "
                                     "folders. Set  blender = ...  in kubakub.ini [settings] instead.")
                if not os.path.isdir(cand) and name not in ("blender.exe", "blender"):
                    raise ValueError(f"blender_path: '{cand}' is not blender.exe (or the folder that holds it). "
                                     "Another program is only started from  blender = ...  in kubakub.ini [settings].")
            if os.path.isdir(cand):
                cand = os.path.join(cand, "blender.exe" if os.name == "nt" else "blender")
            if os.path.isfile(cand):
                if i == 0 and not _installed_blender(cand):
                    raise ValueError(f"blender_path: '{cand}' is not an installed Blender (in Program Files or on PATH). "
                                     "Leave the field empty, or set  blender = ...  in kubakub.ini [settings].")
                return cand
            raise FileNotFoundError(f"Blender not found at {cand}")
    roots = [os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", ""),
             os.path.expanduser("~")]
    found = []
    for r in filter(None, roots):
        for exe in glob.glob(os.path.join(r, "Blender Foundation", "Blender*", "blender.exe")):
            m = re.search(r"Blender\s*([\d.]+)", exe)
            ver = tuple(int(x) for x in m.group(1).split(".") if x) if m else (0,)
            found.append((ver, exe))
    if found:
        return max(found)[1]
    exe = shutil.which("blender")
    if exe:
        return exe
    raise FileNotFoundError("Blender not found: install Blender (4.2 or newer), or set blender_path or blender = ... in kubakub.ini [settings]")


def clean_path(path: str) -> str:
    """A path as typed (quotes from 'Copy as path', %VAR%, ~) -> the file path the export uses."""
    return sp.typed(path)


def _file_stamps(obj, out):
    """Size and mtime of every existing file a job dict names (HDRI, projector image, emissive faces)."""
    if isinstance(obj, dict):
        for k in sorted(obj):
            _file_stamps(obj[k], out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _file_stamps(v, out)
    elif isinstance(obj, str) and len(obj) > 3 and ("/" in obj or "\\" in obj):
        try:
            st = os.stat(obj)
            if not os.path.isdir(obj):
                out.append(f"{obj}|{st.st_size}|{st.st_mtime_ns}")
        except (OSError, ValueError):
            pass
    return out


def stamps(files) -> dict:
    """{path: [size, mtime_ns]} of files as they are now ([0, 0] = missing)."""
    out = {}
    for p in files:
        try:
            st = os.stat(p)
            out[p] = [st.st_size, st.st_mtime_ns]
        except (OSError, ValueError):
            out[p] = [0, 0]
    return out


def _linked_file(path, cache_root) -> str:
    """Where the files a scene file links to are noted (one note per version of the scene file)."""
    st = os.stat(path)
    name = hashlib.sha1(f"{os.path.abspath(path).lower()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8", "replace")).hexdigest()[:16]
    return os.path.join(cache_root, LINKED, name + ".json")


def _linked(path, cache_root) -> dict:
    try:
        with open(_linked_file(path, cache_root), encoding="utf-8") as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def note_linked(path, cache_root, folder):
    """Blender wrote linked.json into a job's folder: the files the scene takes its shapes from (linked .blend libraries,
    point caches ...). Noted with the size and time they had when the scene was read for the first time."""
    try:
        with open(os.path.join(folder, "linked.json"), encoding="utf-8") as f:
            now = json.load(f)
        have = _linked(path, cache_root)
        if any(p not in have for p in now):
            os.makedirs(os.path.join(cache_root, LINKED), exist_ok=True)
            write_json(_linked_file(path, cache_root), {**now, **have})
    except (OSError, ValueError, TypeError):
        pass


def linked_changes(path, cache_root) -> str:
    """The linked files of a scene that were edited since it was first read, with what they are now ("" = none): part
    of the cache key, so an edited library is exported again although the scene file is the same."""
    have = _linked(path, cache_root)
    now = {p: v for p, v in stamps(have).items() if v != have[p]}
    return json.dumps(now, sort_keys=True) if now else ""


def scene_stamp(path, cache_root) -> list:
    """What a loaded scene stands for: the scene file and its linked files as they are now (a serving Blender loads
    the scene again when this changed)."""
    st = os.stat(path)
    return [st.st_size, st.st_mtime_ns, linked_changes(path, cache_root)]


def cache_key(path: str, camera: str, width: int, height: int, frame: int, unit_scale: float = 1.0,
              view: dict | None = None, views: list | None = None, relight: dict | None = None,
              projector: dict | None = None, surroundings: dict | None = None, live_camera: dict | None = None, linked: str = "") -> str:
    """linked: linked_changes() of the scene file."""
    st = os.stat(path)
    h = hashlib.sha1()
    for part in (os.path.abspath(path).lower(), st.st_size, st.st_mtime_ns, camera, width, height, frame,
                 unit_scale, json.dumps(view, sort_keys=True) if view else "",
                 json.dumps(views, sort_keys=True) if views else "",
                 json.dumps(relight, sort_keys=True) if relight else "", *(os.stat(f).st_mtime_ns for f in SCRIPTS)):
        h.update(str(part).encode("utf-8", "replace") + b"|")
    if projector:                                         # kubakub projector: another camera on the same file
        h.update(json.dumps(projector, sort_keys=True).encode("utf-8", "replace") + b"|")
    for s in _file_stamps(relight, []) if relight else ():     # an edited HDRI is a new job
        h.update(s.encode("utf-8", "replace") + b"|")
    if live_camera:                                       # the view sent by the open 3D app (live.py)
        h.update(json.dumps(live_camera, sort_keys=True).encode("utf-8", "replace") + b"|")
    if surroundings:                                      # kubakub scene surroundings: the street around the model
        h.update(json.dumps(surroundings, sort_keys=True).encode("utf-8", "replace") + b"|")
        for s in _file_stamps(surroundings, []):
            h.update(s.encode("utf-8", "replace") + b"|")
    if linked:                         # a linked file was edited since the scene was first read
        h.update(linked.encode("utf-8", "replace") + b"|")
    return h.hexdigest()[:16]


_FOLDERS: dict = {}                                   # folder -> [generation, seen present]


def folder_token(folder: str, ok: bool | None = None) -> bytes:
    """
    Fingerprint part for a result folder. Stays the same from 'not made yet' to 'made' (so the run after the first
    one is cached) and changes once when a folder seen before has vanished (ComfyUI emptied temp at a start, or the
    cache cap removed it): then the node runs again instead of handing on a folder that no longer exists.
    """
    ok = os.path.isdir(folder) if ok is None else bool(ok)
    st = _FOLDERS.setdefault(os.path.normcase(os.path.abspath(folder)), [0, False])
    if ok:
        st[1] = True
    elif st[1]:
        st[0], st[1] = st[0] + 1, False
    return f"gen{st[0]}".encode()


def cache_folder(path, cache_root, camera="", width=0, height=0, frame=-1, unit_scale=1.0, view=None, views=None,
                 relight=None, projector=None, surroundings=None, live_camera=None) -> str:
    """Where export() keeps (or finds) the result for these settings."""
    path = clean_path(path)
    cache_root = os.path.abspath(cache_root)      # Blender runs from its own working directory
    stem = re.sub(r"[^\w.\-]+", "_", os.path.splitext(os.path.basename(path))[0])[:40]
    key = cache_key(path, camera, width, height, frame, unit_scale, view, views, relight, projector, surroundings, live_camera,
                    linked=linked_changes(path, cache_root))
    return os.path.join(cache_root, f"{stem}_{key}")


def job_dict(path, out, camera="", width=0, height=0, frame=-1, unit_scale=1.0, view=None, views=None, relight=None,
             projector=None, surroundings=None, live_camera=None, stamp=None):
    """The job file blender_export.py reads (the worker keeps a loaded scene per file / camera / frame / scale).
    stamp: scene_stamp()."""
    return {"file": clean_path(path), "out": out, "camera": camera, "width": int(width), "height": int(height),
            "frame": int(frame), "unit_scale": float(unit_scale), "view": view, "views": views, "relight": relight,
            "projector": projector or None, "surroundings": surroundings or None, "live_camera": live_camera or None,
            "stamp": stamp}


def scene_opts(scene):
    """The export() / cache_folder() arguments a scene (the KUBA_SCENE dict of scene render) carries along: its
    camera, frame, scale and surroundings. A view of that scene passes them all, so none is forgotten."""
    return {"camera": scene.get("camera", ""), "frame": scene.get("frame", -1),
            "unit_scale": scene.get("unit_scale", 1.0), "surroundings": scene.get("surroundings"),
            "live_camera": scene.get("live_camera")}


def done_files(view=None, views=None, relight=None):
    """The files a finished job leaves (written last)."""
    if relight:                                   # a sequence writes its own frame names; relight.json comes last
        return ("relight.json",) if relight.get("frames") else ("relit.png", "relight.json")
    if views:                                     # walkthrough: one folder per camera, scene.json at the end
        return (os.path.join(f"v_{len(views) - 1:04d}", "faceid.npy"), "scene.json")
    return ("scene.json", "faceid.npy")


def touch(path):
    """Mark a cache entry as used (the size cap removes the least recently used first)."""
    try:
        os.utime(path, None)
    except OSError:
        pass


def is_done(folder, files) -> bool:
    return all(os.path.isfile(os.path.join(folder, f)) for f in files)


def publish(stage, final, files=()) -> str:
    """Rename a finished staging folder into place. Another process that got there first wins (same content)."""
    for attempt in range(5):
        if is_done(final, files) if files else os.path.isdir(final):
            shutil.rmtree(stage, ignore_errors=True)
            return final
        try:
            if os.path.isdir(final):              # a half-written folder from a crash
                shutil.rmtree(final, ignore_errors=True)
            os.rename(stage, final)
            return final
        except OSError:
            time.sleep(0.2 * (attempt + 1))       # Windows: a scanner or reader holds a file for a moment
    shutil.copytree(stage, final, dirs_exist_ok=True)
    shutil.rmtree(stage, ignore_errors=True)
    return final


def stage_path(final) -> str:
    return f"{final}{STAGE}{os.getpid()}-{uuid.uuid4().hex[:8]}"


def export(path: str, cache_root: str, camera: str = "", width: int = 0, height: int = 0, frame: int = -1,
           blender: str = "", timeout: int = 900, force: bool = False, unit_scale: float = 1.0,
           view: dict | None = None, views: list | None = None, relight: dict | None = None,
           transient: bool = False, projector: dict | None = None, surroundings: dict | None = None,
           live_camera: dict | None = None):
    """
    -> (folder with scene.json / faceid.npy / ..., cached: bool, blender log tail).
    transient: always render, into a folder of this call's own (the caller moves the files on and deletes it).
    view: {"location": [x, y, z], "look_at": [x, y, z], "lens": mm, "name": str} renders from that camera
    instead of the file's (audience spots; metres after unit_scale). views: a list of such cameras,
    rendered in one Blender session into v_0000, v_0001 ... (walkthroughs). projector: the dict of kubakub projector
    (autocam.py): the projection camera is placed in front of the facade instead of taken from the file.
    surroundings: {"file": footprints .json or a mesh file, "matrix": 4 x 4, "ground": {"centre", "radius"}} from
    kubakub scene surroundings: the street around the model, in the picture but not part of the model
    (surroundings.py). live_camera: the camera the open 3D app sent (live.blender_camera: Blender axes, before
    unit_scale), used instead of the file's.
    """
    path = clean_path(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"scene file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".c4d":
        raise ValueError("Blender cannot read .c4d files: export FBX or Alembic from Cinema 4D")
    if ext not in FORMATS:
        raise ValueError(f"unsupported file type {ext} (supported: {' '.join(FORMATS)})")
    out = cache_folder(path, cache_root, camera, width, height, frame, unit_scale, view, views, relight, projector,
                       surroundings, live_camera)
    done = done_files(view, views, relight)
    if not force and not transient and is_done(out, done):
        touch(out)
        return out, True, ""
    stage = stage_path(out)
    os.makedirs(stage, exist_ok=True)
    try:
        tail = _run_job(job_dict(path, stage, camera, width, height, frame, unit_scale, view, views, relight, projector,
                                 surroundings, live_camera, scene_stamp(path, os.path.abspath(cache_root))), stage, done,
                        blender, timeout)
        note_linked(path, os.path.abspath(cache_root), stage)
        if transient:
            return stage, False, tail
        if force:
            shutil.rmtree(out, ignore_errors=True)
        return publish(stage, out, done), False, tail
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


class JobFailed(RuntimeError):
    """Blender ran the job and reported an error: running the same job again ends the same way."""


class WorkerEnded(RuntimeError):
    """The open Blender is gone (closed, crashed): the job can run in a new one."""


def _no_stop():
    """Called again and again while Blender works; raises when the user pressed Stop. ComfyUI's check is put in here
    by nodes_scene3d.py (this file knows nothing of ComfyUI)."""


check_stop = _no_stop
POLL_S = 0.25                                         # how often a waiting job looks for Stop


def _too_long(timeout):
    return TimeoutError(f"Blender did not finish within {timeout / 60:.0f} minutes and was stopped (what was rendered before "
                        "is kept). Lower the samples or the render size, or check the scene in Blender.")


def blender_cmd(exe, script, args, autoexec=False) -> list:
    return [exe, "-b", "--factory-startup", *([] if autoexec else ["--disable-autoexec"]), "--python", script, "--", *args]


def run_blender_script(exe, script, args, timeout, autoexec=False):
    """Blender in background mode, once: `script` with `args` after "--" -> subprocess.CompletedProcess (stdout and
    stderr as text). autoexec False: the file's own Python scripts never run. subprocess.TimeoutExpired when it takes
    longer than `timeout` s; that and Stop (check_stop) end Blender. No window on Windows."""
    cmd = blender_cmd(exe, script, args, autoexec)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                            creationflags=flags)
    end = time.monotonic() + timeout
    try:
        while True:
            check_stop()
            try:
                out, err = proc.communicate(timeout=POLL_S)
                return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
            except subprocess.TimeoutExpired:
                if time.monotonic() > end:
                    raise subprocess.TimeoutExpired(cmd, timeout) from None
    except BaseException:
        proc.kill()
        proc.communicate()
        raise


def _run_job(job_d, out, done, blender, timeout):
    job = os.path.join(out, "job.json")
    with open(job, "w", encoding="utf-8") as f:
        json.dump(job_d, f)
    exe = find_blender(blender)
    if worker_enabled():
        try:
            tail = _worker_run(exe, job, timeout)
            if is_done(out, done):
                return tail
        except TimeoutError:                          # (an OSError too) the same job would take as long again
            raise
        except (WorkerEnded, OSError) as e:           # only when Blender itself went away: the one-off process below
            print(f"[KUBA scene3d] Blender worker failed ({e}); running Blender once for this job")
    try:
        res = run_blender_script(exe, SCRIPT, [job], timeout)
    except subprocess.TimeoutExpired:
        raise _too_long(timeout) from None
    tail = "\n".join((res.stdout or "").splitlines()[-40:])
    if res.returncode != 0 or not is_done(out, done):
        err = [ln for ln in (res.stdout or "").splitlines() + (res.stderr or "").splitlines()
               if "[KUBA scene] ERROR" in ln or "Error" in ln]
        raise RuntimeError(f"Blender export failed (exit {res.returncode}): "
                           + ("; ".join(err[-3:]) or tail[-800:]))
    return tail


# --------------------------------------------------------------------------------------------------------------
# a content-addressed store of single files (relight frames): <key>.png + <key>.json (metadata, written last)
# --------------------------------------------------------------------------------------------------------------

def store_get(store, key, ext=".png"):
    """-> (file path, metadata dict) when the store has the key, else None. A hit counts as a use."""
    fp, meta = os.path.join(store, key + ext), os.path.join(store, key + ".json")
    if not (os.path.isfile(fp) and os.path.isfile(meta)):
        return None
    try:
        with open(meta, encoding="utf-8") as f:
            m = json.load(f)
    except (OSError, ValueError):
        return None
    touch(fp)
    touch(meta)
    return fp, m


def store_put(store, key, src, meta, ext=".png", move=True):
    """Put a finished file under its key (renamed when on the same drive), then its metadata. -> the stored path."""
    os.makedirs(store, exist_ok=True)
    fp = os.path.join(store, key + ext)
    tmp = stage_path(fp)
    if move:
        try:
            os.replace(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
    else:
        shutil.copyfile(src, tmp)
    try:
        os.replace(tmp, fp)
    except OSError:                               # another process has it open (it wrote the same pixels)
        os.remove(tmp)
        if not os.path.isfile(fp):
            raise
    write_json(os.path.join(store, key + ".json"), meta)
    return fp


def write_json(path, obj):
    tmp = stage_path(path)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    try:
        os.replace(tmp, path)
    except OSError:
        os.remove(tmp)
        if not os.path.isfile(path):
            raise


# --------------------------------------------------------------------------------------------------------------
# size cap: least recently used entries go first
# --------------------------------------------------------------------------------------------------------------
LINKED = "linked"                                 # notes on the files scenes link to: small, never cleaned up
STORES = ("relight_frames", "walk", "emit", "projector", "warm", "pieces")   # folders whose children are entries


def _size(path):
    if not os.path.isdir(path):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0
    total = 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total


def _stamp(path):
    """Last use of an entry: the newest mtime of the entry and its direct children."""
    try:
        t = os.path.getmtime(path)
    except OSError:
        return 0.0
    if os.path.isdir(path):
        try:
            for e in os.scandir(path):
                try:
                    t = max(t, e.stat().st_mtime)
                except OSError:
                    pass
        except OSError:
            pass
    return t


def entries(root):
    """[(path, size bytes, last use)] of a cache root: each scene folder, and each file / folder inside a store."""
    out = []
    if not os.path.isdir(root):
        return out
    for e in os.scandir(root):
        if e.name == LINKED:
            continue
        if e.name in STORES and e.is_dir():
            for c in os.scandir(e.path):
                if c.name.endswith(".json") and os.path.isfile(c.path[:-5] + ".png"):
                    continue                      # a frame's metadata goes with its image
                out.append((c.path, _size(c.path) + (_size(c.path[:-4] + ".json") if c.name.endswith(".png") else 0),
                            _stamp(c.path)))
        else:
            out.append((e.path, _size(e.path), _stamp(e.path)))
    return out


class Hold:
    """
    Cache files a running job still needs: purge() leaves them alone for as long as this object lives (the job, or
    the readers it handed out, keep it). beat() also marks them as used every BEAT_S, so that another ComfyUI with the
    same cache folder leaves them alone too.
    """
    BEAT_S = 1200.0

    def __init__(self):
        self.paths, self.last = {}, time.time()       # normalised path -> path
        with _HOLD_LOCK:
            _HOLDS.add(self)

    def add(self, *paths):
        with _HOLD_LOCK:
            self.paths.update((_norm(p), p) for p in paths)

    def beat(self):
        if time.time() - self.last < self.BEAT_S:
            return
        self.last = time.time()
        with _HOLD_LOCK:
            files = list(self.paths.values())
        for p in files:
            touch(p)


_HOLDS, _HOLD_LOCK = weakref.WeakSet(), threading.RLock()


def _norm(p):
    return os.path.normcase(os.path.abspath(p))


def beat():
    """Every running job's files are marked as used (see Hold)."""
    with _HOLD_LOCK:
        holds = list(_HOLDS)
    for h in holds:
        h.beat()


def held(path) -> bool:
    """A running job still needs this file."""
    with _HOLD_LOCK:
        return any(_norm(path) in h.paths for h in list(_HOLDS))


def files_of(obj) -> list:
    """Every existing file a job part names (glow faces, projector picture, moved pieces ...)."""
    if isinstance(obj, dict):
        obj = list(obj.values())
    if isinstance(obj, (list, tuple)):
        return [p for v in obj for p in files_of(v)]
    return [obj] if isinstance(obj, str) and ("/" in obj or "\\" in obj) and os.path.isfile(obj) else []


def purge(root, cap_bytes, min_age_s=7200.0, stale_stage_s=6 * 3600.0, now=None):
    """
    Remove the least recently used entries until the cache (one folder, or several together) is under cap_bytes. Entries used in the last
    min_age_s stay (another queue or ComfyUI may be reading them), and so does what a running job here still needs
    (Hold), however old it is. Staging leftovers of crashed runs go after
    stale_stage_s. -> (entries removed, bytes freed, bytes left).
    """
    now = time.time() if now is None else now
    ents = [e for r in ([root] if isinstance(root, str) else root) for e in entries(r)]
    total = sum(s for _, s, _ in ents)
    removed = freed = 0
    for p, s, t in sorted(ents, key=lambda e: e[2]):
        stage = STAGE in os.path.basename(p)
        if not stage and total <= cap_bytes:
            continue                              # under the cap: only staging leftovers still go
        if held(p):
            continue
        if now - t < (stale_stage_s if stage else min_age_s):
            continue
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
        else:
            for f in (p, p[:-4] + ".json") if p.endswith(".png") else (p,):
                try:
                    os.remove(f)
                except OSError:
                    pass
        if not os.path.exists(p):
            total -= s
            freed += s
            removed += 1
    return removed, freed, total


_PURGE = {}                                       # cache root -> time of its last purge


def maybe_purge(root, cap_bytes, every_s=600.0):
    """purge() in a background thread, at most once per every_s (after renders and at start)."""
    now, key = time.time(), root if isinstance(root, str) else tuple(root)
    if now - _PURGE.get(key, 0.0) < every_s or cap_bytes <= 0:
        return None
    _PURGE[key] = now

    def run():
        try:
            n, freed, left = purge(root, cap_bytes)
            if n:
                print(f"[KUBA scene3d] cache: removed {n} old entries ({freed / 2 ** 30:.1f} GB), "
                      f"{left / 2 ** 30:.1f} GB left")
        except Exception as e:  # noqa: BLE001
            print(f"[KUBA scene3d] cache purge failed: {e}")

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


# --------------------------------------------------------------------------------------------------------------
# a Blender that stays open (blender_export.py --serve): jobs skip Blender's start and GPU setup; relight jobs on
# the same scene also skip the file load
# --------------------------------------------------------------------------------------------------------------
import queue as _queue

_WORKERS = {}
_WORKER_LOCK = threading.Lock()


def worker_enabled():
    return kst.switch("blender_worker", True)


def worker_idle_s():
    """Seconds an idle worker stays open (setting blender_idle, default 600). It holds some GPU memory."""
    return max(10.0, kst.number("blender_idle", 600))


class _Worker:
    def __init__(self, exe):
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(blender_cmd(exe, SCRIPT, ["--serve", "--idle", str(worker_idle_s())]),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=flags)
        self.lines = _queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)                              # the process ended

    def alive(self):
        return self.proc.poll() is None

    def run(self, job_path, timeout):
        """Hands the job over under an id of its own and waits for the answer with that id: a late answer to a job
        that was given up is never taken for this one's."""
        jid = uuid.uuid4().hex[:12]
        try:
            self.proc.stdin.write(f"{jid}\t{job_path}\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as e:
            raise WorkerEnded(f"Blender worker ended: {e}") from e
        tail, end = [], time.monotonic() + timeout
        while True:
            check_stop()
            try:
                line = self.lines.get(timeout=POLL_S)
            except _queue.Empty:
                if time.monotonic() > end:
                    raise _too_long(timeout) from None
                continue
            if line is None:
                raise WorkerEnded("Blender worker ended: " + " | ".join(tail[-5:]))
            tail = (tail + [line])[-40:]
            if line.startswith(f"KUBA_DONE {jid}"):
                return "\n".join(tail)
            if line.startswith(f"KUBA_FAIL {jid}"):
                raise JobFailed("Blender export failed: " + line[len(f"KUBA_FAIL {jid}"):].strip())
            if time.monotonic() > end:                    # (a Blender that keeps printing)
                raise _too_long(timeout)


def _worker_run(exe, job_path, timeout, keep=False):
    """One job on the open Blender (started when there is none). A job that is stopped, takes too long or ends Blender
    closes it, so that nothing goes on rendering; an error in the job itself (JobFailed) does not. keep: a job that
    takes too long leaves it open (the pre-start: Blender is still loading the scene the next job needs)."""
    while not _WORKER_LOCK.acquire(timeout=POLL_S):       # one job at a time per Blender
        check_stop()
    try:
        w = _WORKERS.get(exe)
        if w is None or not w.alive():
            w = _WORKERS[exe] = _Worker(exe)
        try:
            return w.run(job_path, timeout)
        except JobFailed:
            raise
        except BaseException as e:
            if not (keep and isinstance(e, TimeoutError)):
                _worker_stop(exe)
            raise
    finally:
        _WORKER_LOCK.release()


def _worker_stop(exe):
    w = _WORKERS.pop(exe, None)
    if w is not None and w.alive():
        w.proc.kill()
        try:
            w.proc.wait(timeout=10)                       # its files and its graphics memory are free after this
        except subprocess.TimeoutExpired:
            pass


def worker_prestart(job_d, folder, blender="", timeout=300):
    """
    Start the worker in the background and let it load the scene of a relight job (job_d from job_dict() with
    relight={"warm": True}), while ComfyUI does other work. The next relight job queues behind it and finds the
    scene loaded. Never raises; -> the thread, or None when the worker is off.
    """
    if not worker_enabled():
        return None

    def run():
        try:
            exe = find_blender(blender)
            os.makedirs(folder, exist_ok=True)
            job = os.path.join(folder, f"warm_{os.getpid()}.json")
            with open(job, "w", encoding="utf-8") as f:
                json.dump(dict(job_d, out=folder), f)
            _worker_run(exe, job, timeout, keep=True)
        except Exception as e:  # noqa: BLE001  (the real job reports problems)
            print(f"[KUBA scene3d] Blender pre-start skipped: {e}")

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t
