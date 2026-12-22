"""
Test of the talk with Blender (kubakub/scene3d/bridge.py) without Blender: a small Python program stands in for it and
answers jobs like blender_export.py does. Job ids, errors in a scene, a Blender that dies or hangs, Stop, light renders
in chunks that are kept, the cache clean-up during a job, edited linked files.

Run from the ComfyUI_windows_portable folder:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI_KubaNodes\\tests\\test_blender_worker.py
"""

import json
import os
import shutil
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))     # ComfyUI (folder_paths, comfy_api)
import folder_paths  # noqa: E402

TMP = tempfile.mkdtemp(prefix="kuba_worker_")
folder_paths.set_temp_directory(os.path.join(TMP, "temp"))
folder_paths.set_user_directory(os.path.join(TMP, "user"))
os.environ["KUBA_CACHE"] = os.path.join(TMP, "cache")
os.environ.pop("KUBA_BLENDER_WORKER", None)
sys.path.insert(0, HERE)
import _pack  # noqa: E402,F401  (the pack as a package, see tests/_pack.py)
import kubapack.nodes.scene3d.nodes_scene3d as ns  # noqa: E402
from kubakub.scene3d import bridge  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(name)


FAKE = r'''
import json, os, sys, time
import cv2, numpy as np
home = sys.argv[1]
def note(x):
    with open(os.path.join(home, "log.txt"), "a") as f: f.write(x + "\n")
def mode():
    with open(os.path.join(home, "mode.txt")) as f: return f.read().strip()
def job(path):
    J = json.load(open(path, encoding="utf-8"))
    m = mode()
    note(f"job {len(J['relight']['frames'])}")
    if m == "fail": raise RuntimeError("camera 'x' not found")
    if m == "die": note("died"); os._exit(3)
    if m == "hang": time.sleep(60)
    for q in J["relight"]["frames"]:
        img = np.full((J["height"], J["width"], 4), int(q["exposure"] * 1000), np.uint16)
        cv2.imwrite(os.path.join(J["out"], q["name"]), img)
    n = len(J["relight"]["frames"])
    if os.path.isfile(os.path.join(home, "lib.blend")):
        p = os.path.join(home, "lib.blend"); st = os.stat(p)
        json.dump({p: [st.st_size, st.st_mtime_ns]}, open(os.path.join(J["out"], "linked.json"), "w"))
    json.dump({"device": "FAKE", "seconds": {"render": 1.0, "per_frame": [1.0 / n] * n}}, open(os.path.join(J["out"], "relight.json"), "w"))
if "--serve" in sys.argv:
    note("start open")
    print("KUBA_READY", flush=True)
    for line in sys.stdin:
        jid, _, path = line.strip().partition("\t")
        if mode() == "late": print("KUBA_DONE 000000000000", flush=True); print("KUBA_DONE", flush=True); time.sleep(0.3)
        try:
            job(path); print("Saved: x\nKUBA_DONE " + jid, flush=True)
        except Exception as e:
            print(f"KUBA_FAIL {jid} {e}", flush=True)
else:
    note("start once")
    if mode() == "die": open(os.path.join(home, "mode.txt"), "w").write("ok")
    job(sys.argv[-1])
'''


def write(name, text):
    with open(os.path.join(TMP, name), "w", encoding="utf-8") as f:
        f.write(text)


def log():
    p = os.path.join(TMP, "log.txt")
    got = open(p).read().split("\n")[:-1] if os.path.isfile(p) else []
    if os.path.isfile(p):
        os.remove(p)
    return got


write("fake.py", FAKE)
write("scene.obj", "v 0 0 0\n")
scene_file = os.path.join(TMP, "scene.obj")
bridge.find_blender = lambda explicit="": "blender"
bridge.blender_cmd = lambda exe, script, args, autoexec=False: [sys.executable, "-I", os.path.join(TMP, "fake.py"), TMP, *args]
scene = {"file": scene_file, "camera": "", "frame": -1, "unit_scale": 1.0}
part = lambda e: {"exposure": e, "background": "black"}      # noqa: E731
W, H = 8, 4

try:
    # --- jobs and their ids ------------------------------------------------------------------------------------------
    write("mode.txt", "ok")
    got, missing, rj = ns.relight_frames(scene, [part(0.1), part(0.2)], W, H, 8)
    check("a job on the open Blender: its frames are kept", missing == [0, 1] and all(os.path.isfile(g[0]) for g in got)
          and rj["device"] == "FAKE" and log() == ["start open", "job 2"])
    write("mode.txt", "late")
    got, _, _ = ns.relight_frames(scene, [part(0.3)], W, H, 8)
    check("a late 'done' of another job is not taken for this one's", os.path.isfile(got[0][0]) and log() == ["job 1"])

    # --- an error in the scene ----------------------------------------------------------------------------------------
    write("mode.txt", "fail")
    try:
        ns.relight_frames(scene, [part(0.4)], W, H, 8)
        said = ""
    except RuntimeError as e:
        said = str(e)
    check("an error in the scene is said once, the job does not run a second time", "camera 'x' not found" in said and log() == ["job 1"], said)
    write("mode.txt", "ok")
    ns.relight_frames(scene, [part(0.4)], W, H, 8)
    check("... and Blender stays open for the next job", log() == ["job 1"])

    # --- a Blender that goes away, or never answers --------------------------------------------------------------------
    write("mode.txt", "die")
    got, _, _ = ns.relight_frames(scene, [part(0.5)], W, H, 8)
    check("a Blender that died: the job runs once more in a new one", os.path.isfile(got[0][0])
          and log() == ["job 1", "died", "start once", "job 1"])
    write("mode.txt", "hang")
    t0 = time.time()
    try:
        ns.relight_frames(scene, [part(0.6)], W, H, 8, timeout=2)
        said = ""
    except TimeoutError as e:
        said = str(e)
    check("a job over its time limit ends with a message and is not started again", "did not finish" in said
          and time.time() - t0 < 15 and log() == ["start open", "job 1"], said)
    check("... and that Blender is closed", not bridge._WORKERS)

    # --- Stop ----------------------------------------------------------------------------------------------------------
    class Stopped(BaseException):
        pass

    pressed = threading.Event()

    def stop():
        if pressed.is_set():
            raise Stopped()

    real_stop, bridge.check_stop = bridge.check_stop, stop
    for worker in ("1", "0"):
        os.environ["KUBA_BLENDER_WORKER"] = worker
        pressed.clear()
        threading.Timer(1.5, pressed.set).start()
        t0 = time.time()
        try:
            ns.relight_frames(scene, [part(0.7)], W, H, 8)
            stopped = False
        except Stopped:
            stopped = True
        check(f"Stop ends a running job ({'open Blender' if worker == '1' else 'one-off Blender'})", stopped and time.time() - t0 < 10
              and not bridge._WORKERS and log()[-1] == "job 1", f"{time.time() - t0:.1f} s")
    os.environ.pop("KUBA_BLENDER_WORKER")
    pressed.clear()
    check("... no unfinished job folder is left", not [f for f in os.listdir(ns.cache_root()) if bridge.STAGE in f])

    # --- chunks ---------------------------------------------------------------------------------------------------------
    write("mode.txt", "ok")
    ns.CHUNK = 5
    log()
    jobs = []
    real_export = bridge.export

    def counted(*a, **k):
        jobs.append((len(k["relight"]["frames"]), k["timeout"]))
        if len(jobs) == 3:
            raise RuntimeError("the graphics card was lost")
        return real_export(*a, **k)

    bridge.export = counted
    parts = [part(1 + i / 100) for i in range(12)]
    try:
        ns.relight_frames(scene, parts, W, H, 8)
    except RuntimeError:
        pass
    got, missing, rj = ns.relight_frames(scene, parts, W, H, 8)
    check("a long job goes to Blender in chunks; after an error in the third the first two are kept",
          [n for n, _ in jobs] == [5, 5, 2, 2] and missing == [10, 11], str(jobs))
    jobs[:] = [(0, 0)] * 3
    got, missing, rj = ns.relight_frames(scene, [part(2 + i / 100) for i in range(12)], W, H, 8)
    check("the chunks come back in order, their times together", len(rj["seconds"]["per_frame"]) == 12
          and [int(cv2.imread(g[0], -1)[0, 0, 0]) for g in got] == [int((2 + i / 100) * 1000) for i in range(12)])
    check("each chunk has its own time limit, longer for more pixels and samples", ns.chunk_timeout(50, 3840, 2160, 64) > 4 * 3600 / 2
          and ns.chunk_timeout(1, W, H, 8) == 900)
    pressed.set()
    jobs[:] = []
    try:
        ns.relight_frames(scene, [part(3.0)], W, H, 8)
    except Stopped:
        jobs.append("stopped")
    check("Stop is looked at before a chunk starts", jobs == ["stopped"], str(jobs))
    pressed.clear()
    bridge.export, bridge.check_stop, ns.CHUNK = real_export, real_stop, 50

    # --- the clean-up while a job runs -----------------------------------------------------------------------------------
    ns.load_scene_cached = lambda scene: ({"info": {"width": W, "height": H}, "faceid": np.ones((H, W), np.uint32)}, None, None, None,
                                          {"centre": np.zeros(3), "ex": np.array([1.0, 0, 0]), "normal": np.array([0, -1.0, 0]),
                                           "ground_z": 0.0, "projector_distance_m": 20.0})
    asked = []

    def frames():
        for i in range(6):
            asked.append(i)
            yield {"environment": "none", "exposure": 5 + i / 10, "samples": 8, "lights": [], "background": "black"}, [], None

    readers, rep = ns.relight_sequence(scene, frames())
    check("a sequence takes its frames from a generator", asked == list(range(6)) and len(readers) == 6 and rep.startswith("6 frames"), rep)
    store = os.path.join(ns.cache_root(), "relight_frames")
    old = time.time() - 5 * 3600
    for f in os.listdir(store):
        os.utime(os.path.join(store, f), (old, old))
    n_before = len([f for f in os.listdir(store) if f.endswith(".png")])
    bridge.purge(ns.cache_root(), cap_bytes=1)
    left = [f for f in os.listdir(store) if f.endswith(".png")]
    check("the clean-up leaves alone what a running job still reads, however old", len(left) == 6 < n_before
          and readers[5]()[0].shape == (H, W, 3), f"{len(left)} of {n_before}")
    for h in list(bridge._HOLDS):
        h.last = 0.0
    bridge.beat()
    check("... and marks it as used, for another ComfyUI on the same cache",
          all(time.time() - os.path.getmtime(os.path.join(store, f)) < 60 for f in left))
    for f in left[1:]:
        os.rename(os.path.join(store, f), os.path.join(store, f + ".away"))
    said = ""
    for r in readers:
        try:
            r()
        except FileNotFoundError as e:
            said = str(e)
    check("a light picture that is gone: a message that says what to do", "cache" in said and "Queue again" in said, said)
    for f in left[1:]:
        os.rename(os.path.join(store, f + ".away"), os.path.join(store, f))
    for f in os.listdir(store):
        os.utime(os.path.join(store, f), (old, old))
    del readers, r, h                                          # the node returned: nobody reads them any more
    bridge.purge(ns.cache_root(), cap_bytes=1)
    check("after the job they can go", not [f for f in os.listdir(store) if f.endswith(".png")])

    # --- what a light render depends on ------------------------------------------------------------------------------------
    cams = [dict(scene, live_camera=c) for c in (None, {"lens": 30.0}, {"lens": 35.0})]
    check("a moved live view is a new light render", len({ns.relight_frame_key(s, W, H, 8, part(0.1)) for s in cams}) == 3)
    write("lib.blend", "one")
    k0 = ns.relight_frame_key(scene, W, H, 8, part(9.0))
    ns.relight_frames(scene, [part(9.0)], W, H, 8)
    check("linked files are noted, the key stays the same while they do", ns.relight_frame_key(scene, W, H, 8, part(9.0)) == k0
          and bridge.linked_changes(scene_file, ns.cache_root()) == "")
    folder0, stamp0 = bridge.cache_folder(scene_file, ns.cache_root()), bridge.scene_stamp(scene_file, ns.cache_root())
    write("lib.blend", "edited")
    check("an edited linked file: new light renders, a new scene export, and Blender loads the scene again",
          ns.relight_frame_key(scene, W, H, 8, part(9.0)) != k0 and bridge.cache_folder(scene_file, ns.cache_root()) != folder0
          and bridge.scene_stamp(scene_file, ns.cache_root()) != stamp0)
finally:
    for exe in list(bridge._WORKERS):
        bridge._worker_stop(exe)
    shutil.rmtree(TMP, ignore_errors=True)

print()
if failures:
    print(f"{len(failures)} FAILED: {', '.join(failures)}")
    sys.exit(1)
print("all Blender worker tests passed")
