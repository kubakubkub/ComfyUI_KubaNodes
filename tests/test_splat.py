"""The camera path and the renderer of kubakub splat flight (kubakub/splat.py), on the CPU, without a model."""
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("kk_splat", os.path.join(ROOT, "kubakub", "splat.py"))
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)
FAILED = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


def splats(xyz, scale, opacity, rgb):
    n = len(xyz)
    return {"xyz": torch.tensor(np.array([sp.flip(p) for p in xyz]), dtype=torch.float32),
            "scale": torch.tensor(scale, dtype=torch.float32).reshape(n, -1).expand(n, 3).clone(),
            "rot": torch.tensor([[1.0, 0, 0, 0]] * n), "opacity": torch.tensor(opacity, dtype=torch.float32),
            "sh": (torch.tensor(rgb, dtype=torch.float32)[:, None] - 0.5) / sp.C0}


HOME = {"p": [0, 0, 0], "yaw": 0.0, "pitch": 0.0}

# ---- the path
V = [{"p": [0, 1, 4], "yaw": 170, "pitch": 0}, {"p": [0, 1, 0], "yaw": -170, "pitch": 5}, {"p": [2, 1.5, -3], "yaw": -90, "pitch": 0}]
for ease in sp.EASES:
    c = sp.path(V, 601, ease, size=5)
    P = np.array([k["p"] for k in c])
    check(f"path {ease}: starts and ends on the views", np.allclose(P[0], V[0]["p"]) and np.allclose(P[-1], V[2]["p"]))
    check(f"path {ease}: passes the view between", np.linalg.norm(P - V[1]["p"], axis=1).min() < 0.03)
    first = P[:int(np.linalg.norm(P - V[1]["p"], axis=1).argmin())]
    check(f"path {ease}: no swing to the side before the door", np.abs(first[:, 0]).max() < 1e-3, f"{np.abs(first[:, 0]).max():.5f}")
    yaw = np.array([k["yaw"] for k in c])
    check(f"path {ease}: the short way round (170 to -170 = 20 degrees)", 169.9 <= yaw.min() and abs(yaw[-1] - 270) < 1e-6)
    check(f"path {ease}: no jumps", np.linalg.norm(np.diff(P, axis=0), axis=1).max() < 0.06)
spin = sp.path([HOME, {**HOME, "yaw": 90}], 11, "linear")
check("a turn on the spot takes time", abs(spin[5]["yaw"] - 45) < 1e-6)
check("the same view twice, and a single view", len(sp.path([HOME, HOME], 5)) == 5 and len(sp.path([HOME], 3)) == 3)
check("broken views are left out", sp.views_of('[{"p":[1,2]}, 5, {"p":[1,2,"x"],"yaw":"nan","pitch":200}]') == [{"p": [1, 2, 0], "yaw": 0.0, "pitch": 89}]
      and sp.views_of("{oops") == [] and sp.views_of("") == [])

# ---- pauses and speeds of the views
F = 1001
for ease in sp.EASES:
    flat = [{"p": [0, 0, 0], "yaw": 0, "pitch": 0}, {"p": [0, 0, -2], "yaw": 0, "pitch": 0, "hold": 2.0}, {"p": [0, 0, -4], "yaw": 0, "pitch": 0}]
    z = np.array([c["p"][2] for c in sp.path(flat, F, ease, 4, 10)])
    still = int((np.abs(z + 2) < 1e-9).sum()) / (F - 1) * 10
    check(f"pause {ease}: exactly 2 of the 10 seconds", abs(still - 2) < 0.03, f"{still:.2f} s")
    step = np.abs(np.diff(z))
    k = int(np.argmax(np.abs(z + 2) < 1e-9))
    check(f"pause {ease}: it slows down before and never goes back", step[k - 5:k].max() < 0.1 * step.max() and bool((np.diff(z) <= 1e-12).all()))
    check(f"pause {ease}: still ends on the last view", abs(z[-1] + 4) < 1e-9)
    check(f"soft start {ease}", (step[0] < 0.02 * step.max()) == (ease == "smooth"), f"{step[0] / step.max():.3f}")
slow = [flat[0], {**flat[1], "hold": 0, "pace": 0.5}, flat[2]]
z = np.array([c["p"][2] for c in sp.path(slow, F, "linear", 4, 10)])
check("half the speed = twice the time (2 of 3 parts)", abs(int((z > -2).sum()) / F - 2 / 3) < 0.01)
z = np.array([c["p"][2] for c in sp.path([flat[0], {**flat[1], "hold": 30}, flat[2]], F, "linear", 4, 10)])
check("too long a pause takes 90 %, the flight still arrives", abs((np.abs(z + 2) < 1e-9).mean() - 0.9) < 0.01 and abs(z[-1] + 4) < 1e-9)
z = np.array([c["p"][2] for c in sp.path([{**flat[0], "hold": 1}, flat[1], {**flat[2], "hold": 1}], F, "smooth", 4, 10)])
check("a pause at the start and at the end", abs((np.abs(z) < 1e-9).mean() - 0.1) < 0.01 and abs((np.abs(z + 4) < 1e-9).mean() - 0.1) < 0.01)
check("only pauses, no way: the camera stands still", len({json.dumps(c) for c in sp.path([{**flat[0], "hold": 3}, {**flat[0], "hold": 3}], 9)}) == 1)
check("hold and pace are read and kept in range", sp.views_of({"views": [{"p": [0, 0, 0], "yaw": 0, "pitch": 0, "hold": 99, "pace": 0}]})
      == [{"p": [0, 0, 0], "yaw": 0, "pitch": 0, "hold": 30, "pace": 0.25}])

# ---- a recorded flight
tt = np.linspace(0, 1, 181)
rng = np.random.default_rng(5)
shake = rng.normal(0, 0.02, (181, 3))
clean = np.stack([np.sin(tt * 3), 1 + 0 * tt, -5 * tt], 1)
hand = [[*(clean[i] + shake[i]), (170 + 40 * tt[i] + 180) % 360 - 180, 5 * tt[i]] for i in range(181)]
REC = {"keys": hand, "seconds": 6.0, "steady": 0.3}
got = sp.replay(REC, 181, "linear")
P = np.array([c["p"] for c in got])
check("a recording starts and ends where it was flown", np.allclose(P[0], hand[0][:3]) and np.allclose(P[-1], hand[-1][:3]))
check("steady takes the shake out", np.abs(P - clean)[20:-20].std() < 0.5 * shake.std(), f"{np.abs(P - clean)[20:-20].std():.4f} / {shake.std():.4f}")
check("steady 0 = exactly as flown", np.allclose([c["p"] for c in sp.replay({**REC, "steady": 0}, 181, "linear")], np.array(hand)[:, :3]))
check("a recording turns on past 180 degrees", abs(got[-1]["yaw"] - 210) < 1e-6 and np.abs(np.diff([c["yaw"] for c in got])).max() < 1)
sm = np.linalg.norm(np.diff([c["p"] for c in sp.replay({**REC, "keys": [[0, 0, -i, 0, 0] for i in range(50)]}, 501, "smooth")], axis=0), axis=1)
check("smooth: a recording starts and stops softly, even between", sm[0] < 0.1 * sm[250] and sm[-1] < 0.1 * sm[250] and abs(sm[150] / sm[350] - 1) < 1e-6)
PLAN = json.dumps({"views": V, "path": REC, "use": "recorded"})
check("the plan: recording and views are both kept, 'use' says which", sp.recording_of(PLAN)["keys"] == hand and len(sp.views_of(PLAN)) == 3
      and sp.recording_of(PLAN.replace('"recorded"', '"views"')) is None)
check("a broken recording is none", all(sp.recording_of(x) is None for x in ("", "{", "[]", {"use": "recorded"}, {"use": "recorded", "path": {"keys": [[1, 2]]}}, {"use": "recorded", "path": 3})))
check("short recordings work", all(len(sp.replay({"keys": hand[:k], "seconds": 0.2, "steady": 2.0}, 9)) == 9 for k in (2, 3, 8)))

# ---- directions
W = H = 64
for nm, pos, cam, want in (("right", (1, 0, -4), HOME, (1, 0)), ("up", (0, 1, -4), HOME, (0, -1)),
                           ("yaw 90 looks along +x", (4, 0, 0), {**HOME, "yaw": 90.0}, (0, 0)),
                           ("pitch 45 looks up", (0, 3, -3), {**HOME, "pitch": 45.0}, (0, 0))):
    cov = sp.render(splats([pos], [0.1], [0.9], [(1, 1, 1)]), cam, W, H)[1]
    yy, xx = divmod(int(cov.argmax()), W)
    got = tuple(0 if abs(v - 31.5) < 2 else int(np.sign(v - 31.5)) for v in (xx, yy))
    check(f"direction: {nm}", got == want, f"{xx}, {yy}")

# ---- blending against the sum done by hand, in any order of the splats and with any chunk size
xyz = [(0, 0, -2), (0.05, 0, -3), (-0.05, 0.05, -4)]
g = splats(xyz, [0.3, 0.5, 0.6], [0.5, 0.6, 0.7], [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
img, cov, dep = sp.render(g, HOME, W, H)
f = 32 / math.tan(math.radians(30))
want, light = np.zeros(3), 1.0
for (x, y, z), s, o, col in zip(xyz, (0.3, 0.5, 0.6), (0.5, 0.6, 0.7), np.eye(3)):
    z = -z
    J = np.array([[f / z, 0, -f * x / z ** 2], [0, f / z, f * y / z ** 2]])
    C = J @ J.T * s * s + np.eye(2) * sp.LOWPASS
    d = np.array([32.5 - (32 + f * x / z), 32.5 - (32 - f * y / z)])
    a = o * math.exp(-0.5 * d @ np.linalg.inv(C) @ d)
    want += light * a * col
    light *= 1 - a
check("blending = the sum by hand", np.allclose(img[32, 32].numpy(), want, atol=2e-3), f"{img[32, 32].numpy().round(4)} / {want.round(4)}")
o = torch.tensor([2, 0, 1])
check("the order in the file does not matter", torch.allclose(sp.render({k: v[o] for k, v in g.items()}, HOME, W, H)[0], img, atol=1e-5))
keep, sp.FRAGMENTS = sp.FRAGMENTS, 500
check("small steps give the same picture", torch.allclose(sp.render(g, HOME, W, H)[0], img, atol=2e-3))
sp.FRAGMENTS = keep

# ---- a big splat right in front of the camera fills the picture (no square block), one behind it is not seen
big = splats([(0, 0, -0.5)], [2.0], [0.99], [(1, 1, 1)])
check("a close big splat reaches every corner", float(sp.render(big, HOME, 320, 180)[1].min()) > 0.5)
check("nothing behind the camera", float(sp.render(splats([(0, 0, 1)], [0.3], [0.9], [(1, 1, 1)]), HOME, W, H)[1].max()) == 0)
bg = sp.render(splats([(0, 0, 1)], [0.3], [0.9], [(1, 1, 1)]), HOME, W, H, background=(0.2, 0.4, 0.6))[0]
check("the background shows where nothing is", np.allclose(bg[5, 5].numpy(), (0.2, 0.4, 0.6)))

# ---- colour by direction: degree 1 by hand, all degrees against scipy's harmonics
d = torch.nn.functional.normalize(torch.randn(200, 3, generator=torch.Generator().manual_seed(3)), dim=-1)
B = torch.stack([sp.colours(torch.eye(16)[i][None, :, None].expand(200, 16, 3) * 0.1, d)[:, 0] - 0.5 for i in range(16)], 1).double() / 0.1
g16 = torch.nn.functional.normalize(torch.randn(200_000, 3, generator=torch.Generator().manual_seed(4)), dim=-1)
B16 = torch.stack([sp.colours(torch.eye(16)[i][None, :, None].expand(len(g16), 16, 3) * 0.1, g16)[:, 0] - 0.5 for i in range(16)], 1) / 0.1
gram = (B16.T @ B16) / len(g16) * 4 * math.pi
check("the 16 harmonics are orthonormal", float((gram - torch.eye(16)).abs().max()) < 0.03, f"{float((gram - torch.eye(16)).abs().max()):.4f}")
check("degree 1 = -y, z, -x", torch.allclose(B[:, 1:4], (sp.C1 * torch.stack([-d[:, 1], d[:, 2], -d[:, 0]], 1)).double(), atol=1e-4))

# ---- the sample: every view inside the room is covered (core Render Splat went empty there), the depth is right
g, views = sp.sample(0.04)
for nm, cam in (("in the doorway", {"p": [0, 1.5, 0.0], "yaw": 0, "pitch": 0}), ("inside", {"p": [0, 1.5, -1.5], "yaw": 0, "pitch": 0}),
                ("inside, to the right", views[-1]), ("close to the wall", {"p": [0, 1.5, -3.6], "yaw": 0, "pitch": 0})):
    img, cov, dep = sp.render(g, cam, 320, 180)
    check(f"sample, {nm}: covered and finite", float((cov > 0.5).float().mean()) > 0.995 and bool(torch.isfinite(img).all()), f"{float((cov > 0.5).float().mean()) * 100:.1f} %")
img, cov, dep = sp.render(g, {"p": [0, 1.5, -1.5], "yaw": 0, "pitch": 0}, 320, 180)
check("the depth of the back wall is 2.5 m", abs(float(dep[90, 160]) - 2.5) < 0.03, f"{float(dep[90, 160]):.3f}")
full, sp.COVERED = sp.COVERED, 1e-12
check("stopping early changes nothing to see", float((sp.render(g, views[-1], 320, 180)[0] - sp.render(g, views[-1], 320, 180)[0]).abs().max()) == 0)
late = sp.render(g, views[-1], 320, 180)[0]
sp.COVERED = full
check("the early stop is within 1 / 255", float((sp.render(g, views[-1], 320, 180)[0] - late).abs().max()) < 1 / 255)
two = torch.zeros(2, 4, 4)
two[0], two[1, :2] = 1.0, 4.0
dp = sp.depth_pictures(two)
check("one depth range for all frames, near = white, nothing = black", float(dp[0].min()) == 1 and float(dp[1].max()) == 0)
v, size = sp.first_view(g["xyz"])
check("the first view sees the whole sample", 0.05 < float((sp.render(g, v, 160, 90)[1] > 0.5).float().mean()) < 0.95, f"size {size:.2f}")

# ---- the same camera in ComfyUI's own words
q = sp.camera_info({"p": [1, 2, 3], "yaw": 90.0, "pitch": 0.0}, 60)
check("camera_info looks the same way", np.allclose([q["target"][k] for k in "xyz"], [2, 2, 3]) and abs(abs(q["quaternion"]["y"]) - math.sqrt(0.5)) < 1e-6)

# ---- the live view flies the same path as the render (web/kubakub_splat_path.js, run with node)
node = shutil.which("node")
if node:
    js = open(os.path.join(ROOT, "web", "kubakub_splat_path.js"), encoding="utf-8").read()
    sets = [V, views, V[:2], [HOME, HOME, {**HOME, "yaw": 90.0}], [HOME], [V[2], V[0], V[0], V[1], HOME],
            [{**V[0], "hold": 1.0}, {**V[1], "hold": 0.5, "pace": 0.4}, {**V[1], "hold": 0.7}, {**V[2], "pace": 3.0, "hold": 2.0}],
            [V[0], {**V[1], "hold": 25.0}, V[2]], [{**HOME, "hold": 2.0}]]
    recs = [REC, {**REC, "steady": 0}, {**REC, "steady": 2.0}, {"keys": hand[:3], "seconds": 0.2, "steady": 1.0}, {"keys": hand[:2], "seconds": 1.0, "steady": 0.3}]
    js += ("; const out = " + json.dumps(sets) + ".map(v => ['smooth', 'linear'].map(e => { const f = flight(v, e, 5, 7); "
           "return Array.from({ length: 41 }, (_, i) => { const c = f(i / 40); return [...c.p, c.yaw, c.pitch, ...axes(c).flat()]; }); })); "
           "const rec = " + json.dumps(recs) + ".map(r => ['smooth', 'linear'].map(e => { const f = recorded(r, e); "
           "return Array.from({ length: 41 }, (_, i) => { const c = f(i / 40); return [...c.p, c.yaw, c.pitch]; }); })); "
           "const times = flight(" + json.dumps(flat) + ", 'linear', 4, 10).times; "
           "console.log(JSON.stringify({ out, rec, times }));")
    with tempfile.TemporaryDirectory() as tmp:
        fn = os.path.join(tmp, "path.mjs")
        with open(fn, "w", encoding="utf-8") as fh:
            fh.write(js)
        run = subprocess.run([node, fn], capture_output=True, text=True, encoding="utf-8")
    got = json.loads(run.stdout) if run.returncode == 0 else None
    py = [[[[*c["p"], c["yaw"], c["pitch"], *np.concatenate(sp.axes(c))] for c in sp.path(v, 41, e, 5, 7)] for e in ("smooth", "linear")] for v in sets]
    check("the live view flies the same path", got is not None and np.allclose(np.array(got["out"]), np.array(py), atol=1e-9), run.stderr[:200])
    py = [[[[*c["p"], c["yaw"], c["pitch"]] for c in sp.replay(r, 41, e)] for e in ("smooth", "linear")] for r in recs]
    check("the live view replays the same recording", got is not None and np.allclose(np.array(got["rec"]), np.array(py), atol=1e-9))
    check("the live view knows when it comes to a view", got is not None and np.allclose(got["times"], [0, 0.4, 1]), str(got and got["times"]))
else:
    print("skip the live view's path (node is not installed)")

print("FAILED: " + ", ".join(FAILED) if FAILED else "all splat tests passed")
sys.exit(1 if FAILED else 0)
