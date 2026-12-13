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

# ---- colour by direction: degree 1 by hand, all 16 orthonormal
g16 = torch.nn.functional.normalize(torch.randn(200_000, 3, generator=torch.Generator().manual_seed(4)), dim=-1)
B16 = torch.stack([sp.colours(torch.eye(16)[i][None, :, None].expand(len(g16), 16, 3) * 0.1, g16)[:, 0] - 0.5 for i in range(16)], 1) / 0.1
gram = (B16.T @ B16) / len(g16) * 4 * math.pi
check("the 16 harmonics are orthonormal", float((gram - torch.eye(16)).abs().max()) < 0.03, f"{float((gram - torch.eye(16)).abs().max()):.4f}")
check("degree 1 = -y, z, -x", torch.allclose(B16[:, 1:4], sp.C1 * torch.stack([-g16[:, 1], g16[:, 2], -g16[:, 0]], 1), atol=1e-4))

# ---- the sample: every view inside the room is covered (core Render Splat went empty there), the depth is right
g, views = sp.sample(0.04)
for nm, cam in (("in the doorway", {"p": [0, 1.5, 0.0], "yaw": 0, "pitch": 0}), ("inside", {"p": [0, 1.5, -1.5], "yaw": 0, "pitch": 0}),
                ("inside, to the right", views[-1]), ("close to the wall", {"p": [0, 1.5, -3.6], "yaw": 0, "pitch": 0})):
    img, cov, dep = sp.render(g, cam, 320, 180)
    check(f"sample, {nm}: covered and finite", float((cov > 0.5).float().mean()) > 0.995 and bool(torch.isfinite(img).all()), f"{float((cov > 0.5).float().mean()) * 100:.1f} %")
img, cov, dep = sp.render(g, {"p": [0, 1.5, -1.5], "yaw": 0, "pitch": 0}, 320, 180)
check("the depth of the back wall is 2.5 m", abs(float(dep[90, 160]) - 2.5) < 0.03, f"{float(dep[90, 160]):.3f}")
full, sp.COVERED = sp.COVERED, 1e-12
late = sp.render(g, views[-1], 320, 180)[0]
sp.COVERED = full
check("the early stop is within 1 / 255", float((sp.render(g, views[-1], 320, 180)[0] - late).abs().max()) < 1 / 255)
two = torch.zeros(2, 4, 4)
two[0], two[1, :2] = 1.0, 4.0
dp = sp.depth_pictures(two)
check("one depth range for all frames, near = white, nothing = black", float(dp[0].min()) == 1 and float(dp[1].max()) == 0)
film = torch.linspace(2, 8, 4000).reshape(1, 40, 100).repeat(40, 1, 1)        # a room, 2 to 8 away ...
film[:4] = torch.linspace(0.06, 0.6, 4000).reshape(1, 40, 100)                # ... and 4 of the 40 frames very close
dp = sp.depth_pictures(film)
spread = (lambda x: float(x.quantile(0.95) - x.quantile(0.05)))
inv = 1 / film
lo, hi = np.quantile(inv.numpy(), [0.02, 0.98])
check("a short close-up does not make the room black", spread(dp[10]) > 3 * spread((inv[10] - lo) / (hi - lo)) and float(dp[10].median()) > 0.1,
      f"grey range {spread(dp[10]):.2f}, with 1 / distance {spread((inv[10] - lo) / (hi - lo)):.2f}, middle {float(dp[10].median()):.2f}")
check("the close-up keeps its detail, nearer is never darker", spread(dp[0]) > 0.1 and float(dp[0].min()) > float(dp[10].max()) and bool((dp[10].flatten().diff() <= 0).all()))
check("the same distance is the same grey in every frame", torch.equal(dp[10], dp[39]))
check("only one distance, or nothing: no error", float(sp.depth_pictures(torch.full((1, 4, 4), 3.0)).min()) == 1 and float(sp.depth_pictures(torch.zeros(1, 4, 4)).max()) == 0)
want = sp.depth_pictures(film)
check("the depth can be made in place (saves a film of memory)", sp.depth_pictures(film, out=film) is film and torch.equal(film, want))
v, size = sp.first_view(g["xyz"])
check("the first view sees the whole sample", 0.05 < float((sp.render(g, v, 160, 90)[1] > 0.5).float().mean()) < 0.95, f"size {size:.2f}")

# ---- the same camera in ComfyUI's own words
q = sp.camera_info({"p": [1, 2, 3], "yaw": 90.0, "pitch": 0.0}, 60)
check("camera_info looks the same way", np.allclose([q["target"][k] for k in "xyz"], [2, 2, 3]) and abs(abs(q["quaternion"]["y"]) - math.sqrt(0.5)) < 1e-6)

# ---- level: the cameras are turned, never the splats
LEV = (-23.5, 12.0)
T = sp.upright(LEV)
check("level is a rotation", np.allclose(T @ T.T, np.eye(3)) and abs(np.linalg.det(T) - 1) < 1e-12 and np.allclose(sp.upright((0, 0)), np.eye(3)))
room, rviews = sp.sample(0.05)
back = torch.tensor(np.diag([1.0, -1, -1]) @ T.T @ np.diag([1.0, -1, -1]), dtype=torch.float32)       # in the splats' frame
from scipy.spatial.transform import Rotation  # noqa: E402
qx = Rotation.from_matrix(back.numpy()).as_quat()
tilted = {**room, "xyz": room["xyz"] @ back.T, "rot": torch.tensor([[qx[3], qx[0], qx[1], qx[2]]], dtype=torch.float32).repeat(len(room["xyz"]), 1)}
a = sp.render(room, rviews[2], 160, 90)[0]
b = sp.render(tilted, rviews[2], 160, 90, level=LEV)[0]
check("a tilted room set level looks like the straight one", float((a - b).abs().mean()) < 0.01, f"{float((a - b).abs().mean()):.4f}")
check("without level it does not", float((a - sp.render(tilted, rviews[2], 160, 90)[0]).abs().mean()) > 0.05)
sh = torch.zeros(len(room["xyz"]), 16, 3)
sh[:, 0] = room["sh"][:, 0]
sh[:, 1:] = torch.tensor(np.random.default_rng(2).normal(0, 0.2, (15, 3)), dtype=torch.float32)
shiny = {**room, "sh": sh}
cam = {"p": [0.2, 1.5, -1.0], "yaw": 0.0, "pitch": 10.0}
now = sp.relevel(cam, (0, 0), (-20, 0))                         # no roll: exactly the same picture
check("level keeps the colours by direction", float((sp.render(shiny, cam, 160, 90)[0] - sp.render(shiny, now, 160, 90, level=(-20, 0))[0]).abs().max()) < 0.01
      and abs(now["pitch"] + 10) < 1e-6, f"pitch {now['pitch']:.3f}")
keep = sp.relevel(sp.relevel({**V[1], "hold": 2.0}, (0, 0), LEV), LEV, (0, 0))
check("level and back: the same view, its pause stays", np.allclose([*keep["p"], keep["yaw"], keep["pitch"]], [*V[1]["p"], V[1]["yaw"], V[1]["pitch"]]) and keep["hold"] == 2)
eye, r_, u_, f_ = sp.pose(V[2], LEV)
q = sp.camera_info(V[2], 60, LEV)
m = Rotation.from_quat([q["quaternion"][k] for k in "xyzw"]).as_matrix()
check("camera_info is for the splat as it came in, with the roll", np.allclose([q["position"][k] for k in "xyz"], eye) and np.allclose(m, np.stack([r_, u_, -f_], 1)))
lv, lsize = sp.first_view(tilted["xyz"], LEV)
check("the first view of a level splat is in front of it", float((sp.render(tilted, lv, 160, 90, level=LEV)[1] > 0.5).float().mean()) > 0.05 and lv["yaw"] == 0)
# ---- the live view over its limit: what is near and looks large wins, not the far sky of a picture
near_n, sky_n = 3000, 3000
near_xyz = torch.rand(near_n, 3) * torch.tensor([2.0, 1.0, 1.0]) + torch.tensor([-1.0, 0.0, 2.0])   # 2..3 ahead
sky_xyz = torch.rand(sky_n, 3) * torch.tensor([200.0, 100.0, 1.0]) + torch.tensor([-100.0, -100.0, 100.0])
pv = {"xyz": torch.cat([near_xyz, sky_xyz]), "scale": torch.cat([torch.full((near_n, 3), 0.004), torch.full((sky_n, 3), 0.16)]),          # one pixel from the camera, as near
      "rot": torch.tensor([[1.0, 0, 0, 0]]).repeat(near_n + sky_n, 1), "opacity": torch.full((near_n + sky_n,), 0.98),
      "sh": torch.zeros(near_n + sky_n, 1, 3)}
b, kept = sp.preview_bytes(pv, limit=3000, eye=[0.0, 0.0, 0.0])
ys = np.frombuffer(b, "<f4").reshape(-1, 12)[:, 2]                       # z in the world = -z of the splats
check("live view over its limit: the near splats are kept, not only the far sky", kept == 3000 and float((ys > -10).mean()) > 0.3,
      f"{float((ys > -10).mean()) * 100:.0f} % near")
# ---- the node's own flight as a motion preset
s0 = {"p": [0.5, 0.2, 3.0], "yaw": 10.0, "pitch": -5.0}
base = sp.ahead(s0, 1.0)
P0 = np.array(s0["p"])
centre = P0 + sp.axes(s0)[2] * 2.0
look = (lambda v: float(np.dot(sp.axes(v)[2], (centre - np.array(v["p"])) / np.linalg.norm(centre - np.array(v["p"])))))
mv = {m: sp.motion_views(base, m, 2.0) for m in sp.MOTIONS}
check("motion ahead = the flight as before", mv["ahead"] == base)
check("every motion starts where the flight starts", all(v[0] == s0 for v in mv.values()))
check("turn: stays in place and turns 25 degrees each way",
      np.allclose(mv["turn left"][1]["p"], s0["p"]) and mv["turn right"][1]["yaw"] - s0["yaw"] == 25 and mv["turn left"][1]["yaw"] - s0["yaw"] == -25)
check("orbit: the same distance from the middle, still looking at it, to the named side",
      all(abs(np.linalg.norm(np.array(mv[m][1]["p"]) - centre) - 2.0) < 1e-6 and look(mv[m][1]) > 0.9999 for m in ("orbit left", "orbit right"))
      and np.dot(np.array(mv["orbit right"][1]["p"]) - P0, sp.axes(s0)[0]) > 0 > np.dot(np.array(mv["orbit left"][1]["p"]) - P0, sp.axes(s0)[0]))
check("wiggle: to both sides and back, looking at the middle",
      mv["wiggle"][-1] == s0 and all(look(v) > 0.9999 for v in mv["wiggle"][1:3])
      and np.dot(np.array(mv["wiggle"][1]["p"]) - P0, sp.axes(s0)[0]) > 0 > np.dot(np.array(mv["wiggle"][2]["p"]) - P0, sp.axes(s0)[0]))
check("rise: up, looking down at the middle", mv["rise"][1]["p"][1] > s0["p"][1] and look(mv["rise"][1]) > 0.9999)
check("a motion flies: the path moves or turns", all(len({(tuple(round(c, 6) for c in v["p"]), round(v["yaw"], 6)) for v in sp.path(m_v, 12)}) > 2 for m_v in mv.values()))
check("the level is read and kept in range", sp.level_of('{"level":[-23.4,999]}') == (-23.4, 180) and all(sp.level_of(x) == (0, 0) for x in ("", "[]", {"level": 5}, {"level": [1]}, {"level": ["x", None]})))

PLANS = ["", "{oops", "[]", "5", '"x"', json.dumps(V), json.dumps({"views": V, "level": [3, "x"]}),
         json.dumps({"views": [{"p": [1, "2", None], "yaw": "nan", "pitch": 95, "hold": 50, "pace": 9}, {"p": [1, 2]}, [1, 2, 3],
                               {"p": [0, 0, 0], "yaw": True, "pitch": -200, "hold": -1, "pace": 0.1}], "level": [999, -999]}),
         json.dumps({"views": V, "path": {"keys": [[0, 0, 0, 0, 95], [1, "x", 2, 3], [1, 1, 1, 1, 1], None], "seconds": 300, "steady": 9}, "use": "recorded"}),
         json.dumps({"views": [], "path": {"keys": [[0, 0, 0, 0, 0]] * 700, "seconds": 0, "steady": -1}, "use": "recorded"}),
         json.dumps({"path": {"keys": [[0, 0, 0, 0, 0], [1, 1, 1, 1, 1]]}, "use": "views"})]

# ---- the live view flies the same path as the render (web/kubakub_splat_path.js, run with node)
node = shutil.which("node")
if node:
    js = open(os.path.join(ROOT, "web", "kubakub_splat_path.js"), encoding="utf-8").read()
    sets = [V, views, V[:2], [HOME, HOME, {**HOME, "yaw": 90.0}], [HOME], [V[2], V[0], V[0], V[1], HOME],
            [{**V[0], "hold": 1.0}, {**V[1], "hold": 0.5, "pace": 0.4}, {**V[1], "hold": 0.7}, {**V[2], "pace": 3.0, "hold": 2.0}],
            [V[0], {**V[1], "hold": 25.0}, V[2]], [{**HOME, "hold": 2.0}]]
    recs = [REC, {**REC, "steady": 0}, {**REC, "steady": 2.0}, {"keys": hand[:3], "seconds": 0.2, "steady": 1.0}, {"keys": hand[:2], "seconds": 1.0, "steady": 0.3}]
    first, rsize = sp.first_view(tilted["xyz"])
    metas = [{"first": first, "size": rsize, "sample": False}, {"first": first, "size": rsize, "sample": True, "views": rviews}]
    js += ("; const own = " + json.dumps(metas) + ".map(m => " + json.dumps([(0, 0), LEV]) + ".map(l => ownViews(m, l).map(c => [...c.p, c.yaw, c.pitch])))"
           "; const out = " + json.dumps(sets) + ".map(v => ['smooth', 'linear'].map(e => { const f = flight(v, e, 5, 7); "
           "return Array.from({ length: 41 }, (_, i) => { const c = f(i / 40); return [...c.p, c.yaw, c.pitch, ...axes(c).flat()]; }); })); "
           "const rec = " + json.dumps(recs) + ".map(r => ['smooth', 'linear'].map(e => { const f = recorded(r, e); "
           "return Array.from({ length: 41 }, (_, i) => { const c = f(i / 40); return [...c.p, c.yaw, c.pitch]; }); })); "
           "const times = flight(" + json.dumps(flat) + ", 'linear', 4, 10).times; "
           "const poses = " + json.dumps([[v, l] for v in V for l in (LEV, (180, 0), (90, -45))]) + ".map(([v, l]) => { const c = relevel(v, [5, -7], l); "
           "return [...c.p, c.yaw, c.pitch, ...pose(v, l).flat()]; }); "
           "console.log(JSON.stringify({ out, rec, times, poses, own, MAX_HOLD, plans: " + json.dumps(PLANS) + ".map(readPlan) }));")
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
    py = []
    for v in V:
        for lv in (LEV, (180, 0), (90, -45)):
            c = sp.relevel(v, (5, -7), lv)
            py.append([*c["p"], c["yaw"], c["pitch"], *np.concatenate(sp.pose(v, lv))])
    check("the live view turns the cameras the same way", got is not None and np.allclose(np.array(got["poses"]), np.array(py), atol=1e-9))
    py = [[sp.own_views(sp.first_view(tilted["xyz"], lv)[0], rsize) for lv in ((0, 0), LEV)],
          [[sp.relevel(v, (0, 0), lv) for v in rviews] for lv in ((0, 0), LEV)]]
    same = got is not None and all(np.allclose(a, [[*c["p"], c["yaw"], c["pitch"]] for c in b], atol=1e-6)
                                   for x, y in zip(got["own"], py) for a, b in zip(x, y))
    check("the live view has the same own flight and the same limit for pauses", same and got["MAX_HOLD"] == sp.MAX_HOLD)
    js_plans = got["plans"] if got else []
    py_plans = [{"views": sp.views_of(t), "path": sp.recording_of(t), "level": list(sp.level_of(t))} for t in PLANS]
    js_plans = [{"views": p["views"], "path": p["path"] if p["use"] == "recorded" else None, "level": p["level"]} for p in js_plans]
    check("the live view reads a plan as the render does", js_plans == py_plans,
          next((f"{t[:60]}: {a} / {b}" for t, a, b in zip(PLANS, js_plans, py_plans) if a != b), ""))

    # the floor and the place inside (web/kubakub_splat_find.js), from splats as the live view has them
    def live(P, sc, turn=np.eye(3)):
        """Round splats of the size sc at the world points P, turned: 12 numbers each, as preview_bytes makes them."""
        out = np.zeros((len(P), 12), "<f4")
        out[:, :3], out[:, 3] = np.asarray(P) @ turn.T, 0.95
        out[:, 4] = out[:, 7] = out[:, 9] = sc * sc
        return out.tobytes()

    pts = [(1, 2, 3), (-1, 0.5, -2)]
    real = np.frombuffer(sp.preview_bytes(splats(pts, [0.3] * 2, [0.95] * 2, [(1, 0, 0)] * 2))[0], "<f4").reshape(-1, 12)
    check("the live view's numbers are where the finder looks", np.allclose(real[:, :10], np.frombuffer(live(pts, 0.3), "<f4").reshape(-1, 12)[:, :10]))
    one = splats([(0, 0, 0)], [1.0], [0.9], [(1, 0.5, 0)])
    one["scale"] = torch.tensor([[0.1, 0.2, 0.3]])
    one["rot"] = torch.tensor([[0.8, 0.36, 0.48, 0.0]])
    M = np.diag([1.0, -1, -1]) @ Rotation.from_quat([0.36, 0.48, 0.0, 0.8]).as_matrix() @ np.diag([0.1, 0.2, 0.3])
    real = np.frombuffer(sp.preview_bytes(one)[0], "<f4")
    check("the live view's covariance and colour of a turned splat", np.allclose(real[4:10], (M @ M.T)[[0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]], atol=1e-6)
          and [real[10] % 256, real[10] // 256, real[11]] == [255, 128, 0], str(real[10:]))

    def shell(n, parts):
        """Points on the sides of boxes (low corner, high corner)."""
        P, rg = [], np.random.default_rng(4)
        for lo, hi in parts:
            lo, hi = np.array(lo, float), np.array(hi, float)
            for c in range(3):
                for end in (lo, hi):
                    p = rg.uniform(lo, hi, (n, 3))
                    p[:, c] = end[c]
                    P.append(p)
        return np.concatenate(P)

    sample_w = room["xyz"].numpy() * [1, -1, -1]
    house = shell(6000, [((4 * k, 0, 0), (4 * k + 4, 2.6, 5)) for k in range(5)])
    figure = shell(4000, [((-0.5, 0, -0.4), (0.5, 6, 0.4)), ((-2, 4, -0.3), (2, 4.6, 0.3))])
    few = shell(60, [((0, 0, 0), (4, 3, 4))])                      # six walls of a few large splats
    wall = np.random.default_rng(6).uniform((0, 0, 0), (8, 5, 0.1), (20000, 3))
    cases = {"sample": live(sample_w, 0.03), "tilted": live(sample_w, 0.03, T.T), "house": live(house, 0.05),
             "figure": live(figure, 0.03), "few": live(few, 0.3), "wall": live(wall, 0.03), "empty": b""}
    with tempfile.TemporaryDirectory() as tmp:
        fn = os.path.join(tmp, "find.mjs")
        with open(fn, "w", encoding="utf-8") as fh:
            fh.write("import { readFileSync } from 'fs';\n" + open(os.path.join(ROOT, "web", "kubakub_splat_find.js"), encoding="utf-8").read()
                     + open(os.path.join(ROOT, "web", "kubakub_splat_path.js"), encoding="utf-8").read()
                     + "; const out = {}; for (const f of process.argv.slice(2)) { const b = readFileSync(f), d = new Float32Array(b.buffer, b.byteOffset, b.length / 4); "
                       "const floor = findFloor(d, upright([0, 0])); out[f.split(/[\\\\/]/).pop()] = { floor, inside: findInside(d, upright(floor || [0, 0])) }; } "
                       "console.log(JSON.stringify(out));")
        for nm, data in cases.items():
            with open(os.path.join(tmp, nm), "wb") as fh:
                fh.write(data)
        run = subprocess.run([node, fn, *(os.path.join(tmp, nm) for nm in cases)], capture_output=True, text=True, encoding="utf-8")
    got = json.loads(run.stdout) if run.returncode == 0 else None
    check("find: it runs", got is not None, run.stderr[:300])
    if got:
        check("find: a straight floor stays", np.allclose(got["sample"]["floor"], [0, 0], atol=0.3), str(got["sample"]["floor"]))
        up = sp.upright(got["tilted"]["floor"] or (0, 0)) @ T.T @ np.array([0, 1, 0])
        check("find: a tilted floor gets level", up[1] > math.cos(math.radians(0.5)), f"{got['tilted']['floor']}, {math.degrees(math.acos(min(1, up[1]))):.2f} degrees left")
        check("find: a wall alone has no floor and no inside", got["wall"] == {"floor": None, "inside": None}, str(got["wall"]))
        check("find: an empty splat is fine", got["empty"] == {"floor": None, "inside": None})
        p = np.array((got["sample"]["inside"] or {"p": [9, 9, 9]})["p"])
        check("find: inside the sample room", bool((p > [-1.8, 0.2, -3.8]).all() and (p < [1.8, 2.8, -0.2]).all()), str(p))
        p = np.array((got["house"]["inside"] or {"p": [99, 9, 9]})["p"])
        check("find: inside a long low house, not in a wall", bool((p > [0.3, 0.3, 0.3]).all() and (p < [19.7, 2.3, 4.7]).all()) and 0.3 < p[0] % 4 < 3.7, str(p))
        check("find: a hollow figure is no place to be", got["figure"]["inside"] is None, str(got["figure"]["inside"]))
        p = np.array((got["few"]["inside"] or {"p": [9, 9, 9]})["p"])
        check("find: walls of few large splats have no holes", bool((p > 0.5).all() and (p < [3.5, 2.5, 3.5]).all()), str(p))
else:
    print("skip the live view's path (node is not installed)")

# ---- land on the photo: the flight starts / ends exactly where the photo was taken, the photo fades in there
out_views = sp.motion_views([dict(sp.HOME)], "orbit left", 2.0)
for land in sp.LANDS:
    lv = sp.landed(out_views, land)
    first_home, last_home = sp._at_home(lv[0]), sp._at_home(lv[-1])
    want = {"off": (True, False), "start": (True, False), "end": (False, True), "start and end": (True, True)}[land]
    check(f"land {land}: starts / ends on the photo as asked", (first_home, last_home) == want, f"{len(lv)} views")
away = [{"p": [1.0, 0.0, 0.0], "yaw": 10.0, "pitch": 0.0}, {"p": [2.0, 0.0, 0.0], "yaw": 20.0, "pitch": 0.0}]
check("land: views that do not start at the photo get it in front", sp._at_home(sp.landed(away, "start")[0])
      and len(sp.landed(away, "start")) == 3)
cams_land = sp.path(sp.landed(out_views, "start and end"), 50, "smooth", 2.0, 5.0)
check("land start and end: the first and the last frame are the photo's camera",
      all(max(abs(a - b) for a, b in zip(c["p"], [0, 0, 0])) < 1e-6 and abs(c["yaw"]) < 1e-6 for c in (cams_land[0], cams_land[-1]))
      and max(abs(c["yaw"]) for c in cams_land) > 5)
wts = sp.land_weights(125, 25, "start and end")
check("land weights: the photo itself on the landing frames, fading within half a second", wts[0] == 1 and wts[-1] == 1
      and wts[13] == 0 and wts[62] == 0 and 0 < wts[5] < 1, f"{np.round(wts[:14], 2)}")
check("land weights: off = none; short flights fade within a fifth", not sp.land_weights(50, 25, "off").any()
      and (sp.land_weights(10, 25, "start") > 0).sum() == 2)
check("photo fov: over the shorter side", abs(sp.photo_fov((0.5, 0.5, 0.5, 0.5), 100, 100) - 90) < 1e-6
      and abs(sp.photo_fov((0.5, 0.8, 0.5, 0.5), 160, 100) - math.degrees(2 * math.atan(0.5 / 0.8))) < 1e-6)

# ---- the splat hears the song: voices per region group, energy per splat, pop / grow / glow
_ss_spec = importlib.util.spec_from_file_location("kk_splat_sound", os.path.join(ROOT, "kubakub", "splat_sound.py"))
ss = importlib.util.module_from_spec(_ss_spec)
_ss_spec.loader.exec_module(ss)
grp = {"windows": list(range(1, 21)), "piers": [21, 22, 23], "cornice": [24], "door": [25], "roof": [26]}
vo = ss.voices_of(grp)
check("sound voices: the group with the most regions takes the beat, then highs, mids, bass, the rest off",
      [vo[k] for k in ("windows", "piers")] == ["beat", "high"] and sorted([vo["cornice"], vo["door"], vo["roof"]]) == ["bass", "mid", "off"], f"{vo}")
vo2 = ss.voices_of(grp, {"windows": "bass", "piers": "nonsense"})
check("sound voices: a chosen voice wins, a broken one is ignored", vo2["windows"] == "bass" and vo2["piers"] == "high")
lab = np.zeros((10, 20), np.int64)
lab[:, 10:] = 1                                       # the right half is region 1
pts = np.array([[-0.5, 0.0, 2.0], [0.5, 0.0, 2.0], [0.0, 0.0, -1.0], [9.0, 0.0, 1.0]])
reg = ss.region_of_splats(pts, (0.5, 0.5, 0.5, 0.5), lab)
check("sound regions: a splat belongs to the region its centre is seen in from the photo; behind or outside = -1",
      reg.tolist() == [0, 1, -1, -1], f"{reg.tolist()}")
voi = ss.voice_of_splats(np.array([1, 21, 0, -1, 26]), grp, vo)
check("sound regions: region ids -> voices, outside and unlisted = off",
      [ss.VOICES[i] for i in voi] == ["beat", "high", "off", "off", vo["roof"]], f"{[ss.VOICES[i] for i in voi]}")
sn = {"level": 0.5, "low": 0.9, "mid": 0.2, "high": 0.1, "beat": 0.8, "bands": [1.0, 0, 0, 0, 0, 0, 0, 0.3]}
e_v = ss.energy(sn, voice=torch.tensor([0, 1, 4]))
e_d = ss.energy(sn, depth=torch.tensor([1.0, 0.0]))
check("sound energy: off = 0, beat = beat squared, bass = low; by depth far = the lowest band, near = the highest",
      torch.allclose(e_v, torch.tensor([0.0, 0.64, 0.9])) and torch.allclose(e_d, torch.tensor([1.0, 0.3])), f"{e_v.tolist()} {e_d.tolist()}")
gs = {"xyz": torch.tensor([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0]]), "scale": torch.full((2, 3), 0.1),
      "rot": torch.tensor([[1.0, 0, 0, 0]] * 2), "opacity": torch.ones(2), "sh": torch.zeros(2, 1, 3)}
am = ss.amounts_of({"burst": 1.0, "size": 1.0, "glow": 1.0, "sparkle": 0.0, "junk": 5})
ga = ss.apply(gs, torch.tensor([1.0, 0.0]), am, 0.0, 1.0)
check("sound apply: the loud splat comes towards the viewer, grows, lights up; the quiet one stays",
      ga["xyz"][0, 2] < 2.0 and ga["scale"][0, 0] > 0.1 and ga["sh"][0, 0, 0] > 0 and torch.equal(ga["xyz"][1], gs["xyz"][1])
      and torch.equal(ga["sh"][1], gs["sh"][1]) and torch.equal(gs["sh"], torch.zeros(2, 1, 3)), f"{ga['xyz'][0].tolist()}")
gsp = ss.apply(gs, torch.zeros(2), ss.amounts_of({"sparkle": 1.0, "glow": 0, "burst": 0, "size": 0}), 1.0, 3.0, torch.tensor([0.0, 0.0]))
check("sound apply: splats that do not listen never sparkle", torch.equal(gsp["sh"], gs["sh"]))
check("sound amounts: missing / broken = default, clamped", ss.amounts_of(None) == ss.AMOUNTS
      and ss.amounts_of({"burst": 99, "glow": "x"})["burst"] == 2.0 and ss.amounts_of({"glow": "x"})["glow"] == ss.AMOUNTS["glow"])
dsh = ss.depth_share(torch.tensor([[0.0, 0, 1], [0, 0, 5], [0, 0, 9]]))
check("sound depth: near 0 ... far 1", float(dsh[0]) < 0.05 and float(dsh[-1]) > 0.95, f"{dsh.tolist()}")

# ---- the dream: flocks of splats drift on swirls
_sd_spec = importlib.util.spec_from_file_location("kk_splat_dream", os.path.join(ROOT, "kubakub", "splat_dream.py"))
sd = importlib.util.module_from_spec(_sd_spec)
_sd_spec.loader.exec_module(sd)
rs = np.random.default_rng(5)
place = torch.tensor(rs.uniform(-3, 3, (20000, 3)) + [0, 0, 6], dtype=torch.float32)
gd = {"xyz": place, "scale": torch.full((20000, 3), 0.02), "opacity": torch.ones(20000)}
moved = {a: torch.linalg.vector_norm(sd.apply(gd, 1.3, a, 6.0)["xyz"][:20000] - place, dim=1) for a in (0.3, 0.6, 1.0)}
check("dream 0: the splat as it is", sd.apply(gd, 1.3, 0.0, 6.0) is gd)
check("dream: a larger amount moves more; at 0.3 much of the place stays", moved[0.3].mean() < moved[0.6].mean() < moved[1.0].mean()
      and float((moved[0.3] < 0.01).float().mean()) > 0.3, f"mean {[round(float(m.mean()), 3) for m in moved.values()]}, still at 0.3: {float((moved[0.3] < 0.01).float().mean()):.2f}")
a0, a1 = (sd.apply(gd, t, 1.0, 6.0)["xyz"] for t in (1.3, 1.34))
check("dream: no jumps from frame to frame", float(torch.linalg.vector_norm(a1 - a0, dim=1).max()) < 0.25, f"{float(torch.linalg.vector_norm(a1 - a0, dim=1).max()):.3f} of 6")
check("dream: the same on every scale", torch.allclose(sd.apply({"xyz": place * 50, "scale": gd["scale"], "opacity": gd["opacity"]}, 1.3, 1.0, 300.0)["xyz"] / 50, sd.apply(gd, 1.3, 1.0, 6.0)["xyz"], atol=2e-2))
px = torch.tensor(rs.uniform(-4, 4, (500, 3)), dtype=torch.float64)
div = sum((sd.swirl(px + torch.eye(3, dtype=torch.float64)[i] * 1e-4, 0.7)[:, i] - sd.swirl(px - torch.eye(3, dtype=torch.float64)[i] * 1e-4, 0.7)[:, i]) / 2e-4 for i in range(3))
check("dream: the swirls have no sources (the splats do not bunch up)", float(div.abs().max()) < 2e-3, f"{float(div.abs().max()):.1e}")
part = float((sd.strays(place / (sd.SWIRL * 6)) > 0.5).float().mean())
both = sd.apply(gd, 1.3, 1.0, 6.0)
check("dream: the strays are extra copies that fly further, so the wall keeps its splats", len(both["xyz"]) > 20000 and len({len(v) for v in both.values()}) == 1
      and torch.equal(both["opacity"][:20000], gd["opacity"]) and bool((both["scale"][20000:] <= gd["scale"][0, 0]).all()))
check("dream: a splat that also hears a song keeps its own swirl", torch.allclose(sd.apply({**gd, "xyz": place + 0.1}, 1.3, 1.0, 6.0, place)["xyz"], both["xyz"] + 0.1, atol=1e-4))
check("dream: the strays are a few of them", 0.02 < part < 0.2, f"{part:.3f}")
env = [sd.envelope(t, 6.0, "start and end") for t in (0, 0.2, 3.0, 5.9, 6.0)]
check("dream: everything is in its place when the film lands", env[0] == env[1] == env[3] == env[4] == 0 and env[2] == 1
      and sd.envelope(0, 6.0) == 1 and sd.envelope(6.0, 6.0, "start") == 1, f"{env}")
js = open(os.path.join(ROOT, "web", "kubakub_splat.js"), encoding="utf-8").read()
check("dream: the live view has the same numbers of waves and steps",
      f"WAVES = {len(sd.WAVES)}, FLOW = {sd.FLOW}, STEPS = {sd.STEPS};" in js)

print("FAILED: " + ", ".join(FAILED) if FAILED else "all splat tests passed")
sys.exit(1 if FAILED else 0)
