"""kubakub splat grow (kubakub/splat_grow.py and its node) on the CPU, without a model: the made-up scene of
test_splat_lift, the picture model replaced by the true picture and the depth model by the true depth (at another
scale, as a depth model gives it)."""
import math
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = sys.argv[:1] + ["--cpu"]
import _pack  # noqa: E402,F401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))     # ComfyUI first (its nodes, comfy_api)
from kubakub import splat as sp  # noqa: E402
from kubakub import splat_grow as sg  # noqa: E402
from kubakub import splat_lift as sl  # noqa: E402
from kubakub import splat_tune as st  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


def truth(c, w, h, fov):
    """The exact picture and depth along the view of the sample scene from camera c."""
    right, up, fwd = (sp.flip(a) for a in sp.axes(c))
    f = h / 2 / math.tan(math.radians(fov) / 2)
    x, y = np.meshgrid((np.arange(w) + 0.5 - w / 2) / f, (np.arange(h) + 0.5 - h / 2) / f)
    d = fwd + x[..., None] * right - y[..., None] * up
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    rgb, dist = sl.trace(sp.flip(c["p"]), d / n)
    return rgb.astype(np.float32), (dist / n[..., 0]).astype(np.float32)


dev = torch.device("cpu")
start = {"p": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0}

# ---- the flight to grow for
for motion in sp.MOTIONS:
    v = sg.grow_views(start, motion, 2.0, 2.0)
    check(f"grow views, {motion}: start where the photo was, all numbers", v[0]["p"] == [0.0, 0.0, 0.0]
          and all(np.isfinite([*x["p"], x["yaw"], x["pitch"]]).all() for x in v))
v = sg.grow_views(start, "turn right", 2.0, 2.0)
check("turn right, twice as far: 60 degrees, in place", abs(v[-1]["yaw"] - 60) < 1e-6 and v[-1]["p"] == [0.0, 0.0, 0.0])
v = sg.grow_views(start, "orbit left", 2.0, 2.0)
centre = np.array(start["p"]) + sp.axes(start)[2] * 2.0
check("orbit: every view at the same distance from the middle, 40 degrees",
      all(abs(np.linalg.norm(np.subtract(x["p"], centre)) - 2.0) < 1e-6 for x in v) and abs(v[-1]["yaw"] - 40) < 1e-6,
      f"{len(v)} views")
v = sg.grow_views(start, "ahead", 2.0, 1.0)
check("ahead: forwards (the views look along -Z)", v[-1]["p"][2] < -0.5)
cams = sg.grow_cameras(sg.grow_views(start, "orbit left", 2.0, 2.0), 2.0, 8)
turns = [abs(b["yaw"] - a["yaw"]) for a, b in zip([start] + cams, cams)]
check("grow cameras: small steps, the last one at the end", max(turns) <= sg.STEP_TURN + 1e-6 and abs(cams[-1]["yaw"] - 40) < 1e-3,
      f"{len(cams)} steps, largest {max(turns):.1f} deg")
check("grow cameras: at most max_steps", len(sg.grow_cameras(sg.grow_views(start, "turn left", 2.0, 5.0), 2.0, 3)) == 3)

# ---- drapes: a splat stretched along its ray at a depth jump is squashed; from the photo it looks the same
z = np.full((40, 60), 4.0, np.float32)
z[:, 30:] = 8.0
photo = sg.Photo(np.full((40, 60, 3), 0.5, np.float32), z, np.ones(z.shape, bool), (0.6, 0.9, 0.5, 0.5), 5.0)
xyz = np.array([[0.0, 0.0, 6.0], [0.0, 0.0, 6.0]], np.float32)
q_long = [1.0, 0.0, 0.0, 0.0]                                  # identity: sizes along x, y, z of the photo's frame
g = sp.packed(xyz, np.array([[0.02, 0.02, 1.5], [0.3, 0.3, 0.01]], np.float32), np.array([q_long, q_long], np.float32),
              0.9, np.full((2, 3), 0.5, np.float32))
s = sg.stretch(g)
d = sg.drapes(g, photo)
check("drapes: the long one along the ray, not the flat one", bool(d[0]) and not bool(d[1]), f"stretch {s.round(1)}")
q = sg.squash(g, d)
check("squashed: no longer long along the ray, as wide across", sg.stretch(q)[0] < 1.0
      and abs(float(q["scale"][0].max()) - 0.02) < 1e-3 and torch.equal(q["scale"][1], g["scale"][1]))
c0 = {"p": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0}
a = sp.render({k: v.float() for k, v in g.items()}, c0, 60, 40, 60.0)[0]
b = sp.render({k: v.float() for k, v in q.items()}, c0, 60, 40, 60.0)[0]
check("squashed: from the photo the same picture", float((a - b).abs().max()) < 0.02, f"{float((a - b).abs().max()):.3f}")

# ---- colours and depth of a painted view
rng = np.random.default_rng(0)
fill = rng.random((64, 64, 3)).astype(np.float32)
hole = np.zeros((64, 64), bool)
hole[:, 40:] = True
raw = (fill * 0.8 + 0.1).astype(np.float32)
m = sg.match_colours(fill, raw, hole)
check("colour match: the model's shift is undone in the holes", float(np.abs(m - fill)[hole].max()) < 1e-3)
zr = np.full((64, 64), 3.0, np.float32)
zr[hole] = 0
zn, scale = sg.tie_depth(np.full((64, 64), 1.5, np.float32), np.ones((64, 64), bool), zr, hole)
check("depth tie: another scale is found, the holes follow", abs(scale - 2.0) < 1e-3 and float(np.abs(zn - 3.0).max()) < 1e-2)
try:
    sg.tie_depth(np.ones((64, 64), np.float32), np.ones((64, 64), bool), np.zeros((64, 64), np.float32), np.ones((64, 64), bool))
    check("depth tie: a view without anything known says so", False)
except ValueError as e:
    check("depth tie: a view without anything known says so", "steps smaller" in str(e))

yy, xx = np.mgrid[0:200, 0:300]
ramp = (2 + xx / 300).astype(np.float32)
mid_hole = (xx > 100) & (xx < 220) & (yy > 50) & (yy < 160)
zt, _ = sg.tie_depth(np.ones(ramp.shape, np.float32), np.ones(ramp.shape, bool), np.where(mid_hole, 0, ramp), mid_hole)
check("harmonic tie: a sloped surface goes on through the hole, no seam", float(np.abs(zt - ramp)[mid_hole].max()) < 0.01,
      f"largest error {float(np.abs(zt - ramp)[mid_hole].max()):.4f}")

# ---- one grow step on the made-up scene: the painted view is the truth, the depth model gives half the distances
W, H, F = 120, 80, 0.6
rays, px, length = sl.photo_rays(W, H, F, F * W / H)
rgb, dist = sl.trace((0, 0, 0), rays)
zph = (dist * rays[..., 2]).astype(np.float32)
g0, n0 = st.start(rgb, dist, rays, px, 10.0)
K = (F, F * W / H, 0.5, 0.5)
middle = float(np.median(dist))
torch.manual_seed(0)
with torch.inference_mode():
    tuned, _ = st.tune({k: v.clone() for k, v in g0.items()}, n0, rgb, zph, np.ones(zph.shape, bool),
                       (F * W, F * W, W / 2, H / 2), middle, 40, dev)
n1 = len(tuned["xyz"]) - (len(g0["xyz"]) - n0)
ph = sg.Photo(rgb, zph, np.ones(zph.shape, bool), K, middle)
cam = sg.grow_views(start, "turn right", middle, 1.0)[-1]
flight = sg.flight_cameras(sg.grow_views(start, "turn right", middle, 1.0), middle)
j, share = sg.next_camera(sg.seen_front(tuned, n1, ph), ph, flight, 0, dev)
check("scan: the first frame of the turn with enough hole is found", j is not None and 0 < j < len(flight) and share > sg.TRIGGER,
      f"frame {j} of {len(flight) - 1}, {share * 100:.0f} %")
still = sg.flight_cameras([start, start], middle)
check("scan: a flight that stays where the photo was: only its start, wider than the photo, is grown",
      sg.next_camera(sg.seen_front(tuned, n1, ph), ph, still, -1, dev)[0] == 0)
check("grown views: a film frame wide, a little wider than the flight sees", ph.vw / ph.vh > 1.7 and ph.vfov >= sg.VIEW_FOV + sg.MARGIN,
      f"{ph.vw}x{ph.vh}, {ph.vfov:.0f} deg")
pre, hole, dep, covered, blur = sg.holes(tuned, n1, ph, cam, dev)
check("a turned view has holes", hole.mean() > 0.1, f"{hole.mean() * 100:.0f} %")
true_rgb, true_z = truth(cam, ph.vw, ph.vh, ph.vfov)
fill = np.where(hole[..., None], true_rgb, pre.astype(np.float32) / 255).astype(np.float32)
with torch.inference_mode():
    grown, n2, rec, notes = sg.grow_step(tuned, n1, ph, cam, fill, true_rgb, hole, dep, lambda pic: (true_z * 0.5, np.ones(true_z.shape, bool)),
                                         [], dev, steps=40)
fine = all(bool(torch.isfinite(v).all()) for v in grown.values())
check("grown: only numbers, more splats", fine and len(grown["xyz"]) > len(tuned["xyz"]), notes[0])
_, hole2, _, _, _ = sg.holes(grown, n2, ph, cam, dev)
check("grown: the turned view has (almost) no holes left", hole2.mean() < 0.25 * hole.mean(), f"{hole.mean() * 100:.0f} -> {hole2.mean() * 100:.0f} %")
seen_new = sp.render({k: v.float() for k, v in grown.items()}, cam, ph.vw, ph.vh, ph.vfov)[0].numpy()
err = float(np.abs(seen_new - true_rgb)[hole].mean())
check("grown: what was added is the true scene", err < 0.1,   # a checkerboard at 144x80: blocks blur it a little
      f"mean error in the holes {err:.3f}")
p0 = sp.render({k: v.float() for k, v in tuned.items()}, c0, W, H, ph.fov)[0].numpy()
p1 = sp.render({k: v.float() for k, v in grown.items()}, c0, W, H, ph.fov)[0].numpy()
db = [10 * math.log10(1 / float(((p - rgb) ** 2).mean())) for p in (p0, p1)]
check("grown: the photo's own view is kept", db[1] > db[0] - 1.0, f"{db[0]:.1f} -> {db[1]:.1f} dB")

# ---- coming close: the splats there are drawn blurry, found, split and trained sharp
near_cam = {"p": [0.0, 0.0, -0.6 * middle], "yaw": 0.0, "pitch": 0.0}       # straight ahead, 60 % of the way
_, h3, _, _, blur3 = sg.holes(tuned, n1, ph, near_cam, dev)
check("closer: the blurry part is found", blur3.mean() > 0.2, f"{blur3.mean() * 100:.0f} % blurry, {h3.mean() * 100:.0f} % holes")
_, _, _, _, blur0 = sg.holes(tuned, n1, ph, start, dev)
check("closer: from where the photo was nothing is blurry", blur0.mean() < 0.02, f"{blur0.mean() * 100:.1f} %")
true3, tz3 = truth(near_cam, ph.vw, ph.vh, ph.vfov)
before3 = sp.render({k: v.float() for k, v in tuned.items()}, near_cam, ph.vw, ph.vh, ph.vfov)[0].numpy()
with torch.inference_mode():
    g3, n3, rec3, notes3 = sg.grow_step(tuned, n1, ph, near_cam, true3, true3, h3, tz3, lambda pic: (tz3 * 0.5, np.ones(tz3.shape, bool)),
                                        [], dev, steps=60, blur=blur3)
after3 = sp.render({k: v.float() for k, v in g3.items()}, near_cam, ph.vw, ph.vh, ph.vfov)[0].numpy()
sh = [sg.sharpness((np.clip(a, 0, 1) * 255).astype(np.uint8)) for a in (before3, after3)]
e3 = [float(np.abs(a - true3)[blur3].mean()) for a in (before3, after3)]
check("closer: split for detail, truer there", "split for detail" in notes3[0] and rec3["rgb"].shape[0] == ph.vh
      and e3[1] < e3[0], f"{notes3[0].split(',')[1].strip()}; error {e3[0]:.3f} -> {e3[1]:.3f}; sharpness {sh[0]:.1f} -> {sh[1]:.1f}")
ph.refs.append((rec3["R"], rec3["eye"]))
_, _, _, _, blur4 = sg.holes(g3, n3, ph, near_cam, dev)
check("closer: once refined from there, the same view is not blurry again", blur4.mean() < 0.02, f"{blur4.mean() * 100:.1f} %")
ph.refs.clear()
p3 = sp.render({k: v.float() for k, v in g3.items()}, c0, W, H, ph.fov)[0].numpy()
db3 = 10 * math.log10(1 / float(((p3 - rgb) ** 2).mean()))
check("closer: the photo's own view is kept", db3 > db[0] - 1.0, f"{db[0]:.1f} -> {db3:.1f} dB")

# ---- needles (long along one axis: a wall the photo saw at a slant) are split along their length
needle = {"xyz": torch.tensor([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0]]), "scale": torch.tensor([[0.8, 0.02, 0.02], [0.1, 0.1, 0.01]]),
          "rot": torch.tensor([[1.0, 0, 0, 0], [1.0, 0, 0, 0]]), "opacity": torch.tensor([0.9, 0.9]),
          "sh": torch.zeros(2, 1, 3)}
pc = sg.pieces_of(needle, np.array([20.0, 20.0]))
cut = sg.split(needle, np.array([True, True]), pc)
xs = cut["xyz"][:, 0]
kids = torch.arange(len(cut["xyz"])) >= 4                 # the flat one's 4 kids come first, the needle's pieces after
check("needles: split along their length into short pieces, over the same stretch; flat ones into 4",
      pc[0] == 8 and pc[1] == 4 and len(cut["xyz"]) == 12 and int(kids.sum()) == 8
      and float(xs[kids].min()) < -1.2 and float(xs[kids].max()) > 1.2
      and float(cut["scale"][kids, 0].max()) < 0.25 and abs(float(cut["scale"][kids, 1].max()) - 0.02) < 1e-6,
      f"pieces {pc.tolist()}, needle pieces {int(kids.sum())} from {float(xs[kids].min()):.2f} to {float(xs[kids].max()):.2f}, "
      f"long sigma {float(cut['scale'][kids, 0].max()):.3f}")
cam_n = {"p": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0}
a0 = sp.render({k: v[:1] for k, v in needle.items()}, cam_n, 200, 120, 60.0)[1].numpy()
a1 = sp.render({k: v[kids] for k, v in cut.items()}, cam_n, 200, 120, 60.0)[1].numpy()
check("needles: the pieces cover what the needle covered", abs(float(a1.sum()) / max(float(a0.sum()), 1e-9) - 1) < 0.2,
      f"coverage {float(a0.sum()):.0f} -> {float(a1.sum()):.0f}")

# ---- memory: the training plans with the free graphics card memory instead of running out mid-way
sg.MIN_VIEW = 16                                   # the made-up views are only 80 high
with torch.inference_mode(False):
    spl = st._Splats(g3, n3, dev)
    eye3 = lambda r: (torch.tensor(r["R"], dtype=torch.float32), torch.tensor(r["eye"], dtype=torch.float32))   # noqa: E731
    mk = (lambda r: st._View(spl, *eye3(r), r["rgb"].shape[1], r["rgb"].shape[0], r["f"], r["f"],
                             r["rgb"].shape[1] / 2, r["rgb"].shape[0] / 2, 0.01 * middle, build=False))
    vph = st._View(spl, torch.eye(3), torch.zeros(3), W, H, F * W, F * W, W / 2, H / 2, 0.01 * middle, build=False)
    recs_m = [rec, rec3]
    vs = [vph] + [mk(r) for r in recs_m]
    pr = [v.pairs() for v in vs]
    built = st._View(spl, *eye3(rec3), rec3["rgb"].shape[1], rec3["rgb"].shape[0], rec3["f"], rec3["f"],
                     rec3["rgb"].shape[1] / 2, rec3["rgb"].shape[0] / 2, 0.01 * middle)
    check("memory: the pair estimate is never below what is built", pr[2] >= len(built.pix), f"{pr[2]:,} >= {len(built.pix):,}")
    full = sg.need(pr, len(g3["xyz"]))
    same, recs_same, nt = sg.fit_views(list(vs), recs_m, len(g3["xyz"]), full / sg.FREE_PART * 1.01, 0.01 * middle)
    check("memory: enough free = nothing changes", not nt and [v.h for v in same] == [v.h for v in vs])
    tight = (sg.need([pr[0], pr[2]], len(g3["xyz"])) + 1) / sg.FREE_PART          # room for the photo + the newest
    small, recs_small, nt = sg.fit_views(list(vs), recs_m, len(g3["xyz"]), tight, 0.01 * middle)
    check("memory: short of memory = the oldest view left out, the newest kept at full size, the photo kept",
          len(small) == 2 and small[0].h == H and small[1].h == vs[2].h and len(recs_small) == 1
          and recs_small[0]["rgb"].shape[0] == vs[2].h and "view 1 left out" in nt[0], "; ".join(nt))
    tighter = (sg.need([pr[0], pr[2] // 2], len(g3["xyz"])) + 1) / sg.FREE_PART
    small, recs_small, nt = sg.fit_views(list(vs), recs_m, len(g3["xyz"]), tighter, 0.01 * middle)
    check("memory: shorter still = the newest trained in crops at full size, its picture kept whole",
          len(small) == 2 and isinstance(small[1], sg.Tiled) and small[1].H == vs[2].h
          and recs_small[0]["rgb"].shape[0] == vs[2].h and recs_small[0]["tiles"] >= 2
          and small[1].pairs() < pr[2] and any("crops" in t for t in nt), "; ".join(nt))
    mt0, sg.MAX_TILES = sg.MAX_TILES, 1               # crops not allowed: then the newest is made smaller
    try:
        small, recs_small, nt = sg.fit_views(list(vs), recs_m, len(g3["xyz"]), tighter, 0.01 * middle)
    finally:
        sg.MAX_TILES = mt0
    fits = sg.need([v.pairs() for v in small], len(g3["xyz"])) <= sg.FREE_PART * tighter
    check("memory: where crops are not enough, the newest is made smaller, its picture with it", fits and len(small) == 2
          and not isinstance(small[1], sg.Tiled) and small[1].h < vs[2].h and recs_small[0]["rgb"].shape[0] == small[1].h
          and recs_m[1]["rgb"].shape[0] == vs[2].h, "; ".join(nt))
    try:
        sg.fit_views(list(vs), recs_m, len(g3["xyz"]), 1e6, 0.01 * middle)
        check("memory: far too little = a clear message", False)
    except RuntimeError as e:
        check("memory: far too little = a clear message", "graphics card" in str(e) and "how_far" in str(e))
    for v in vs:
        v.build()
    old_pps = st.PAIRS_PER_STEP
    st.PAIRS_PER_STEP = 1000
    try:
        bands = [sg.band_of(v) for v in vs]
    finally:
        st.PAIRS_PER_STEP = old_pps
    check("memory: rows with many pairs = fewer rows per training step", all(16 <= b <= sg.BAND for b in bands)
          and min(bands) < min(sg.BAND, H), f"{bands}")
    del spl, vs, built, same, small
with torch.inference_mode():
    gt, nt_, notes_t = sg.train(g3, n3, ph, [rec, rec3], dev, steps=4, free=tight)
check("memory: training on a short card leaves the old view out, says so", any("left out" in t for t in notes_t)
      and all(bool(torch.isfinite(v).all()) for v in gt.values()), "; ".join(notes_t))
with torch.inference_mode():
    gt2, _, notes_t2 = sg.train(g3, n3, ph, [rec, rec3], dev, steps=40, free=tighter)
r3 = sp.render({k: v.float() for k, v in gt2.items()}, near_cam, ph.vw, ph.vh, ph.vfov)[0].numpy()
e_t = float(np.abs(r3 - true3)[blur3].mean())
mt = sg.MAX_TILES
sg.MAX_TILES = 1
try:
    with torch.inference_mode():
        gt3, _, notes_t3 = sg.train(g3, n3, ph, [rec, rec3], dev, steps=40, free=tighter)
finally:
    sg.MAX_TILES = mt
r4 = sp.render({k: v.float() for k, v in gt3.items()}, near_cam, ph.vw, ph.vh, ph.vfov)[0].numpy()
print("     (the same made smaller instead:", "; ".join(notes_t3), f"; error where refined {float(np.abs(r4 - true3)[blur3].mean()):.3f})")
check("memory: training the newest view in crops works, all of it is trained", any("crops" in t for t in notes_t2)
      and all(bool(torch.isfinite(v).all()) for v in gt2.values()) and e_t < e3[0] + 0.01,
      f"{'; '.join(notes_t2)}; error where refined {e3[0]:.3f} -> {e_t:.3f}")

# ---- the ground: the photo's floor as a plane, a painted floor guessed at another slope laid back onto it
gp = sg.ground_plane(ph)
check("ground: the photo's floor is found (y down, 1.5 below the camera)", gp is not None and gp[0][1] < -0.98
      and abs(gp[1] - 1.5) < 0.05, f"n {np.round(gp[0], 3) if gp else None}, height {gp[1] if gp else 0:.3f}")
floor_cam = {"p": [0.0, 0.0, 0.0], "yaw": 70.0, "pitch": -20.0}
_, hf, _, _, _ = sg.holes(tuned, n1, ph, floor_cam, dev)
tf_rgb, tf_z = truth(floor_cam, ph.vw, ph.vh, ph.vfov)
yy_f = (np.arange(ph.vh)[:, None] + 0.5 - ph.vh / 2) / ph.vf
tilted = (tf_z * np.exp(0.25 * yy_f)).astype(np.float32)        # rows lower down further away: a ground at another slope
zl, part = sg.lock_ground(tilted, np.ones(tf_z.shape, bool), hf, floor_cam, ph)
Rf, ef = sg._camera(floor_cam)
xf, yf = np.meshgrid((np.arange(ph.vw) + 0.5 - ph.vw / 2) / ph.vf, (np.arange(ph.vh) + 0.5 - ph.vh / 2) / ph.vf)
fp = (np.stack([xf, yf, np.ones_like(xf)], -1) * tf_z[..., None]) @ Rf + ef
on_floor = hf & (np.abs(fp[..., 1] - 1.5) < 0.02)
e_before = float(np.abs(np.log(tilted / tf_z))[on_floor].mean()) if on_floor.any() else 0.0
e_after = float(np.abs(np.log(zl / tf_z))[on_floor].mean()) if on_floor.any() else 0.0
check("ground lock: a painted floor at another slope is laid back onto the photo's", on_floor.mean() > 0.02 and part > 0.02
      and e_after < 0.3 * e_before, f"floor {on_floor.mean() * 100:.0f} % of the view, locked {part * 100:.0f} %, "
      f"depth error {e_before:.3f} -> {e_after:.3f}")
half_cam = {"p": [0.0, 0.0, 0.0], "yaw": 35.0, "pitch": -25.0}     # half in the photo: its floor next to the painted one
_, hh_, _, _, _ = sg.holes(tuned, n1, ph, half_cam, dev)
_, th_z = truth(half_cam, ph.vw, ph.vh, ph.vfov)
Rh, eh = sg._camera(half_cam)
hp = (np.stack([xf, yf, np.ones_like(xf)], -1) * th_z[..., None]) @ Rh + eh
fl_h = np.abs(hp[..., 1] - 1.5) < 0.02
off_z = np.where(hh_, th_z * np.exp(0.25 * yy_f), th_z * math.exp(0.05)).astype(np.float32)   # the splat's floor 5 % off
zo, _ = sg.lock_ground(off_z, np.ones(th_z.shape, bool), hh_, half_cam, ph)
rim = hh_ & fl_h & (cv2.dilate((~hh_).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
inner = hh_ & fl_h & (cv2.erode(hh_.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0)
step = float(np.abs(np.log(zo / th_z) - 0.05)[rim].mean()) if rim.any() else 1.0
check("ground lock: the painted floor meets the splat's own floor without a step", rim.sum() > 50 and step < 0.01,
      f"{int((fl_h & ~hh_).sum())} px of its own floor; at the border {step:.4f} off the splat's floor; inside {float(np.log(zo / th_z)[inner].mean()) if inner.any() else 0:+.3f} (plane 0, splat +0.05)")
wall = hf & ~on_floor & (np.abs(fp[..., 1] - 1.5) > 0.3)
check("ground lock: what stands on it stays", float(np.abs(np.log(zl / tilted))[wall].mean()) < 0.02 if wall.any() else True,
      f"wall change {float(np.abs(np.log(zl / tilted))[wall].mean()) if wall.any() else 0:.4f}")

# ---- the training repeats with the same seed; a new splat that covers the photo's own view is caught and dropped
band0 = sg.BAND
sg.BAND = 16                                     # the test views fit in one band: rows to choose only in smaller ones
try:
    with torch.inference_mode():
        sa, _, _ = sg.train(tuned, n1, ph, [rec], dev, steps=6, seed=7)
        sb, _, _ = sg.train(tuned, n1, ph, [rec], dev, steps=6, seed=7)
        sc, _, _ = sg.train(tuned, n1, ph, [rec], dev, steps=6, seed=8)
finally:
    sg.BAND = band0
# (up to rounding: threads and the card add the pixels up in another order each time, about 1e-6)
apart = lambda a, b: max(float((a[k].float() - b[k].float()).abs().max()) for k in ("xyz", "sh"))  # noqa: E731
check("seed: the same seed trains the same, another one not", apart(sa, sb) < 1e-4 and apart(sa, sc) > 1e-2,
      f"same seed {apart(sa, sb):.1e}, another seed {apart(sa, sc):.1e}")
blob = sp.packed(np.array([[0.0, 0.0, 0.3 * middle]], np.float32), np.full((1, 3), 0.2 * middle, np.float32),
                 np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), 0.95, np.array([[1.0, 0.0, 1.0]], np.float32))
gb = {k: torch.cat([tuned[k][:n1].float(), blob[k].float(), tuned[k][n1:].float()]) for k in tuned}
ph.db = 40.0
with torch.inference_mode():
    gg, _, ng_ = sg.train(gb, n1 + 1, ph, [rec], dev, steps=4, new=(n1, n1 + 1))
ph.db = 40.0
with torch.inference_mode():
    gn, _, nn_notes = sg.train(gb, n1 + 1, ph, [rec], dev, steps=4)
pg = sp.render({k: v.float() for k, v in gg.items()}, c0, W, H, ph.fov)[0].numpy()
pn = sp.render({k: v.float() for k, v in gn.items()}, c0, W, H, ph.fov)[0].numpy()
dbg, dbn = (10 * math.log10(1 / float(((p - rgb) ** 2).mean())) for p in (pg, pn))
check("guard: a new splat in front of the photo is dropped, the photo's view comes back", any("1 new splats" in t for t in ng_)
      and len(gg["xyz"]) == len(gn["xyz"]) - 1 and dbg > dbn + 3, f"{'; '.join(ng_[:2])}; {dbn:.1f} -> {dbg:.1f} dB")
check("guard: without a fall nothing is dropped", not any("in front of it dropped" in t for t in notes + nn_notes))
del ph.db

# ---- the node
try:
    from kubapack.nodes.scene3d import nodes_splat_grow as ng  # noqa: E402
    from kubapack.nodes.scene3d import nodes_splatter as nsp  # noqa: E402
    from comfy_api.latest import Types  # noqa: E402
except ImportError as e:
    print(f"     (the node: {e})")
    ng = None
if ng:
    plain = Types.SPLAT(tuned["xyz"][None], tuned["scale"][None], tuned["rot"][None], tuned["opacity"][None, :, None], tuned["sh"][None])
    try:
        ng.KUBA_SplatGrow.execute(plain, None, None, None, None)
        check("node: a splat without a photo says so", False)
    except ValueError as e:
        check("node: a splat without a photo says so", "from a photo" in str(e))
    sp_out = nsp.KUBA_Splatter.execute(detail=256)
    check("splatter: nothing connected = the sample, not grown, and it says so", "not grown" in sp_out.args[2]
          and int(sp_out.args[0].positions.shape[1]) > 1000 and tuple(sp_out.args[1].shape[-1:]) == (3,), sp_out.args[2].splitlines()[0])
    try:
        nsp.KUBA_Splatter.execute(detail=256, model=object())
        check("splatter: half of Klein connected = an error that names what is missing", False)
    except ValueError as e:
        check("splatter: half of Klein connected = an error that names what is missing", "clip, vae, moge_model" in str(e))
    try:
        nsp.KUBA_Splatter.execute(detail=256, model=object(), clip=object(), vae=object(), moge_model=object())
        check("splatter: the sample (a panorama) cannot grow, and says so", False)
    except ValueError as e:
        check("splatter: the sample (a panorama) cannot grow, and says so", "only a splat made from a photo can grow" in str(e))
    # ---- splat flight hears a song: the regions on the photo pulse with it, the rest stays calm
    from kubapack.nodes.scene3d import nodes_splat as nfl  # noqa: E402
    xs_, ys_ = np.meshgrid(np.linspace(-1, 1, 80), np.linspace(-0.6, 0.6, 50))
    wall = np.stack([xs_.ravel(), ys_.ravel(), np.full(xs_.size, 2.0)], 1).astype(np.float32)
    nw = len(wall)
    shw = torch.zeros(nw, 1, 3)
    shw[:, 0] = (torch.tensor([0.3, 0.3, 0.35]) - 0.5) / sp.C0
    ws = Types.SPLAT(torch.from_numpy(wall)[None], torch.full((1, nw, 3), 0.02), torch.tensor([[1.0, 0, 0, 0]]).repeat(nw, 1)[None],
                     torch.full((1, nw, 1), 0.95), shw[None])
    ws.kubakub_photo = {"rgb": np.full((120, 200, 3), 0.3, np.float32), "K": (0.5, 0.5 * 200 / 120, 0.5, 0.5), "middle": 2.0,
                        "n_front": nw, "far": 10.0}
    ws.kubakub_views = [{"p": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0}]
    ws.kubakub_scale = 12.0
    hz_ = 22050
    tt_ = np.arange(int(hz_ * 2.0)) / hz_
    kick = (np.sin(2 * math.pi * 60 * tt_) * np.exp(-((tt_ % 0.5) * 18))).astype(np.float32)
    song = {"waveform": torch.from_numpy(kick)[None, None], "sample_rate": hz_}
    left = torch.zeros(1, 120, 200)
    left[0, :, :100] = 1
    loud = nfl.KUBA_SplatFlight.execute(ws, "", 2.0, 160, 96, 60.0, "linear", 10.0, 1.0, "#000000", "wiggle", "off", None, song, None, left)
    calm = nfl.KUBA_SplatFlight.execute(ws, "", 2.0, 160, 96, 60.0, "linear", 10.0, 1.0, "#000000", "wiggle", "off")
    lum_l = loud.args[0][:, :, :80].mean(dim=(1, 2, 3))
    lum_r = loud.args[0][:, :, 96:].mean(dim=(1, 2, 3))      # away from the border (growing splats reach over it)
    lum_c = calm.args[0].mean(dim=(1, 2, 3))
    check("flight + sound: the region pulses with the kicks, outside it stays as without sound",
          float(lum_l.max() - lum_l.min()) > 0.003 and float((lum_r - calm.args[0][:, :, 96:].mean(dim=(1, 2, 3))).abs().max()) < 1e-4
          and float(lum_c.max() - lum_c.min()) < 0.002 and "regions hear: mask = beat" in loud.args[5],
          f"region {float(lum_l.min()):.3f}..{float(lum_l.max()):.3f}; right off by {float((lum_r - calm.args[0][:, :, 96:].mean(dim=(1, 2, 3))).abs().max()):.5f}; calm {float(lum_c.max() - lum_c.min()):.5f}; {loud.args[5].splitlines()[-1]}")
    check("flight + sound: the song goes out cut to the film; without one, silence of its length",
          loud.args[6]["waveform"].shape[-1] == 2 * hz_ and calm.args[6]["waveform"].shape[-1] == 2 * 44100)
else:
    print("skip the node: the pack is not inside ComfyUI")

print("\nALL OK" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
