"""kubakub image to splat (kubakub/splat_lift.py and its node) on the CPU, without a model: a made-up scene with exact
distances, filmed with our own renderer and compared with the true picture."""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = sys.argv[:1] + ["--cpu"]
import _pack  # noqa: E402,F401
from kubakub import splat as sp  # noqa: E402
from kubakub import splat_lift as sl  # noqa: E402

FAILED = []
W, H, FOV = 320, 180, 70.0


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


def true(c, fov=FOV):
    """The exact picture of the sample scene for a camera of the flight."""
    right, up, fwd = (sp.flip(a) for a in sp.axes(c))
    f = H / 2 / np.tan(np.radians(fov) / 2)
    x, y = np.meshgrid((np.arange(W) + 0.5 - W / 2) / f, (np.arange(H) + 0.5 - H / 2) / f)
    d = fwd + x[..., None] * right - y[..., None] * up
    return sl.trace(sp.flip(c["p"]), d / np.linalg.norm(d, axis=-1, keepdims=True))[0]


def wrong(g, c, fov=FOV):
    """(clearly wrong, empty) in % of the picture"""
    im, cov, _ = sp.render(g, c, W, H, fov)
    off = np.abs(im.numpy() - true(c, fov)).mean(-1) > 0.15
    return float(off.mean()) * 100, float((cov < 0.5).float().mean()) * 100


def cam(x=0.0, z=0.0, yaw=0.0, pitch=0.0):
    return {"p": [x, 0.0, z], "yaw": yaw, "pitch": pitch}


def batch(a):
    return torch.from_numpy(np.ascontiguousarray(a)).float()[None]


# ---- the panorama: every direction is where it belongs
rgb, dist = sl.sample(1024)
rays, px = sl.pano_rays(1024, 512)
one, n1 = sl.lift(rgb, dist, rays, px, True, 0)
two, n2 = sl.lift(rgb, dist, rays, px, True, 10)
check("one layer has only the first layer", len(one["xyz"]) == n1 == n2 < len(two["xyz"]), f"{n1} / {len(two['xyz'])}")
check("fewer splats towards the poles", n1 < 0.8 * 1024 * 512, f"{n1 / (1024 * 512):.2f}")
for name, c in (("ahead", cam()), ("right", cam(yaw=90)), ("behind (the seam)", cam(yaw=180)), ("left", cam(yaw=-90)),
                ("down", cam(pitch=-89)), ("up", cam(pitch=89))):
    bad, empty = wrong(two, c)
    check(f"panorama from its place, {name}: the true picture", bad < 4 and empty < 0.1, f"wrong {bad:.1f} %, empty {empty:.2f} %")

# ---- the second layer closes gaps when the camera moves
a, b = wrong(one, cam(x=0.5)), wrong(two, cam(x=0.5))
check("0.5 m to the side: the second layer closes the gaps", b[1] < 0.5 * a[1] + 0.05 and b[0] < a[0],
      f"wrong {a[0]:.1f} -> {b[0]:.1f} %, empty {a[1]:.2f} -> {b[1]:.2f} %")

# ---- a photo
pw, ph, fx = 640, 400, 0.6
prays, ppx, length = sl.photo_rays(pw, ph, fx, fx * pw / ph)
prgb, pdist = sl.trace((0, 0, 0), prays)
check("photo: depth along the view times the ray's length is the distance", np.allclose(pdist * prays[..., 2] * length, pdist))
photo, _ = sl.lift(prgb, pdist, prays, ppx, False, 10)
bad, empty = wrong(photo, cam(), 40.0)             # inside what the photo shows
check("photo from its place: the true picture", bad < 5 and empty < 0.5, f"wrong {bad:.1f} %, empty {empty:.2f} %")

# ---- quality tuned (kubakub/splat_tune.py), small, on the processor
from kubakub import splat_tune as st  # noqa: E402
tw, th, tf = 160, 100, 0.6
trays, tpx, _ = sl.photo_rays(tw, th, tf, tf * tw / th)
trgb, tdist = sl.trace((0, 0, 0), trays)
tstart, tfront = st.start(trgb, tdist, trays, tpx, 10.0)
check("tuned: blocks make fewer splats than pixels", tfront < 0.7 * tw * th, f"{tfront} for {tw * th} pixels")
torch.manual_seed(0)
tK = (tf * tw, tf * tw, tw / 2, th / 2)
with torch.inference_mode():                           # as ComfyUI runs a node
    tstart = {k: v.clone() for k, v in tstart.items()}
    tuned, tnotes = st.tune(tstart, tfront, trgb, tdist * trays[..., 2], np.ones(tdist.shape, bool), tK,
                            float(np.median(tdist)), 60, torch.device("cpu"))
psnr = [float(v) for v in tnotes[0].split("view ")[1].replace(" dB", "").split(" -> ")]
check("tuned: closer to the photo than at the start", psnr[1] > psnr[0] + 1.5, tnotes[0])
fine = all(bool(torch.isfinite(v).all()) for v in tuned.values())
check("tuned: only numbers, opacities 0..1, rotations of length 1",
      fine and 0 <= float(tuned["opacity"].min()) and float(tuned["opacity"].max()) <= 1
      and float((tuned["rot"].norm(dim=-1) - 1).abs().max()) < 1e-4)
own = sp.render({k: v.float() for k, v in tuned.items()}, cam(), tw, th, float(np.degrees(2 * np.arctan(0.5 / (tf * tw / th)))))[0]
own_db = 10 * np.log10(1 / float(((own.numpy() - trgb) ** 2).mean()))
check("tuned: the flight's renderer sees what the training saw", abs(own_db - psnr[1]) < 1.0,
      f"{own_db:.1f} dB / {psnr[1]:.1f} dB")
stopped = []
def _stop():
    if len(stopped) > 2:
        raise InterruptedError("stop")
    stopped.append(1)
try:
    st.tune(tstart, tfront, trgb, tdist * trays[..., 2], np.ones(tdist.shape, bool), tK, float(np.median(tdist)), 30,
            torch.device("cpu"), stop=_stop)
    check("tuned: can be cancelled", False)
except InterruptedError:
    check("tuned: can be cancelled", True)

# ---- the splats
for name, g in (("panorama", two), ("photo", photo)):
    fine = all(bool(torch.isfinite(v).all()) for v in g.values())
    check(f"{name}: only numbers, sizes above 0, rotations of length 1",
          fine and float(g["scale"].min()) > 0 and float((g["rot"].norm(dim=-1) - 1).abs().max()) < 1e-4)

# ---- the distances
d = np.full((8, 16), 2.0)
d[0, 0], d[0, 1], d[0, 2] = np.nan, np.inf, -1
c, none, far = sl.clean(d, np.ones(d.shape, bool))
check("clean: not a number, infinite, negative = far behind", np.allclose(c[0, :3], 2.0 * sl.SKY) and abs(none - 3 / 128) < 1e-9)
try:
    sl.clean(np.full((4, 8), np.nan), np.ones((4, 8), bool))
    said = ""
except ValueError as e:
    said = str(e)
check("clean: nothing usable is an error that says what to do", "--fp32-text-enc" in said)
d = np.tile(np.where(np.arange(64) < 32, 1.0, 4.0), (16, 1))
d[:, 31], d[:, 32] = 1.6, 2.7
check("snap_edges: nothing hangs between two surfaces", set(np.unique(sl.snap_edges(d))) == {1.0, 4.0})
ramp = np.tile(np.linspace(1, 3, 64), (16, 1))
check("snap_edges: a slanted wall keeps its shape", np.abs(sl.snap_edges(ramp) - ramp).max() < 0.15)

# ---- the nodes (they need ComfyUI)
COMFY = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if os.path.isfile(os.path.join(COMFY, "comfy_api", "latest", "__init__.py")):
    sys.path.append(COMFY)
    import comfy.options
    comfy.options.enable_args_parsing()
    from kubapack.nodes.scene3d import nodes_splat as nf  # noqa: E402
    from kubapack.nodes.scene3d import nodes_splat_lift as nl  # noqa: E402

    make = nl.KUBA_ImageToSplat.execute
    s, report = make().args
    check("node: nothing connected = the sample", "sample" in report and s.positions.shape[0] == 1 and s.sh.shape[2:] == (1, 3))
    g, notes = nf.splats_of(s)
    check("splat flight reads it", len(g["xyz"]) == s.positions.shape[1] and not notes)
    home = s.kubakub_views
    check("splat flight starts where the picture was taken", home[0]["p"] == [0, 0, 0] and home[1]["p"][2] < 0)
    check("splat flight can read these views", nf.sp.views_of(home) == home)

    import folder_paths  # noqa: E402
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp(prefix="kk_lift_")
    folder_paths.set_temp_directory(tmp)
    fly = (lambda s: nf.KUBA_SplatFlight.execute(s, "", 0.2, 64, 36, 60.0, "linear", 10.0).ui["kubakub_splat"][0])
    try:
        sky = np.ones(dist.shape, bool)
        sky[:200] = False                                  # outdoors: the upper part has no depth
        inside = fly(make({"image": batch(rgb), "depth": batch(dist), "mask": torch.ones((1, *sky.shape), dtype=torch.bool)}, 1024, 10.0).args[0])
        s = make({"image": batch(rgb), "depth": batch(dist), "mask": torch.tensor(sky)[None]}, 1024, 10.0).args[0]
        out = fly(s)
        check("the sky does not count for the size of the place", out["size"] < 1.3 * inside["size"]
              and abs(out["views"][1]["p"][2]) < 1.3 * abs(inside["views"][1]["p"][2]),
              f"size {out['size']:.2f} / {inside['size']:.2f}, first step {out['views'][1]['p'][2]:.2f} / {inside['views'][1]['p'][2]:.2f}")
        sky_share = float((~s.kubakub_solid).float().mean())
        check("the sky is still there, far away", 0.2 < sky_share < 0.6 and float(s.positions[0][~s.kubakub_solid].norm(dim=-1).min())
              > 2 * float(s.positions[0][s.kubakub_solid].norm(dim=-1).median()),
              f"{sky_share * 100:.0f} % of the splats")

        sr, spx = sl.pano_rays(1024, 512)
        y = sr[..., 1]
        ground = (y > 0.02)
        street = np.where(ground, np.minimum(1.6 / np.maximum(y, 1e-6), 40.0), np.inf)
        st_ = fly(make({"image": torch.full((1, 512, 1024, 3), 0.5), "depth": torch.tensor(street, dtype=torch.float32)[None],
                        "mask": torch.tensor(ground)[None]}, 1024, 10.0).args[0])
        mid = float(np.median(street[ground]))
        check("a street: speeds and the near limit follow the place around the camera", st_["size"] <= 6.01 * mid
              and st_["near"] < 0.05 and abs(st_["views"][1]["p"][2]) < 0.5, f"size {st_['size']:.1f}, near {st_['near']:.3f}, ground {mid:.2f}")
        cams = nf.KUBA_SplatFlight.execute(s, "", 0.2, 64, 36, 60.0, "linear", 10.0).args[4]
        check("the cameras say the shape of the picture", abs(cams[0]["aspect"] - 64 / 36) < 1e-9 and cams[0]["fov"] == 60)
        check("temp holds whole files only", not [f for f in os.listdir(os.path.join(tmp, "kubakub_splat")) if f.startswith("part")])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    s, report = make({"image": batch(rgb), "depth": batch(dist), "mask": torch.ones((1, 512, 1024), dtype=torch.bool)}, 1024, 10.0).args
    bad, empty = wrong(nf.splats_of(s)[0], cam(yaw=90))
    check("node: a MoGe panorama, looking right", bad < 4 and empty < 0.1 and "a panorama" in report, f"wrong {bad:.1f} %")
    K = torch.tensor([[[fx, 0, 0.5], [0, fx * pw / ph, 0.5], [0, 0, 1]]])
    z = pdist * prays[..., 2]
    z[:20] = np.inf
    s, report = make({"image": batch(prgb), "depth": batch(z), "intrinsics": K}, 640, 10.0).args
    bad, empty = wrong(nf.splats_of(s)[0], cam(), 40.0)
    rec = __import__("json").dumps({"path": {"keys": [[0, 0, 0, 0, 0], [0, 0, 0.1, 0, 0]], "seconds": 1, "steady": 0}, "use": "recorded"})
    lands = [nf.KUBA_SplatFlight.execute(s, v, 0.2, 64, 36, 60.0, "linear", 10.0, land_on_photo="end").ui["kubakub_splat"][0]["land"]
             for v in ("", rec)]
    check("splat flight tells the live view whether the film really lands", lands == [{"asked": "end", "used": "end"}, {"asked": "end", "used": "off"}],
          str(lands))
    node = __import__("shutil").which("node")
    if node:
        with open(os.path.join(os.path.dirname(HERE), "web", "kubakub_splat.js"), encoding="utf-8") as fh:
            src = fh.read()
        src = src[src.index("  function landing() {"):src.index("  function dreaming() {")]
        run = __import__("subprocess").run([node, "-e", "let use, w, land; const plan = () => ({ use }), val = () => w, st = { get meta() { return land && { land }; } };" + src
                                            + "const out = []; for ([use, w, land] of [['views', 'end', null], ['recorded', 'end', null], ['views', 'end', { asked: 'end', used: 'off' }], "
                                              "['views', 'start', { asked: 'end', used: 'off' }]]) out.push(landing()); console.log(out.join())"], capture_output=True, text=True)
        check("the live view settles the dream only for a real landing", run.stdout.strip() == "end,off,off,start", run.stdout + run.stderr[-300:])
    check("node: a MoGe photo, a part without depth", bad < 6 and "no depth" in report and "a photo" in report, f"wrong {bad:.1f} %")
    s, report = make({"image": batch(rgb), "depth": batch(dist)}, 256, 0.0).args
    check("node: detail makes it smaller", s.positions.shape[1] < 256 * 128 and "256x128" in report)
else:
    print("skip the nodes: the pack is not inside ComfyUI")

print("\nALL OK" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
