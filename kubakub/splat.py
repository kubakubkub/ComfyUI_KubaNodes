"""Gaussian splats filmed from anywhere, also from inside: the camera path and the renderer of kubakub splat flight.

World = Load 3D's (Y up, the camera looks along -Z at yaw 0). Splats stay in their own frame (3DGS: Y down, Z forward);
the two differ by (x, y, z) -> (x, -y, -z), as in ComfyUI's comfy_extras/nodes_gaussian_splat.py.
Projection, the 0.3 pixel low-pass and the colour by direction follow "3D Gaussian Splatting for Real-Time Radiance
Field Rendering" (Kerbl et al. 2023). Every pixel is blended front to back in the splats' depth order (no depth
slabs), a splat's box is only cut by the picture, and it stops early only when every pixel is covered.
"""

from __future__ import annotations

import json
import math

import numpy as np
import torch

C0 = 0.28209479177387814
C1 = 0.4886025119029199
EASES = ("smooth", "linear")
MAX_VIEWS = 64
MAX_KEYS = 600                                      # keys of a recorded flight
MAX_HOLD = 0.9                                      # the holds take at most this part of the flight
PREVIEW_SPLATS = 400_000                            # the live view draws at most this many (the ones that show most)
FRAGMENTS = 6_000_000                               # pixel samples blended at a time (bounds the memory)
CUT = 3.0                                           # a splat is drawn this many sigmas wide
LOWPASS = 0.3                                       # pixels squared, added to every splat (as in 3DGS)
COVERED = 1e-3                                      # a pixel that lets less light through than this is done


# ------------------------------------------------------------------------------------------ the camera path

def _num(v, default=0.0, lo=-1e6, hi=1e6):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, v)) if math.isfinite(v) else default


def views_of(raw) -> list:
    """The saved views (JSON text, a list, or the node's whole plan) -> [{"p": [x, y, z], "yaw", "pitch"}], with "hold"
    (seconds it waits there) and "pace" (how fast it comes there) where they are set; what cannot be read is left out."""
    raw = _json(raw)
    if isinstance(raw, dict):
        raw = raw.get("views")
    out = []
    for v in raw if isinstance(raw, list) else []:
        p = v.get("p") if isinstance(v, dict) else None
        if isinstance(p, (list, tuple)) and len(p) == 3:
            one = {"p": [_num(c) for c in p], "yaw": _num(v.get("yaw")), "pitch": _num(v.get("pitch"), 0.0, -89, 89)}
            hold, pace = _num(v.get("hold"), 0.0, 0, 30), _num(v.get("pace"), 1.0, 0.25, 4)
            out.append({**one, **({"hold": hold} if hold else {}), **({"pace": pace} if pace != 1 else {})})
    return out[:MAX_VIEWS]


def _json(raw):
    if isinstance(raw, str):
        try:
            return json.loads(raw) if raw.strip() else []
        except ValueError:
            return []
    return raw


def recording_of(raw):
    """The recorded flight, if there is one and it is the one to use: {"keys": [[x, y, z, yaw, pitch], ...] (evenly
    spaced in time), "seconds" (as it was recorded), "steady"}, else None."""
    raw = _json(raw)
    rec = raw.get("path") if isinstance(raw, dict) and raw.get("use") == "recorded" else None
    if not isinstance(rec, dict) or not isinstance(rec.get("keys"), list):
        return None
    keys = [[*(_num(c) for c in k[:4]), _num(k[4], 0.0, -89, 89)] for k in rec["keys"][:MAX_KEYS]
            if isinstance(k, (list, tuple)) and len(k) == 5]
    if len(keys) < 2:
        return None
    return {"keys": keys, "seconds": _num(rec.get("seconds"), 5.0, 0.1, 120), "steady": _num(rec.get("steady"), 0.3, 0, 2)}


def _unwrap(K):
    """The yaw of every row the short way round from the one before."""
    for i in range(1, len(K)):
        K[i, 3] = K[i - 1, 3] + (K[i, 3] - K[i - 1, 3] + 180) % 360 - 180
    return K


def _fly(u, K, x, soft=False):
    """The cameras at the times x on the PCHIP curve through the rows of K at the times u: it never leaves the range of
    the two rows around it. soft = it starts and stops softly."""
    from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
    m = PchipInterpolator(u, K).derivative()(u)
    if soft:
        m[0] = m[-1] = 0.0
    return [_cam(k) for k in CubicHermiteSpline(u, K, m)(x)]


def path(views, n, ease="smooth", size=1.0, seconds=5.0):
    """n cameras along the views. A stretch lasts as long as its way (in units of the scene's size) plus its turn
    (90 degrees = half the size), divided by its pace; a hold is a stretch without a way, in real seconds (all holds
    together at most 90 % of the flight). Before and after a hold the camera slows down by itself. smooth = it also
    starts and stops softly."""
    if not views:
        raise ValueError("splat flight: there is no view to fly from.")
    K = _unwrap(np.array([[*v["p"], v["yaw"], v["pitch"]] for v in views], np.float64))
    rows, parts = [K[0]], []                                    # parts: [is a hold, its length]
    for i, v in enumerate(views):
        if i:
            w = np.linalg.norm(K[i, :3] - K[i - 1, :3]) / max(float(size), 1e-6) + math.hypot(*(K[i, 3:] - K[i - 1, 3:])) / 180
            if w > 1e-6:                                        # the same view twice = once
                rows.append(K[i])
                parts.append([False, w / v.get("pace", 1.0)])
        if v.get("hold", 0) > 0:
            if parts and parts[-1][0]:
                parts[-1][1] += v["hold"]
            else:
                rows.append(rows[-1])
                parts.append([True, v["hold"]])
    way = sum(w for hold, w in parts if not hold)
    if way <= 0 or n <= 1:
        return [_cam(rows[0]) for _ in range(max(1, n))]
    wait = sum(w for hold, w in parts if hold)
    share = min(wait / max(float(seconds), 1e-6), MAX_HOLD)
    u = np.concatenate([[0.0], np.cumsum([w / wait * share if hold else w / way * (1 - share) for hold, w in parts])])
    u /= u[-1]
    return _fly(u, np.array(rows), np.arange(n) / (n - 1), ease == "smooth")


def steadied(keys, seconds, steady):
    """The recorded keys without the shake of the hand: a soft average over about `steady` seconds. The first and the
    last key stay where they are."""
    K = _unwrap(np.array(keys, np.float64))
    n = len(K)
    sigma = steady / seconds * (n - 1)
    if sigma < 0.05:
        return K
    r = min(n - 1, math.ceil(3 * sigma))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    E = np.concatenate([2 * K[0] - K[r:0:-1], K, 2 * K[-1] - K[-2:-r - 2:-1]])
    return np.stack([np.convolve(E[:, c], w / w.sum(), "valid") for c in range(K.shape[1])], 1)


def ramp(a, r=0.1):
    """0..1 with a soft start and stop (the first and the last tenth) and an even speed between."""
    a = min(1.0, max(0.0, a))
    v = 1 / (1 - r)
    return v * a * a / (2 * r) if a < r else 1 - v * (1 - a) ** 2 / (2 * r) if a > 1 - r else v * (a - r / 2)


def replay(rec, n, ease="smooth"):
    """n cameras along a recorded flight, with its own speed; smooth = it also starts and stops softly."""
    K = steadied(rec["keys"], rec["seconds"], rec["steady"])
    if n <= 1:
        return [_cam(K[0])]
    x = np.arange(n) / (n - 1)
    return _fly(np.linspace(0, 1, len(K)), K, [ramp(a) for a in x] if ease == "smooth" else x)


def _cam(k):
    return {"p": [float(c) for c in k[:3]], "yaw": float(k[3]), "pitch": float(k[4])}


def axes(cam):
    """(right, up, forward) of a camera in the world; yaw > 0 turns right, pitch > 0 looks up."""
    y, p = math.radians(cam["yaw"]), math.radians(cam["pitch"])
    fwd = np.array([math.sin(y) * math.cos(p), math.sin(p), -math.cos(y) * math.cos(p)])
    right = np.array([math.cos(y), 0.0, math.sin(y)])
    return right, np.cross(right, fwd), fwd


def flip(v):
    """World <-> the splats' frame (its own inverse)."""
    return np.asarray(v, np.float64) * np.array([1.0, -1.0, -1.0])


def level_of(raw):
    """The saved level: degrees (around x, around z) that turn a tilted splat upright, (0, 0) = as it is."""
    raw = _json(raw)
    v = raw.get("level") if isinstance(raw, dict) else None
    return (_num(v[0], 0.0, -180, 180), _num(v[1], 0.0, -180, 180)) if isinstance(v, list) and len(v) == 2 else (0.0, 0.0)


def upright(level):
    """The matrix from the file's world to the level one (around x first, then around z). The splats are never turned:
    the cameras are, so the colours by direction stay right."""
    a, b = (math.radians(v) for v in level)
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    return np.array([[cb, -sb * ca, sb * sa], [sb, cb * ca, -cb * sa], [0.0, sa, ca]])


def relevel(cam, old, new):
    """The same place and direction, in the world of another level (a roll is lost); hold and pace stay."""
    T = upright(new) @ upright(old).T
    f = T @ axes(cam)[2]
    return {**cam, "p": [float(c) for c in T @ np.asarray(cam["p"], np.float64)],
            "yaw": math.degrees(math.atan2(f[0], -f[2])),
            "pitch": min(89.0, max(-89.0, math.degrees(math.asin(min(1.0, max(-1.0, float(f[1])))))))}


def pose(cam, level=(0.0, 0.0)):
    """(position, right, up, forward) of a camera of the level world, in the file's world."""
    T = upright(level)
    return (np.asarray(cam["p"], np.float64) @ T, *(a @ T for a in axes(cam)))


def camera_info(cam, fov, level=(0.0, 0.0), aspect=None):
    """The camera as ComfyUI's camera_info (Render Splat, Preview Splat ...), for the splat as it came in; fov over the
    shorter side, as Render Splat reads it; aspect = width / height."""
    eye, right, up, fwd = pose(cam, level)
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(np.stack([right, up, -fwd], 1)).as_quat()
    xyz = (lambda v: {k: float(c) for k, c in zip("xyz", v)})
    return {"position": xyz(eye), "target": xyz(eye + fwd),
            "quaternion": {**xyz(q[:3]), "w": float(q[3])}, "fov": float(fov), "zoom": 1.0, "cameraType": "perspective",
            **({"aspect": float(aspect)} if aspect else {})}


def first_view(xyz, level=(0.0, 0.0), most=None):
    """(a view of the whole splat from the front, the scene's size); single far splats do not count. most = the size is
    never larger than this (the place around the camera of a picture, without what is far away)."""
    if len(xyz) == 0:
        raise ValueError("splat flight: the splat is empty.")
    x = xyz[:: max(1, len(xyz) // 200_000)].float().cpu().numpy()
    lo, hi = np.quantile(x, 0.02, 0), np.quantile(x, 0.98, 0)
    size = max(min(float(np.linalg.norm(hi - lo)), most or math.inf), 1e-4)
    return {"p": [float(c) for c in upright(level) @ flip((lo + hi) / 2) + np.array([0, 0, 1.3 * size])], "yaw": 0.0, "pitch": 0.0}, size


def ahead(first, way):
    """A view and the same one `way` further ahead (for views that look along -Z)."""
    p = first["p"]
    return [first, {**first, "p": [p[0], p[1], p[2] - way]}]


def own_views(first, size):
    """The flight when no view is saved: slowly towards the splat, as long as the way is."""
    return ahead(first, 0.5 * size)


LANDS = ("off", "start", "end", "start and end")
LAND_SECONDS = 0.5                                  # the photo itself fades into (out of) the flight over this long
HOME = {"p": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0}   # where a splat from a photo was taken (splatter)


def _at_home(v):
    return max(abs(c) for c in v["p"]) < 1e-9 and abs(v["yaw"]) < 1e-6 and abs(v["pitch"]) < 1e-6


def landed(views, land):
    """The views of a flight that starts and / or ends exactly where the photo was taken (HOME): start = from the
    photo out along the views; end = the same way back, arriving at the photo; start and end = out and back again."""
    if land == "off" or not views:
        return list(views)
    out = [dict(v) for v in views]
    if not _at_home(out[0]):
        out.insert(0, dict(HOME))
    if land == "end":
        out = out[::-1]
    elif land == "start and end":
        out = out + [dict(v) for v in out[-2::-1]]
    return out


def land_weights(n, fps, land):
    """How much of the photo itself is shown in each of n frames: 1 on the frame that lands on it, easing to 0
    within LAND_SECONDS (at most a fifth of the flight)."""
    w = np.zeros(n, np.float32)
    if land == "off" or n < 2:
        return w
    k = max(1, min(int(round(LAND_SECONDS * float(fps))), n // 5))
    ramp = np.clip(1 - np.arange(n) / k, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    if land in ("start", "start and end"):
        w = np.maximum(w, ramp)
    if land in ("end", "start and end"):
        w = np.maximum(w, ramp[::-1])
    return w.astype(np.float32)


def photo_fov(K, w, h):
    """A photo's field of view over its shorter side, in degrees (splat flight's fov); K = fx/w, fy/h, cx/w, cy/h."""
    return math.degrees(2 * math.atan(0.5 / (K[1] if h <= w else K[0])))


MOTIONS = ("ahead", "wiggle", "turn left", "turn right", "orbit left", "orbit right", "rise")


def motion_views(base, motion, reach):
    """The node's own flight as one of MOTIONS. base = the views of 'ahead' (it starts at base[0]); reach = how far
    ahead the place is that the camera keeps in the middle while it moves (wiggle, orbit, rise)."""
    if motion not in MOTIONS or motion == "ahead" or not base:
        return base
    s = base[0]
    p, (right, up, fwd) = np.asarray(s["p"], np.float64), axes(s)
    yaw, pitch, D = float(s["yaw"]), float(s["pitch"]), max(float(reach), 1e-6)
    centre = p + fwd * D
    view = (lambda q, y, pt: {"p": [float(c) for c in q], "yaw": y, "pitch": pt})
    if motion == "wiggle":                               # a small step to each side, still looking at the middle
        r = 0.05 * D
        a = math.degrees(math.atan2(r, D))
        return [s, view(p + right * r, yaw - a, pitch), view(p - right * r, yaw + a, pitch), s]
    if motion in ("turn left", "turn right"):            # stands and turns
        return [s, view(p, yaw + (25.0 if motion == "turn right" else -25.0), pitch)]
    if motion in ("orbit left", "orbit right"):          # around the middle, at the same distance
        y = yaw + (-15.0 if motion == "orbit right" else 15.0)
        return [s, view(centre - axes({"yaw": y, "pitch": pitch})[2] * D, y, pitch)]
    h = 0.3 * D                                          # rise: up, looking down at the middle
    return [s, view(p + up * h, yaw, pitch - math.degrees(math.atan2(h, D)))]


# ------------------------------------------------------------------------------------------ the splats

def packed(xyz, scale, rot, opacity, rgb):
    """Arrays -> the renderer's dict: one opacity for all, rgb (0..1) as the base colour."""
    t = (lambda a: torch.from_numpy(np.ascontiguousarray(a)).float())
    return {"xyz": t(xyz), "scale": t(scale), "rot": t(rot), "opacity": torch.full((len(xyz),), opacity),
            "sh": t(((rgb - 0.5) / C0)[:, None, :])}


def preview_bytes(g, limit=PREVIEW_SPLATS, eye=None):
    """The splats for the live view: per splat 12 float32 in the world (Y up) = x y z opacity, covariance xx xy xz yy,
    yz zz and the base colour as 2 values (r + 256 g, b). Over `limit`, the ones that look largest from `eye` (the
    splats' frame; None = their middle) are kept: by size in the world, a far sky of a picture would win over
    everything near."""
    s = g["scale"].sort(-1).values
    idx = torch.arange(len(s))
    if len(s) > limit:
        x = g["xyz"].float()
        at = torch.as_tensor(eye, dtype=x.dtype) if eye is not None else x[:: max(1, len(x) // 100_000)].median(0).values
        d2 = ((x - at) ** 2).sum(-1)
        d2 = d2.clamp_min(float(d2.median()) * 1e-4 + 1e-12)
        idx = torch.topk(g["opacity"] * s[:, 1] * s[:, 2] / d2, limit).indices.sort().values
    turn = torch.tensor([1.0, -1.0, -1.0])
    M = turn[None, :, None] * rotations(g["rot"][idx]) * g["scale"][idx][:, None, :]
    S = M @ M.transpose(1, 2)
    rgb = ((g["sh"][idx, 0] * C0 + 0.5).clamp(0, 1) * 255).round()
    out = torch.cat([g["xyz"][idx] * turn, g["opacity"][idx][:, None],
                     torch.stack([S[:, 0, 0], S[:, 0, 1], S[:, 0, 2], S[:, 1, 1], S[:, 1, 2], S[:, 2, 2]], 1),
                     torch.stack([rgb[:, 0] + 256 * rgb[:, 1], rgb[:, 2]], 1)], 1)
    return np.ascontiguousarray(out.numpy().astype("<f4")).tobytes(), len(idx)


# ------------------------------------------------------------------------------------------ the renderer

def rotations(q):
    """Quaternions wxyz (N, 4) -> matrices (N, 3, 3)."""
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def colours(sh, d):
    """SH coefficients (N, K, 3) seen along the unit directions d (N, 3) -> colours (N, 3), up to degree 3."""
    x, y, z = d.unbind(-1)
    K = sh.shape[1]
    b = [torch.full_like(x, C0)]
    if K >= 4:
        b += [-C1 * y, C1 * z, -C1 * x]
    if K >= 9:
        b += [1.0925484305920792 * x * y, -1.0925484305920792 * y * z, 0.31539156525252005 * (3 * z * z - 1),
              -1.0925484305920792 * x * z, 0.5462742152960396 * (x * x - y * y)]
    if K >= 16:
        b += [-0.5900435899266435 * y * (3 * x * x - y * y), 2.890611442640554 * x * y * z,
              -0.4570457994644658 * y * (5 * z * z - 1), 0.3731763325901154 * z * (5 * z * z - 3),
              -0.4570457994644658 * x * (5 * z * z - 1), 1.445305721320277 * z * (x * x - y * y),
              -0.5900435899266435 * x * (x * x - 3 * y * y)]
    B = torch.stack(b, -1)
    return ((B[:, :, None] * sh[:, :B.shape[1]]).sum(1) + 0.5).clamp_min(0)


def _project(g, R, eye, W, H, f, near, scale):
    """The splats that show, nearest first: their numbers, distance, middle, opacity, the inverse of their covariance
    (xx xy yy) and their box (x0 y0 w h); None when all are behind the camera. Its own function, so that everything
    else it needs is gone from the memory before the blending starts."""
    c = (g["xyz"] - eye) @ R.T
    ids = (c[:, 2] > near).nonzero().flatten()
    if not len(ids):
        return None
    c = c[ids]
    x, y, z = c.unbind(-1)
    M = R[None] @ rotations(g["rot"][ids]) * (g["scale"][ids] * scale)[:, None, :]
    S = M @ M.transpose(1, 2)
    # the projection is linearised; far outside the picture that blows a splat up, so it is held at its edge
    lx, ly = 1.3 * W / 2 / f, 1.3 * H / 2 / f
    tx, ty = (x / z).clamp(-lx, lx), (y / z).clamp(-ly, ly)
    J = torch.zeros((len(ids), 2, 3), device=c.device)
    J[:, 0, 0] = J[:, 1, 1] = f / z
    J[:, 0, 2], J[:, 1, 2] = -f * tx / z, -f * ty / z
    C = J @ S @ J.transpose(1, 2)
    a, b, d = C[:, 0, 0] + LOWPASS, C[:, 0, 1], C[:, 1, 1] + LOWPASS
    px, py = W / 2 + f * x / z, H / 2 + f * y / z
    rx, ry = CUT * a.sqrt(), CUT * d.sqrt()
    det = a * d - b * b
    x0, x1 = (px - rx).floor().clamp(0, W), (px + rx).ceil().clamp(0, W)
    y0, y1 = (py - ry).floor().clamp(0, H), (py + ry).ceil().clamp(0, H)
    op = g["opacity"][ids].reshape(-1) * ((z - near) / near).clamp(0, 1)
    ok = ((x1 > x0) & (y1 > y0) & (op > 1 / 512) & (det > 0) & torch.isfinite(det)).nonzero().flatten()
    ok = ok[torch.argsort(z[ok], stable=True)]              # nearest first
    ids, z, px, py, op = ids[ok], z[ok], px[ok], py[ok], op[ok]
    ia, ib, id_ = d[ok] / det[ok], -b[ok] / det[ok], a[ok] / det[ok]
    x0, y0, w, h = x0[ok].long(), y0[ok].long(), (x1 - x0)[ok].long(), (y1 - y0)[ok].long()
    return ids, z, px, py, op, ia, ib, id_, x0, y0, w, h


def render(g, cam, W, H, fov=60.0, near=0.01, background=(0.0, 0.0, 0.0), scale=1.0, stop=None,
           level=(0.0, 0.0)):
    """One picture: (colour (H, W, 3), coverage (H, W), distance along the view (H, W), 0 = nothing there).
    g = {"xyz", "scale", "rot", "opacity", "sh"}, tensors on one device. Splats nearer than `near` are gone and fade
    in up to twice that. stop() is called between the steps (it may raise to cancel)."""
    dev = g["xyz"].device
    pos, right, up, fwd = pose(cam, level)
    R = torch.tensor(np.stack([flip(right), flip(-up), flip(fwd)]), dtype=torch.float32, device=dev)  # x right, y down, z ahead
    eye = torch.tensor(flip(pos), dtype=torch.float32, device=dev)
    f = min(W, H) / 2 / math.tan(math.radians(fov) / 2)
    img = torch.zeros((H * W, 3), device=dev)
    dep = torch.zeros(H * W, device=dev)
    logt = torch.zeros(H * W, device=dev)                       # log of the light that still gets through
    shown = _project(g, R, eye, W, H, f, near, scale)
    if shown:
        ids, z, px, py, op, ia, ib, id_, x0, y0, w, h = shown
        count = w * h
        ends = torch.cumsum(count, 0)
        lo, n, done = 0, len(ids), 0
        while lo < n:
            if stop:
                stop()
            hi = max(lo + 1, int(torch.searchsorted(ends, done + FRAGMENTS, right=True)))
            k = torch.repeat_interleave(torch.arange(lo, hi, device=dev), count[lo:hi])     # the splat of every sample
            off = torch.arange(len(k), device=dev) - (ends[k] - count[k] - done)
            sx, sy = x0[k] + off % w[k], y0[k] + torch.div(off, w[k], rounding_mode="floor")
            pix = sy * W + sx
            dx, dy = sx + 0.5 - px[k], sy + 0.5 - py[k]
            q = ia[k] * dx * dx + 2 * ib[k] * dx * dy + id_[k] * dy * dy
            al = (op[k] * torch.exp(-0.5 * q)).clamp(max=0.9999)
            use = ((q < CUT * CUT) & (al > 1 / 1024) & (logt[pix] > math.log(COVERED))).nonzero().flatten()
            if len(use):
                pix, o = torch.sort(pix[use], stable=True)      # by pixel; inside one the depth order stays
                use = use[o]
                al, k = al[use], k[use]
                lg = torch.log1p(-al.double())
                before = torch.cumsum(lg, 0) - lg
                new = torch.ones_like(pix, dtype=torch.bool)
                new[1:] = pix[1:] != pix[:-1]
                before = (before - before[new][torch.cumsum(new, 0) - 1]).float()
                weight = al * torch.exp(logt[pix] + before)
                part = ids[lo:hi]
                rgb = colours(g["sh"][part], torch.nn.functional.normalize(g["xyz"][part] - eye, dim=-1))
                img.index_add_(0, pix, weight[:, None] * rgb[k - lo])
                dep.index_add_(0, pix, weight * z[k])
                logt.index_add_(0, pix, lg.float())
            done = int(ends[hi - 1])
            lo = hi
            if lo < n and float(logt.max()) < math.log(COVERED):     # EVERY pixel is covered
                break
    through = logt.exp()
    cov = 1 - through
    depth = torch.where(cov > 0.5, dep / cov.clamp_min(1e-6), torch.zeros_like(dep))
    img = img + through[:, None] * torch.tensor(background, dtype=torch.float32, device=dev)
    return img.clamp(0, 1).reshape(H, W, 3), cov.reshape(H, W), depth.reshape(H, W)


def depth_pictures(depth, out=None):
    """Distances of all frames (N, H, W; 0 = nothing) -> near = white, far = black. One range for the whole flight,
    so the depth does not pump from frame to frame: m / (m + distance), m = the middle distance, 2 % cut off at both
    ends. Far away that goes like 1 / distance; near by it flattens, so a short close-up does not make the rest black.
    out = where to write them (may be depth itself: it saves a whole film of memory)."""
    out = torch.empty_like(depth) if out is None else out
    total = sum(int((f > 0).sum()) for f in depth)
    if not total:
        return out.zero_()
    step, seen, v = max(1, total // 1_000_000), 0, []           # every step-th distance of the film, frame by frame
    for f in depth:
        hit = f[f > 0]
        v.append(hit[(-seen) % step::step].clone())             # a copy: a view would keep all of `hit`
        seen += len(hit)
    v = torch.cat(v).cpu().numpy()
    m = float(np.median(v))
    lo, hi = (float(q) for q in np.quantile(m / (m + v), [0.02, 0.98]))
    for f, o in zip(depth, out):
        hit = f > 0
        o.copy_(hit.float() if hi - lo < 1e-6
                else torch.where(hit, ((m / (m + f) - lo) / (hi - lo)).clamp(0, 1), torch.zeros_like(f)))
    return out


# ------------------------------------------------------------------------------------------ the sample

def sample(step=0.02):
    """A facade with an open door and a room behind it, and four views that fly in: (splats, views)."""
    P, C, N = [], [], []
    rng = np.random.default_rng(1)

    def wall(o, u, v, w, h, colour, axis, hole=None):
        a, b = (c.ravel() for c in np.meshgrid(np.arange(step / 2, w, step), np.arange(step / 2, h, step)))
        if hole:
            k = ~((a > hole[0]) & (a < hole[1]) & (b > hole[2]) & (b < hole[3]))
            a, b = a[k], b[k]
        P.append(np.asarray(o, float) + a[:, None] * np.asarray(u) + b[:, None] * np.asarray(v))
        tile = ((np.floor(a / 0.25) + np.floor(b / 0.25)) % 2)[:, None]
        C.append(np.clip(np.asarray(colour) * (0.65 + 0.35 * tile) + rng.normal(0, 0.02, (len(a), 3)), 0, 1))
        s = np.full((len(a), 3), step * 0.6)
        s[:, axis] = step * 0.05                                # flat against its wall
        N.append(s)

    X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    wall((-2, 0, 0), X, Y, 4, 3, (0.95, 0.54, 0.35), 2, hole=(1.5, 2.5, 0, 2))
    wall((-2, 0, -4), X, Y, 4, 3, (0.35, 0.55, 0.95), 2)
    wall((-2, 0, -4), Z, Y, 4, 3, (0.63, 0.53, 0.72), 0)
    wall((2, 0, -4), Z, Y, 4, 3, (0.4, 0.8, 0.5), 0)
    wall((-2, 0, -4), X, Z, 4, 4, (0.5, 0.45, 0.4), 1)
    wall((-2, 3, -4), X, Z, 4, 4, (0.85, 0.85, 0.8), 1)
    xyz = flip(np.concatenate(P))
    g = packed(xyz, np.concatenate(N), np.tile([1.0, 0, 0, 0], (len(xyz), 1)), 0.98, np.concatenate(C))
    views = [{"p": [0.0, 1.5, 4.0], "yaw": 0.0, "pitch": 0.0}, {"p": [0.0, 1.4, 0.4], "yaw": 0.0, "pitch": 0.0},
             {"p": [0.0, 1.5, -1.5], "yaw": 25.0, "pitch": 0.0}, {"p": [-0.5, 1.6, -2.4], "yaw": 80.0, "pitch": 4.0}]
    return g, views
