"""Growing a splat from one photo past what the photo saw: render it from a camera further along, let a picture model
fill the holes, give the filled view a depth tied to the splat's, add splats only where the photo saw nothing, then
train the photo and every filled view together. Used by kubakub splat grow.

The photo's own look is kept: splats the photo shows clearly are only tuned on the photo's steps. Splats stretched
along the photo's rays (they bridged a depth jump: "drapes") are squashed to a thin layer: from the photo they look the
same, from the side they no longer hang like a curtain. The guessed layer behind edges goes where a filled view shows
the real thing."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import splat as sp
from . import splat_lift as sl
from . import splat_tune as st

STRETCH = 2.5          # longer along the ray than across it by more than this = a drape
TOP_NEW = 16           # the largest block of a filled view, in pixels (a generated picture is smooth: big blocks = blur)
HOLE_COV = 0.6         # where the splat covers less than this, the view has a hole (soft blends above it are none)
STEPS = 160            # training steps of one grow step (at most; fewer where the view had little to fill)
MIN_STEPS = 100        # ... and at least
PHOTO_SEEN = 0.5       # splats the photo shows with more weight than this are only tuned on the photo's steps
BAND = 256
VIEW_ASPECT = 16 / 9    # the grown views are at least this wide: a film frame (the photo may be narrower)
VIEW_FOV = 60.0        # ... and see at least this much up and down (splat flight's own), plus MARGIN
MARGIN = 8.0           # degrees more than a film frame sees: its edges are grown too
VIEW_MAX = 1024        # the grown views are at most this high, in pixels
BLUR_PX = 4.0          # a splat drawn wider than this (its sigma, in pixels of a grown view) is blurry there: refined
FOOT_RANGE = 16.0      # footprints are rendered up to this many pixels
SHARPER = 1.25         # a filled view may tune a splat the photo shows when it sees it this much larger than the photo
MAX_SPLIT = 250_000    # at most this many splats are split in one step (the widest drawn first): 12 GB holds the rest
MAX_SPLATS = 3_000_000  # no splitting past this many splats in all
CLOSER = 1.6           # ... and its splats are refined where the camera is this much closer than the photo was
PROMPT = ("photo of the rest of the same place, its surroundings continued, nothing new standing in it, the same light, "
          "sharp, realistic")


class Photo:
    """The photo the splat was made from: picture (h, w, 3) 0..1, depth along the view, where it counts, the intrinsics
    as parts of the picture size (fx/w, fy/h, cx/w, cy/h), the middle distance of the place."""

    def __init__(self, rgb, z, ok, K, middle):
        self.rgb, self.z, self.ok, self.K, self.middle = rgb.astype(np.float32), z.astype(np.float32), ok.astype(bool), [float(k) for k in K], float(middle)
        self.h, self.w = z.shape
        self.refs = []        # (R, eye) of the views painted again for detail: "closer" counts from the nearest of them

    @property
    def fov(self):
        """The vertical field of view in degrees (the renderer's)."""
        return math.degrees(2 * math.atan(0.5 / self.K[1]))

    @property
    def f_px(self):
        return self.h / 2 / math.tan(math.radians(self.fov) / 2)

    # the grown views: as wide as a film frame, a little wider than the flight sees (multiples of 16 for the model)
    @property
    def vfov(self):
        return max(self.fov, VIEW_FOV) + MARGIN

    @property
    def vh(self):
        return min(VIEW_MAX, self.h) // 16 * 16

    @property
    def vw(self):
        return int(round(self.vh * max(VIEW_ASPECT, self.w / self.h) / 16)) * 16

    @property
    def vf(self):
        return self.vh / 2 / math.tan(math.radians(self.vfov) / 2)


# ------------------------------------------------------------------------------------------ drapes

def _cov(g):
    x = g["xyz"].float().cpu().numpy().astype(np.float64)
    s = g["scale"].float().cpu().numpy().astype(np.float64)
    q = g["rot"].float().cpu().numpy().astype(np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    R = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    S = R @ (s[:, :, None] ** 2 * np.transpose(R, (0, 2, 1)))
    r = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    P = np.eye(3)[None] - r[:, :, None] * r[:, None, :]
    return S, r, P


def stretch(g):
    """How much longer each splat is along its ray from the photo's eye than its widest extent across it."""
    if not len(g["xyz"]):
        return np.zeros(0)
    S, r, P = _cov(g)
    along = np.einsum("ni,nij,nj->n", r, S, r)
    across = np.linalg.eigvalsh(P @ S @ P)[:, -1]
    return np.sqrt(along / np.maximum(across, 1e-24))


def _jumps(photo):
    z = photo.z
    jump = cv2.dilate(z, np.ones((5, 5), np.float32)) > cv2.erode(z, np.ones((5, 5), np.float32)) * sl.JUMP
    return cv2.dilate(jump.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def drapes(g, photo):
    """Splats the photo shows, at one of its depth jumps, stretched along its ray (they bridge the jump): not thin
    things on an edge, and not grown splats (outside the photo or behind what it shows: a side wall a turned view
    found runs along the photo's rays and is meant to)."""
    if not len(g["xyz"]):
        return np.zeros(0, bool)
    x = g["xyz"].float().cpu().numpy()
    z = np.maximum(x[:, 2], 1e-9)
    K = photo.K
    u, v = (K[0] * x[:, 0] / z + K[2]) * photo.w, (K[1] * x[:, 1] / z + K[3]) * photo.h
    ins = (x[:, 2] > 0) & (u >= 0) & (u < photo.w) & (v >= 0) & (v < photo.h)
    at = np.zeros(len(x), bool)
    ui, vi = u[ins].astype(int), v[ins].astype(int)
    seen = x[ins, 2] <= cv2.dilate(np.where(photo.ok, photo.z, 0).astype(np.float32), np.ones((5, 5), np.uint8))[vi, ui] * 1.05
    at[ins] = _jumps(photo)[vi, ui] & seen
    if not at.any():
        return at
    out = np.zeros(len(x), bool)
    out[at] = stretch({k: val[torch.from_numpy(at)] for k, val in g.items()}) > STRETCH
    return out


def squash(g, mask):
    """The marked splats squashed along their ray to a quarter of their narrow width across it."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return g
    S, r, P = _cov({k: v[idx] for k, v in g.items()})
    Sp = P @ S @ P
    depth2 = np.maximum(np.linalg.eigvalsh(Sp)[:, 1], 1e-24) * 0.25
    l2, V = np.linalg.eigh(Sp + depth2[:, None, None] * r[:, :, None] * r[:, None, :])
    V[np.linalg.det(V) < 0, :, 0] *= -1
    out = {k: v.clone() for k, v in g.items()}
    out["scale"][idx] = torch.from_numpy(np.sqrt(l2.clip(min=1e-24))).to(out["scale"].dtype)
    out["rot"][idx] = torch.from_numpy(Rotation.from_matrix(V).as_quat()[:, [3, 0, 1, 2]]).to(out["rot"].dtype)
    return out


def sharpness(img):
    """Mean absolute Laplacian of a picture (h, w, 3) 0..1: higher = more fine detail."""
    g = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.abs(cv2.Laplacian(g, cv2.CV_32F)).mean())


# ------------------------------------------------------------------------------------------ one grow step

def footprint(g, cam, f):
    """How wide every splat is drawn from cam (its largest sigma, in pixels at focal length f); 0 behind the camera."""
    R, eye = _camera(cam)
    c = (g["xyz"].float() - torch.tensor(eye, dtype=torch.float32, device=g["xyz"].device)) @ torch.tensor(R, dtype=torch.float32, device=g["xyz"].device).T
    z = c[:, 2]
    return torch.where(z > 1e-6, f * g["scale"].float().max(1).values / z.clamp_min(1e-6), torch.zeros_like(z))


def _depth(g, R, eye):
    d = g["xyz"].device
    return ((g["xyz"].float() - torch.tensor(eye, dtype=torch.float32, device=d)) @ torch.tensor(R, dtype=torch.float32, device=d).T)[:, 2]


def closer(g, cam, refs=()):
    """Per splat: how many times closer cam is to it than the nearest earlier view that had it ahead - the photo, or
    one of refs, the views already painted again for detail (0 where none had it ahead)."""
    R, eye = _camera(cam)
    zc = _depth(g, R, eye)
    zp = g["xyz"][:, 2].float()                                       # the photo looks along +z from the origin
    best = torch.where(zp > 1e-6, zp, torch.full_like(zp, float("inf")))
    for Rr, er in refs:
        zr = _depth(g, np.asarray(Rr), np.asarray(er))
        best = torch.where((zr > 1e-6) & (zr < best), zr, best)
    return torch.where((zc > 1e-6) & torch.isfinite(best), best / zc.clamp_min(1e-6), torch.zeros_like(zc))


def _blur_map(front, cam, w, h, fov, f, near, refs=()):
    """Per pixel: how wide the splats drawn there are, in pixels of a view f wide - only splats the camera came
    CLOSER to than the photo (a large flat block the photo made large anyway is no blur) (front on the device)."""
    v = (footprint(front, cam, f) / FOOT_RANGE).clamp(0, 1) * (closer(front, cam, refs) > CLOSER)
    g = {**front, "sh": ((v[:, None].repeat(1, 3) - 0.5) / sp.C0)[:, None, :]}
    with torch.no_grad():
        im, cov, _ = sp.render(g, cam, w, h, fov=fov, near=near)
    return im[..., 0] / cov.clamp_min(1e-6) * FOOT_RANGE, cov


def holes(g, n, photo, cam, dev):
    """The splat's front (drapes squashed, no layer behind edges) seen from cam -> (picture with the holes pre-filled
    (h, w, 3) uint8, holes (h, w) bool, depth (h, w), coverage, blurry (h, w) bool: where its splats are drawn wider than
    BLUR_PX - the camera came closer than the photo was)."""
    front = {k: v[:n] for k, v in g.items()}
    front = squash(front, drapes(front, photo))
    fd = {k: v.to(dev).float() for k, v in front.items()}
    with torch.no_grad():
        im, cov, dep = sp.render(fd, cam, photo.vw, photo.vh, fov=photo.vfov, near=0.01 * photo.middle)
        foot, _ = _blur_map(fd, cam, photo.vw, photo.vh, photo.vfov, photo.vf, 0.01 * photo.middle, photo.refs)
    im, cov, dep = im.cpu().numpy(), cov.cpu().numpy(), dep.cpu().numpy()
    blur = cv2.morphologyEx(((foot.cpu().numpy() > BLUR_PX) & (cov > HOLE_COV)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    blur = cv2.dilate(blur, np.ones((9, 9), np.uint8)) > 0
    hole = cv2.morphologyEx((cov < HOLE_COV).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # specks are no hole
    hole = cv2.dilate(hole, np.ones((7, 7), np.uint8)) > 0                     # the frayed rim of a real one goes too
    rgb8 = (np.clip(im, 0, 1) * 255).astype(np.uint8)
    pre = cv2.inpaint(rgb8, hole.astype(np.uint8) * 255, 9, cv2.INPAINT_TELEA)
    return pre, hole, dep, float((cov > HOLE_COV).mean()), blur & ~hole


def match_colours(fill, raw, hole):
    """The model's own picture -> the splat's colours (3x3 + offset fitted where both are known), used in the holes."""
    kn = cv2.erode((~hole).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if kn.sum() < 1000:
        return fill
    A = np.concatenate([raw[kn], np.ones((int(kn.sum()), 1), np.float32)], 1)
    M, *_ = np.linalg.lstsq(A, fill[kn], rcond=None)
    rawm = (np.concatenate([raw, np.ones(raw.shape[:2] + (1,), np.float32)], -1) @ M).clip(0, 1)
    return np.where(hole[..., None], rawm, fill).astype(np.float32)


def harmonic(r, known, iters=60):
    """r spread from the known pixels into the others as the smoothest surface that meets them exactly (Laplace(r) = 0
    there, r fixed where known): coarse to fine, a few Jacobi rounds per level."""
    h, w = r.shape
    if min(h, w) > 16:
        k2 = cv2.resize(known.astype(np.float32), ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
        r2 = cv2.resize((r * known).astype(np.float32), ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
        some = k2 > 1e-3
        coarse = harmonic(np.where(some, r2 / np.maximum(k2, 1e-6), 0).astype(np.float32), some, iters)
        x = np.where(known, r, cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)).astype(np.float32)
    else:
        x = np.where(known, r, float(r[known].mean()) if known.any() else 0.0).astype(np.float32)
        iters = 500
    ker = np.array([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]], np.float32)
    for _ in range(iters):
        x = np.where(known, r, cv2.filter2D(x, -1, ker, borderType=cv2.BORDER_REPLICATE))
    return x


def tie_depth(zm, okm, zr, hole):
    """The filled view's depth (from a depth model, any scale) -> the splat's: one scale from where both are known
    (median in log depth, then two robust rounds), then the remaining difference spread into the holes as a harmonic
    surface (exact at the border, smooth inside). -> (depth, the scale)."""
    known = cv2.erode((~hole & okm & (zr > 0)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if known.sum() < 100:
        raise ValueError("splat grow: the next view shares almost nothing with the splat - make the steps smaller.")
    lr = np.log(np.maximum(zr, 1e-9)) - np.log(np.maximum(zm, 1e-9))
    s = float(np.median(lr[known]))
    for _ in range(2):                                         # Huber: far-off pixels (a wrong edge) count less
        e = lr[known] - s
        c = 1.5 * float(np.median(np.abs(e))) + 1e-6
        wt = np.minimum(1.0, c / np.maximum(np.abs(e), 1e-9))
        s += float((wt * e).sum() / wt.sum())
    res = np.where(known, lr - s, 0).astype(np.float32)
    full = harmonic(res, known)
    return np.exp(np.log(np.maximum(zm, 1e-9)) + s + full).astype(np.float32), math.exp(s)


# ------------------------------------------------------------------------------------------ the ground

GROUND_TILT = 45.0     # the photo's ground: surfaces facing up within this many degrees ...
GROUND_FIT = 0.01      # ... a plane through them, within this part of their middle distance
GROUND_MIN = 0.03      # ... holding at least this part of what the photo shows (else: no ground lock)
LOCK_TILT = 25.0       # a painted surface facing the ground's way within this many degrees is ground ...
LOCK_FAR = 1.0         # ... when the depth model puts it within e^this times the plane's distance


def ground_plane(photo):
    """The photo's ground as a plane (n, d) with n . x + d = 0 in the splat's frame (= the photo camera's: x right,
    y down, z ahead), n pointing up, d = the camera's height above it; None when the photo shows too little ground.
    Fitted once (RANSAC, seeded) and kept on the photo."""
    if hasattr(photo, "_ground"):
        return photo._ground
    photo._ground = None
    s = max(1, int(round(math.sqrt(photo.h * photo.w / 40_000))))
    z = photo.z[::s, ::s].astype(np.float64)
    ok = photo.ok[::s, ::s] & (z > 0)
    h, w = z.shape
    K = photo.K
    u = ((np.arange(w) * s + 0.5) / photo.w - K[2]) / K[0]
    v = ((np.arange(h) * s + 0.5) / photo.h - K[3]) / K[1]
    P = np.stack([u[None, :] * z, v[:, None] * z, z], -1)
    nrm = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)
    nrm = np.where(((nrm * P).sum(-1) > 0)[..., None], -nrm, nrm)        # facing the camera
    cand = ok & (-nrm[..., 1] > math.cos(math.radians(GROUND_TILT)))
    if cand.sum() < max(200, GROUND_MIN * ok.sum()):
        return None
    pts = P[cand]
    tol = GROUND_FIT * float(np.median(pts[:, 2]))
    rng = np.random.default_rng(0)
    best = None
    for _ in range(200):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((pts - a) @ n) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < max(200, GROUND_MIN * ok.sum()):
        return None
    q = pts[best]
    c0 = q.mean(0)
    n = np.linalg.svd(q - c0, full_matrices=False)[2][-1]
    n = -n if n[1] > 0 else n                                            # up = -y
    d = -float(n @ c0)
    if d <= 0 or -n[1] < math.cos(math.radians(GROUND_TILT)):           # the camera under it, or a wall
        return None
    photo._ground = (n.astype(np.float64), d)
    return photo._ground


def lock_ground(z, okm, hole, cam, photo):
    """The painted ground in the holes laid onto the photo's ground plane (a depth model guesses the slope of a ground
    it sees on its own a few degrees off: the grown ground would rise or sink away from the photo's). Where the splat's
    ground already lies a little off the plane, that offset goes on into the holes (smooth, exact at their border):
    no step where the painted ground meets it. -> (depth, the part of the view locked)."""
    pl = ground_plane(photo)
    if pl is None or not hole.any():
        return z, 0.0
    n, d = pl
    h, w = z.shape
    f = photo.vf
    R, eye = _camera(cam)
    xs, ys = np.meshgrid((np.arange(w) + 0.5 - w / 2) / f, (np.arange(h) + 0.5 - h / 2) / f)
    dc = np.stack([xs, ys, np.ones_like(xs)], -1)
    den = (dc @ R) @ n
    t = -(float(n @ eye) + d) / np.where(np.abs(den) > 1e-9, den, -1e-9)
    P = dc * z[..., None].astype(np.float64)
    nc = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    nc /= np.maximum(np.linalg.norm(nc, axis=-1, keepdims=True), 1e-12)
    nw = (nc @ R) @ n
    nw = np.where((nc * P).sum(-1) > 0, -nw, nw)                        # facing the camera, measured against up
    lz = np.log(np.maximum(z, 1e-9))
    lt = np.log(np.maximum(t, 1e-9))
    flat = okm & (den < 0) & (t > 0) & (nw > math.cos(math.radians(LOCK_TILT))) & (np.abs(lz - lt) < LOCK_FAR)
    flat = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    ground = flat & hole
    if ground.mean() < 0.002:
        return z, 0.0
    known = cv2.erode((flat & ~hole).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0     # the splat's own ground
    off = harmonic(np.where(known, lz - lt, 0).astype(np.float32), known) if known.sum() > 100 else 0.0
    wt = cv2.GaussianBlur(ground.astype(np.float32), (0, 0), 3.0)
    wt = np.where(hole & (den < 0) & (t > 0), wt, 0.0)                   # outside the holes the splat's own depth stays
    return np.exp(lz + wt * (lt + off - lz)).astype(np.float32), float(ground.mean())


def _camera(cam):
    """-> (rows: the camera's axes in the splat's frame, its place); a record's camera as it is."""
    if "R" in cam:
        return np.asarray(cam["R"], np.float64), np.asarray(cam["eye"], np.float64)
    pos, right, up, fwd = sp.pose(cam, (0.0, 0.0))
    return np.stack([sp.flip(right), sp.flip(-up), sp.flip(fwd)]), sp.flip(pos)     # rows: the camera's axes in the splat's frame


EDGE_PX = 4            # new splats this close to the photo frame's edge (photo pixels) are kept at the photo's depth ...
EDGE_FRONT = 0.8       # ... unless this much closer to the camera than the photo there


def new_splats(fill, z_new, okm, hole, cam, photo):
    """Splats for the filled view's holes, where the photo saw nothing (outside it, or behind what it shows)."""
    h, w = z_new.shape
    f = photo.vf
    rays, px, length = sl.photo_rays(w, h, f / w, f / h, 0.5, 0.5)
    dist, _none, _far = sl.clean(z_new * length, okm)
    top0, st.TOP = st.TOP, TOP_NEW
    try:
        mu, scale, quat, col = st.surfels(fill, dist, rays, px)
    finally:
        st.TOP = top0
    ok = np.isfinite(mu).all(1) & np.isfinite(scale).all(1) & np.isfinite(quat).all(1) & (mu[:, 2] > 1e-3 * photo.middle)
    mu, scale, quat, col = mu[ok], scale[ok], quat[ok], col[ok]
    # seen from its own camera no splat is larger than the largest block (a guessed depth can tilt one edge on)
    Rm = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    Sg = Rm @ (scale[:, :, None] ** 2 * np.transpose(Rm, (0, 2, 1)))
    z = mu[:, 2]
    J = np.zeros((len(mu), 2, 3))
    J[:, 0, 0] = J[:, 1, 1] = f / z
    J[:, 0, 2], J[:, 1, 2] = -f * mu[:, 0] / z ** 2, -f * mu[:, 1] / z ** 2
    sig = np.sqrt(np.linalg.eigvalsh(J @ Sg @ np.transpose(J, (0, 2, 1)))[:, 1].clip(min=1e-12))
    L = TOP_NEW / math.sqrt(12) * st.SPREAD
    scale = (scale * np.where(sig > L, L / sig, 1.0)[:, None]).astype(np.float32)
    u = np.clip(mu[:, 0] / z * f + w / 2, 0, w - 1).astype(int)
    v = np.clip(mu[:, 1] / z * f + h / 2, 0, h - 1).astype(int)
    keep = hole[v, u]
    R, eye = _camera(cam)
    xw = mu[keep] @ R + eye
    qw = Rotation.from_matrix(R.T[None] @ Rotation.from_quat(quat[keep][:, [1, 2, 3, 0]]).as_matrix()).as_quat()[:, [3, 0, 1, 2]]
    K = photo.K
    zq = xw[:, 2]
    uq = (K[0] * xw[:, 0] / np.maximum(zq, 1e-9) + K[2]) * photo.w
    vq = (K[1] * xw[:, 1] / np.maximum(zq, 1e-9) + K[3]) * photo.h
    # inside the photo: only behind what it shows. Next to the photo camera: never (it would cover the photo). On the
    # frame's edge, with its size (3 sigma) reaching in: unless clearly in front of the photo (no gap at the edge)
    sel_all = np.flatnonzero(keep)
    r3 = 3 * scale[sel_all].max(1)
    rp = r3 * K[1] * photo.h / np.maximum(zq, 1e-9)
    m = EDGE_PX
    inside = (zq > r3) & (uq >= m) & (uq < photo.w - m) & (vq >= m) & (vq < photo.h - m)
    at_cam = (zq > -r3) & (zq <= r3)
    edge = (zq > r3) & ~inside & (uq > -rp) & (uq < photo.w + rp) & (vq > -rp) & (vq < photo.h + rp)
    zp = cv2.erode(np.where(photo.ok, photo.z, np.inf).astype(np.float32), np.ones((5, 5), np.uint8))
    zpp = zp[np.clip(vq, 0, photo.h - 1).astype(int), np.clip(uq, 0, photo.w - 1).astype(int)]
    hidden = ~(inside | at_cam | edge) | (inside & (zq > zpp * 1.05)) | (edge & (zq > zpp * EDGE_FRONT))
    sel = sel_all[hidden]
    return sp.packed(xw[hidden].astype(np.float32), scale[sel], qw[hidden].astype(np.float32), st.OPACITY, col[sel])


def record(fill, z_new, okm, cam, photo, full=False):
    """A filled view as the training uses it: half size (a painted hole has no finer detail to give), full size when
    it was refined because the camera came close (then its detail is the point)."""
    R, eye = _camera(cam)
    k = 1 if full else 2
    w, h = photo.vw // k, photo.vh // k
    rs = (lambda a, it=cv2.INTER_AREA: cv2.resize(a.astype(np.float32), (w, h), interpolation=it))
    return {"R": R, "eye": eye, "f": photo.vf / k, "rgb": rs(fill), "lz": rs(np.log(np.maximum(z_new, 1e-9)), cv2.INTER_NEAREST),
            "ok": rs(okm, cv2.INTER_NEAREST) > 0.5, "full": bool(full)}


# graphics card memory of the training, measured (street picture, 0.8-1.2 M splats, photo + 0 to 5 filled views of 1824x1024,
# what the card really holds incl. the allocator's spare blocks; fitted, then the largest miss added to FIXED_BYTES)
KEEP_BYTES = 11        # per (pixel, splat) pair of a view's box estimate (its pair lists, kept)
BUILD_BYTES = 23       # ... of the largest view, while it is (re)built
SPLAT_BYTES = 700      # per splat: its values, gradients, Adam, the projection with its gradients
FIXED_BYTES = 4.5 * 2**30   # one training step's draw (PAIRS_PER_STEP pairs), the photo's pictures, spare blocks
MIN_VIEW = 128         # a filled view is not trained smaller than this many pixels high (nor in crops smaller)
MAX_TILES = 3          # ... and in at most 3 x 3 crops
FREE_PART = 0.9        # the training plans with at most this part of the free graphics card memory


def need(pairs, n_splats):
    """The graphics card memory the training needs: every view's pair lists kept, the largest one being built again
    on top, the splats, one training step's draw."""
    return KEEP_BYTES * sum(pairs) + BUILD_BYTES * max(pairs, default=0) + SPLAT_BYTES * n_splats + FIXED_BYTES


class Tiled:
    """A filled view trained in n x n crops at full size, one crop's pair lists on the card at a time (the next crop
    every SWITCH uses): the detail of a close view for a fraction of the memory. Looks like st._View to train()."""

    SWITCH = 4

    def __init__(self, spl, R, eye, w, h, f, near, n, rec, dev):
        self.s, self.R, self.eye, self.f, self.near, self.n, self.rec, self.dev = spl, R, eye, f, near, n, rec, dev
        xs, ys = np.linspace(0, w, n + 1).round().astype(int), np.linspace(0, h, n + 1).round().astype(int)
        self.crops = [(xs[a], ys[b], xs[a + 1], ys[b + 1]) for b in range(n) for a in range(n)]
        self.W, self.H, self.at, self.uses, self.view = w, h, -1, 0, None

    def _crop_view(self, c):
        x0, y0, x1, y1 = c
        return st._View(self.s, self.R, self.eye, x1 - x0, y1 - y0, self.f, self.f, self.W / 2 - x0, self.H / 2 - y0,
                        self.near, build=False)

    def pairs(self):
        return max(self._crop_view(c).pairs() for c in self.crops)

    def use(self, k):
        """Crop k built (the one before freed first) -> its targets (rgb, log depth, ok) on the card."""
        self.view = None
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        self.at, self.uses = k, 0
        self.view = self._crop_view(self.crops[k])
        self.view.build()
        x0, y0, x1, y1 = self.crops[k]
        return tuple(torch.from_numpy(np.ascontiguousarray(self.rec[key][y0:y1, x0:x1])).to(self.dev) for key in ("rgb", "lz", "ok"))

    def __getattr__(self, name):              # h, w, rows, draw, build: the crop now in use
        return getattr(self.__dict__["view"], name)


class NoRoom(RuntimeError):
    """The next grow step does not fit on the graphics card (the node then stops growing and keeps what it has)."""


def fit_views(views, recs, n_splats, free, near):
    """Until the training fits into free bytes: the oldest filled views are left out (the newest one, the photo and
    whatever views still fit stay; splats only a left-out view sees are then not tuned, so what it taught them stays),
    then the newest is trained in 2 x 2, then 3 x 3 crops at full size (one crop on the card at a time), and only then
    made smaller (half). Its detail is the point of the step: a closer view trained small gives nothing. recs: their pictures (copies). -> (views, recs, notes). Raises when even the photo and the newest
    view at its smallest do not fit: a clear message instead of a card that runs out mid-training (on Windows the
    driver then borrows system memory, slows to a crawl and can stop the computer)."""
    recs = [dict(r) for r in recs]
    pairs = [v.pairs() for v in views]
    names = list(range(len(views)))                # the views' numbers as they came, for the notes
    left, notes = [], []
    while need(pairs, n_splats) > FREE_PART * free:
        if len(views) > 2:                         # the oldest filled view out
            left.append(names.pop(1))
            views.pop(1), recs.pop(0), pairs.pop(1)
            continue
        v = views[-1] if len(views) > 1 else None
        full_h = (v.H if isinstance(v, Tiled) else v.h) if v is not None else 0
        can_tile = (v is not None and recs[-1].get("tiles", 1) < MAX_TILES
                    and min(v.W if isinstance(v, Tiled) else v.w, full_h) // (recs[-1].get("tiles", 1) + 1) >= MIN_VIEW)
        if v is None or (not can_tile and full_h // 2 < MIN_VIEW):
            raise NoRoom(
                f"splat grow: the training would need about {need(pairs, n_splats) / 2**30:.1f} GB of graphics card "
                f"memory, {free / 2**30:.1f} GB are free ({n_splats:,} splats; the camera came very close to some). "
                "Lower how_far or max_steps, or close other programs that use the card.")
        r = recs[-1]
        if can_tile:                                # trained in crops at full size, one at a time
            r["tiles"] = r.get("tiles", 1) + 1
            views[-1] = Tiled(v.s, v.R, v.eye, v.W if isinstance(v, Tiled) else v.w, full_h, r["f"], near, r["tiles"], r, None)
            pairs[-1] = views[-1].pairs()
            notes = [f"view {names[-1]} trained in {r['tiles']}x{r['tiles']} crops (memory)"]
            continue
        if isinstance(v, Tiled):                    # back to one piece, half the size
            r["tiles"] = 1
            v = st._View(v.s, v.R, v.eye, v.W, v.H, r["f"], r["f"], v.W / 2, v.H / 2, near, build=False)
        w, h = max(16, v.w // 2), v.h // 2
        rs = (lambda a, it: cv2.resize(a.astype(np.float32), (w, h), interpolation=it))
        r.update(rgb=rs(r["rgb"], cv2.INTER_AREA), lz=rs(r["lz"], cv2.INTER_NEAREST), ok=rs(r["ok"], cv2.INTER_NEAREST) > 0.5,
                 f=r["f"] * w / v.w)
        views[-1] = st._View(v.s, v.R, v.eye, w, h, r["f"], r["f"], w / 2, h / 2, near, build=False)
        pairs[-1] = views[-1].pairs()
        notes = [f"view {names[-1]} trained at {w}x{h} (memory)"]
    if left:
        notes.insert(0, f"view{'s' if len(left) > 1 else ''} {', '.join(map(str, left))} left out of this step's training "
                        "(memory; what they taught stays)")
    return views, recs, notes


def band_of(view):
    """How many rows of a view one training step draws: BAND, fewer where its rows hold so many pairs that one step
    would draw more than PAIRS_PER_STEP (the camera close to big splats)."""
    per_row = int((view.rows[1:] - view.rows[:-1]).max()) if view.h else 1
    return int(min(BAND, view.h, max(16, st.PAIRS_PER_STEP // max(per_row, 1))))


def free_memory(dev):
    """Free bytes on dev (cached blocks handed back first); None off the graphics card (no plan needed)."""
    if dev.type != "cuda":
        return None
    torch.cuda.empty_cache()
    return torch.cuda.mem_get_info(dev)[0]


def steps_for(share):
    """Training steps of a grow step whose view had this share to fill (holes + half the blurry part)."""
    return int(round(min(STEPS, max(MIN_STEPS, STEPS * (0.5 + share)))))


GUARD_DB = 3.0         # the photo's own view this much worse than after the last step: something new covers it
GUARD_SEEN = 0.1       # ... and the new splats the photo view shows with more weight than this are dropped


def train(g, n, photo, recs, dev, steps=STEPS, stop=None, progress=None, free=None, seed=0, new=None):
    """g's first n splats (and the new ones among them) trained against the photo and every filled view in recs.
    free: bytes of graphics card memory to plan with (None: what the card has free; on the processor no plan).
    seed: the rows trained on each step (the same seed trains the same). new: (first, end) of this step's new
    splats in g: when the photo's own view came out GUARD_DB worse than the last training left it (photo.db), those
    it shows are dropped. -> (the splat, how many of it are tuned (the rest: the layer behind edges), notes)."""
    mid = photo.middle
    free = free_memory(dev) if free is None else free        # before the splats go to the card: need() counts them
    with torch.inference_mode(False), torch.enable_grad():
        spl = st._Splats(g, n, dev)
        with torch.no_grad():
            o = g["opacity"][:n].to(dev).float().clamp(0.02, 0.98)
            spl.P["op"].copy_(torch.log(o / (1 - o)))
        K = photo.K
        views = [st._View(spl, torch.eye(3, device=dev), torch.zeros(3, device=dev), photo.w, photo.h,
                          K[0] * photo.w, K[1] * photo.h, K[2] * photo.w, K[3] * photo.h, 0.01 * mid, build=False)]
        for r in recs:
            h, w = r["rgb"].shape[:2]
            views.append(st._View(spl, torch.tensor(r["R"], dtype=torch.float32, device=dev), torch.tensor(r["eye"], dtype=torch.float32, device=dev),
                                  w, h, r["f"], r["f"], w / 2, h / 2, 0.01 * mid, build=False))
        fitted = []
        if free is not None:
            views, recs, fitted = fit_views(views, recs, len(g["xyz"]), free, 0.01 * mid)
        tgt = [torch.from_numpy(photo.rgb).to(dev)]
        lz = [torch.from_numpy(np.log(np.maximum(photo.z, 1e-9)).astype(np.float32)).to(dev)]
        okz = [torch.from_numpy(photo.ok).to(dev)]
        for i, r in enumerate(recs, 1):
            if r.get("tiles", 1) > 1:
                views[i] = Tiled(spl, views[i].R, views[i].eye, r["rgb"].shape[1], r["rgb"].shape[0], r["f"], 0.01 * mid, r["tiles"], r, dev)
                tgt.append(None), lz.append(None), okz.append(None)
            else:
                tgt.append(torch.from_numpy(r["rgb"]).to(dev))
                lz.append(torch.from_numpy(r["lz"]).to(dev))
                okz.append(torch.from_numpy(r["ok"]).to(dev))
        seen_photo = torch.zeros(len(g["xyz"]), device=dev)
        seen = torch.zeros(len(g["xyz"]), device=dev)

        def look(i, vw):
            b = band_of(vw)
            for r0 in range(0, vw.h, b):
                vw.draw(r0, min(vw.h, r0 + b), seen_photo if i == 0 else seen)
        with torch.no_grad():
            for i, vw in enumerate(views):
                if isinstance(vw, Tiled):
                    for k in range(len(vw.crops)):
                        vw.use(k)
                        look(i, vw)
                    tgt[i], lz[i], okz[i] = vw.use(0)
                else:
                    vw.build()
                    look(i, vw)                     # the lists stay: the splats do not change before the training
            for vw in views:
                if not isinstance(vw, Tiled) and vw.pix is None:     # the photo's lists are still there
                    vw.build()
        band = [band_of(vw) for vw in views]
        tunable = (seen + seen_photo)[:n] > st.SEEN
        # what the photo shows stays the photo's - unless a filled view comes closer and sees it larger (finer)
        g0 = {k: v[:n].to(dev).float() for k, v in g.items()}
        home = {"p": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0}
        in_photo = footprint(g0, home, K[1] * photo.h)
        shown = seen_photo[:n] > PHOTO_SEEN
        kept = [shown & ~(footprint(g0, {"R": r["R"], "eye": r["eye"]}, r["f"]) > SHARPER * in_photo) for r in recs]
        del g0
        opt = torch.optim.Adam([{"params": [spl.P[k]], "lr": st.LR[k]} for k in spl.P], eps=1e-15)
        win = st._window(dev)

        def error(i):
            e = 0.0
            with torch.no_grad():
                for r0 in range(0, views[i].h, band[i]):
                    im, _, _ = views[i].draw(r0, min(views[i].h, r0 + band[i]))
                    e += float(((im - tgt[i][r0:r0 + len(im)]) ** 2).sum())
            return 10 * math.log10(1 / max(e / tgt[i].numel(), 1e-12))
        before = error(0)
        guard = []
        last = getattr(photo, "db", None)
        if new is not None and last is not None and before < last - GUARD_DB:
            a, b = new
            bad = torch.zeros(len(g["xyz"]), dtype=torch.bool, device=dev)
            bad[a:b] = seen_photo[a:b] > GUARD_SEEN
            with torch.no_grad():
                spl.P["op"][bad[:len(spl.P["op"])]] = -30.0       # gone (the alive filter drops them at the end)
            tunable = tunable & ~bad[:n]
            fixed = error(0)
            guard.append(f"the photo's own view had fallen to {before:.1f} dB (after the last step {last:.1f}): "
                         f"{int(bad.sum()):,} new splats in front of it dropped -> {fixed:.1f} dB"
                         + ("" if fixed >= last - GUARD_DB else " - still worse: the cause is not the new splats (squashed or split ones?)"))
            before = fixed
        gen = torch.Generator().manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
        P = spl.P
        for it in range(steps):
            if stop:
                stop()
            if it == steps // 2:                       # the splats moved a little: the lists made again once
                for vw in views:
                    vw.build()
                band = [band_of(vw) for vw in views]
            if it % 4 == 0 or not recs:                # the photo (tuned already): a quarter
                i = 0
            elif it % 4 != 2 or len(recs) == 1:
                i = len(recs)                          # the newest view: what this step is for, half
            else:
                i = 1 + (it // 4) % (len(recs) - 1)    # the older filled views take turns in the last quarter
            vw = views[i]
            if isinstance(vw, Tiled):
                vw.uses += 1
                if vw.uses > Tiled.SWITCH:
                    tgt[i], lz[i], okz[i] = vw.use((vw.at + 1) % len(vw.crops))
                    band[i] = band_of(vw)
            hh = views[i].h
            bd = min(band[i], hh)
            r0 = int(torch.randint(0, hh - bd + 1, (1,), generator=gen))
            im, cov, dep = views[i].draw(r0, r0 + bd)
            t = tgt[i][r0:r0 + bd]
            loss = 0.8 * (im - t).abs().mean() + 0.2 * (1 - st._ssim(im, t, win))
            m = okz[i][r0:r0 + bd] & (cov > 0.5)
            if m.any():
                loss = loss + 0.5 * (dep[m].clamp_min(1e-9).log() - lz[i][r0:r0 + bd][m]).abs().mean()
            loss = loss + 0.1 * (1 - cov).clamp_min(0).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            hit = tunable & ((P["col"].grad.abs().sum(1) > 0) | (P["op"].grad != 0))
            if i:
                hit = hit & ~kept[i - 1]
            old = {k: v.detach().clone() for k, v in P.items()}
            opt.step()
            with torch.no_grad():
                for k, v in P.items():                 # what was not hit stays (no boolean index: no wait for the card)
                    v.copy_(torch.where(hit.view(-1, *[1] * (v.dim() - 1)), v, old[k]))
            if progress:
                progress(it + 1, steps)
        views[0].build()
        after = error(0)
        if after < before - GUARD_DB:                  # the training itself covered the photo: what came into its view goes
            now = torch.zeros(len(g["xyz"]), device=dev)
            with torch.no_grad():
                b0 = band_of(views[0])
                for r0 in range(0, views[0].h, b0):
                    views[0].draw(r0, min(views[0].h, r0 + b0), now)
                bad = (now[:n] > GUARD_SEEN) & ~(seen_photo[:n] > GUARD_SEEN)
                spl.P["op"][bad] = -30.0
            fixed = error(0)
            guard.append(f"the training covered the photo's own view ({before:.1f} -> {after:.1f} dB): {int(bad.sum()):,} splats "
                         f"that came into it dropped -> {fixed:.1f} dB")
            after = fixed
        with torch.no_grad():
            xyz, ls, q, op, col = spl.now()
            alive = op > 0.02
            out = {"xyz": xyz[alive].cpu(), "scale": ls.exp()[alive].cpu(), "rot": torch.nn.functional.normalize(q[alive], dim=-1).cpu(),
                   "opacity": op[alive].cpu(), "sh": ((col[alive] - 0.5) / sp.C0)[:, None, :].cpu()}
            n_keep = int(alive[:n].sum())
        del spl, views, opt
    photo.db = after
    return out, n_keep, [f"the photo's own view {before:.1f} -> {after:.1f} dB", *guard, *fitted]


NEEDLE = 3.0           # a splat this many times longer than its second axis is split along its length only
PIECE_PX = 2.5         # ... into pieces about this long where the camera came closest (drawn pixels)
MAX_PIECES = 12


def pieces_of(g, foot):
    """How many pieces each splat would become: a needle (long along one axis, as a wall the photo saw at a slant
    leaves them) one per PIECE_PX of its drawn length; any other splat 4."""
    s = torch.sort(g["scale"].float(), dim=1, descending=True).values.numpy()
    needle = s[:, 0] > NEEDLE * np.maximum(s[:, 1], 1e-12)
    return np.where(needle, np.clip(np.ceil(np.asarray(foot) / PIECE_PX), 2, MAX_PIECES), 4).astype(int)


def split(g, mask, pieces=None):
    """Every marked splat -> finer ones placed where it was (the usual densification), room for the finer detail a
    closer view brings: a needle -> pieces[i] short ones along its length (halving across would leave needles); any
    other -> 4, each half as wide in its two widest directions."""
    idx = torch.from_numpy(np.flatnonzero(mask))
    if not len(idx):
        return g
    k = np.full(len(g["xyz"]), 4) if pieces is None else np.asarray(pieces)
    sel = {key: v[idx].float() for key, v in g.items()}
    s = sel["scale"]
    M = sp.rotations(sel["rot"])                                         # columns: the splat's axes
    order = torch.argsort(s, dim=1, descending=True)
    a, b = order[:, 0], order[:, 1]
    ar = torch.arange(len(s))
    long_ = s[ar, a] > NEEDLE * s[ar, b]
    kk = torch.from_numpy(k[idx.numpy()]).long()
    kids = []
    flat = ~long_                                        # 4 kids across the two widest axes
    if flat.any():
        f = flat.nonzero().flatten()
        ea = M[f, :, a[f]] * s[f, a[f], None] * 0.5
        eb = M[f, :, b[f]] * s[f, b[f], None] * 0.5
        s2 = s[f].clone()
        s2[torch.arange(len(f)), a[f]] *= 0.55
        s2[torch.arange(len(f)), b[f]] *= 0.55
        part = {key: v[f] for key, v in sel.items()}
        for sa, sb in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            kids.append({**part, "xyz": part["xyz"] + sa * ea + sb * eb, "scale": s2})
    for m in torch.unique(kk[long_]).tolist():           # needles: m pieces along the long axis, evenly over +-2 sigma
        f = (long_ & (kk == m)).nonzero().flatten()
        ax = M[f, :, a[f]] * s[f, a[f], None]
        d = 4.0 / m                                      # the pieces' spacing, in sigmas of the needle
        s2 = s[f].clone()
        s2[torch.arange(len(f)), a[f]] *= 0.6 * d        # overlapping: no gaps between them
        part = {key: v[f] for key, v in sel.items()}
        for t in np.linspace(-2.0, 2.0, 2 * m + 1)[1::2]:
            # together they draw the needle's own fall-off: each one as opaque as the needle is where it sits
            op = (part["opacity"] * math.exp(-0.5 * t * t) * d / (0.6 * d * math.sqrt(2 * math.pi))).clamp(max=0.99)
            kids.append({**part, "xyz": part["xyz"] + float(t) * ax, "scale": s2, "opacity": op})
    keep = torch.ones(len(g["xyz"]), dtype=torch.bool)
    keep[idx] = False
    return {key: torch.cat([g[key][keep].float()] + [c[key] for c in kids]) for key in g}


def grow_step(g, n, photo, cam, fill, raw, hole, dep, depth_of, recs, dev, steps=STEPS, stop=None, progress=None,
              blur=None, seed=0):
    """One step: the filled view (fill = kept outside the holes, raw = the model's whole picture, both (h, w, 3) 0..1)
    -> new splats, drapes squashed, the layer behind edges dropped in the holes, everything trained.
    depth_of(picture) -> (depth along the view, where it counts). blur: where the view was refined (painted again
    lightly) because the camera came close: the splats there are split, the view is trained at full size.
    -> (splat, n tuned, the view's record, notes)."""
    fill = match_colours(fill, raw, hole if blur is None else hole | blur)
    zm, okm = depth_of(fill)
    z_new, scale = tie_depth(zm, okm, dep, hole)
    z_new, locked = lock_ground(z_new, okm, hole, cam, photo)
    new = new_splats(fill, z_new, okm, hole, cam, photo)
    front = {k: v[:n] for k, v in g.items()}
    behind = {k: v[n:] for k, v in g.items()}
    dr = drapes(front, photo)
    front = squash(front, dr)
    n_split = 0
    if blur is not None and blur.any():                 # came closer than the photo: the splats there get finer
        foot = footprint(front, cam, photo.vf).numpy()
        Rc, ec = _camera(cam)
        xc = (front["xyz"].float().numpy() - ec) @ Rc.T
        zc = np.maximum(xc[:, 2], 1e-9)
        u = photo.vf * xc[:, 0] / zc + photo.vw / 2
        v = photo.vf * xc[:, 1] / zc + photo.vh / 2
        ins = (xc[:, 2] > 0.01 * photo.middle) & (u >= 0) & (u < photo.vw) & (v >= 0) & (v < photo.vh)
        # every splat the view shows (not hidden behind what it draws in front), drawn wide, and come closer to
        big = np.zeros(len(foot), bool)
        ui, vi = u[ins].astype(int), v[ins].astype(int)
        shown = (dep[vi, ui] > 0) & (xc[ins, 2] <= dep[vi, ui] * 1.05)
        big[ins] = shown & (foot[ins] > BLUR_PX) & (closer(front, cam, photo.refs).numpy()[ins] > CLOSER)
        pieces = pieces_of(front, foot)
        room = MAX_SPLATS - (len(foot) + len(g["xyz"]) - n)
        order = np.argsort(-np.where(big, foot, -1.0))   # the widest drawn ones first, as many as there is room for
        extra = np.cumsum(pieces[order] - 1)
        take = order[:int(np.searchsorted(extra, min(room, MAX_SPLIT)))]
        cand = big.copy()
        big[:] = False
        big[take[cand[take]]] = True
        n_split = int(big.sum())
        front = split(front, big, pieces)                 # the split ones move to the end of the front
    R, eye = _camera(cam)
    xb = behind["xyz"].float().cpu().numpy()
    if len(xb):
        xc = (xb - eye) @ R.T
        f = photo.vf
        ub = f * xc[:, 0] / np.maximum(xc[:, 2], 1e-9) + photo.vw / 2
        vb = f * xc[:, 1] / np.maximum(xc[:, 2], 1e-9) + photo.vh / 2
        ib = (xc[:, 2] > 0.01 * photo.middle) & (ub >= 0) & (ub < photo.vw) & (vb >= 0) & (vb < photo.vh)
        drop = np.zeros(len(xb), bool)
        drop[ib] = hole[vb[ib].astype(int), ub[ib].astype(int)]
        behind = {k: v[torch.from_numpy(~drop)] for k, v in behind.items()}
    else:
        drop = np.zeros(0, bool)
    rec = record(fill, z_new, okm, cam, photo, full=n_split > 0)
    g_all = {k: torch.cat([front[k].float(), new[k].float(), behind[k].float()]) for k in front}
    nn_ = len(front["xyz"]) + len(new["xyz"])
    first = len(front["xyz"])
    out, n_keep, notes = train(g_all, nn_, photo, recs + [rec], dev, steps, stop, progress, seed=seed, new=(first, nn_))
    ground = f", ground locked on {locked * 100:.0f} % of the view" if locked else ""
    notes = [f"{len(new['xyz']):,} new splats, {n_split:,} split for detail, {int(dr.sum()):,} drapes squashed, "
             f"{int(drop.sum()):,} guessed splats behind edges dropped, depth scale {scale:.2f}{ground}", *notes]
    return out, n_keep, rec, notes


# ------------------------------------------------------------------------------------------ where to grow

STEP_TURN = 12.5       # degrees of turn per grow step at most
STEP_WAY = 0.15        # way per grow step at most, in parts of the middle distance
MOVES = {"ahead": 0.5, "wiggle": 0.1, "turn": 30.0, "orbit": 20.0, "rise": 0.3}   # at 'how far' 1


def grow_views(start, motion, reach, far=1.0):
    """The flight to grow for: the motions of kubakub splat flight (sp.MOTIONS), `far` times as far. reach = the
    distance of what the camera keeps in the middle. An orbit gets a view every 10 degrees: it follows the circle."""
    p, (right, up, fwd) = np.asarray(start["p"], np.float64), sp.axes(start)
    yaw, pitch, D, far = float(start["yaw"]), float(start["pitch"]), max(float(reach), 1e-6), max(float(far), 0.05)
    view = (lambda q, y, pt: {"p": [float(c) for c in q], "yaw": float(y), "pitch": float(pt)})
    s = view(p, yaw, pitch)
    if motion == "wiggle":
        r = MOVES["wiggle"] * D * far
        a = math.degrees(math.atan2(r, D))
        return [s, view(p + right * r, yaw - a, pitch), view(p - right * r, yaw + a, pitch), s]
    if motion in ("turn left", "turn right"):
        return [s, view(p, yaw + (1 if motion == "turn right" else -1) * MOVES["turn"] * far, pitch)]
    if motion in ("orbit left", "orbit right"):
        centre, ang = p + fwd * D, MOVES["orbit"] * far
        k = max(1, math.ceil(ang / 10))
        out = []
        for a in np.linspace(0, ang, k + 1):
            y = yaw + (-a if motion == "orbit right" else a)
            out.append(view(centre - sp.axes({"yaw": y, "pitch": pitch})[2] * D, y, pitch))
        return out
    if motion == "rise":
        h = MOVES["rise"] * D * far
        return [s, view(p + up * h, yaw, pitch - math.degrees(math.atan2(h, D)))]
    return [s, view(p + fwd * MOVES["ahead"] * D * far, yaw, pitch)]                 # ahead


def flight_cameras(views, middle):
    """The flight as DENSE + 1 cameras, its start first."""
    return sp.path(views, DENSE + 1, "linear", middle, 1.0)


def grow_cameras(views, middle, most=8):
    """Cameras along the flight, close enough that each sees a fair part of what the one before saw."""
    turn = way = 0.0
    for a, b in zip(views, views[1:]):
        turn += math.hypot(b["yaw"] - a["yaw"], b["pitch"] - a["pitch"])
        way += float(np.linalg.norm(np.subtract(b["p"], a["p"])))
    n = int(min(most, max(1, math.ceil(max(turn / STEP_TURN, way / (STEP_WAY * middle))))))
    return sp.path(views, n + 1, "linear", middle, 1.0)[1:]


TRIGGER = 0.2          # a frame of the flight with more hole than this is painted next
DENSE = 48             # the flight is checked at this many frames
SCAN = 256             # ... rendered this wide


def seen_front(g, n, photo):
    """What the scan renders: the tuned front, drapes squashed (no layer behind edges: it is only a guess)."""
    front = {k: v[:n] for k, v in g.items()}
    return squash(front, drapes(front, photo))


def hole_share(front, photo, cam, dev):
    """How much of the view from cam needs painting, from a small render: where the splat leaves it empty, and (half
    counted) where it came so close that the splats are drawn blurry."""
    w = SCAN
    h = max(16, round(SCAN * photo.vh / photo.vw))
    with torch.no_grad():
        foot, cov = _blur_map(front, cam, w, h, photo.vfov, photo.vf, 0.01 * photo.middle, photo.refs)
    empty = cov < HOLE_COV
    return float(empty.float().mean() + 0.5 * ((foot > BLUR_PX) & ~empty).float().mean())


def next_camera(front, photo, cams, pos, dev):
    """From frame pos on: the first frame with more hole than TRIGGER (or the last one, if it has any hole worth
    painting) -> (its index, its hole share), or (None, 0) when the rest of the flight needs nothing."""
    fd = {k: v.to(dev).float() for k, v in front.items()}
    share = 0.0
    for j in range(pos + 1 if pos >= 0 else 0, len(cams)):
        share = hole_share(fd, photo, cams[j], dev)
        if share > TRIGGER:
            return j, share
    if pos + 1 < len(cams) and share > 0.03:
        return len(cams) - 1, share
    return None, 0.0
