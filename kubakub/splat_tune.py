"""A splat that looks trained, from one photo and its depth (MoGe), without a second model.

1. start: the picture is split into blocks wherever colour or depth change (a quadtree); every block becomes one flat
   splat on the surface MoGe measured there (its middle, size and slant from the block's 3D points). Calm areas become a
   few large splats, detail and edges small ones. The second layer behind the edges is the one of splat_lift.
2. tune: a short training against the photo, as in 3D gaussian splatting, with the photo's camera only. That camera
   never moves, so the splats behind every pixel (and their order) are listed once and listed again every few steps;
   each step only blends them again, differentiably. MoGe's depth keeps the splats on the surface, and two slightly
   turned cameras keep holes from opening (no flat cut-outs that only work from the photo).

The tuning follows 3D Gaussian Splatting (Kerbl et al. 2023) and, for the start from depth, WonderWorld (Yu et al. 2024).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as Fn
from scipy.spatial.transform import Rotation

from . import splat as sp
from . import splat_lift as sl

COLOUR_TOL = 0.035          # a block is split when its colour varies more than this (0..1)
DEPTH_TOL = 0.012           # ... or its log distance varies more than this
TOP = 64                    # the largest block, in pixels
SPREAD = 2.1                # a block's splat is this many sigmas of its points wide, so neighbours overlap
OPACITY = 0.95              # opacity at the start of the tuning
GROW = 1.5                  # a splat may grow at most this much while tuning (the pixel lists are made for it)
SHRINK = 4.0                # ... and shrink at most this much
SEEN = 0.25                 # only splats the photo sees over this many pixels are tuned
REBUILD = 50                # the pixel lists are made again every this many steps
LR = {"col": 3e-2, "op": 3e-1, "ls": 3e-2, "q": 2e-4, "d": 1e-4}
DECAY = 0.5                 # the learning rates fall to this part of themselves by the last step
GUARD_TURN = 4.0            # degrees the guard cameras turn around the middle of the place
GUARD_SIZE = 512
STEPS = 120                 # training steps
PAIRS_PER_STEP = 10_000_000
MAX_SPAN = 0.05             # a splat's sigma is at most this part of its distance (a photo's blocks stay under it)
MAX_BOX, NEAR_BIG = 0.05, 30   # a splat covering more of a view than this, closer than 30 x near, is not trained there  # (pixel, splat) pairs blended per step: sets the rows per step and the memory


# ------------------------------------------------------------------------------------------ the start


def _normals(P, rays):
    def step(axis):
        ahead, back = np.roll(P, -1, axis) - P, P - np.roll(P, 1, axis)
        last, first = [slice(None)] * 3, [slice(None)] * 3
        last[axis], first[axis] = -1, 0
        ahead[tuple(last)], back[tuple(first)] = back[tuple(last)], ahead[tuple(first)]
        same = np.linalg.norm(ahead, axis=-1) < np.linalg.norm(back, axis=-1)          # the side on the same surface
        return np.where(same[..., None], ahead, back)

    n = np.cross(step(1), step(0))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    return np.where(((n * rays).sum(-1) > 0)[..., None], -n, n)                         # towards the camera


def surfels(rgb, dist, rays, px):
    """The blocks as flat splats: (centres, sigmas, quaternions wxyz, colours), float32, in the camera's frame."""
    h, w = dist.shape
    P = rays * dist[..., None]
    lind = np.log(np.maximum(dist, 1e-9))
    nrm = _normals(P, rays)
    F = np.concatenate([rgb, lind[..., None], P,
                        P[..., [0]] * P[..., [0]], P[..., [0]] * P[..., [1]], P[..., [0]] * P[..., [2]],
                        P[..., [1]] * P[..., [1]], P[..., [1]] * P[..., [2]], P[..., [2]] * P[..., [2]],
                        rgb * rgb, lind[..., None] ** 2, nrm], -1).astype(np.float64)
    S = np.zeros((h + 1, w + 1, F.shape[-1]))
    S[1:, 1:] = F.cumsum(0).cumsum(1)                                                   # sums of any block at once
    del F
    ys, xs = np.mgrid[0:h:TOP, 0:w:TOP]
    y, x, s, out = ys.ravel(), xs.ravel(), TOP, []
    while len(y):
        y1, x1 = np.minimum(y + s, h), np.minimum(x + s, w)
        m = (S[y1, x1] - S[y, x1] - S[y1, x] + S[y, x]) / ((y1 - y) * (x1 - x)).astype(np.float64)[:, None]
        cvar = (m[:, 13:16] - m[:, 0:3] ** 2).clip(0).sum(1)
        dvar = (m[:, 16] - m[:, 3] ** 2).clip(0)
        split = ((np.sqrt(cvar) > COLOUR_TOL) | (np.sqrt(dvar) > DEPTH_TOL)) & (s > 1)
        out.append(m[~split])
        s //= 2
        y, x = y[split], x[split]
        y, x = np.concatenate([y, y, y + s, y + s]), np.concatenate([x, x + s, x, x + s])
        keep = (y < h) & (x < w)
        y, x = y[keep], x[keep]
    M = np.concatenate(out)
    mu = M[:, 4:7]
    C = np.empty((len(M), 3, 3))
    for (i, j), k in zip(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)), range(7, 13)):
        C[:, i, j] = C[:, j, i] = M[:, k]
    C -= mu[:, :, None] * mu[:, None, :]                                                # the points' own spread
    ray = mu / np.linalg.norm(mu, axis=1, keepdims=True)
    ln = np.linalg.norm(M[:, 17:20], axis=1, keepdims=True)
    nl = np.where(ln > 1e-6, M[:, 17:20] / np.maximum(ln, 1e-12), -ray)                 # no normal (a broken depth): faces the eye
    cos = np.clip(np.abs((nl * ray).sum(1)), sl.SLANT, 1)
    t1 = ray - (ray * nl).sum(1, keepdims=True) * nl                                     # along the slant
    lt = np.linalg.norm(t1, axis=1, keepdims=True)
    alt = np.cross(nl, np.where(np.abs(nl[:, :1]) < 0.9, [1.0, 0, 0], [0, 1.0, 0]))
    t1 = np.where(lt > 1e-3, t1 / np.maximum(lt, 1e-12), alt / np.linalg.norm(alt, axis=1, keepdims=True))
    T = np.stack([t1, np.cross(nl, t1)], -1)                                             # (N, 3, 2)
    Ct = np.einsum("nki,nkl,nlj->nij", T, C, T)
    foot = (np.linalg.norm(mu, axis=1) * float(np.median(px))) ** 2 / 12                # one pixel, on the surface
    Ct[:, 0, 0] += foot / cos ** 2
    Ct[:, 1, 1] += foot
    l2, V2 = np.linalg.eigh(Ct)
    e = np.einsum("nki,nij->nkj", T, V2)
    R = np.stack([e[:, :, 0], e[:, :, 1], nl], -1)
    R[np.linalg.det(R) < 0, :, 0] *= -1
    # a surface seen almost edge on (a guessed depth can be one) would make a splat larger than everything around it
    st = np.minimum(np.sqrt(l2.clip(min=1e-12)) * SPREAD, MAX_SPAN * np.linalg.norm(mu, axis=1, keepdims=True))
    scale = np.concatenate([st, st.min(1, keepdims=True) * sl.FLAT], 1)
    quat = Rotation.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]
    f32 = (lambda a: np.ascontiguousarray(a, np.float32))
    return f32(mu), f32(scale), f32(quat), f32(M[:, 0:3].clip(0, 1))


def start(rgb, dist, rays, px, reach=10.0):
    """The splat before tuning (the renderer's dict) and how many splats are the tuned front (the rest is behind
    edges)."""
    xyz, scale, quat, col = surfels(rgb, dist, rays, px)
    g = sp.packed(xyz, scale, quat, OPACITY, col)
    r = int(round(math.radians(reach) / float(np.median(px))))
    if r > 0:
        cb, db, where = sl.behind(rgb, sl.snap_edges(dist), min(r, dist.shape[1] // 4))
        if where.any():
            bx, bs, bM, bc = sl.discs(rays, px, cb, db, where)
            gb = sp.packed(bx, bs, Rotation.from_matrix(bM).as_quat()[:, [3, 0, 1, 2]], sl.OPACITY, np.clip(bc, 0, 1))
            g = {k: torch.cat([g[k], gb[k]]) for k in g}
    return g, len(xyz)


# ------------------------------------------------------------------------------------------ the tuning


class _Splats:
    """The splats being tuned: the front is trained, the layer behind the edges stays."""

    def __init__(self, g, n, dev):
        self.n, self.dev = n, dev
        self.g0 = {k: v.to(dev).float().clone() for k, v in g.items()}          # out of ComfyUI's inference mode
        self.col0 = (self.g0["sh"][:, 0] * sp.C0 + 0.5).clamp(0, 1)
        self.ls0 = self.g0["scale"].clamp_min(1e-9).log()
        self.P = {"col": self.col0[:n].clone(), "op": torch.full((n,), math.log(OPACITY / (1 - OPACITY)), device=dev),
                  "ls": self.ls0[:n].clone(), "q": self.g0["rot"][:n].clone(), "d": torch.zeros(n, device=dev)}
        for v in self.P.values():
            v.requires_grad_()

    def now(self):
        """centres, log sigmas, quaternions, opacities, colours of all splats."""
        g0, n, P = self.g0, self.n, self.P
        ls = torch.minimum(torch.maximum(P["ls"], self.ls0[:n] - math.log(SHRINK)), self.ls0[:n] + math.log(GROW))
        return (torch.cat([g0["xyz"][:n] * P["d"].exp()[:, None], g0["xyz"][n:]]), torch.cat([ls, self.ls0[n:]]),
                torch.cat([P["q"], g0["rot"][n:]]), torch.cat([torch.sigmoid(P["op"]), g0["opacity"][n:]]),
                torch.cat([P["col"].clamp(0, 1), self.col0[n:]]))

    def result(self):
        with torch.no_grad():
            xyz, ls, q, op, col = self.now()
            alive = op > 0.02
            return {"xyz": xyz[alive].cpu(), "scale": ls.exp()[alive].cpu(),
                    "rot": torch.nn.functional.normalize(q[alive], dim=-1).cpu(), "opacity": op[alive].cpu(),
                    "sh": ((col[alive] - 0.5) / sp.C0)[:, None, :].cpu()}


def _project(splats, R, eye, fx, fy, cx, cy, grow=1.0, zmin=1e-6):
    """zmin: splats behind the camera or at it count as this far. Kept clear of 0: an infinite size there would make
    the training's gradients NaN (inf * 0) even for splats that are never drawn (a turned camera has such splats)."""
    xyz, ls, q, op, col = splats.now()
    c = (xyz - eye) @ R.T
    z = c[:, 2].clamp_min(zmin)
    M = R[None] @ sp.rotations(q) * (ls.exp() * grow)[:, None, :]
    S = M @ M.transpose(1, 2)
    J = torch.zeros((len(z), 2, 3), device=z.device)
    J[:, 0, 0], J[:, 1, 1] = fx / z, fy / z
    J[:, 0, 2], J[:, 1, 2] = -fx * c[:, 0] / z ** 2, -fy * c[:, 1] / z ** 2
    C = J @ S @ J.transpose(1, 2)
    a, b, d = C[:, 0, 0] + sp.LOWPASS, C[:, 0, 1], C[:, 1, 1] + sp.LOWPASS
    det = (a * d - b * b).clamp_min(1e-12)
    return c[:, 2], cx + fx * c[:, 0] / z, cy + fy * c[:, 1] / z, d / det, -b / det, a / det, a, d, op, col


class _View:
    """One camera and its (pixel, splat) pairs, by pixel and then by depth."""

    def __init__(self, splats, R, eye, w, h, fx, fy, cx, cy, near, build=True):
        self.s, self.R, self.eye, self.w, self.h, self.k, self.near = splats, R, eye, w, h, (fx, fy, cx, cy), near
        if build:
            self.build()

    def _boxes(self):
        """Every splat's projection and the box of pixels it may touch; ok = the splats in this view's list."""
        w, h = self.w, self.h
        z, px, py, ia, ib, id_, a, d, _, _ = _project(self.s, self.R, self.eye, *self.k, grow=GROW, zmin=0.1 * self.near)
        rx, ry = sp.CUT * a.sqrt(), sp.CUT * d.sqrt()
        x0, x1 = (px - rx).floor().clamp(0, w), (px + rx).ceil().clamp(0, w)
        y0, y1 = (py - ry).floor().clamp(0, h), (py + ry).ceil().clamp(0, h)
        # a splat the camera is almost inside covers the whole picture: left out of this view's list (the large
        # soft splats of a sky or a wall further away stay)
        close = (z < NEAR_BIG * self.near) & ((x1 - x0) * (y1 - y0) > MAX_BOX * w * h)
        ok = ((z > self.near) & (x1 > x0) & (y1 > y0) & ~close).nonzero().flatten()
        return z, px, py, ia, ib, id_, x0, x1, y0, y1, ok

    def pairs(self):
        """At most how many (pixel, splat) pairs build() makes (the boxes; the ellipses inside them are fewer)."""
        with torch.no_grad():
            *_, x0, x1, y0, y1, ok = self._boxes()
            return int(((x1 - x0)[ok] * (y1 - y0)[ok]).sum())

    def build(self):
        dev, w, h = self.s.dev, self.w, self.h
        with torch.no_grad():
            z, px, py, ia, ib, id_, x0, x1, y0, y1, ok = self._boxes()
            n = len(z)
            rank = torch.empty(n, dtype=torch.long, device=dev)
            rank[torch.argsort(z)] = torch.arange(n, device=dev)
            ww, hh = (x1 - x0)[ok].long(), (y1 - y0)[ok].long()
            cnt = ww * hh
            ends = cnt.cumsum(0)
            keys, lo, done = [], 0, 0
            while lo < len(ok):
                hi = max(lo + 1, int(torch.searchsorted(ends, done + 20_000_000, right=True)))
                k = torch.repeat_interleave(torch.arange(lo, hi, device=dev), cnt[lo:hi])
                off = torch.arange(len(k), device=dev) - (ends[k] - cnt[k] - done)
                g = ok[k]
                sx = x0[g].long() + off % ww[k]
                sy = y0[g].long() + torch.div(off, ww[k], rounding_mode="floor")
                dx, dy = sx + 0.5 - px[g], sy + 0.5 - py[g]
                inside = ia[g] * dx * dx + 2 * ib[g] * dx * dy + id_[g] * dy * dy < sp.CUT ** 2
                keys.append(((sy * w + sx) * n + rank[g])[inside])
                done, lo = int(ends[hi - 1]), hi
            key = torch.sort(torch.cat(keys)).values if keys else torch.zeros(0, dtype=torch.long, device=dev)
            del keys
            order = torch.empty(n, dtype=torch.long, device=dev)
            order[rank] = torch.arange(n, device=dev)
            self.pix = torch.div(key, n, rounding_mode="floor").int()          # int32: half the memory
            self.gid = order[key % n].int()
            del key
            new = torch.ones(len(self.pix), dtype=torch.bool, device=dev)
            new[1:] = self.pix[1:] != self.pix[:-1]
            self.start = torch.nonzero(new).flatten().int()[torch.cumsum(new, 0) - 1]  # the first pair of its pixel
            del new
            self.rows = torch.searchsorted(self.pix, torch.arange(h + 1, device=dev, dtype=torch.int32) * w)

    def draw(self, r0=0, r1=None, seen=None):
        """Rows r0..r1 -> colour (rows, w, 3), coverage, depth; differentiable. seen: adds the weight of every
        splat."""
        r1 = self.h if r1 is None else r1
        f0, f1 = int(self.rows[r0]), int(self.rows[r1])
        pix, gid, first = self.pix[f0:f1].long(), self.gid[f0:f1].long(), (self.start[f0:f1] - f0).long()
        z, px, py, ia, ib, id_, _, _, op, col = _project(self.s, self.R, self.eye, *self.k, zmin=0.1 * self.near)
        dx = (pix % self.w).float() + 0.5 - px[gid]
        dy = torch.div(pix, self.w, rounding_mode="floor").float() + 0.5 - py[gid]
        al = (op[gid] * torch.exp(-0.5 * (ia[gid] * dx * dx + 2 * ib[gid] * dx * dy + id_[gid] * dy * dy))).clamp(max=0.9999)
        lg = torch.log1p(-al).double()
        before = torch.cumsum(lg, 0) - lg
        wgt = al * torch.exp(before - before[first]).float()
        if seen is not None:
            seen.index_add_(0, gid, wgt.detach())
        n, loc = (r1 - r0) * self.w, pix - r0 * self.w
        img = torch.zeros((n, 3), device=wgt.device).index_add(0, loc, wgt[:, None] * col[gid])
        cov = torch.zeros(n, device=wgt.device).index_add(0, loc, wgt)
        dep = torch.zeros(n, device=wgt.device).index_add(0, loc, wgt * z[gid])
        return img.reshape(-1, self.w, 3), cov.reshape(-1, self.w), (dep / cov.clamp_min(1e-6)).reshape(-1, self.w)


def _window(dev):
    g = torch.exp(-((torch.arange(11, device=dev) - 5.0) ** 2) / (2 * 1.5 ** 2))
    g /= g.sum()
    return (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)


def _ssim(x, y, win):
    x, y = x.permute(2, 0, 1)[None], y.permute(2, 0, 1)[None]
    m = (lambda t: Fn.conv2d(t, win, padding=5, groups=3))
    mx, my = m(x), m(y)
    vx, vy, cxy = m(x * x) - mx * mx, m(y * y) - my * my, m(x * y) - mx * my
    return (((2 * mx * my + 1e-4) * (2 * cxy + 9e-4)) / ((mx * mx + my * my + 1e-4) * (vx + vy + 9e-4))).mean()


def _camera(cam, w, h, f, dev):
    pos, right, up, fwd = sp.pose(cam, (0.0, 0.0))
    R = torch.tensor(np.stack([sp.flip(right), sp.flip(-up), sp.flip(fwd)]), dtype=torch.float32, device=dev)
    return R, torch.tensor(sp.flip(pos), dtype=torch.float32, device=dev), w, h, f, f, w / 2, h / 2


def tune(g, n_front, rgb, depth, ok, K, middle, steps=STEPS, dev=None, stop=None, progress=None):
    """Trains the front of g (from start) against the photo rgb (h, w, 3; 0..1). depth: MoGe's depth along the view
    (h, w), ok: where it counts; K = fx, fy, cx, cy in pixels; middle: a typical distance of the place.
    stop() may raise to cancel, progress(done, total) is called every step. -> (the tuned dict on the CPU, notes).
    Works inside ComfyUI's inference mode too: it switches gradients on for itself."""
    with torch.inference_mode(False), torch.enable_grad():
        return _tune(g, n_front, rgb, depth, ok, K, middle, steps, dev, stop, progress)


def _tune(g, n_front, rgb, depth, ok, K, middle, steps, dev, stop, progress):
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h, w = depth.shape
    splats = _Splats(g, n_front, dev)
    photo = torch.from_numpy(np.ascontiguousarray(rgb, np.float32)).to(dev)
    eye = torch.zeros(3, device=dev)
    view = _View(splats, torch.eye(3, device=dev), eye, w, h, *K, 0.01 * middle)
    f = K[1] * GUARD_SIZE / h
    guards = []
    for deg in (-GUARD_TURN, GUARD_TURN):
        a = math.radians(deg)
        cam = {"p": [middle * math.sin(a), 0, middle - middle * math.cos(a)], "yaw": -deg, "pitch": 0}
        v = _View(splats, *_camera(cam, GUARD_SIZE, GUARD_SIZE, f, dev), 0.01 * middle)
        with torch.no_grad():
            _, v.cov0, v.dep0 = v.draw()
        guards.append(v)
    lz = torch.from_numpy(np.log(np.maximum(depth, 1e-9)).astype(np.float32)).to(dev)
    lz4 = lz[None, None]
    edge = (Fn.max_pool2d(lz4, 5, 1, 2) + Fn.max_pool2d(-lz4, 5, 1, 2))[0, 0] > 0.05
    use_depth = torch.from_numpy(np.asarray(ok, bool)).to(dev) & ~edge
    per_row = max(1.0, len(view.pix) / h)
    band = int(min(h, max(16, PAIRS_PER_STEP // per_row)))

    def picture_error():
        err, seen = 0.0, torch.zeros(len(splats.g0["xyz"]), device=dev)
        with torch.no_grad():
            for r0 in range(0, h, band):
                img, _, _ = view.draw(r0, min(h, r0 + band), seen)
                err += float(((img - photo[r0:r0 + len(img)]) ** 2).sum())
        return 10 * math.log10(1 / max(err / (h * w * 3), 1e-12)), seen

    before, seen = picture_error()
    tunable = seen[:n_front] > SEEN
    opt = torch.optim.Adam([{"params": [splats.P[k]], "lr": LR[k]} for k in splats.P], eps=1e-15)
    slower = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: DECAY ** (i / max(1, steps)))   # fast first, then calm
    win = _window(dev)
    P = splats.P
    for it in range(steps):
        if stop:
            stop()
        if it and it % REBUILD == 0:
            for v in [view] + guards:
                v.build()
        r0 = int(torch.randint(0, h - band + 1, (1,)))
        img, cov, dep = view.draw(r0, r0 + band)
        tgt = photo[r0:r0 + band]
        loss = 0.8 * (img - tgt).abs().mean() + 0.2 * (1 - _ssim(img, tgt, win))
        m = use_depth[r0:r0 + band] & (cov > 0.5)
        if m.any():
            loss = loss + 0.5 * (dep[m].clamp_min(1e-9).log() - lz[r0:r0 + band][m]).abs().mean()
        loss = loss + 0.1 * (1 - cov).clamp_min(0).mean()
        if it % 4 == 0:
            v = guards[(it // 4) % 2]
            _, gc, gd = v.draw()
            both = (v.cov0 > 0.5) & (gc > 0.5)
            loss = loss + 0.5 * (v.cov0 - gc).clamp_min(0).mean()
            if both.any():
                loss = loss + 0.5 * (gd[both].log() - v.dep0[both].log()).abs().mean()
        s = P["ls"].exp()
        loss = loss + 0.01 * (s.max(1).values / s[:, :2].min(1).values.clamp_min(1e-12) - 10).clamp_min(0).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        hit = tunable & ((P["col"].grad.abs().sum(1) > 0) | (P["op"].grad != 0))   # only what this step saw
        old = {k: v.detach().clone() for k, v in P.items()}
        opt.step()
        with torch.no_grad():
            for k, v in P.items():
                v[~hit] = old[k][~hit]
        slower.step()
        if progress:
            progress(it + 1, steps)
    view.build()
    after, _ = picture_error()
    out = splats.result()
    notes = [f"tuned in {steps} steps: the photo's own view {before:.1f} -> {after:.1f} dB"]
    del splats, view, guards, opt
    return out, notes
