"""A picture and its distances -> gaussian splats: the lifting of kubakub image to splat.

Every pixel becomes a flat disc that lies on its surface. A second layer goes on behind the edges of near things, so a
small move of the camera does not open black gaps. Everything is in the splats' own frame (x right, y down, z ahead);
the picture was taken at (0, 0, 0), looking along z.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage

from .splat import packed

JUMP = 1.12                                         # a neighbour this much further away is another surface
FLAT = 0.1                                          # a disc's thickness, as a part of its width
SIZE = 0.6                                          # a disc's sigma, in pixels
SLANT = 0.2                                         # a disc is stretched at most 1 / SLANT times
SKY = 5.0                                           # where there is no distance: this many times the far distance
OPACITY = 0.98


# ------------------------------------------------------------------------------------------ the rays

def pano_rays(w, h):
    """A 360 panorama: unit directions (h, w, 3) and the size of a pixel at distance 1 (h, w)."""
    lon = ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi
    lat = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    lon, lat = np.meshgrid(lon, lat)
    d = np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    return d, np.full((h, w), np.pi / h)


def photo_rays(w, h, fx, fy, cx=0.5, cy=0.5):
    """A photo; fx, fy, cx, cy as parts of the picture's width and height (as MoGe gives them). Returns as pano_rays,
    and the length of the rays with z = 1 (depth along the view -> distance)."""
    x, y = np.meshgrid(((np.arange(w) + 0.5) / w - cx) / fx, ((np.arange(h) + 0.5) / h - cy) / fy)
    d = np.stack([x, y, np.ones_like(x)], -1)
    n = np.linalg.norm(d, axis=-1)
    return d / n[..., None], 1 / (fx * w * n), n


# ------------------------------------------------------------------------------------------ the distances

def clean(dist, ok):
    """Distances without holes: where there is none (sky, windows) the picture is put far behind everything.
    -> (distances, the share that had none, the distance given to those)."""
    ok = ok & np.isfinite(dist) & (dist > 0)
    if not ok.any():
        raise ValueError("image to splat: the depth has no usable values (all empty or 'not a number'). MoGe in half "
                         "precision on the processor does this: use the graphics card, or start ComfyUI with "
                         "--fp32-text-enc.")
    far = SKY * float(np.quantile(dist[ok], 0.95))
    return np.where(ok, dist, far).astype(np.float64), float(1 - ok.mean()), far


def _pad(a, n, wrap):
    """n columns more on both sides: the other side of a panorama, or the edge of a photo again."""
    return np.pad(a, ((0, 0), (n, n)) + ((0, 0),) * (a.ndim - 2), "wrap" if wrap else "edge") if n else a


def snap_edges(dist, wrap=False, r=2):
    """Depth models blur the outline of things: those pixels would hang in the air between the two surfaces. Each one
    goes to the nearer of the two."""
    d = _pad(dist, r, wrap)
    lo, hi = ndimage.minimum_filter(d, 2 * r + 1), ndimage.maximum_filter(d, 2 * r + 1)
    between = (hi > lo * JUMP) & (d > lo * 1.02) & (d < hi / 1.02)
    d = np.where(between, np.where(d * d < lo * hi, lo, hi), d)
    return d[:, r:-r]


# ------------------------------------------------------------------------------------------ the splats

def discs(rays, px, rgb, dist, keep, wrap=False):
    """One flat disc per pixel where keep is set: centres, sigmas, axes as matrices, colours."""
    P = rays * dist[..., None]

    def step(axis):
        ahead, back = np.roll(P, -1, axis) - P, P - np.roll(P, 1, axis)
        if not (wrap and axis == 1):
            last, first = [slice(None)] * 3, [slice(None)] * 3
            last[axis], first[axis] = -1, 0
            ahead[tuple(last)], back[tuple(first)] = back[tuple(last)], ahead[tuple(first)]
        ahead, back = ahead[keep], back[keep]
        same = np.linalg.norm(ahead, axis=-1) < np.linalg.norm(back, axis=-1)       # the side on the same surface
        return np.where(same[..., None], ahead, back)

    n = np.cross(step(1), step(0))                                                  # only this needs the neighbours
    rays, px, dist, P, rgb = (a[keep] for a in (rays, px, dist, P, rgb))
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), -rays)
    cos = (n * rays).sum(-1, keepdims=True)
    n, cos = np.where(cos > 0, -n, n), np.clip(np.abs(cos), SLANT, 1)
    t = rays - (rays * n).sum(-1, keepdims=True) * n                                # along the slant
    lt = np.linalg.norm(t, axis=-1, keepdims=True)
    other = np.cross(n, np.where(np.abs(n[..., :1]) < 0.9, [1.0, 0, 0], [0, 1.0, 0]))
    other /= np.linalg.norm(other, axis=-1, keepdims=True)
    t = np.where(lt > 1e-3, t / np.maximum(lt, 1e-12), other)
    M = np.stack([t, np.cross(n, t), n], -1)
    s = (dist * px * SIZE)[..., None]
    scale = np.concatenate([s / cos, s, s * FLAT], -1)
    return P, scale, M, rgb


def behind(rgb, dist, reach, wrap=False):
    """What may be behind the edges: beside a jump the far surface goes on under the near one, `reach` pixels far.
    -> (colours, distances, where)"""
    pad = reach + 8 if wrap else 0
    c, d = _pad(rgb, pad, wrap).astype(np.float32), _pad(dist, pad, wrap)
    edge = d > ndimage.minimum_filter(d, 3) * JUMP                                  # the far side of a jump
    if not edge.any():
        return rgb, dist, np.zeros(dist.shape, bool)
    gap, (iy, ix) = ndimage.distance_transform_edt(~edge, return_indices=True)
    fd = d[iy, ix]
    where = (gap <= reach) & (gap > 0) & (fd > d * JUMP)
    colour = cv2.GaussianBlur(c[iy, ix], (0, 0), 1.5)
    out = (colour, 1 / cv2.GaussianBlur((1 / fd).astype(np.float32), (0, 0), 1.5).astype(np.float64), where)
    return tuple(a[:, pad:-pad] for a in out) if pad else out


def thin(w, h):
    """Which pixels of a panorama are needed: towards the poles its pixels lie closer and closer together."""
    lat = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    every = np.maximum(1, np.floor(1 / np.maximum(np.cos(lat), 1e-6)).clip(max=max(1, w // 8))).astype(int)
    return np.arange(w)[None, :] % every[:, None] == 0


def lift(rgb, dist, rays, px, wrap=False, reach=0.0):
    """A picture (h, w, 3; 0..1), its distances, rays and pixel sizes -> (the renderer's dict, splats in the first
    layer). wrap = a 360 panorama; reach = how far the second layer goes behind the edges, in degrees (0 = off)."""
    from scipy.spatial.transform import Rotation
    h, w = dist.shape
    dist = snap_edges(dist, wrap)
    keep = thin(w, h) if wrap else np.ones((h, w), bool)
    parts = [discs(rays, px, rgb, dist, keep, wrap)]
    r = int(round(math.radians(reach) / float(np.median(px))))
    if r > 0:
        c, d, where = behind(rgb, dist, min(r, w // 4), wrap)
        if (where & keep).any():
            parts.append(discs(rays, px, c, d, where & keep, wrap))
    xyz, scale, M, col = (np.concatenate(a) for a in zip(*parts))
    quat = Rotation.from_matrix(M).as_quat()[:, [3, 0, 1, 2]]
    return packed(xyz, scale, quat, OPACITY, np.clip(col, 0, 1)), len(parts[0][0])


# ------------------------------------------------------------------------------------------ the sample

ROOM = np.array([-3.0, -1.5, -2.5]), np.array([3.0, 1.5, 9.0])          # two rooms, x right, y down, z ahead
BOXES = (((-3, -1.5, 3), (-0.8, 1.5, 3.3), (0.95, 0.54, 0.35)), ((0.8, -1.5, 3), (3, 1.5, 3.3), (0.95, 0.54, 0.35)),
         ((-0.8, -1.5, 3), (0.8, -0.8, 3.3), (0.95, 0.54, 0.35)), ((-1.7, -1.5, 1.5), (-1.3, 1.5, 1.9), (0.95, 0.85, 0.4)),
         ((1.2, 0.7, 0.9), (2.0, 1.5, 1.6), (0.45, 0.3, 0.6)), ((1.3, -0.7, 5.9), (1.8, 1.5, 6.4), (0.3, 0.85, 0.8)))
WALLS = np.array([[0.62, 0.53, 0.72], [0.45, 0.78, 0.52], [0.86, 0.86, 0.82], [0.5, 0.45, 0.4], [0.9, 0.7, 0.6],
                  [0.35, 0.55, 0.95]])


def trace(origin, rays):
    """The sample scene seen from a place along unit rays (..., 3): (colours, exact distances)."""
    o, d = np.asarray(origin, float), np.where(np.abs(rays) < 1e-9, 1e-9, rays)
    far = np.maximum((ROOM[0] - o) / d, (ROOM[1] - o) / d)
    axis, dist = far.argmin(-1), far.min(-1)
    base = WALLS[axis * 2 + (np.take_along_axis(d, axis[..., None], -1)[..., 0] > 0)]
    for lo, hi, colour in BOXES:
        a, b = (np.array(lo) - o) / d, (np.array(hi) - o) / d
        near, end = np.minimum(a, b), np.maximum(a, b)
        t = near.max(-1)
        hit = (t < end.min(-1)) & (t > 1e-4) & (t < dist)
        dist, axis = np.where(hit, t, dist), np.where(hit, near.argmax(-1), axis)
        base = np.where(hit[..., None], np.array(colour), base)
    p = o + d * dist[..., None]
    u, v = np.where(axis == 0, p[..., 1], p[..., 0]), np.where(axis == 2, p[..., 1], p[..., 2])
    tile = (np.floor(u / 0.5) + np.floor(v / 0.5)) % 2
    return np.clip(base * (0.72 + 0.25 * tile)[..., None], 0, 1), dist


def sample(w=1024):
    """A panorama of two rooms with exact distances: (picture, distances)."""
    return trace((0, 0, 0), pano_rays(w, w // 2)[0])
