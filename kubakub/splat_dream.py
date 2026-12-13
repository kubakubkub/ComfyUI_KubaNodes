"""The splat dreams (kubakub splat flight, 'dream'): flocks of splats come loose, drift on slow swirls and settle again.

The swirls are a sum of waves, each pushing across its own direction: such a field has no sources and no sinks, so the
splats stream past each other like smoke and do not bunch up or thin out. Which splats are loose is a second, slower
sum of waves over the place: whole flocks come and go, the rest stays. All of it follows from a splat's place and the
time alone, so every frame can be drawn on its own, and the live view (web/kubakub_splat.js) draws the same from the
same table.
"""

from __future__ import annotations

import math

import numpy as np
import torch

FLOW, FLOCK = 8, 4                                # waves of the swirls / of what is loose
STEPS = 5                                         # a splat follows the swirl in this many steps: it curls
SWIRL = 0.22                                      # a swirl's size, in distances to the place (reach)
FAR = 0.18                                        # how far a loose splat drifts at dream 1, in swirls
STRAY = 7.5                                       # the strays, small flocks in between, drift this many times further
SETTLE = 1.5                                      # seconds to come loose after (settle before) a landing


def _table():
    r = np.random.default_rng(11)
    out = []
    for j in range(FLOW + FLOCK):
        k = r.normal(size=3)
        k /= np.linalg.norm(k)
        c = np.cross(k, r.normal(size=3))
        c /= np.linalg.norm(c)
        if j < FLOW:
            octave = 1.0 if j < 5 else 2.3         # large swirls and a few small ones on them
            k, c, w = k * octave * r.uniform(0.8, 1.2), c / octave, r.uniform(0.35, 0.8) * octave ** 0.5
        else:
            k, c, w = k * r.uniform(0.45, 0.9), c * 0, r.uniform(0.15, 0.35)
        out.append([*k, w * (1 if r.random() < 0.5 else -1), *c, r.uniform(0, 2 * math.pi)])
    return [[round(float(v), 4) for v in row] for row in out]


WAVES = _table()                                  # per wave: direction x number (3), speed, push (3), phase


def envelope(t, seconds, land="off"):
    """How much of the dream there is at t seconds: all of it, but none while the film lands on the photo."""
    ramp = min(SETTLE, 0.35 * seconds)
    out = 1.0
    for on, d in ((land in ("start", "start and end"), t), (land in ("end", "start and end"), seconds - t)):
        if on:
            u = min(1.0, max(0.0, (d - 0.2 * ramp) / max(1e-6, ramp)))
            out *= u * u * (3 - 2 * u)
    return out


def loose(x, t, amount):
    """0 (stays) .. 1 (drifts) for places x (in swirls): more and larger flocks with a larger amount."""
    s = torch.zeros(len(x), dtype=x.dtype, device=x.device)
    for kx, ky, kz, w, _a, _b, _c, ph in WAVES[FLOW:]:
        s = s + torch.sin(x[:, 0] * kx + x[:, 1] * ky + x[:, 2] * kz + w * t + ph)
    u = ((s / FLOCK * 0.9 + 1.5 * amount - 0.55) / 0.6).clamp(0, 1)
    return u * u * (3 - 2 * u)


def strays(x):
    """0 .. 1: the few splats whose copies leave the surface and fly (the same ones all the time, all over it)."""
    a, b, c = x[:, 0], x[:, 1], x[:, 2]
    s = (torch.sin(91 * a + 37 * b - 53 * c + 3 * torch.sin(17 * b + 11 * c)) + torch.sin(-43 * a + 79 * b + 61 * c + 3 * torch.sin(13 * a - 19 * c))
         + torch.sin(67 * a - 59 * b + 31 * c + 3 * torch.sin(23 * a + 7 * b)))
    return ((s - 1.2) / 0.5).clamp(0, 1)


def swirl(x, t):
    """The push of the swirls at places x (in swirls)."""
    v = torch.zeros_like(x)
    for kx, ky, kz, w, a, b, c, ph in WAVES[:FLOW]:
        s = torch.cos(x[:, 0] * kx + x[:, 1] * ky + x[:, 2] * kz + w * t + ph)
        v[:, 0] += a * s
        v[:, 1] += b * s
        v[:, 2] += c * s
    return v


def follow(x, far, t):
    """Places x after drifting `far` (in swirls, per splat) along the swirls."""
    y = x
    for _ in range(STEPS):
        y = y + swirl(y, t) * (far / STEPS)[:, None]
    return y


def apply(g, t, amount, reach, rest=None):
    """The splat at t seconds. g: the renderer's dict; amount 0..1; reach = how far the place is from the camera; rest =
    the places the swirls are read at (a splat that also hears a song: where it was before that). The surface drifts as
    a whole; the strays are extra copies that fly further, so they leave no holes in it."""
    if amount <= 0:
        return g
    size = SWIRL * float(reach)
    x = (g["xyz"] if rest is None else rest) / size
    far = FAR * amount * loose(x, t, amount)
    out = strays(x) * (far > 0)
    ids = out.nonzero().flatten()
    surface = g["xyz"] + (follow(x, far, t) - x) * size
    if not len(ids):
        return {**g, "xyz": surface}
    fly = far[ids] * STRAY
    copies = {k: v[ids] for k, v in g.items()}
    copies["xyz"] = copies["xyz"] + (follow(x[ids], fly, t) - x[ids]) * size
    copies["scale"] = copies["scale"] * (1 - 0.45 * fly / (fly + 0.2))[:, None]      # a stray is a speck of dust, not a patch
    if "opacity" in g:
        copies["opacity"] = copies["opacity"] * out[ids] * (fly / 0.15).clamp(max=1)  # it appears as it leaves
    moved = {**g, "xyz": surface}
    return {k: torch.cat([moved[k], copies[k]]) for k in g}
