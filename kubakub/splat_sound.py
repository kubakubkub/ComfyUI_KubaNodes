"""The splat hears the song (kubakub splat flight): every splat listens to one voice of it and pops out towards the
viewer, grows and lights up with it.

Without regions the depth hears the song, as in the pointclouder: far = the bass ... near = the highs. With regions
(kubakub regions, or masks) each group of regions has its own voice: by default the group with the most regions (the
windows) takes the beat, the next ones the highs, the mids and the bass; splats outside every region stay calm. The
regions lie on the photo the splat was made from (kubakub splatter): a splat belongs to the region its centre is seen
in from the photo's camera.
"""

from __future__ import annotations

import numpy as np
import torch

VOICES = ("off", "beat", "high", "mid", "bass", "level")
AUTO = ("beat", "high", "mid", "bass")           # the groups' voices, the group with the most regions first
AMOUNTS = {"burst": 0.6, "size": 0.4, "glow": 0.5, "sparkle": 0.3}
RANGES = {"burst": (0.0, 2.0), "size": (0.0, 2.0), "glow": (0.0, 1.0), "sparkle": (0.0, 1.0)}
C0 = 0.28209479177387814                          # the colour term of a splat's spherical harmonics


def amounts_of(raw):
    """The plan's 'sound' block -> how strong each effect is (missing or broken = the default)."""
    out = dict(AMOUNTS)
    for k, (lo, hi) in RANGES.items():
        try:
            out[k] = min(hi, max(lo, float((raw or {}).get(k, out[k]))))
        except (TypeError, ValueError, AttributeError):
            pass
    return out


def voices_of(groups, chosen=None):
    """{group: [region ids]} -> {group: voice}: the plan's choice where it is a voice, else AUTO by the number of
    regions (most first), the rest 'off'."""
    chosen = chosen if isinstance(chosen, dict) else {}
    order = sorted(groups, key=lambda g: (-len(groups[g]), str(g)))
    auto = {g: (AUTO[i] if i < len(AUTO) else "off") for i, g in enumerate(order)}
    return {g: chosen[g] if chosen.get(g) in VOICES else auto[g] for g in order}


def region_of_splats(xyz, K, labels):
    """The region id of every splat: where its centre is seen from the photo's camera (the splat's frame: x right,
    y down, z ahead; K = fx/w, fy/h, cx/w, cy/h), on the labels map (any size, 0 = none). -1 outside the photo."""
    x = np.asarray(xyz, np.float64)
    z = x[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0] * x[:, 0] / z + K[2]
        v = K[1] * x[:, 1] / z + K[3]
    h, w = labels.shape
    inside = (z > 0) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    out = np.full(len(x), -1, np.int64)
    out[inside] = labels[(v[inside] * h).astype(int).clip(0, h - 1), (u[inside] * w).astype(int).clip(0, w - 1)]
    return out


def voice_of_splats(region, groups, voices):
    """Every splat's voice (an index into VOICES; 0 = off) from its region id."""
    table = np.zeros(int(max([0, *[int(i) for ids in groups.values() for i in ids], int(region.max(initial=0))])) + 2, np.int64)
    for g, ids in groups.items():
        for i in ids:
            if int(i) >= 0:
                table[int(i)] = VOICES.index(voices.get(g, "off"))
    out = np.zeros(len(region), np.int64)
    ok = region >= 0
    out[ok] = table[region[ok]]
    return out


def depth_share(xyz):
    """0 = near ... 1 = far for every splat, by its distance from where the flight started (2nd..98th percentile)."""
    d = torch.linalg.vector_norm(xyz, dim=-1)
    q = torch.quantile(d[torch.randperm(len(d), device=d.device)[:200_000]] if len(d) > 200_000 else d,
                       torch.tensor([0.02, 0.98], device=d.device, dtype=d.dtype))
    return ((d - q[0]) / (q[1] - q[0]).clamp_min(1e-9)).clamp(0, 1)


def energy(sn, voice=None, depth=None):
    """How loud each splat's voice is in this frame (0..1). sn: {level, low, mid, high, beat, bands}; voice: per splat
    index into VOICES (with regions), or depth: per splat 0..1 (without: far = the bass ... near = the highs)."""
    if voice is not None:
        dev = voice.device
        sig = torch.tensor([0.0, float(sn["beat"]) ** 2, float(sn["high"]), float(sn["mid"]), float(sn["low"]),
                            float(sn["level"])], device=dev)
        return sig[voice]
    bands = torch.tensor(sn["bands"], dtype=depth.dtype, device=depth.device)
    x = (1 - depth) * (len(bands) - 1)                # near = the last (highest) band
    b0 = torch.floor(x).long().clamp(0, len(bands) - 2)
    return bands[b0] + (bands[b0 + 1] - bands[b0]) * (x - b0.to(x.dtype))


def apply(g, e, amounts, high, seed, on=None):
    """The splat of one frame: each splat pops out towards where the flight started (burst), grows (size) and lights
    up (glow) with its energy e; the highs make a few splats sparkle (only those that listen: on, None = all).
    g: the renderer's dict (on the card)."""
    out = dict(g)
    a = amounts
    if a["burst"] > 0:
        out["xyz"] = g["xyz"] * (1 - a["burst"] * 0.04 * e)[:, None]
    if a["size"] > 0:
        out["scale"] = g["scale"] * (1 + a["size"] * 0.6 * e)[:, None]
    lift = a["glow"] * e
    if a["sparkle"] > 0 and high > 0:
        r = torch.frac(torch.sin(seed + torch.arange(len(e), device=e.device, dtype=e.dtype) * 12.9898) * 43758.5453)
        spark = ((r - (1 - a["sparkle"] * high * 0.3)) / 0.02).clamp(0, 1)
        lift = lift + (spark if on is None else spark * on)
    if bool((lift > 0).any()):
        col = g["sh"][:, 0] * C0 + 0.5
        col = col + (1 - col.clamp(0, 1)) * lift.clamp(0, 1)[:, None]
        sh = g["sh"].clone()
        sh[:, 0] = (col - 0.5) / C0
        out["sh"] = sh
    return out
