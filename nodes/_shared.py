"""Helpers that several node files use: size and RAM checks, previews, the files the web views read. No node class here,
so a node file that ComfyUI cannot load takes only itself along."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

import folder_paths

from ..kubakub import imio
from ..kubakub import maskfields as mf
from ..kubakub import materials as ma
from ..kubakub import shadertoy as st
from ..kubakub import sound as so

log = logging.getLogger("KUBA.regions")

PREVIEW_PX, PREVIEW_FRAMES = 384, 36               # the animated preview of a clip on its node
MAX_FRAMES = 3000                                  # of a clip written for a web view

_decoded = weakref.WeakKeyDictionary()            # VIDEO -> (frames, fps): the last one decoded, gone with its VIDEO
KEEP_DECODED_GB = 4.0                             # a bigger clip is decoded again rather than kept in RAM


def ram_check(name, frames, w, h, per_pixel):
    """Says so before a clip that does not fit into the free RAM is started (per_pixel = bytes it needs per pixel)."""
    need = frames * w * h * per_pixel
    try:
        import psutil
        free = int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        return
    if need > 0.7 * free:
        raise ValueError(f"{name}: {frames} frames at {w}x{h} need about {need / 2 ** 30:.0f} GB of RAM, "
                         f"{free / 2 ** 30:.0f} GB are free. Lower 'seconds' or the size.")


def fit(a, w, h):
    """[h0, w0] or [h0, w0, c] float32 at w x h."""
    if a.shape[1] == w and a.shape[0] == h:
        return a
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)


def built_in_beat(secs, hz=44100):
    """The beat a shader hears when it listens and no sound is connected: (waveform, sample rate, mono)."""
    wave = torch.from_numpy(so.sample_sound(secs, mf.SAMPLE_BPM, hz))[None, None]
    return wave, hz, so.to_mono(wave)


def luma_masks(images):
    """How bright each frame is, as masks [frames, h, w]; in blocks, so there is no second copy of the whole clip."""
    masks = torch.empty(images.shape[:3], dtype=torch.float32)
    lum = torch.tensor(ma.LUMA)
    for a in range(0, len(images), 16):
        masks[a:a + 16] = (images[a:a + 16] * lum).sum(-1).clamp_(0.0, 1.0)
    return masks


def controls_text(t, values):
    return ", ".join(f"{c.colour} = {st.colour_hex(values, c.colour)}" if c.colour else f"{c.name.rstrip('_')} = {values[c.name]:g} ({c.lo:g} to {c.hi:g})"
                     for c in t.controls if not c.colour or c.name.endswith("_r"))


def preview(out, fps):
    """The frames as a small animated WebP in ComfyUI's temp folder, shown on the node."""
    try:
        from PIL import Image
        step = max(1, int(np.ceil(len(out) / PREVIEW_FRAMES)))
        k = min(1.0, PREVIEW_PX / float(out.shape[2]))
        size = (max(8, int(out.shape[2] * k)), max(8, int(out.shape[1] * k)))
        imgs = [Image.fromarray((np.clip(cv2.resize(m, size, interpolation=cv2.INTER_AREA), 0, 1) * 255).astype(np.uint8))
                for m in out[::step]]
        fn = "kubakub_shader_" + "".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6)) + ".webp"
        folder = folder_paths.get_temp_directory()
        os.makedirs(folder, exist_ok=True)
        imgs[0].save(os.path.join(folder, fn), save_all=True, append_images=imgs[1:], duration=int(round(1000.0 * step / fps)),
                     loop=0, quality=80, method=2)
        return {"images": [{"filename": fn, "subfolder": "", "type": "temp"}], "animated": (True,)}
    except Exception as e:  # noqa: BLE001      the preview must never cost the frames
        log.warning("[KUBA] no preview: %s", e)
        return None


def frames_of(x):
    """IMAGE (n, h, w, c) or a VIDEO -> (frames tensor, fps or None, 'image' | 'video'). A VIDEO is decoded once:
    Load Video hands every node after it (and every run while it is cached) the same object, so the tracker, the
    pointclouder and a re-run read the frames decoded the first time. The frames are read only, never changed."""
    if x is None:
        return None, None, None
    if hasattr(x, "get_components"):
        try:
            return (*_decoded[x], "video")
        except (KeyError, TypeError):
            pass
        c = x.get_components()
        fps = float(c.frame_rate) if getattr(c, "frame_rate", None) else None
        _decoded.clear()
        if c.images.numel() * c.images.element_size() <= KEEP_DECODED_GB * 2 ** 30:
            try:
                _decoded[x] = (c.images, fps)
            except TypeError:                       # not weak-referenceable: no cache
                pass
        return c.images, fps, "video"
    if hasattr(x, "shape") and len(x.shape) == 4:
        return x, None, "image"
    raise ValueError("connect a picture (IMAGE) or a video (VIDEO).")


def write_side(frames, tag: str, side: int | None) -> dict:
    """The frames as JPEGs in temp/kubakub_compare/<key>/ -> what the web file reads."""
    n = min(int(frames.shape[0]), MAX_FRAMES)
    h, w = int(frames.shape[1]), int(frames.shape[2])
    k = 1.0 if not side else min(1.0, side / max(h, w))
    pw, ph = max(1, round(w * k)), max(1, round(h * k))
    digest = hashlib.sha1(f"{n}|{w}|{h}|{pw}".encode())
    workers = max(1, min(8, (os.cpu_count() or 4) - 2))

    def seen(i):                                    # every pixel: two clips that differ anywhere never share a folder
        return hashlib.sha1(np.ascontiguousarray(frames[i].cpu().numpy())).digest()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for d in pool.map(seen, range(n)):
            digest.update(d)
    key = digest.hexdigest()[:16]
    sub = f"kubakub_compare/{key}"
    out = os.path.join(folder_paths.get_temp_directory(), "kubakub_compare", key)
    os.makedirs(out, exist_ok=True)

    def one(i):
        path = os.path.join(out, f"{i:05d}.jpg")
        if os.path.isfile(path):
            return
        f = frames[i].cpu().float().numpy()[..., :3]
        if k < 1:
            f = cv2.resize(f, (pw, ph), interpolation=cv2.INTER_AREA)
        u8 = (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)
        if u8.shape[-1] == 1:
            u8 = np.repeat(u8, 3, -1)
        imio.imwrite(path, cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, range(n)))
    return {"subfolder": sub, "type": "temp", "n": n, "w": w, "h": h, "cut": int(frames.shape[0]) > n, "tag": tag}


def temp_file(folder, name, write) -> dict:
    """temp/<folder>/<name>, written by write(path) unless it is there -> the reference the web files /view."""
    out = os.path.join(folder_paths.get_temp_directory(), folder)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name)
    if not os.path.isfile(path):                        # written under another name first: never half a file
        part = os.path.join(out, f"part{os.getpid()}_{threading.get_ident()}_{name}")
        try:
            write(part)
            os.replace(part, path)
        finally:
            if os.path.exists(part):
                os.remove(part)
    return {"filename": name, "subfolder": folder, "type": "temp"}


def save_json(data, folder) -> dict:
    """data as compact JSON in temp, named by its content."""
    text = json.dumps(data, separators=(",", ":"))

    def write(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    return temp_file(folder, hashlib.sha1(text.encode()).hexdigest()[:20] + ".json", write)


def save_wav(audio, folder) -> dict:
    """A core AUDIO as a WAV in temp (for a node to play along), named by its content."""
    from ..kubakub.director.export import write_wav
    w = audio["waveform"][0].float().cpu().numpy()
    name = hashlib.sha1(w[:, ::97].tobytes() + f"{w.shape}|{int(audio['sample_rate'])}".encode()).hexdigest()[:20] + ".wav"
    return temp_file(folder, name, lambda path: write_wav(path, w[:2], int(audio["sample_rate"])))


REGION_MASKS_GB = 4.0                              # one mask per region is always made up to this size


def region_masks(regions, wanted=True):
    """The 'one mask per region' output of a regions node -> (masks, a report line or ""). A full-size mask per region
    is made whether or not something reads it: above 4 GB and a quarter of the free RAM it is not, and a node
    connected to it stops with the reason instead of working on something else."""
    n, (w, h) = len(regions.table.get("regions", [])), regions.size
    if not wanted:
        return torch.zeros((1, h, w), dtype=torch.float32), "output_masks is off: the masks output is one empty mask"
    gb, most = n * w * h * 4 / 2 ** 30, REGION_MASKS_GB
    try:
        import psutil
        most = max(most, psutil.virtual_memory().available / 4 / 2 ** 30)
    except Exception:  # noqa: BLE001
        pass
    if gb <= most:
        return regions.masks(), ""
    from comfy_execution.graph_utils import ExecutionBlocker
    note = (f"one mask per region is not made: {n} regions at {w}x{h} would take {gb:.1f} GB of RAM (at most {most:.1f} GB "
            "here). The 'regions' output has them all; kubakub regions to mask makes masks of the regions you pick.")
    return ExecutionBlocker(note), note


def free_vram():
    """Let ComfyUI hand back the graphics card memory a node used."""
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception:  # noqa: BLE001
        pass
