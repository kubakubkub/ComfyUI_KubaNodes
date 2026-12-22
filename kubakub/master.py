"""
master.py

The master timeline (web/kubakub_master.js): the bottom panel above the directors, where directors and rendered clips
are put one after another. Pure logic for its routes (nodes/master/nodes_master.py); no ComfyUI imports, so the tests
run without a server.

The timeline document lives in the workflow (workflow.extra.kubakub_master). A clip on it is one segment of the
director's video model (kubakub/director/media.py: start / in / out / speed / length / fill / reverse, in seconds), so
a clip behaves on the master timeline exactly as a video layer does in the director.
"""

from __future__ import annotations

import os
import re
import shutil

VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".gif"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO_EXT = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".opus"}
WAVE_RATE = 50                     # waveform peaks per second
LIST_LIMIT = 400
SEQUENCE_MIN = 24                  # numbered pictures in a row that count as one sequence (a second of film)


def kind_of(name: str) -> str | None:
    """'video', 'image', 'audio' or None (not something the timeline takes)."""
    ext = os.path.splitext(str(name))[1].lower()
    return "video" if ext in VIDEO_EXT else "image" if ext in IMAGE_EXT else "audio" if ext in AUDIO_EXT else None


def sequences(names) -> dict[str, list[str]]:
    """The numbered sequences among the file names of one folder: {first frame: [every frame in order]}. Numbered =
    digits right before the extension (name_000123.png), SEQUENCE_MIN or more without a gap. ComfyUI's own saves
    (name_00001_.png) are single pictures and stay so."""
    groups = {}
    for f in names:
        m = re.fullmatch(r"(.*?)(\d+)(\.\w+)", f)
        if m and len(m[2]) < 19:
            groups.setdefault((m[1], len(m[2]), m[3].lower()), []).append((int(m[2]), f))
    # unpadded numbers change their width (9, 10, ... 100): the same sequence
    merged = {}
    for (stem, width, ext), fs in groups.items():
        loose = all(len(str(n)) == width for n, _ in fs)
        merged.setdefault((stem, 0 if loose else width, ext), []).extend(fs)
    out = {}
    for fs in merged.values():
        fs.sort()
        run = [fs[0]]
        for cur in fs[1:] + [None]:
            if cur is not None and cur[0] == run[-1][0] + 1:
                run.append(cur)
                continue
            if len(run) >= SEQUENCE_MIN:
                out[run[0][1]] = [f for _, f in run]
            run = [cur]
    return out


def list_media(base: str, limit: int = LIST_LIMIT) -> list[dict]:
    """Videos, pictures and sounds under `base`, newest first: {name (relative, '/'), kind, mtime, size}. A numbered
    picture sequence is one entry, its first frame, with "frames" and the newest frame's time. Folders starting with
    '.' are skipped (proxies, partial uploads). See media_list for how many there are in all."""
    return media_list(base, limit)["files"]


def media_list(base: str, limit: int = LIST_LIMIT) -> dict:
    """{files: list_media(), total: how many there are before the list is cut}."""
    out = []
    if not base or not os.path.isdir(base):
        return {"files": out, "total": 0}
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        files = [f for f in files if kind_of(f) and not f.startswith(".")]
        seq = sequences(f for f in files if kind_of(f) == "image")
        rest = {f for run in seq.values() for f in run[1:]}
        for f in files:
            if f in rest:
                continue
            p = os.path.join(root, f)
            try:
                st = os.stat(p)
                mtime = os.stat(os.path.join(root, seq[f][-1])).st_mtime if f in seq else st.st_mtime
            except OSError:
                continue
            e = {"name": os.path.relpath(p, base).replace(os.sep, "/"), "kind": kind_of(f), "mtime": mtime, "size": st.st_size}
            if f in seq:
                e["frames"] = len(seq[f])
            out.append(e)
    out.sort(key=lambda e: e["mtime"], reverse=True)
    return {"files": out[:limit], "total": len(out)}


def safe_name(name: str) -> str | None:
    """The file name of an upload as it may be saved ('' or a type the timeline cannot use -> None)."""
    n = os.path.basename(str(name or "").replace("\\", "/"))
    n = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", n).strip(" .")
    return n if n and kind_of(n) else None


def safe_folder(name: str) -> str:
    """One folder name for an upload ('' when nothing usable is left): no paths, no dots in front."""
    n = os.path.basename(str(name or "").replace("\\", "/").rstrip("/"))
    n = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", n).strip(" .")
    return n[:80]


def same_file(a: str, b: str) -> bool:
    """The two files hold the same bytes (compared by content, not only by size)."""
    if os.path.getsize(a) != os.path.getsize(b):
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(1 << 20), fb.read(1 << 20)
            if x != y:
                return False
            if not x:
                return True


def copy_into(src: str, folder: str, name: str) -> str:
    """`src` copied into `folder` as `name` -> the name it has there. A copy made earlier (also as 'name (1).ext') is
    used again when it holds the same picture; another file of that name is never handed out instead."""
    stem, ext = os.path.splitext(name)
    cand, i = name, 1
    while os.path.exists(os.path.join(folder, cand)):
        if os.path.isfile(os.path.join(folder, cand)) and same_file(src, os.path.join(folder, cand)):
            return cand
        cand = f"{stem} ({i}){ext}"
        i += 1
    shutil.copy2(src, os.path.join(folder, cand))
    return cand


def free_name(folder: str, name: str) -> str:
    """`name`, or 'name (1).ext', 'name (2).ext' ... the first one not taken in `folder`."""
    stem, ext = os.path.splitext(name)
    cand, i = name, 1
    while os.path.exists(os.path.join(folder, cand)):
        cand = f"{stem} ({i}){ext}"
        i += 1
    return cand


def resolve(source: str, input_dir: str, output_dir: str) -> str | None:
    """'file:<name in input/>' or 'output:<name in output/>' -> the file (never outside those folders), or None."""
    source = str(source or "")
    base, name = (output_dir, source[7:]) if source.startswith("output:") else (input_dir, source[5:] if source.startswith("file:") else "")
    if not name or not base:
        return None
    base = os.path.realpath(base)
    path = os.path.realpath(os.path.join(base, name))
    return path if path.startswith(base + os.sep) and os.path.isfile(path) else None


def peaks(mono, sr: int, rate: int = WAVE_RATE) -> list[float]:
    """Loudest sample of every 1/rate s of a mono float signal, 0..1, rounded (the waveform on the timeline)."""
    import numpy as np
    a = np.abs(np.asarray(mono, np.float32))
    step = max(1, int(round(sr / rate)))
    n = -(-a.size // step) if a.size else 0
    if not n:
        return []
    a = np.pad(a, (0, n * step - a.size))
    return [round(float(v), 3) for v in np.clip(a.reshape(n, step).max(axis=1), 0, 1)]
