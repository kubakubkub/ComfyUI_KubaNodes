"""
Model free test of the director's delivery export (kubakub/director/export.py): every format writes a short
clip (a known colour patch, a moving box, sound, alpha where asked), then the file is read back: size, frame count,
pixel format, Rec.709 tags, alpha, sound and the colour error after the round trip.

Run from the ComfyUI_windows_portable folder:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI_KubaNodes\\tests\\test_export.py
"""

import glob
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from kubakub.director import export as ex  # noqa: E402
from kubakub.director import media  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


W, H, N, FPS, SR = 320, 180, 12, 25, 48000
COL = np.array([0.30, 0.55, 0.80], np.float32)           # a known colour patch (left half)
tmp = tempfile.mkdtemp(prefix="kuba_export_")
audio = (0.3 * np.sin(2 * np.pi * 440 * np.arange(int(N / FPS * SR)) / SR)).astype(np.float32)[None].repeat(2, 0)


def frame(k):
    f = np.zeros((H, W, 3), np.float32)
    f[:, :W // 2] = COL
    f[60:120, 170 + k * 8:210 + k * 8] = 1.0               # a moving white box
    a = np.zeros((H, W), np.float32); a[:, :W // 2] = 1; a[60:120, 170 + k * 8:210 + k * 8] = 1
    return f, a


def run(fmt, alpha=False):
    w = ex.Writer(fmt, os.path.join(tmp, fmt + ("_a" if alpha else "")), "show", W, H, FPS, alpha=alpha, audio=audio, sr=SR)
    for k in range(N):
        w.write(*frame(k))
    return w.close()


exe = media.ffmpeg_exe()
for fmt in ("prores4444", "prores422hq", "h264", "h264_444", "h265", "preview"):
    files = run(fmt, alpha=(fmt == "prores4444"))
    path = files[0]
    info = media.probe(path)
    head = subprocess.run([exe, "-hide_banner", "-i", path], capture_output=True).stderr.decode("utf-8", "replace")
    want = (W // 2, H // 2) if fmt == "preview" else (W, H)
    tagged = "bt709" in head
    dec = media.decode(path, [0, N - 1], info=info)
    f0 = media.mix(dec, [(0, 1.0)])
    patch = f0[H // 2 - 10:H // 2 + 10, 20:60, :3].reshape(-1, 3).mean(0) if fmt != "preview" else f0[H // 4 - 5:H // 4 + 5, 10:30, :3].reshape(-1, 3).mean(0)
    err = float(np.abs(patch - COL).max() * 255)
    ok = (info["w"], info["h"]) == want and info["frames"] == N and tagged and info["audio"] and err <= (2.5 if "prores" in fmt or fmt == "h264_444" else 4)
    check(f"{fmt}: {want[0]}x{want[1]}, {N} frames, Rec.709 tags, sound, colour error {err:.1f}/255",
          ok, f"{info['w']}x{info['h']} {info['frames']} frames {info['pix_fmt']} tagged={tagged} audio={info['audio']}")
    if fmt == "prores4444":
        check("prores4444 with alpha: 4:4:4 with alpha, alpha comes back", info["alpha"] and info["pix_fmt"].startswith("yuva444p1")
              and dec[0][10, 300, 3] < 1000 and dec[0][10, 20, 3] > 60000, info["pix_fmt"])
for bits in (8, 16):
    files = run(f"png{bits}", alpha=True)
    pngs = sorted(glob.glob(os.path.join(files[0], "*.png")))
    img = cv2.imread(pngs[0], cv2.IMREAD_UNCHANGED)
    maxv = 65535 if bits == 16 else 255
    c = img[H // 2, 30, [2, 1, 0]].astype(np.float32) / maxv
    check(f"png{bits}: {N} RGBA files, {bits} bit, exact colour, alpha, a .wav next to them",
          len(pngs) == N and img.shape == (H, W, 4) and img.dtype == (np.uint16 if bits == 16 else np.uint8)
          and np.abs(c - COL).max() * 255 <= 0.6 and img[10, 300, 3] == 0 and img[10, 20, 3] == maxv and any(f.endswith(".wav") for f in files),
          f"{len(pngs)} files {img.shape} {img.dtype} colour {np.round(c * 255, 1).tolist()}")
check("the formats that carry alpha: the PNG sequences and ProRes 4444", ex.ALPHA_FORMATS == ["png8", "png16", "prores4444"])
w = ex.Writer("h264", os.path.join(tmp, "noalpha"), "x", W, H, FPS, alpha=True)
w.write(*frame(0))
w.close()
check("alpha on a format without alpha: left out, with a note that names the formats that can",
      not w.alpha and "alpha not written" in w.alpha_note and all(f in w.alpha_note for f in ex.ALPHA_FORMATS), w.alpha_note)
check("no note when the format carries alpha, or when no alpha was asked for",
      ex.alpha_note("prores4444") == "" and ex.alpha_note("png8") == "" and ex.alpha_note("h264", False) == "")
try:
    w = ex.Writer("h264", os.path.join(tmp, "bad"), "x", W, H, FPS)
    w.write(np.zeros((10, 10, 3), np.float32))
    check("a frame of the wrong size is refused", False)
except ValueError:
    check("a frame of the wrong size is refused", True)
    w.close()

for fmt in ("h264", "prores422hq"):                      # stopped half way: no file that looks finished
    d = os.path.join(tmp, "stop_" + fmt)
    w = ex.Writer(fmt, d, "show", W, H, FPS, audio=audio, sr=SR)
    for k in range(4):
        w.write(*frame(k))
    seen = os.listdir(d)
    left = w.abort()
    check(f"{fmt} stopped: only .part names while it runs, nothing left afterwards",
          seen and all(".part" in f for f in seen) and left == "" and not os.path.exists(d), str(seen))
d = os.path.join(tmp, "stop_png")
w = ex.Writer("png8", d, "show", W, H, FPS, audio=audio, sr=SR)
for k in range(3):
    w.write(*frame(k))
left = w.abort()
check("PNG sequence stopped: the frames stay in a .part folder, no finished folder, no sound file",
      os.listdir(d) == ["show_png.part"] and len(os.listdir(os.path.join(d, "show_png.part"))) == 3 and "3 frames" in left, left)
w = ex.Writer("png8", os.path.join(tmp, "again"), "show", W, H, FPS)
first = w.prep(0, *frame(0)); w.put(first)
w.put(w.again(1, 0, first)); w.put(w.prep(2, *frame(2)))
files = w.close()
got = [cv2.imread(os.path.join(files[0], f"show_{k:06d}.png")) for k in range(3)]
check("a repeated frame is written under its own number", w.n == 3 and np.array_equal(got[0], got[1]) and not np.array_equal(got[1], got[2])
      and files[0].endswith("show_png"))
w = ex.Writer("h264", os.path.join(tmp, "broken"), "x", W, H, FPS)
w.write(*frame(0))
w.proc.kill()
try:
    w.close()
    check("an encoder that died: an error and no file", False)
except RuntimeError:
    check("an encoder that died: an error and no file", not os.path.exists(os.path.join(tmp, "broken", "x.mp4")))

shutil.rmtree(tmp, ignore_errors=True)
print()
if failures:
    print(f"{len(failures)} FAILED: {', '.join(failures)}")
    sys.exit(1)
print("all export tests passed")
