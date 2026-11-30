"""
mask_files.py

Regions as files for other programs (kubakub regions to mask files): After Effects, Houdini, TouchDesigner. numpy +
opencv, no ComfyUI imports (tests/test_mask_files.py).

    regions_00001/
        masks/<group>/<region>.png   white on black, 8 bit, full size (or masks/<group>.png, one per group)
        ids_elements.png + .txt      every region in its own flat colour, legend '<name> #rrggbb'
        ids_group.png + .txt         the same for the groups
        regions.json                 name, group, colours, file, box and tags of every region

The masks folder is what regions from matrix / masks reads, the whole folder what regions from id renders reads.
"""

from __future__ import annotations

import json
import os
import re

import cv2
import numpy as np

ONE_PER = ("region", "group")
_RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.I)      # not file names on Windows
_LEVELS = 56                # 32, 36 .. 252 per channel: never black, always further apart than a reader's tolerance


def safe_name(name: str, default: str = "region") -> str:
    """A region name as a file and legend name: letters, digits, '_', '-' and '.', no folders, no spaces."""
    s = re.sub(r"[^\w.\-]+", "_", str(name or "")).strip("._")[:80].rstrip("._") or default
    return "_" + s if _RESERVED.fullmatch(s) else s


def unique_names(names, default: str = "region") -> list[str]:
    """safe_name of every name, all different, also where upper and lower case are the same (Windows, macOS)."""
    out, used = [], set()
    plain = [safe_name(n, default) for n in names]
    taken = {p.lower() for p in plain}
    for p in plain:
        name, k = p, 1
        while name.lower() in used or (k > 1 and name.lower() in taken):
            k += 1
            name = f"{p}_{k}"
        used.add(name.lower())
        out.append(name)
    return out


def colours(n: int) -> np.ndarray:
    """n different flat colours (n x 3 uint8 RGB), neighbours far apart, the same every time."""
    total = _LEVELS ** 3
    if n > total:
        raise ValueError(f"{n} regions are too many for one ID map (at most {total})")
    k = (np.arange(n, dtype=np.int64) * 108301 + 60013) % total        # 108301 shares no factor with 56: no repeats
    return (32 + 4 * np.stack([k // _LEVELS ** 2, k // _LEVELS % _LEVELS, k % _LEVELS], 1)).astype(np.uint8)


def _hex(c) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in c)


def _png(path: str, img: np.ndarray):
    ok, data = cv2.imencode(".png", img)
    if not ok:
        raise ValueError(f"cannot make a PNG of {os.path.basename(path)}")
    data.tofile(path)                       # not imwrite: it cannot open every path on Windows


def _paint(labels: np.ndarray, ids, cols) -> np.ndarray:
    """RGB picture: the pixels of region ids[i] in cols[i], the rest black."""
    lut = np.zeros((max(int(labels.max()), max(ids)) + 2, 3), np.uint8)    # the last row is label -1
    lut[np.asarray(ids)] = cols
    return lut[labels]


def _new_folder(parent: str) -> str:
    os.makedirs(parent, exist_ok=True)
    n = 1
    while True:
        path = os.path.join(parent, f"regions_{n:05d}")
        try:
            os.mkdir(path)
            return path
        except FileExistsError:             # an earlier export stays as it is
            n += 1


def write(labels: np.ndarray, table: dict, ids, parent: str, one_per: str = "region") -> dict:
    """Write the regions into a new numbered folder in parent.
    -> {"folder", "masks", "files" (number of mask PNGs), "idmap" (RGB uint8), "regions", "groups", "empty" (names)}"""
    if one_per not in ONE_PER:
        raise ValueError(f"one_png_per must be one of {ONE_PER}")
    rows = {int(r["region_id"]): r for r in table.get("regions", [])}
    count = np.bincount(labels[labels >= 0].ravel(), minlength=max(rows, default=0) + 1)
    chosen = [int(i) for i in ids]
    empty = [str(rows[i].get("name", i)) for i in chosen if not count[i]]
    ids = [i for i in chosen if count[i]]
    if not ids:
        raise ValueError("none of the chosen regions has any pixels, there is nothing to write")

    names = unique_names([rows[i].get("name") or f"region_{i}" for i in ids])
    group_of = [str(rows[i].get("group_id") or rows[i].get("name") or f"region_{i}") for i in ids]
    groups = list(dict.fromkeys(group_of))
    group_name = dict(zip(groups, unique_names(groups, "group")))
    cols, group_cols = colours(len(ids)), dict(zip(groups, colours(len(groups))))

    folder = _new_folder(parent)
    masks = os.path.join(folder, "masks")
    os.mkdir(masks)
    files = {}
    if one_per == "group":
        for g in groups:
            f = group_name[g] + ".png"
            members = [i for i, gi in zip(ids, group_of) if gi == g]
            _png(os.path.join(masks, f), np.isin(labels, members).astype(np.uint8) * 255)
            files.update((i, f"masks/{f}") for i in members)
    else:
        for i, name, g in zip(ids, names, group_of):
            os.makedirs(os.path.join(masks, group_name[g]), exist_ok=True)
            _png(os.path.join(masks, group_name[g], name + ".png"), (labels == i).astype(np.uint8) * 255)
            files[i] = f"masks/{group_name[g]}/{name}.png"

    idmap = _paint(labels, ids, cols)
    for stem, img, legend in (
            ("ids_elements", idmap, zip(names, cols)),
            ("ids_group", _paint(labels, ids, np.stack([group_cols[g] for g in group_of])),
             ((group_name[g], group_cols[g]) for g in groups))):
        _png(os.path.join(folder, stem + ".png"), img[..., ::-1])
        with open(os.path.join(folder, stem + ".txt"), "w", encoding="utf-8", newline="\n") as f:
            f.writelines(f"{n} {_hex(c)}\n" for n, c in legend)

    info = []
    for i, name, g, c in zip(ids, names, group_of, cols):
        x, y, w, h = cv2.boundingRect((labels == i).astype(np.uint8))
        info.append({"name": name, "region": str(rows[i].get("name", "")), "group": g, "file": files[i],
                     "color": _hex(c), "group_color": _hex(group_cols[g]), "bbox": [x, y, w, h],
                     "area": int(count[i]), "tags": [str(t) for t in rows[i].get("tags") or []]})
    with open(os.path.join(folder, "regions.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"width": int(labels.shape[1]), "height": int(labels.shape[0]), "regions": info}, f,
                  indent=1, ensure_ascii=False)
    return {"folder": folder, "masks": masks, "files": len(set(files.values())), "idmap": idmap,
            "regions": len(ids), "groups": len(groups), "empty": empty}
