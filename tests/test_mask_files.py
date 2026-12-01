"""
Model free test of kubakub regions to mask files (kubakub/mask_files.py): names, colours, the written files, and that
regions from matrix / masks and regions from id renders read them back pixel for pixel. Also that a typed file name
of regions to svg / pdf / dxf stays in its folder. Writes only into a temp folder.

Run from the ComfyUI_windows_portable folder:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI_KubaNodes\\tests\\test_mask_files.py
"""

import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))     # ComfyUI (folder_paths, comfy_api)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import folder_paths  # noqa: E402

TMP = tempfile.mkdtemp(prefix="kkd_maskfiles_")
OUT = os.path.join(TMP, "output")
os.makedirs(OUT)
folder_paths.set_temp_directory(os.path.join(TMP, "temp"))
folder_paths.set_output_directory(OUT)

import _pack  # noqa: E402,F401
import kubapack.nodes.regions.nodes_mask_files as nm  # noqa: E402
from kubapack.kubakub import save_paths as nsp  # noqa: E402
from kubakub import facade_core as fc  # noqa: E402
from kubakub import idmaps as im  # noqa: E402
from kubakub import mask_files as mf  # noqa: E402
from kubakub import save_paths as sp  # noqa: E402
from kubakub import vector as vec  # noqa: E402
from kubakub.types import Regions  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(name)


def raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError as e:
        return str(e)
    return ""


def run(*a, **k):
    return nm.KUBA_RegionsToMaskFiles.execute(*a, **k).result


nsp.anywhere = sp.anywhere = lambda: False              # the default, whatever this install's kubakub.ini says
try:
    # ---- names and colours
    check("a name cannot leave its folder", all(not set('/\\: ') & set(mf.safe_name(n)) and not mf.safe_name(n).startswith(".")
          for n in ("../../x", r"..\..\x", "D:x", "a/b", "ground door", "..", "", "x:stream", "//server/share")))
    check("Windows device names are changed", mf.safe_name("CON") == "_CON" and mf.safe_name("nul.x") == "_nul.x")
    check("letters of other languages stay", mf.safe_name("Säule_ł1") == "Säule_ł1")
    u = mf.unique_names(["a b", "a/b", "A_B", "a_b_2", "x"])
    check("names are unique without upper / lower case, and a real name keeps its own",
          len({n.lower() for n in u}) == 5 and u[0] == "a_b" and u[3] == "a_b_2" and u[4] == "x", str(u))
    c = mf.colours(5000)
    check("5000 colours: all different, none near black", len(np.unique(c, axis=0)) == 5000 and c.min() >= 32 and c.max() <= 252)
    import math
    check("the colours never repeat", math.gcd(108301, 56 ** 3) == 1)

    # ---- a small facade: a wall, windows, names that need cleaning, a region without pixels
    W, H = 200, 120
    lab = np.full((H, W), -1, np.int32)
    lab[10:110, 10:190] = 0
    lab[20:50, 20:60] = 1
    lab[20:50, 120:160] = 2
    lab[70:110, 80:110] = 3
    lab[70:90, 130:160] = 4
    table = {"regions": [
        {"region_id": 0, "name": "wall", "group_id": "wall", "tags": []},
        {"region_id": 1, "name": "W_F1_01", "group_id": "Windows", "tags": ["floor 1"]},
        {"region_id": 2, "name": "W_F1_02", "group_id": "Windows", "tags": []},
        {"region_id": 3, "name": "ground door", "group_id": "ground doors", "tags": []},
        {"region_id": 4, "name": "../../Tür", "group_id": "ground/doors", "tags": []},
        {"region_id": 5, "name": "hidden", "group_id": "wall", "tags": []},
    ]}
    regions = Regions.from_numpy(lab, table)
    want = {"wall": 0, "W_F1_01": 1, "W_F1_02": 2, "ground_door": 3, "Tür": 4}

    img, masks, folder, report = run(regions)
    check("it writes into output/kuba_masks/regions_00001",
          os.path.normcase(folder) == os.path.normcase(os.path.realpath(os.path.join(OUT, "kuba_masks", "regions_00001"))), folder)
    info = json.load(open(os.path.join(folder, "regions.json"), encoding="utf-8"))
    by = {r["name"]: r for r in info["regions"]}
    check("the list has every region that has pixels, with its box, area and tags", set(by) == set(want)
          and by["W_F1_01"]["bbox"] == [20, 20, 40, 30] and by["W_F1_01"]["area"] == 1200
          and by["W_F1_01"]["tags"] == ["floor 1"] and by["Tür"]["region"] == "../../Tür", str(by))
    check("no path of this computer in the list", TMP not in json.dumps(info) and not any(os.path.isabs(r["file"]) for r in info["regions"]))
    check("a region without pixels is named in the report", "hidden" in report and "5 mask PNGs" in report, report)
    check("every mask is exactly its region", all(np.array_equal(
        fc.read_mask_png(os.path.join(folder, *by[n]["file"].split("/"))), lab == i) for n, i in want.items()))
    check("groups whose cleaned names are equal get their own folders",
          os.path.dirname(by["ground_door"]["file"]) != os.path.dirname(by["Tür"]["file"]))
    px = (img[0].numpy() * 255).round().astype(int)
    check("the id_map output has the colours of the list, black elsewhere", tuple(img.shape) == (1, H, W, 3)
          and all(_ok for _ok in ("#%02x%02x%02x" % tuple(px[lab == i][0]) == by[n]["color"] for n, i in want.items()))
          and not px[lab < 0].any())

    # ---- read back: the mask folder
    back, meta, _, _, _ = fc.label_mask_folder(masks, W, H, recursive=True, group_by="folder")
    got = {m["name"]: k for k, m in enumerate(meta)}
    check("regions from matrix / masks reads the same regions back", set(got) == set(want)
          and all(np.array_equal(back == got[n], lab == i) for n, i in want.items()))
    check("... with their groups", {m["name"]: m["group"] for m in meta}["W_F1_02"] == "Windows")

    # ---- read back: the ID maps, with the node's own defaults
    for enc in ("auto", "srgb", "linear"):
        if enc == "srgb":                # the legend holds the PNG's own values, so only 'auto' and 'linear' fit
            continue
        r = im.build(folder, encoding=enc)
        names = {a["name"]: a["region_id"] for a in r["atlas"]["regions"]}
        check(f"regions from id renders reads the same regions back ({enc})", set(names) == set(want)
              and all(np.array_equal(r["labels"] == names[n], lab == i) for n, i in want.items()), str(names))
    tags = {a["name"]: a["tags"] for a in r["atlas"]["regions"]}
    check("... and tags them with their group", "Windows" in tags["W_F1_01"], str(tags))
    many = np.arange(60 * 80).reshape(60, 80).astype(np.int32)
    mt = {"regions": [{"region_id": i, "name": f"r{i}", "group_id": f"g{i % 7}"} for i in range(4800)]}
    idmap = mf._paint(many, list(range(4800)), mf.colours(4800))
    legend = [(f"r{i}", v / 255) for i, v in enumerate(mf.colours(4800).astype(float))]
    dec, enc, _ = im.decode_idmap(idmap.astype(np.float32) / 255, legend)
    check("4800 regions are told apart by colour, 'auto' reads them as they are", enc == "linear" and np.array_equal(dec, many))

    # ---- settings
    _, masks2, folder2, rep2 = run(regions, "group", "group:Windows")
    check("a second run writes a new folder, the first stays", folder2.endswith("regions_00002") and os.path.isfile(
        os.path.join(folder, "regions.json")))
    check("one PNG per group, only the chosen regions", os.listdir(masks2) == ["Windows.png"] and "1 mask PNGs (2 regions" in rep2
          and np.array_equal(fc.read_mask_png(os.path.join(masks2, "Windows.png")), (lab == 1) | (lab == 2)), rep2)
    check("a choice that matches nothing is said, and writes nothing", "matches no region" in raises(run, regions, "region", "nothing_*")
          and len(os.listdir(os.path.join(OUT, "kuba_masks"))) == 2)
    check("a chosen region without pixels is said, and writes nothing", "has any pixels" in raises(run, regions, "region", "hidden")
          and len(os.listdir(os.path.join(OUT, "kuba_masks"))) == 2)
    check("the typed folder stays inside output", run(regions, folder="show/masks")[2].startswith(os.path.realpath(OUT)))
    outside = os.path.join(TMP, "outside")
    check("a folder elsewhere, '..' and a network path are refused", all("outside ComfyUI's output" in raises(run, regions, folder=f)
          for f in (outside, "../outside", "\\\\server\\share\\x")) and not os.path.exists(outside))
    schema = nm.KUBA_RegionsToMaskFiles.define_schema()
    check("every input and output has a tooltip", all(getattr(i, "tooltip", None) for i in list(schema.inputs) + list(schema.outputs)))
    js = open(os.path.join(os.path.dirname(HERE), "web", "kubakub_which.js"), encoding="utf-8").read()
    check("the node has the pick regions button", 'KUBA_RegionsToMaskFiles: "select"' in js)

    # ---- the example's saved values: ComfyUI lists the required fields first, then the optional ones
    order = [i for i in schema.inputs if i.id != "regions"]
    order = [i for i in order if not i.optional] + [i for i in order if i.optional]
    with open(os.path.join(os.path.dirname(HERE), "example_workflows", "regions_to_mask_files.json"), encoding="utf-8") as fh:
        saved = [dict(zip([i.id for i in order], n["widgets_values"], strict=True)) for n in json.load(fh)["nodes"]
                 if n["type"] == "KUBA_RegionsToMaskFiles"]
    check("the example's values are in their own fields", saved == [
        {"one_png_per": "region", "select": "", "folder": ""},
        {"one_png_per": "group", "select": "group:Windows", "folder": ""}], str(saved))

    # ---- regions to svg / pdf / dxf: the typed name
    doc = vec.build(lab, table, [0, 1])
    vdir = os.path.join(OUT, "vec")
    for prefix in ("sub/D:x", "D:x", "../x", "..\\..\\x", "sub/x:stream", "a:b/x", "//server/share/x", "C:/x/y", "/x/y"):
        files = vec.write_all(doc, vdir, prefix, ("svg",))
        check(f"svg: the name '{prefix}' stays in its folder", len(files) == 1 and os.path.isfile(files[0]) and ":" not in
              os.path.splitdrive(files[0])[1] and sp.save_folder(os.path.dirname(files[0]), vdir).startswith(os.path.realpath(vdir)), str(files))
    f = vec.write_all(doc, vdir, "project/my regions", ("svg",))[0]
    check("svg: 'project/name' still writes into a subfolder", f == os.path.join(vdir, "project", "my regions_00001.svg"), f)
finally:
    shutil.rmtree(TMP, ignore_errors=True)

print()
print("all mask file tests passed" if not failures else f"{len(failures)} FAILED: " + ", ".join(failures))
sys.exit(1 if failures else 0)
