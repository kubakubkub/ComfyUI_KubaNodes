"""
What a workflow brings into the browser stays text: every settings value of the tracker, track draw, the pointclouder
and the director's panels is fed with a quote and a tag (tests/js/safe_checks.mjs) and none may reach the panel's HTML
as it is. And the look / settings are read the same way in the browser and in the render.

    python tests/test_web_safe.py
Without node the JavaScript part is skipped and said so.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(HERE), "web")
sys.path.insert(0, os.path.dirname(HERE))
from kubakub import pointcloud as pc  # noqa: E402
from kubakub import trackdraw as td  # noqa: E402
from kubakub import tracking as tk  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(name)


bad = 'x"><b>'
looks = ["", "constellation", {"marks": [{"type": "box", "colour": "#39ff6a", "width": 2, "size": "1.5", "kinds": ["yolo", 3], "span": [0.1, 0.5], "blend": "screen"}, bad, None],
                               "connect": [{"mode": "within", "same_depth": 0.2, "dash": True, "fade": 1}, {"mode": "hub", "colour": "track", "distance": bad, "span": [bad, 1], "nonsense": bad}]},
         {"background": bad, "stamp": {"on": True, "every": bad, "size": "fixed", "blend": "screen", "span": [0, 0.5], "width": bad}, "states": {"moving": bad, "new": 3, "words": ["a", 5]}, "sound": bad},
         {"marks": bad, "states": 5, "stamp": None, "depth": [{"type": "fog", "colour": "red", "near": "#112233", "amount": True}]}, bad, [bad]]
settings = [{}, {"smooth": bad, "keep_lost": "5", "analysis": 640, "colour": {"on": 1, "hex": bad, "tolerance": 0.5}, "yolo": {"classes": [bad, 3], "model": 7}, "motif": {"points": [[0, 0.5, 0.5, 1, 0], [bad, 1], bad]}, "x": bad}, [bad]]
raw = [v if isinstance(v, str) else json.dumps(v) for v in looks]
py = [td.look(v) for v in raw]
check("look: a wrong value is the default, a right one stays", py[2]["marks"][0] == {"type": "box", "colour": "#39ff6a", "width": 2, "size": 1.5, "kinds": ["yolo"], "span": [0.1, 0.5], "blend": "screen"}
      and py[2]["connect"][1] == {"mode": "hub", "colour": "track"} and py[3]["stamp"]["every"] == 14 and py[3]["stamp"]["blend"] == "screen" and py[4]["marks"] == td.DEFAULT_LOOK["marks"], str(py[2:4]))
for name, p in td.PRESETS.items():
    lk = td.look(name)
    check(f"look: the preset '{name}' is read whole", all(lk[k] == p[k] for k in ("marks", "connect", "inside", "background")) and all(lk["stamp"][k] == v for k, v in p["stamp"].items()))

node = shutil.which("node")
if node is None:
    print("skip the JavaScript checks: node is not installed")
else:
    with tempfile.TemporaryDirectory() as d:
        web = os.path.join(d, "extensions", "web")
        os.makedirs(web)
        os.makedirs(os.path.join(d, "scripts"))

        def put(path, text):
            with open(os.path.join(d, path), "w", encoding="utf-8") as f:
                f.write(text)
        put("package.json", '{"type": "module"}')
        put("scripts/app.js", "export const app = { registerExtension() {}, queuePrompt() {} };")
        put("scripts/api.js", "export const api = globalThis.KKAPI;")
        exports = {"kubakub_track.js": "trackerUI, drawUI", "kubakub_pointcloud.js": "cloudUI", "kubakub_director.js": "Director"}
        for name in os.listdir(WEB):
            if name.endswith(".js"):
                src = open(os.path.join(WEB, name), encoding="utf-8").read()
                put(f"extensions/web/{name}", src + (f"\nexport {{ {exports[name]} }};\n" if name in exports else ""))
        put("extensions/web/safe_checks.mjs", open(os.path.join(HERE, "js", "safe_checks.mjs"), encoding="utf-8").read())
        put("in.json", json.dumps({"look": td.DEFAULT_LOOK, "presets": td.PRESETS, "settings": tk.DEFAULTS, "cloud": pc.DEFAULT_LOOK, "looks": raw, "rawSettings": settings}))
        run = subprocess.run([node, os.path.join(web, "safe_checks.mjs"), os.path.join(d, "in.json")], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=120)
    if run.returncode or not run.stdout.strip():
        check("the panels run in node", False, run.stderr.strip()[-900:])
    else:
        js = json.loads(run.stdout.strip().splitlines()[-1])
        check("no value of a workflow is written into the panels as HTML", js["bad"] == 0, run.stderr.strip()[:3000])
        check("every panel was really written", {"tracker all", "track draw", "pointclouder"} <= set(js["by"]) and "NOTHING" not in run.stderr and "BROKE" not in run.stderr, str(js["by"]) + run.stderr[:1500])
        same = lambda v: json.loads(json.dumps(v), parse_float=lambda s: int(float(s)) if float(s).is_integer() else float(s))  # noqa: E731
        for n, (a, b) in enumerate(zip(js["looks"], py)):
            check(f"look {n}: the browser and the render read the same", same(a) == same(b), f"{a} / {b}")
        for n, (a, b) in enumerate(zip(js["settings"], [tk.settings(json.dumps(s)) for s in settings])):
            check(f"tracker settings {n}: the browser and the node read the same", same(a) == same(b), f"{a} / {b}")

# a new template must not bring back a raw esc without the single quote
for name in sorted(os.listdir(WEB)):
    if name.endswith(".js"):
        src = open(os.path.join(WEB, name), encoding="utf-8").read()
        for m in re.finditer(r"const esc = [^\n]+", src):
            check(f"{name}: esc() also covers the single quote", "&#39;" in m.group(0))

print("\nall ok" if not failures else f"\n{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
