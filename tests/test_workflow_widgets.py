"""
The order of a node's widgets is a contract: ComfyUI saves their values by position, so an input put in the middle
moves every later value in all saved workflows. Checks that the widgets of tests/widgets.json (each node's names, in
order) still come first in every node, that new ones are at the end, that no node id is gone or used twice, and that
the values in the example workflows fit the types and choices of today's nodes.

After adding inputs at the end (or changing the order on purpose): run it with --update to write the list.

Run from the ComfyUI_windows_portable folder:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI_KubaNodes\\tests\\test_workflow_widgets.py
"""

import glob
import importlib
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
LIST = os.path.join(HERE, "widgets.json")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(PACK)))         # ComfyUI (comfy_api)
if importlib.util.find_spec("comfy_api") is None:
    print("skip: the pack is not inside ComfyUI")
    sys.exit(0)
sys.path.insert(0, list(importlib.util.find_spec("comfy_api").submodule_search_locations)[0] + "/..")
import nodes as _core  # noqa: E402,F401  (ComfyUI's own, before the pack's folder of the same name can be found)
import _pack  # noqa: E402,F401  (the pack as a package, see tests/_pack.py)

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(name)


def widgets(cls):
    """[(name, type, options)] in the order ComfyUI saves their values."""
    out, inputs = [], cls.INPUT_TYPES()
    for part in ("required", "optional"):
        for name, v in (inputs.get(part) or {}).items():
            kind, opt = v[0], (v[1] if len(v) > 1 else None) or {}
            if opt.get("forceInput"):
                continue
            if isinstance(kind, (list, tuple)) or kind in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COLOR") or str(kind).startswith("COMFY_"):
                out.append((name, kind, opt))
                if opt.get("control_after_generate"):
                    out.append((name + " (after generate)", "CONTROL", {}))
    return out


def misfits(ws, values, cabled=()):
    """What does not fit when the saved values are read by position. cabled: inputs that take their value from a cable
    (the saved one may be empty)."""
    bad = [f"{len(values)} values for {len(ws)} widgets"] if len(values) > len(ws) else []
    for (name, kind, opt), v in zip(ws, values):
        choices = kind if isinstance(kind, (list, tuple)) else opt.get("options")
        if name in cabled and v in ("", None):
            continue
        if kind in ("INT", "FLOAT") and (isinstance(v, bool) or not isinstance(v, (int, float))):
            bad.append(f"{name} = {v!r}")
        elif kind == "BOOLEAN" and not isinstance(v, bool):
            bad.append(f"{name} = {v!r}")
        elif choices and all(isinstance(c, str) for c in choices) and v not in choices \
                and not re.search(r"\.\w{2,11}$", str(v)):             # a file of the machine it was saved on is fine
            bad.append(f"{name} = {v!r} is no choice")
    return bad


# the module list as the loader has it, without running the loader (menu switches could leave nodes out)
with open(os.path.join(PACK, "__init__.py"), encoding="utf-8") as f:
    modules = re.findall(r'^    "(nodes\.[\w.]+)",$', f.read(), re.M)
nodes, twice = {}, []
for name in modules:
    for key, cls in importlib.import_module("kubapack." + name).NODE_CLASS_MAPPINGS.items():
        twice += [key] if key in nodes else []
        nodes[key] = cls
check("every node id is used once", not twice, str(twice))

now = {k: [w[0] for w in widgets(c)] for k, c in sorted(nodes.items())}
if "--update" in sys.argv:
    with open(LIST, "w", encoding="utf-8", newline="\n") as f:
        f.write("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in now.items()) + "\n}\n")
    print(f"wrote {LIST}")
with open(LIST, encoding="utf-8") as f:
    saved = json.load(f)
gone = [k for k in saved if k not in now]
check("no node of the list is gone", not gone, str(gone))
moved = [f"{k}: {saved[k]} -> {now[k]}" for k in saved if k in now and now[k][:len(saved[k])] != saved[k]]
check("the widgets of every node keep their places, new ones are at the end", not moved, "; ".join(moved))
new = [k for k in now if now[k] != saved.get(k)]
if new and not moved:
    print(f"note: new inputs or nodes that are not in the list yet (--update writes them): {', '.join(new)}")

seen, bad, unknown = 0, [], set()
for path in sorted(glob.glob(os.path.join(PACK, "example_workflows", "*.json"))):
    with open(path, encoding="utf-8") as f:
        w = json.load(f)
    for n in w.get("nodes", []) + [n for s in (w.get("definitions") or {}).get("subgraphs", []) for n in s.get("nodes", [])]:
        if n["type"] not in nodes:
            unknown.update([n["type"]] if n["type"].startswith("KUBA_") else [])
            continue
        if isinstance(n.get("widgets_values"), list):
            seen += 1
            cabled = {i.get("name") for i in n.get("inputs") or [] if i.get("link") is not None}
            bad += [f"{os.path.basename(path)}, {n['type']}: {b}" for b in misfits(widgets(nodes[n["type"]]), n["widgets_values"], cabled)]
check("the example workflows know every kubakub node they use", not unknown, str(unknown))
check(f"the values of the {seen} pack nodes in the example workflows fit", seen > 100 and not bad, "; ".join(bad[:8]))

# the check itself: a widget put in the middle is found
shown = widgets(nodes["KUBA_MaskAnimate"])
vals = [o.get("default") for _n, _k, o in shown]
check("a shifted node is found", not misfits(shown, vals) and misfits(shown[:3] + [("new", "BOOLEAN", {})] + shown[3:], vals))

print()
print("all workflow widget tests passed" if not failures else f"{len(failures)} FAILED: " + ", ".join(failures))
sys.exit(1 if failures else 0)
