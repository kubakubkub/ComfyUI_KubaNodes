"""
The pack's loader (__init__.py): one node file that ComfyUI cannot load takes only the nodes along that really need it,
those say so in one line, and of two nodes with the same id the first is kept.

Run from the ComfyUI_windows_portable folder:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI_KubaNodes\\tests\\test_loader.py
"""

import contextlib
import importlib.abc
import importlib.util
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(PACK)))         # ComfyUI (comfy_api)
if importlib.util.find_spec("comfy_api") is None:
    print("skip: the pack is not inside ComfyUI")
    sys.exit(0)
sys.path.insert(0, list(importlib.util.find_spec("comfy_api").submodule_search_locations)[0] + "/..")
import nodes as _core  # noqa: E402,F401  (ComfyUI's own, before the pack's folder of the same name can be found)

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(name)


class Broken(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """nodes_shader raises while it is loaded."""

    def __init__(self, name):
        self.shader = name + ".nodes.shader.nodes_shader"

    def find_spec(self, name, path=None, target=None):
        return importlib.util.spec_from_loader(name, self) if name == self.shader else None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        exec("raise RuntimeError('a part of ComfyUI changed')", module.__dict__)


def load(name, finder=None):
    """The pack under another name -> (module, what it printed)."""
    if finder:
        sys.meta_path.insert(0, finder)
    out = io.StringIO()
    try:
        spec = importlib.util.spec_from_file_location(name, os.path.join(PACK, "__init__.py"), submodule_search_locations=[PACK])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            spec.loader.exec_module(mod)
    finally:
        if finder:
            sys.meta_path.remove(finder)
    return mod, out.getvalue()


m, said = load("kk_broken", Broken("kk_broken"))
rows = [r for r in said.splitlines() if r.startswith("[Kub] failed to load")]
check("a broken shader file takes only the shader mix along", m._failed == ["nodes.shader.nodes_shader", "nodes.shader.nodes_mix"], str(m._failed))
check("the first says why, the second only what it needs", len(rows) == 2 and said.count("Traceback") == 1
      and rows[1] == "[Kub] failed to load shader.nodes_mix: it needs shader.nodes_shader, which failed above", str(rows))
check("the tracker, point cloud and splat nodes are there", {"KUBA_Tracker", "KUBA_PointCloud", "KUBA_SplatGrow", "KUBA_Sound"}
      <= set(m.NODE_CLASS_MAPPINGS), str(sorted(m.NODE_CLASS_MAPPINGS))[:400])

# two files with the same node id: the first one stays, as the console says
src = open(os.path.join(PACK, "__init__.py"), encoding="utf-8").read()
a, b = type("A", (), {}), type("B", (), {})
fake = {"nodes.one": ({"KUBA_X": a}, {"KUBA_X": "first"}), "nodes.two": ({"KUBA_X": b, "KUBA_Y": b}, {"KUBA_X": "second", "KUBA_Y": "y"})}
start, end = src.index("_loaded, _failed = "), src.index("try:                              # kubakub.ini")
space = {"__name__": "kk_twice", "_MODULES": list(fake), "NODE_CLASS_MAPPINGS": {}, "NODE_DISPLAY_NAME_MAPPINGS": {}, "traceback": None}
space["importlib"] = type("I", (), {"import_module": staticmethod(lambda n, p: type("M", (), dict(
    zip(("NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"), fake[n[1:]]))))})
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(src[start:end], space)
check("the same id twice: the first class and name are kept, and it is said",
      space["NODE_CLASS_MAPPINGS"] == {"KUBA_X": a, "KUBA_Y": b} and space["NODE_DISPLAY_NAME_MAPPINGS"] == {"KUBA_X": "first", "KUBA_Y": "y"}
      and "keeping the first" in out.getvalue(), out.getvalue())

print()
print("all loader tests passed" if not failures else f"{len(failures)} FAILED: " + ", ".join(failures))
sys.exit(1 if failures else 0)
