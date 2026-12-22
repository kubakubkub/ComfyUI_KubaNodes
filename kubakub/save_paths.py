"""
save_paths.py

Which files a node or a route may touch: the one place for these rules.
- typed(): a file or folder typed into a node (quotes, ~ and %VARIABLES% resolved, no network path)
- inside(): a name that must stay in one of ComfyUI's folders (input, output, temp)
- save_folder(): where a node may write

Where a node may write when a workflow names the folder (save_folder and the like). A workflow can come from anyone,
so a folder typed into a node stays inside ComfyUI's output folder unless the owner of the install allows more:

    [settings]
    save_anywhere = on      # kubakub.ini: save_folder inputs may name any folder on this computer

Pure logic (no ComfyUI import): the caller passes the output folder.
"""

from __future__ import annotations

import os
import re


def _pack_settings():
    """The pack's settings.py (kubakub.ini [settings]); loaded by path when this module is imported on its own."""
    try:
        from .. import settings
        return settings
    except ImportError:
        import importlib.util
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "settings.py")
        spec = importlib.util.spec_from_file_location("kubakub_pack_settings", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


kst = _pack_settings()

HOW = "Type a folder name (it is created inside ComfyUI's output folder), or allow any folder with\n" \
      "    save_anywhere = on\nin kubakub.ini [settings] (next to kubakub.ini.example in the pack folder)."


def anywhere() -> bool:
    return kst.switch("save_anywhere", False)


def is_network(path: str) -> bool:
    """A UNC or device path (\\\\server\\share, //server/share, \\\\?\\...): opening it talks to another computer."""
    return (path or "").strip().strip('"').replace("/", "\\").startswith("\\\\")


def local(path: str) -> str:
    """The path as it is; a ValueError for a network path. A workflow from someone else could name any server
    there, and Windows would contact it (and offer your login) the moment the path is looked at."""
    if is_network(path):
        raise ValueError("a network path (\\\\server\\share) is not opened from a node. Give the share a drive letter "
                         "in Windows (Map network drive) and use that path.")
    return path


def typed(value) -> str:
    """A path as typed or pasted (quotes from 'Copy as path', ~, %VARIABLES%) -> the path to open. A ValueError for a
    network path, also for one that only a variable turns into one."""
    return local(os.path.expandvars(os.path.expanduser(str(value or "").strip().strip('"').strip("'").strip())))


def _under(path: str, root: str) -> bool:
    """path is root or below it, by the text of two absolute paths (nothing is opened)."""
    a, b = os.path.normcase(os.path.normpath(path)), os.path.normcase(os.path.normpath(root))
    return a == b or a.startswith(b.rstrip(os.sep) + os.sep)


def within(path: str, root: str) -> bool:
    """path is root or below it, links followed. For paths that are already known to be on this computer."""
    return _under(os.path.realpath(path), os.path.realpath(root))


def inside(base: str, name, exists: bool = True) -> str | None:
    """The file `name` below the folder `base` (its real path), or None. The text decides first: a network path,
    another drive or a '..' that climbs out is refused before Windows looks at it (looking is already enough to
    contact a server); then links are followed and checked again. exists=False: a file that will be written."""
    name = str(name or "").strip()
    if not base or not name or "\0" in name:
        return None
    base = os.path.abspath(base)
    path = os.path.normpath(os.path.join(base, name))
    if not _under(path, base):
        return None
    path, base = os.path.realpath(path), os.path.realpath(base)
    if path == base or not _under(path, base):
        return None
    return path if not exists or os.path.isfile(path) else None


def save_folder(value: str, output_dir: str, what: str = "save_folder") -> str:
    """'' -> ''. A relative folder -> inside output_dir. An absolute folder, or one that climbs out with '..',
    only with save_anywhere = on; else a ValueError that says how to allow it."""
    p = os.path.expandvars(os.path.expanduser((value or "").strip().strip('"').strip("'")))
    if not p:
        return ""
    base = os.path.realpath(output_dir)
    if is_network(p):
        full = os.path.normpath(p)                       # never resolved: that would already open the share
    elif os.path.isabs(p) or os.path.splitdrive(p)[0]:
        full = os.path.realpath(p)
    else:
        full = os.path.realpath(os.path.join(base, p))
    if not _under(full, base) and not anywhere():
        raise ValueError(f"{what}: '{value.strip()}' is outside ComfyUI's output folder.\n{HOW}")
    return full


def file_stem(name: str, default: str = "frame") -> str:
    """A file name start from a typed prefix: no folders, no '..', only letters, digits, '_', '-', '.', spaces."""
    stem = re.sub(r"[^\w.\- ]+", "_", os.path.basename((name or "").replace("\\", "/")).strip()).strip(". ")
    return stem or default
