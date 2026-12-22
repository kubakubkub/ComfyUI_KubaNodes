"""
settings.py

Pack settings with plain names, in kubakub.ini next to this file (the same file as the menu switches):

    [settings]
    region_cache_mb = 4096      # region sampler results (0 = off)
    cond_cache_mb = 2048        # prompt encodings (0 = off)
    director_seq_cache = 2      # director sequence results kept (0 = off)
    cache_folder =              # scene render / relight / walkthrough cache (empty = user/kubakub_cache)
    cache_gb = 20               # its size cap
    blender =                   # blender.exe (empty = Program Files / PATH)
    blender_worker = on         # keep one Blender process loaded between jobs
    blender_idle = 600          # seconds before that process quits
    live_folder =               # scene render source = live blender / houdini: the hand-off folder (empty = ~/kubakub_live)
    live_wait = 60              # seconds a refresh waits for the app's answer
    save_anywhere = off         # on: save_folder inputs may name any folder (off = inside ComfyUI/output)
    remote_paths = off          # on: with --listen or behind a tunnel the pack's routes still read files by path

Order: the key in kubakub.ini, then the old environment variable of the same setting (KUBA_ + the key in capitals,
kept so older setups still work), then the default. No file = the defaults.
"""

from __future__ import annotations

import configparser
import os

INI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kubakub.ini")
OLD_ENV = {"cache_folder": "KUBA_CACHE"}      # old names that are not KUBA_ + the key
_cache = {}


def _ini():
    try:
        st = os.stat(INI)
    except OSError:
        return {}
    key = (st.st_mtime_ns, st.st_size)
    if _cache.get("key") != key:
        cp = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), interpolation=None)   # paths may hold %
        try:
            with open(INI, encoding="utf-8") as f:
                cp.read_string(f.read())
            vals = {k.strip().lower(): v.strip() for k, v in cp.items("settings")} if cp.has_section("settings") else {}
        except (OSError, configparser.Error):
            vals = {}
        _cache.update(key=key, vals=vals)
    return _cache["vals"]


def get(key, default=""):
    """The setting as a string: kubakub.ini [settings], else the old environment variable, else the default."""
    v = _ini().get(key, "")
    if v != "":
        return v
    v = os.environ.get(OLD_ENV.get(key, "KUBA_" + key.upper()), "").strip()
    return v if v != "" else str(default)


def number(key, default):
    try:
        return float(get(key, default))
    except ValueError:
        return float(default)


def switch(key, default=True):
    return get(key, "on" if default else "off").strip().lower() not in ("off", "false", "no", "0")


def reachable_from_outside():
    """ComfyUI was started with --listen on more than this computer: its routes answer other machines too."""
    try:
        from comfy.cli_args import args
        hosts = [h.strip().lower() for h in str(getattr(args, "listen", "") or "").split(",")]
    except Exception:  # noqa: BLE001
        return False
    return any(h not in ("", "127.0.0.1", "localhost", "::1") for h in hosts)


_FORWARDED = ("Forwarded", "X-Forwarded-For", "X-Real-IP", "CF-Connecting-IP", "CF-Ray")
_HERE = ("127.0.0.1", "localhost", "::1")


def from_this_computer(request) -> bool:
    """The request comes from the browser of this computer. A tunnel or proxy (cloudflared, as in the Colab notebook)
    also connects from 127.0.0.1, so the address alone is not enough: no with --listen, no when it was passed on, and
    no when the page was opened under another name than this computer's own."""
    if reachable_from_outside() or any(h in request.headers for h in _FORWARDED):
        return False
    host = str(request.headers.get("Host") or "").strip().lower()
    host = host[1:].split("]", 1)[0] if host.startswith("[") else host.rsplit(":", 1)[0] if host.count(":") == 1 else host
    return (request.remote or "") in _HERE and host in _HERE


def route_paths_ok(request) -> bool:
    """May this request to one of the pack's routes name a file by its path? Yes from this computer; from elsewhere
    only when kubakub.ini says remote_paths = on. A workflow that runs is not affected."""
    return from_this_computer(request) or switch("remote_paths", False)


def save(key, value, path=None):
    """Writes key = value into the [settings] section of kubakub.ini, keeping every other line and comment."""
    path = path or INI
    lines = open(path, encoding="utf-8").read().splitlines() if os.path.isfile(path) else []
    start = next((i for i, ln in enumerate(lines) if ln.strip().lower() == "[settings]"), None)
    entry = f"{key} = {value}"
    if start is None:
        lines += ([""] if lines and lines[-1].strip() else []) + ["[settings]", entry]
    else:
        end = next((i for i in range(start + 1, len(lines)) if lines[i].strip().startswith("[")), len(lines))
        hit = next((i for i in range(start + 1, end)
                    if lines[i].split("=", 1)[0].strip().lower() == key and not lines[i].lstrip().startswith(("#", ";"))), None)
        if hit is None:
            lines.insert(end, entry)
        else:
            lines[hit] = entry
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    _cache.clear()
