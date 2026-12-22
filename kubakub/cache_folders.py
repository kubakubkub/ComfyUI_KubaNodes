"""
cache_folders.py

Where the pack keeps what it can make again (setting cache_folder in kubakub.ini) and the one size limit over all of it
(cache_gb): scene exports, ID passes, relit frames and walkthrough views in kuba_scene3d, tracks in kuba_tracks.
No ComfyUI import: the caller passes its temp and user folder.
"""

from __future__ import annotations

import os

from . import save_paths

SCENES, TRACKS = "kuba_scene3d", "kuba_tracks"


def base(kst, temp_dir, user_dir, lasting=False):
    """The folder the caches live in: cache_folder ('temp' = ComfyUI's temp, emptied at every start), else
    kubakub_cache in ComfyUI's user directory. lasting: for what must survive a restart: 'temp' then still means the
    user directory."""
    env = kst.get("cache_folder", "").strip()
    if env.lower() in ("temp", "off", "0"):
        if not lasting:
            return temp_dir
        env = ""
    return save_paths.typed(env) if env else os.path.join(user_dir, "kubakub_cache")


def cap_bytes(kst):
    return int(kst.number("cache_gb", 20) * 2 ** 30)


def purge(kst, folder):
    """Keep all caches in `folder` together under cache_gb, least used first (in the background)."""
    from .scene3d import bridge
    bridge.maybe_purge([os.path.join(folder, n) for n in (SCENES, TRACKS)], cap_bytes(kst))
