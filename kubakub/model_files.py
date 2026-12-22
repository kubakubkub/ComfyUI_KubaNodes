"""
model_files.py

Opens a 3D file for trimesh. The material and texture files it names are read only from the folder the model lies in
(and the folders below), and pictures and .mtl files also from a folder beside it (../textures/wall.png, as many
programs export): a model from someone else can name any file or server there.
"""

from __future__ import annotations

import logging
import os
import re

from . import save_paths

log = logging.getLogger("KUBA.scene3d")
BESIDE = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".tga", ".bmp", ".webp", ".mtl")


def _beside(root, name):
    """../textures/wall.png: a picture or .mtl in a folder next to the model's own, or None."""
    n = name.replace("\\", "/")
    if not re.match(r"\.\./[^./][^/:]*/", n) or not n.lower().endswith(BESIDE):
        return None
    folder, rest = n[3:].split("/", 1)
    return save_paths.inside(os.path.join(os.path.dirname(root), folder), rest)


def _folder_of(root, source, refused):
    from trimesh import resolvers

    class ModelFolder(resolvers.Resolver):
        """What trimesh asks for a name found in the model file."""

        def __init__(self):
            self.parent, self.file_name = root, os.path.basename(source)

        def get(self, name):
            name = str(name).strip()
            # as written; else the file of that name beside the model (what trimesh itself falls back to)
            path = save_paths.inside(root, name.lstrip("/\\") if not save_paths.is_network(name) else "") or \
                save_paths.inside(root, name.replace("\\", "/").rsplit("/", 1)[-1]) or _beside(root, name)
            if not path:
                if name not in refused:
                    refused.append(name)
                raise FileNotFoundError(f"{name} is not in the model's folder")
            with open(path, "rb") as f:
                return f.read()

        def keys(self):
            return [os.path.relpath(os.path.join(d, f), root) for d, _, files in os.walk(root) for f in files]

        def namespaced(self, namespace):
            raise NotImplementedError("not used by the formats read here")

        def write(self, name, data):
            raise NotImplementedError("a model is only read here")

    return ModelFolder()


def load(path, **kw):
    """trimesh.load(path, **kw) with the rule above."""
    import trimesh
    refused = []
    root = os.path.dirname(os.path.abspath(path))
    out = trimesh.load(path, resolver=_folder_of(root, path, refused), **kw)
    if refused:
        out.kuba_left_out = refused                        # not in .metadata: that is written into a saved .glb
        log.warning("[KUBA scene3d] %s", left_out(out)[0])
    return out


def left_out(loaded):
    """[one line for the report] when files the model names were not read, else []."""
    names = getattr(loaded, "kuba_left_out", None) or []
    return [f"not found in the model's folder, so left out: {', '.join(names[:5])}{' ...' if len(names) > 5 else ''}. Put material and texture files beside the "
            "model (or in a folder below it) and export it again."] if names else []
