"""
What a director document holds, for the version that reads it. The window (web/kubakub_doc.js LAYER_KEYS) keeps
settings it does not know and writes them back; the render cannot show them and says so. tests/test_director_doc.py
checks that both lists are the same.
"""

VERSION = 1
LAYER_KEYS = frozenset((
    "id", "name", "kind", "source", "visible", "opacity", "blend", "x", "y", "w", "h", "rotation", "flip_h", "flip_v", "clip",
    "clip_feather", "holes", "mask", "adjust", "action", "prompt", "denoise", "color", "size", "remove_bg", "light", "anim",
    "video", "media", "shape", "crop", "fx", "light_react", "height", "motion"))
RENDER_KEYS = frozenset(("clip_field", "clip_mix", "stagger"))                 # written into a frame's document by the render


def check(doc) -> list[str]:
    """Report lines about settings this version does not know. A document of a later format raises ValueError."""
    if not isinstance(doc, dict):
        return []
    made = f" ({doc['made_with']})" if isinstance(doc.get("made_with"), str) else ""
    v = doc.get("version")
    if isinstance(v, (int, float)) and v > VERSION:
        raise ValueError(f"kubakub director: this composition was saved by a newer version of kubakub nodes{made}: update the pack to use it")
    out = []
    for L in doc.get("layers") if isinstance(doc.get("layers"), list) else []:
        odd = sorted(str(k) for k in L if k not in LAYER_KEYS and k not in RENDER_KEYS and not str(k).startswith("_")) if isinstance(L, dict) else []
        if odd:
            out.append(f"{L.get('name') or L.get('id')}: this version does not know {', '.join(odd)}{made}, kept but not rendered")
    return out
