"""Small runtime helpers for nodes that run a model several times inside ONE node execution."""

import importlib
import logging

log = logging.getLogger("KUBA.regions")
_said = set()


def between_runs():
    """The cleanup ComfyUI runs after every node (execution.py, when dynamic VRAM / aimdo is on).

    A node that calls core Generate Text several times (one prompt enhance per clip) skips it between the calls; the
    second call then reuses the first run's recorded memory graph and aborts with a CUDA 'scatter gather index out of
    bounds' or 'index_copy_(): index out of bounds' assert (found 2026-09-29, 2026-10-16). Calling this after each run
    does what the node boundary would do. Nothing to do when dynamic VRAM is off; a step this ComfyUI does not have (it
    was renamed) is said once in the console, since the next text may then stop the server."""
    try:
        import comfy.memory_management as mem
    except ImportError:                                       # tests without ComfyUI, an old core
        return
    if not getattr(mem, "aimdo_enabled", False):
        return
    for module, name in (("comfy.model_prefetch", "cleanup_prefetch_queues"), ("comfy.model_management", "reset_cast_buffers"),
                         ("comfy_aimdo.model_vbar", "vbars_reset_watermark_limits")):
        try:
            getattr(importlib.import_module(module), name)()
        except Exception as e:  # noqa: BLE001
            if name not in _said:
                _said.add(name)
                log.warning("[KUBA] the memory clean-up between two runs lacks %s.%s (%s): several texts or clips in one "
                            "node may fail. Update the pack, or start ComfyUI with --disable-dynamic-vram.", module, name, e)
