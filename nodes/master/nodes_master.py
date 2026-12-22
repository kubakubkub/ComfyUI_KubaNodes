"""
nodes_master.py

The master timeline (web/kubakub_master.js, the "kubakub timeline" tab of ComfyUI's bottom panel): its render node and
its routes. Preview copies of videos come from the director's own route (/kubakub/director/media), which also reads
'output:<name>' sources.

kubakub timeline render: the whole show at the project size x scale and fps -> frames, fps, audio (into kubakub
export video / frames for a delivery file). The panel keeps the show in the node's hidden 'timeline' widget; the
directors on the timeline are rendered from their 'director' outputs connected to it.

    GET  /kubakub/master/outputs           {files: videos, images and sounds in output/, newest first (a numbered
                                           sequence = one entry with "frames"), total: how many there are}
    GET  /kubakub/master/version           {version} of this pack (written into the shows and compositions that are saved)
    POST /kubakub/master/upload            multipart "file" -> input/kuba_director/<name> (streamed, so videos bigger
                                           than ComfyUI's upload limit work too); an optional "folder" field before it
                                           -> input/kuba_director/<folder>/<name> (a folder dropped on the shelf)
    POST /kubakub/master/wave              {source} -> {duration, rate, peaks}: the sound of a clip as a waveform
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid

import folder_paths
import numpy as np
import torch
from comfy_api.latest import io
import cv2

from ...kubakub import master as ms
from ...kubakub import master_render as mr
from ...kubakub.director import media as md
from ...kubakub.io_types import DirectorType
from ...kubakub.director import export as exm
from ..director.nodes_director import _export_dir, sequence_frames, sequence_size, sequence_stream

log = logging.getLogger("KUBA.master")

UPLOAD_SUB = "kuba_director"       # the director's import folder: a file dropped on either lands in the same place


def pack_version():
    """The version in pyproject.toml ('' when it cannot be read): the windows write it into what they save."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pyproject.toml"), encoding="utf-8") as f:
            m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', f.read())
        return m[1] if m else ""
    except OSError:
        return ""


_WAVES = {}                       # (path, mtime, size) -> the answer of /wave (a few files, small lists)


def _wave(path):
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    if key not in _WAVES:
        sr = 2000
        res = md._run([md.ffmpeg_exe(), "-v", "error", *md.source(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"])
        mono = md.audio_floats(res, path)              # a sound that cannot be read is an error, never kept as silence
        while len(_WAVES) >= 64:
            _WAVES.pop(next(iter(_WAVES)))
        _WAVES[key] = {"duration": round(mono.size / sr, 4), "rate": ms.WAVE_RATE, "peaks": ms.peaks(mono, sr)}
    return _WAVES[key]


def _register_routes():
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:  # noqa: BLE001  (tests / no server)
        return

    async def outputs(request):
        import asyncio
        return web.json_response(await asyncio.get_running_loop().run_in_executor(
            None, ms.media_list, folder_paths.get_output_directory()))

    async def version(request):
        return web.json_response({"version": pack_version()})

    async def upload(request):
        import asyncio
        try:
            reader = await request.multipart()
            field, sub = await reader.next(), ""
            while field is not None and field.name != "file":
                if field.name == "folder":              # the shelf: a dropped folder keeps its files together
                    sub = ms.safe_folder(await field.text())
                field = await reader.next()
            name = ms.safe_name(field.filename if field is not None else "")
            if not name:
                return web.json_response({"error": "not a video, picture or sound the timeline can use"}, status=400)
            rel = f"{UPLOAD_SUB}/{sub}" if sub else UPLOAD_SUB
            folder = os.path.join(folder_paths.get_input_directory(), *rel.split("/"))
            os.makedirs(folder, exist_ok=True)
            tmp = os.path.join(folder, f".upload_{uuid.uuid4().hex}.part")
            try:
                with open(tmp, "wb") as f:
                    while chunk := await field.read_chunk(1 << 20):
                        f.write(chunk)
                same = os.path.isfile(os.path.join(folder, name)) and await asyncio.get_running_loop().run_in_executor(
                    None, ms.same_file, tmp, os.path.join(folder, name))
                if not same:                            # the same file dropped again is reused, never copied twice
                    name = ms.free_name(folder, name)
                    os.replace(tmp, os.path.join(folder, name))
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
            return web.json_response({"name": f"{rel}/{name}", "kind": ms.kind_of(name)})
        except Exception as e:  # noqa: BLE001
            log.exception("[KUBA master] upload failed")
            return web.json_response({"error": str(e).splitlines()[0]}, status=500)

    async def wave(request):
        import asyncio
        try:
            src = str((await request.json()).get("source") or "")
            path = ms.resolve(src, folder_paths.get_input_directory(), folder_paths.get_output_directory())
            if not path or ms.kind_of(path) not in ("video", "audio"):
                return web.json_response({"error": "not found: " + src.split(":", 1)[-1]}, status=404)
            return web.json_response(await asyncio.get_running_loop().run_in_executor(None, _wave, path))
        except Exception as e:  # noqa: BLE001
            log.exception("[KUBA master] waveform failed")
            return web.json_response({"error": str(e).splitlines()[0]}, status=500)

    try:
        PromptServer.instance.routes.post("/kubakub/master/wave")(wave)
        PromptServer.instance.routes.get("/kubakub/master/outputs")(outputs)
        PromptServer.instance.routes.get("/kubakub/master/version")(version)
        PromptServer.instance.routes.post("/kubakub/master/upload")(upload)
    except (AttributeError, RuntimeError) as e:
        log.warning("[KUBA master] routes not registered: %s", e)


_register_routes()


def show_of(timeline, extra_pnginfo=None):
    """The show: the node's 'timeline' text (written by the panel when queued), else the one saved in the workflow."""
    try:
        d = json.loads(timeline) if timeline else None
    except ValueError:
        d = None
    if isinstance(d, dict) and d.get("tracks") is not None:
        return d
    try:
        d = (extra_pnginfo or {}).get("workflow", {}).get("extra", {}).get("kubakub_master")
    except AttributeError:
        d = None
    return d if isinstance(d, dict) else None


class DirectorFrames:
    """A director's frames, rendered when the show gets there (sequence_stream) and dropped behind it: .shape and
    .span(a, b) as master_render reads them. Pieces that follow each other in the director go on with one render."""

    def __init__(self, shape, stream):
        self.shape, self.stream, self.runs = shape, stream, []      # runs: [generator, number of its first held frame, held frames]

    def span(self, a, b):
        ready = [r for r in self.runs if r[1] <= a]
        run = max(ready, key=lambda r: r[1] + len(r[2])) if ready else None
        if run is None:
            run = [self.stream(a), a, []]
            self.runs.append(run)
        while run[1] < a or run[1] + len(run[2]) < b:
            if run[2] and run[1] < a:                               # behind the show
                run[2].pop(0)
                run[1] += 1
                continue
            got = next(run[0], None)
            if got is None:
                raise RuntimeError(f"kubakub timeline render: a director ended at its frame {run[1] + len(run[2])} of {self.shape[0]}")
            run[2].append(got)
        return run[2][:b - a]

    def close(self):
        for r in self.runs:
            r[0].close()
        self.runs = []


def _free_ram():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        return None


STILLS = 24                        # an export hands on this many small pictures of the show, not every frame
_SKIPPED = {}                      # what an unconnected node would have rendered -> how often it did not


def _skip_key(timeline, scale):
    return hashlib.sha1(f"{scale}|{timeline}".encode("utf-8", "replace")).hexdigest()


class KUBA_MasterRender(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KUBA_MasterRender",
            display_name="kubakub timeline render",
            category="kubakub/2d/director",
            search_aliases=["master timeline", "edit", "sequence", "show", "montage"],
            description=(
                "Renders the whole show of the kubakub timeline (bottom panel) at the project size x scale and the "
                "project fps: every director on it, rendered clips, pictures and sounds, cut, trimmed and sped up as on "
                "the timeline. Connect the 'director' output of every director that is on the timeline. For a file: "
                "choose an export here (any length, frame by frame), or take the frames into kubakub export video / frames."),
            is_output_node=True,                             # an export runs with nothing connected behind it
            inputs=[
                io.Autogrow.Input("directors", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=DirectorType.Input("director", tooltip="The 'director' output of a kubakub director on the timeline."),
                    prefix="director_", min=0, max=16)),
                io.Float.Input("scale", default=0.5, min=0.1, max=1.0, step=0.05,
                               tooltip="Size of the frames and of the export: 1 = the project size (memory without an export: "
                                       "frames x width x height x 12 bytes)."),
                io.String.Input("timeline", default="", tooltip="The show, written here by the kubakub timeline panel "
                                                                "(hidden; empty = the one saved in the workflow)."),
                io.Autogrow.Input("clips", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Video.Input("clip", tooltip="The video output of a node whose saved clip is on the timeline "
                                                         "(e.g. Save Video after an LTX node): the show is rendered after "
                                                         "it, so a clip made in the same run is there."),
                    prefix="clip_", min=0, max=16)),
                io.Combo.Input("export", options=["none", *exm.FORMATS], default="none", optional=True,
                               tooltip="Write the show into a file, frame by frame, at any length (it never has to fit into "
                                       "memory): PNG sequence 8/16 bit, ProRes 4444 / 422 HQ, H.264 (4:2:0 8 bit or 4:4:4 10 "
                                       "bit), H.265 10 bit, or a small preview. Rec.709 tagged, with the show's sound, into "
                                       "output/kubakub_director/<name>_<time>/. The frames output is then a few small "
                                       "pictures of the show. Set scale to 1 for a delivery. none: every frame goes out."),
                io.String.Input("export_name", default="show", optional=True, tooltip="Name of the export folder and files."),
            ],
            outputs=[
                io.Image.Output("frames", tooltip="Every frame of the show (with an export: a few small pictures of it, the show is in the file)."),
                io.Float.Output("fps", tooltip="The project's frames per second."),
                io.Audio.Output("audio", tooltip="The show's sound: the clips' and the directors' sound mixed."),
                io.Int.Output("frame_count", tooltip="Frames of the show (its length x fps)."),
                io.String.Output("report", tooltip="What was rendered, what was left out and why, and the exported files."),
            ],
            hidden=[io.Hidden.extra_pnginfo, io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, scale=0.5, timeline="", **_):
        """The files on the timeline (name, size, time): one that was saved again under its name renders again."""
        inp, outp, out = folder_paths.get_input_directory(), folder_paths.get_output_directory(), []
        for m in (show_of(timeline) or {}).get("media") or []:
            src = str(m.get("source") or "") if isinstance(m, dict) else ""
            try:
                st = os.stat(ms.resolve(src, inp, outp) or "")
                out.append(f"{src}|{st.st_size}|{st.st_mtime_ns}")
            except (OSError, ValueError):
                out.append(f"{src}|missing")
        return "\n".join([*sorted(out), str(_SKIPPED.get(_skip_key(timeline, scale), 0))])

    @classmethod
    def execute(cls, scale, timeline="", directors=None, clips=None, export="none", export_name="show") -> io.NodeOutput:
        # clips only set the order (the files are read from the timeline's sources, after the nodes that save them)
        hid = getattr(cls, "hidden", None)
        doc = show_of(timeline, getattr(hid, "extra_pnginfo", None))
        if doc is None:
            raise ValueError("kubakub timeline render: no show yet - open the kubakub timeline tab of the bottom panel, "
                             "put something on it, and queue again")
        if isinstance(doc.get("version"), (int, float)) and doc["version"] > 1:
            raise ValueError("kubakub timeline render: this show was saved by a newer version of kubakub nodes"
                             + (f" ({doc['made_with']})" if doc.get("made_with") else "") + ": update the pack to render it")
        inp, outp = folder_paths.get_input_directory(), folder_paths.get_output_directory()
        export = export or "none"
        prompt, uid = getattr(hid, "prompt", None), getattr(hid, "unique_id", None)
        if export == "none" and isinstance(prompt, dict) and uid is not None and not any(
                isinstance(v, list) and len(v) == 2 and str(v[0]) == str(uid)
                for n in prompt.values() if isinstance(n, dict) for v in (n.get("inputs") or {}).values()):
            key = _skip_key(timeline, scale)                # asked again next time: something may be connected then
            _SKIPPED[key] = _SKIPPED.get(key, 0) + 1
            report = "not rendered: nothing takes the frames. Connect them, or choose an export"
            log.info("[KUBA timeline render] %s", report)
            return io.NodeOutput(torch.zeros((1, 16, 16, 3)), 25.0, {"waveform": torch.zeros((1, 2, 1)), "sample_rate": mr.SR}, 0, report)
        states = {}
        for S in (directors or {}).values():
            if S is not None and getattr(S, "uid", ""):
                states[str(S.uid)] = S
        done, streams, told, uses = {}, [], [], mr.director_uses(doc)
        N, ow, oh, _ = mr.show_size(doc, float(scale))
        room, show_bytes = _free_ram(), N * ow * oh * 12
        if export == "none" and room is not None and show_bytes > 0.9 * room:
            raise ValueError(f"kubakub timeline render: all {N} frames at {ow}x{oh} need about {show_bytes / 2 ** 30:.0f} GB of "
                             f"RAM, {room / 2 ** 30:.0f} GB are free. Lower scale, or choose an export: it writes the show "
                             "frame by frame and has no such limit")

        def director(node_id, w, h):
            S = states.get(str(node_id))
            if str(node_id) in uses:
                uses.remove(str(node_id))
            if S is None:
                return None
            if not S.doc:                                   # nothing applied yet: its still
                return S.still, float(S.fps), S.audio
            dscale = min(1.0, max(0.05, max(w / S.W, h / S.H)))
            key = (str(node_id), round(dscale, 4))          # a director on the timeline twice at one size: rendered once
            if key not in done:
                shape = sequence_size(S, dscale)
                held = sum(int(np.prod(v.shape)) * 4 for v in done.values() if not isinstance(v, DirectorFrames))
                if export != "none" or (room is not None and show_bytes + held + int(np.prod(shape)) * 4 > 0.8 * room):
                    if export == "none":
                        told.append(f"director node {node_id}: rendered frame by frame, there is no room to keep all its frames")
                    done[key] = DirectorFrames(shape, lambda first, S=S, dscale=dscale: sequence_stream(S, dscale, first))
                    streams.append(done[key])
                else:
                    done[key] = sequence_frames(S.doc, S.base, S.sources, S.labels, S.table, S.scene, S.W, S.H, dscale,
                                                False, S.pmask)[0]
            got = done[key]
            if str(node_id) not in uses:                    # its last piece: not held any longer than that is drawn
                for k in [k for k in done if k[0] == str(node_id)]:
                    del done[k]
            return got, float(S.fps), S.audio

        out, stills = {}, []

        def open_file(w, h, fps, sound):
            import comfy.model_management
            out_dir, name = _export_dir(str(export_name or "show"))
            wr = out["writer"] = exm.Writer(export, out_dir, name, w, h, fps, audio=sound, sr=mr.SR)
            out["dir"], pick = out_dir, {round(i * (N - 1) / max(1, min(STILLS, N) - 1)) for i in range(min(STILLS, N))}
            small = min(1.0, 960 / max(w, h))

            def write(frame):
                comfy.model_management.throw_exception_if_processing_interrupted()
                i = out["n"] = out.get("n", -1) + 1
                if i in pick:
                    stills.append(cv2.resize(frame, (max(1, round(w * small)), max(1, round(h * small))), interpolation=cv2.INTER_AREA)
                                  if small < 1 else frame.copy())
                wr.write(frame)
            return write

        try:
            frames, sound, fps, lines = mr.render(doc, float(scale), lambda src: ms.resolve(src, inp, outp), director,
                                                  writer=open_file if export != "none" else None)
        except BaseException:
            if "writer" in out:                             # ends the encoder; what is unfinished is not left as a file
                try:
                    getattr(out["writer"], "abort", out["writer"].close)()
                except Exception as e:  # noqa: BLE001      (the first error is the one to show)
                    log.warning("[KUBA timeline render] export: %s", e)
            raise
        finally:
            for s in streams:
                s.close()
        lines += told
        if export != "none":
            files = out["writer"].close()
            frames = np.stack(stills)
            lines += [f"export {exm.FORMATS[export]['label']}: {', '.join(os.path.basename(f) for f in files)} in {out['dir']}",
                      f"frames output: {len(stills)} small pictures spread over the show, all {N} frames are in the export"]
        report = "\n".join(lines)
        log.info("[KUBA timeline render] %s", report.replace("\n", "\n    "))
        audio = {"waveform": torch.from_numpy(sound)[None], "sample_rate": mr.SR}
        return io.NodeOutput(torch.from_numpy(frames), float(fps), audio, N, report)


NODE_CLASS_MAPPINGS = {"KUBA_MasterRender": KUBA_MasterRender}
NODE_DISPLAY_NAME_MAPPINGS = {"KUBA_MasterRender": "kubakub timeline render"}
