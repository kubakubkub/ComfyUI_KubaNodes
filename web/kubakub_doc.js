// Shared by the director (kubakub_director.js) and the timeline (kubakub_master.js): how a clip runs in time, and what
// their documents keep. No page, no server: tests/test_director_doc.py runs it in node. No extension of its own.

// ---- a clip in time (= kubakub/director/media.py segments / source_time, checked by tests/test_master.py)
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
// one segment, normalised: {start, in, out, speed, length, fill, reverse} in seconds, for a file of `dur` seconds
export function segOf(c, dur) {
  const num = (k, d) => (typeof c?.[k] === "number" && Number.isFinite(c[k]) ? c[k] : d);
  const D = +dur || 0, tin = D ? Math.min(Math.max(num("in", 0), 0), Math.max(0, D - 1e-3)) : Math.max(num("in", 0), 0);
  let tout = num("out", -1); if (tout <= tin || (D && tout > D)) tout = D;
  const speed = clamp(num("speed", 1), 0.01, 100), natural = Math.max(1e-3, (tout - tin) / speed), len = num("length", -1);
  return { start: num("start", 0), in: tin, out: tout, speed, natural, length: len <= 0 ? natural : len,
    fill: c?.fill === "loop" ? "loop" : "hold", reverse: !!c?.reverse };
}
// seconds into the file at timeline time t, or null outside the segment. Held at the end = the last frame inside
// 'out', never the first one after it
export function srcTime(s, t) {
  if (!(s.start - 1e-9 <= t && t < s.start + s.length - 1e-9)) return null;
  let local = (t - s.start) * s.speed; const span = s.out - s.in;
  if (local >= span) local = s.fill === "loop" && span > 1e-9 ? local % span : Math.max(0, span - 1e-6);
  return s.reverse ? Math.max(s.in, s.out - local - 1e-6) : s.in + local;
}
// the last frame stands still here (the segment is longer than what it plays, and does not loop)
export const heldAt = (s, t) => s.fill !== "loop" && (t - s.start) * s.speed >= s.out - s.in;
export function mediaSegs(media, dur) {             // every segment of a video layer, sorted by start; i = its place in the list
  const raw = Array.isArray(media?.segments) && media.segments.length ? media.segments : [{}];
  return raw.filter(s => s && typeof s === "object").map((s, i) => ({ i, ...segOf(s, dur) })).sort((a, b) => a.start - b.start);
}
export function mediaTime(segs, t) {                // [segment, seconds into the file, held] or null (the later segment wins)
  for (let k = segs.length - 1; k >= 0; k--) { const ts = srcTime(segs[k], t); if (ts !== null) return [segs[k], ts, heldAt(segs[k], t)]; }
  return null;
}

// ---- the director's document
export const DOC_VERSION = 1;                       // a higher one is never opened, so never written over
// every setting of a layer that is saved. A new one goes in here, and is then saved, read, undone and duplicated
export const LAYER_KEYS = ["id", "name", "kind", "source", "visible", "opacity", "blend", "x", "y", "w", "h", "rotation", "flip_h", "flip_v",
  "clip", "clip_feather", "holes", "mask", "adjust", "action", "prompt", "denoise", "color", "size", "remove_bg", "light", "anim", "video", "media",
  "shape", "crop", "fx", "light_react", "height", "motion"];
const LIVE_KEYS = ["_rest", "_applied", "_off", "_extra"];        // the behaviours' bookkeeping, and settings this version does not know
const RENDER_KEYS = ["clip_field", "clip_mix", "stagger"];        // written into a frame's document by the render, never kept
const TIMELINE_KEYS = ["duration", "fps", "time", "markers", "audio", "beat", "snap", "clips", "h3"];
const DOC_KEYS = ["version", "made_with", "canvas", "layers", "dismissed", "timeline", "diffusion", "projection_mask", "tracks"];
export const deep = v => (v && typeof v === "object" ? structuredClone(v) : v);
// a layer of its own: no setting is shared with the original. frame: for one frame's picture (a repeated copy), where the
// keys, behaviours and segments are only read
export function copyLayer(L, frame = false) {
  const c = { ...L };
  for (const k of [...LAYER_KEYS, ...LIVE_KEYS]) if (c[k] && typeof c[k] === "object" && !(frame && ["anim", "motion", "media", "video"].includes(k))) c[k] = deep(c[k]);
  return c;
}
// the settings of a saved object that this version does not know -> {key: value} or null
const others = (o, known) => { const e = Object.entries(o || {}).filter(([k]) => !known.includes(k) && !k.startsWith("_")); return e.length ? Object.fromEntries(e) : null; };
export function readLayer(d) {                      // a saved layer -> its known settings, the unknown ones aside in _extra
  const extra = others(d, [...LAYER_KEYS, ...RENDER_KEYS]);
  const out = Object.fromEntries(LAYER_KEYS.filter(k => d[k] !== undefined).map(k => [k, d[k]]));
  return extra ? { ...out, _extra: deep(extra) } : out;
}
export const saveLayer = L => ({ ...Object.fromEntries(LAYER_KEYS.filter(k => L[k] !== undefined).map(k => [k, L[k]])), ...(L._extra || {}) });
export const extraOf = doc => others(doc, DOC_KEYS) || {};       // unknown settings of the document itself
export function readTimeline(T) {                   // a saved timeline, limits kept; what this version does not know stays in it
  T = T && typeof T === "object" ? T : {};
  const tl = { ...(others(T, TIMELINE_KEYS) || {}), duration: clamp(+T.duration || 10, 0.5, 3600), fps: clamp(Math.round(+T.fps || 25), 1, 120) };
  tl.time = clamp(+T.time || 0, 0, tl.duration);
  tl.markers = (Array.isArray(T.markers) ? T.markers : []).filter(q => q && Number.isFinite(+q.t)).map(({ anchor, ...q }) => ({ ...q, t: +q.t, name: String(q.name || ""), ...(anchor ? { anchor: true } : {}) }));
  tl.audio = T.audio?.file ? { ...T.audio, file: String(T.audio.file), offset: +T.audio.offset || 0, gain: Number.isFinite(+T.audio.gain) ? +T.audio.gain : 1 } : null;
  tl.beat = T.beat?.bpm > 0 ? { ...T.beat, bpm: +T.beat.bpm, phase: +T.beat.phase || 0 } : null;
  tl.snap = T.snap !== false;
  tl.clips = (Array.isArray(T.clips) ? T.clips : []).filter(c => c && Number.isFinite(+c.t_start) && Number.isFinite(+c.t_end))
    .map((c, i) => ({ ...c, id: String(c.id || "c" + (i + 1)), t_start: +c.t_start, t_end: +c.t_end, mode: c.mode === "reference" ? "reference" : "keyframes",
      prompt: String(c.prompt || ""), audio: String(c.audio || ""), refs: Array.isArray(c.refs) ? c.refs.map(String) : [], raw: !!c.raw, on: c.on !== false }));
  tl.h3 = Object.assign({ look: "", camera: "", avoid: "", audio: "" }, T.h3 && typeof T.h3 === "object" ? T.h3 : {});
  return deep(tl);
}
// the number the next new layer gets: above every number in use, so an id is never given twice
export const nextUid = layers => 1 + Math.max(0, ...layers.map(l => +(String(l.id).match(/\d+$/) || [0])[0]));

// ---- documents of another version
export function checkVersion(doc, what) {           // throws for a document of a later format
  if (+doc?.version > DOC_VERSION) throw Object.assign(new Error(`${what} was saved by a newer kubakub nodes${doc.made_with ? " (" + doc.made_with + ")" : ""}: update the pack to open it. Nothing in it was changed`), { newer: true });
}
export function unknownIn(doc) {                    // the names of settings this version keeps but does not show
  const out = Object.keys(extraOf(doc));
  for (const L of Array.isArray(doc?.layers) ? doc.layers : []) if (L && typeof L === "object") { const e = others(L, [...LAYER_KEYS, ...RENDER_KEYS]); if (e) out.push(`${L.name || L.id}: ${Object.keys(e).join(", ")}`); }
  const t = others(doc?.timeline, TIMELINE_KEYS); if (t) out.push("timeline: " + Object.keys(t).join(", "));
  return out;
}
export function unknownNote(doc) {                  // "" or a line for the user
  const u = unknownIn(doc); if (!u.length) return "";
  return `${doc.made_with ? `made with kubakub nodes ${doc.made_with}: ` : ""}settings this version does not know are kept, but not shown (${u.slice(0, 3).join(" · ")}${u.length > 3 ? " …" : ""})`;
}
