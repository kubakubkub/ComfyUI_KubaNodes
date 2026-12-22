// The director's own logic in node, from the real web modules (tests/test_director_doc.py copies them and passes the
// fixture): what its document keeps, what an undo step brings back, and its twins of the Python side.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [, , dir, fixture] = process.argv, fx = JSON.parse(readFileSync(fixture, "utf8"));
let bad = 0;
const check = (name, ok, extra = "") => { console.log(ok ? "ok  " : "FAIL", name, ok ? "" : (typeof extra === "string" ? extra : JSON.stringify(extra))); if (!ok) bad++; };

// a page that remembers nothing: enough for the modules to load and for a window without its DOM
const ctx = () => ({ save() {}, restore() {}, clearRect() {}, fillRect() {}, drawImage() {}, beginPath() {}, rect() {}, clip() {}, fill() {}, stroke() {}, translate() {}, rotate() {}, scale() {},
  putImageData(im) { this.im = im; }, getImageData: () => ({ data: new Uint8ClampedArray(4) }), createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }) });
const el = tag => ({ tagName: tag, style: {}, dataset: {}, classList: { add() {}, remove() {}, toggle() {} }, append() {}, appendChild() {}, remove() {}, setAttribute() {}, addEventListener() {},
  querySelector: () => null, querySelectorAll: () => [], getContext() { return (this._c ||= Object.assign(ctx(), { canvas: this })); } });
globalThis.document = { createElement: el, createElementNS: (n, t) => el(t), head: el("head"), body: el("body"), addEventListener() {}, querySelector: () => null, getElementById: () => null };
globalThis.window = globalThis; globalThis.addEventListener ||= () => {}; globalThis.removeEventListener ||= () => {};
globalThis.HTMLVideoElement = class {}; globalThis.location = { href: "http://127.0.0.1:8188/", origin: "http://127.0.0.1:8188" };
globalThis.requestAnimationFrame = () => 0; globalThis.cancelAnimationFrame = () => {};

const { Director, FX_DEF, analyzeBeats } = await import(pathToFileURL(dir + "/kubakub_director.js"));
const doc = await import(pathToFileURL(dir + "/kubakub_doc.js"));

const quiet = ["scheduleDraft", "refresh", "draw", "drawNow", "drawTimeline", "fillTl", "syncVideos", "loadAudio", "loadPm", "stopAudio", "renderClips", "renderDiffPop", "fillRanges", "busy"];
const calls = {};
function open() {
  const d = new Director({ widgets: [] }, { canvas: [400, 200], proxy_scale: 0.5, inputs: [], views: {}, regions: [], groups: [] });
  for (const k of quiet) d[k] = (...a) => { calls[k] = (calls[k] || 0) + 1; };
  return d;
}
const sorted = v => (Array.isArray(v) ? v.map(sorted) : v && typeof v === "object" ? Object.fromEntries(Object.keys(v).sort().map(k => [k, sorted(v[k])])) : v);
const text = d => JSON.stringify(sorted(d.serialize()));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// ---- 1. saved and read again: every setting comes back, also the ones this version does not know
const D = open(); await D.loadDocument(structuredClone(fx.doc));
const out = D.serialize(), lay = id => out.layers.find(l => l.id === id);
check("unknown settings are written back", out.mood === "warm" && out.timeline.swing === 0.3 && same(lay("L3").sparkle, { a: [1, 2] }), out);
check("... and are named for the user", /mood/.test(doc.unknownNote(fx.doc)) && /sparkle/.test(doc.unknownNote(fx.doc)) && /9\.9\.9/.test(doc.unknownNote(fx.doc)), doc.unknownNote(fx.doc));
check("a plain document has nothing to note", doc.unknownNote({ version: 1, made_with: "0.7", layers: [{ id: "a", kind: "paint", clip_field: {} }], timeline: { fps: 25 } }) === "");
for (const L of fx.doc.layers) for (const [k, v] of Object.entries(L)) if (!same(lay(L.id)?.[k], v)) check(`layer ${L.id} keeps ${k}`, false, [v, lay(L.id)?.[k]]);
check("clips, h3 texts and sound come back", out.timeline.clips[0].prompt === "smoke" && out.timeline.h3.look === "stone" && out.timeline.audio.offset === 1.5 && out.timeline.beat.bpm === 98, out.timeline);
D.madeWith = "0.7.7"; check("saved with the version that made it", D.serialize().made_with === "0.7.7" && D.serialize().version === doc.DOC_VERSION);
let why = ""; const E0 = open(); try { await E0.loadDocument({ version: 2, made_with: "9.9.9", layers: [] }); } catch (e) { why = e.message; }
check("a later format is refused, not half read", /newer/.test(why) && E0.layers === undefined, why);

// ---- 2. a copy shares nothing with its original
const L3 = D.layers.find(l => l.id === "L3"); D.sel = D.layers.indexOf(L3);
const c = doc.copyLayer(L3); let shared = doc.LAYER_KEYS.filter(k => L3[k] && typeof L3[k] === "object" && L3[k] === c[k]);
check("a copied layer shares no setting", shared.length === 0 && c._extra !== L3._extra, shared);

// ---- 3. undo brings back the whole document
const before = text(D);
D.snap();
D.tl.clips[0].prompt = "fire"; D.tl.clips.push({ id: "c9", t_start: 0, t_end: 1 }); D.tl.h3.look = "glass"; D.tl.beat.bpm = 140; D.tl.snap = false; D.tl.audio.gain = 0.2; D.diff.steps = 77; D.diff.loras = [{ name: "x", strength: 1 }];
L3.crop.x0 = 0.4; L3.motion[0].amount = 9; L3._extra.sparkle.a.push(3);
const after = text(D);
D.doUndo(); check("undo: clips, h3, beat, snap, sound, diffusion, layers", text(D) === before, [before, text(D)]);
D.doRedo(); check("redo: all of it again", text(D) === after);
D.doUndo();
const first = text(D), n = calls.loadAudio || 0;
await D.useDocument({ version: 1, odd: 1, layers: [{ id: "L1", kind: "paint", name: "other" }], timeline: { duration: 3, fps: 50, clips: [{ id: "z", t_start: 0, t_end: 1, prompt: "other" }], audio: { file: "b.wav" } }, diffusion: { steps: 3 } });
check("another file replaces everything", D.tl.fps === 50 && D.tl.clips[0].id === "z" && D.serialize().odd === 1 && D.serialize().mood === undefined);
D.doUndo(); D.tl.time = 2;                                // (the playhead is not part of a step)
check("open a file, undo: one document, not two mixed", text(D) === first, [first, text(D)]);
check("... and its sound is read again", (calls.loadAudio || 0) >= n + 2);

// ---- 4. ids are never given twice after an undo
const U = open(); await U.loadDocument({ version: 1, layers: [{ id: "L7", kind: "paint", name: "a" }] });
U.snap(); U.layers = U.layers.filter(l => l.kind === "base"); await U.useDocument({ version: 1, layers: [] }); U.uid = 1;
U.doUndo(); U.doUndo(); check("a new layer after undo gets a free id", U.layers.some(l => l.id === "L7") && U.uid > 7, U.uid);

// ---- 5. what a light's preview depends on
const K = open(); await K.loadDocument({ version: 1, layers: [
  { id: "S", kind: "shape", name: "s", x: 10, y: 10, w: 50, h: 50, color: "#ff0000", shape: { type: "rect", feather: 0 } }, { id: "base", kind: "base", name: "base" }] });
const S = K.layers[0], key = () => JSON.stringify(K.pixDeps(S)), k0 = key(), stale = [];
for (const [name, edit, undo] of [["shape", () => (S.shape.feather = 9), () => (S.shape.feather = 0)], ["fx", () => (S.fx = { blur: 5 }), () => delete S.fx], ["colour", () => (S.color = "#00ff00"), () => (S.color = "#ff0000")],
  ["crop", () => (S.crop = { x0: 0.5 }), () => delete S.crop], ["height", () => (S.height = { value: 1 }), () => delete S.height], ["clip feather", () => (S.clip_feather = 4), () => (S.clip_feather = 0)],
  ["light on it", () => (S.light_react = { light: "any", amount: 1 }), () => delete S.light_react]]) { edit(); if (key() === k0) stale.push(name); undo(); }
S.vinfo = { duration: 4, fps: 25 }; S.media = { segments: [{ in: 0 }] }; const v0 = key(); K.tl.time = 1; if (key() === v0) stale.push("video frame"); delete S.vinfo; delete S.media; K.tl.time = 0;
S.shape.code = "void main(){}"; const s0 = key(); K.tl.time = 1; if (key() === s0) stale.push("shader time");
check("a light's preview goes stale with every change of a glowing layer", stale.length === 0, stale);

// ---- 6. a layer used as a mask gives what it looks like: height, effects, grain and light included
const M = open(); await M.loadDocument({ version: 1, layers: [
  { id: "A", kind: "shape", name: "a", w: 50, h: 50, mask: { by: "below", mode: "brightness" }, shape: { type: "rect" } },
  { id: "B", kind: "image", name: "b", source: "", w: 50, h: 50, fx: { blur: 8, grain: 0.5 }, height: { value: 1 }, light_react: { light: "any", amount: 1 } }, { id: "base", kind: "base", name: "base" }] });
const steps = []; M.applyHeight = (g, L) => steps.push("height " + L.id); M.applyGrain = () => steps.push("grain"); M.applyShade = (g, L) => steps.push("light " + L.id); M.fxFilter = L => (L.fx?.blur ? (steps.push("blur " + L.id), "blur(4px)") : "");
M.drawContent = (g, L) => steps.push("draw " + L.id);
M.composite(M.comp, [0]); check("mask by a layer with effects = its finished picture", same(steps.slice(0, 5), ["draw B", "blur B", "height B", "grain", "light B"]) && steps[5] === "draw A", steps);

// ---- 6b. the size the window works at, and what a clean up must not touch
check("the window says when its preview is smaller", D.sizeNote().includes("50 %") && (() => { const F = open(); F.k = 1; return F.sizeNote() === ""; })());
{ const C = open(); await C.loadDocument({ version: 1, layers: [{ id: "L1", kind: "paint", name: "now", source: "file:kuba_director/paint_aaaaaaaa.png" }] });
  C.snap(); C.layers[0].source = "file:kuba_director/paint_bbbbbbbb.png"; const t = C.openText();
  check("clean up: the open composition and its undo steps count as used", t.includes("paint_aaaaaaaa") && t.includes("paint_bbbbbbbb")); }

// ---- 7. twins of the Python side
check("effect defaults = fx.py", same(Object.fromEntries(Object.entries(FX_DEF).sort()), Object.fromEntries(Object.entries(fx.fx).sort())), [FX_DEF, fx.fx]);
const rig = M.rigDefaults({}), off = Object.entries(fx.rig).filter(([k, v]) => rig[k] !== v); check("light rig defaults = scene_view.py", off.length === 0, off);
for (const b of fx.beats) { const r = analyzeBeats(Float32Array.from(b.x), b.sr);
  check(`beats = sound.py (${b.name})`, b.want === null ? r === null : r && Math.abs(r.bpm - b.want.bpm) < 0.11 && Math.abs(r.phase - b.want.phase) < 0.011, [r, b.want]); }
const wrong = [];
for (const m of fx.media) for (const [t, want] of m.at) { const got = doc.mediaTime(doc.mediaSegs(m.media, m.dur), t); if ((got === null) !== (want === null) || (got && Math.abs(got[1] - want) > 1.5e-6)) wrong.push([m.media, t, got?.[1], want]); }
check(`segments in time = media.py (${fx.media.length} layers)`, wrong.length === 0, wrong.slice(0, 4));
check("held: the last frame of the piece", doc.mediaTime(doc.mediaSegs({ segments: [{ in: 1, out: 3, length: 9 }] }, 8), 6)[1] < 3);
check("the lists of layer settings agree (kubakub/director/doc.py)", same([...doc.LAYER_KEYS].sort(), fx.layer_keys), doc.LAYER_KEYS.filter(k => !fx.layer_keys.includes(k)));
process.exit(bad ? 1 : 0);
