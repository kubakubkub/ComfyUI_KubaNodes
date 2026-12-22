// Values as they come in a workflow, a tracks file or a composition, with a quote and a tag in every one of them:
// nothing the panels write as HTML may hold that quote or tag as it is. Run by tests/test_web_safe.py (a copy of web/
// with ComfyUI's app / api replaced); argv[2] = a JSON file with the nodes' defaults, prints the looks as read.
import { readFileSync } from "fs";
const IN = JSON.parse(readFileSync(process.argv[2], "utf8"));
const EVIL = `EV"'><evil a=1>`, LOOSE = /EV"|EV&quot;'|<evil/;
const sinks = []; let who = ""; const err0 = console.error; console.error = (...a) => { if (!String(a[0]).startsWith("[kubakub")) err0(...a); };   // the panels' own notes: no pictures here
// ---- just enough of a page: every innerHTML that is written is kept
const any = new Proxy(function () {}, { get: (t, k) => k === Symbol.toPrimitive ? () => 1 : k === Symbol.iterator ? function* () {} : k === "length" ? 0 : any, apply: () => any, construct: () => any, set: () => true });
class El {
  constructor(tag = "div") { this.tagName = tag; this.style = {}; this.dataset = {}; this.children = []; this.on = {}; this.offsetWidth = this.offsetHeight = this.clientWidth = this.clientHeight = 100;
    this.classList = { add() {}, remove() {}, toggle() {}, contains: () => false }; this.isConnected = true; this.kids = {}; }
  set innerHTML(v) { sinks.push([who, String(v)]); this._h = String(v); } get innerHTML() { return this._h || ""; }
  set kkdHTML(v) { this.innerHTML = v; }
  get outerHTML() { return this._h || ""; }
  querySelector(q) { return this.kids[q] ||= new El(); } querySelectorAll() { return []; }
  addEventListener(t, f) { (this.on[t] ||= []).push(f); } removeEventListener() {}
  appendChild(c) { this.children.push(c); return c; } append() {} remove() {} setAttribute() {} getAttribute() { return null; }
  getContext(k) { return k === "webgl2" ? null : any; } getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100, right: 100, bottom: 100 }; } focus() {} scrollIntoView() {} closest() { return null; } matches() { return false; }
}
globalThis.document = { createElement: t => new El(t), createElementNS: (_, t) => new El(t), head: new El(), body: new El(), addEventListener() {}, fonts: any };
globalThis.window = globalThis; globalThis.addEventListener = () => {}; globalThis.removeEventListener = () => {};
globalThis.devicePixelRatio = 1; globalThis.innerWidth = globalThis.innerHeight = 1000;
globalThis.ResizeObserver = globalThis.MutationObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
globalThis.requestAnimationFrame = () => 0; globalThis.cancelAnimationFrame = () => {}; globalThis.setInterval = () => 0;
globalThis.Image = class extends El { async decode() { throw new Error("no picture"); } }; globalThis.Audio = class { pause() {} };
const tick = () => new Promise(r => setTimeout(r, 5));
const attempt = async f => { try { await f(); } catch (e) { console.error(`BROKE ${who}: ${e.message}`); } };
// the same shape with the evil text in every leaf
const evil = v => Array.isArray(v) ? (v.length ? v.map(evil) : [EVIL, { type: EVIL }]) : v && typeof v === "object" ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, evil(x)])) : EVIL;
const TRACKS = { W: 100, H: 100, n: EVIL, fps: EVIL, frames: [[[1, 0.5, 0.5, 0.5]]], curves: { beat: [1] }, tracks: [
  { id: EVIL, kind: EVIL, label: EVIL, t0: 0, box: [[1, 1, 5, 5]], z: [0.5], colour: EVIL }, { id: 2, kind: "yolo", label: EVIL, t0: 0, box: [[1, 1, 5, 5]] }] };
globalThis.fetch = async () => ({ ok: true, json: async () => TRACKS });
globalThis.KKAPI = { apiURL: p => p, addEventListener() {}, fetchApi: async p => ({ ok: true, json: async () => p.includes("pointcloud/defaults") ? IN.cloud : p.includes("track/models")
  ? { yolo: [EVIL], sam2: [EVIL], dino: [EVIL], presets: Object.keys(IN.presets), looks: IN.presets, default_look: IN.look, defaults: IN.settings } : {} }) };

const T = await import(new URL("./kubakub_track.js", import.meta.url)), P = await import(new URL("./kubakub_pointcloud.js", import.meta.url)), D = await import(new URL("./kubakub_director.js", import.meta.url));
const widget = (name, value) => ({ name, value });
const nodeWith = (widgets, extra = {}) => ({ id: 1, widgets, properties: {}, inputs: [], graph: { setDirtyCanvas() {} }, setDirtyCanvas() {}, ...extra });
const meta = { W: 100, H: 100, n: 3, fps: 25, frames: { subfolder: EVIL, n: 3 }, tracks: { filename: "a.json" }, depth: { n: 3, subfolder: EVIL } };

// ---- kubakub tracker: every finder on, one setting at a time and all of them
const paths = []; const walk = (o, p = []) => { for (const [k, v] of Object.entries(o)) v && typeof v === "object" && !Array.isArray(v) ? walk(v, [...p, k]) : paths.push([...p, k]); };
walk(IN.settings);
const allOn = () => { const s = structuredClone(IN.settings); for (const v of Object.values(s)) if (v && "on" in Object(v)) v.on = true; return s; };
for (const p of [null, ...paths]) {
  who = "tracker " + (p || ["all"]).join(".");
  let s = allOn(); if (p) { let q = s; for (const k of p.slice(0, -1)) q = q[k]; q[p.at(-1)] = EVIL; }
  else { s = evil(s); for (const k of Object.keys(s)) if (Object(s[k]).on) s[k].on = true; }
  const el = T.trackerUI(nodeWith([widget("settings", JSON.stringify(s))], { properties: { kubakub_track: meta } })); await attempt(() => el.kktLoad()); await tick();
}
// before the server has answered (no defaults) the settings are read as they are: the rows must escape by themselves
who = "tracker, no defaults";
{ const api = globalThis.KKAPI.fetchApi; const t2 = await import(new URL("./kubakub_track.js?2", import.meta.url)); globalThis.KKAPI.fetchApi = () => new Promise(() => {});
  const s = evil(IN.settings); for (const k of Object.keys(s)) if (Object(s[k]).on) s[k].on = true;
  try { t2.trackerUI(nodeWith([widget("settings", JSON.stringify(s))])).kktLoad(); t2.trackerUI(nodeWith([widget("settings", JSON.stringify({ smooth: EVIL, keep_lost: EVIL }))])).kktLoad(); } catch (e) { console.error("tracker, no defaults:", e.message); }
  globalThis.KKAPI.fetchApi = api; }

// ---- kubakub track draw: the editor with one entry of every kind, every field evil
const EV_ENTRY = Object.fromEntries(["type", "mode", "colour", "near", "far", "width", "size", "opacity", "distance", "k", "length", "fill", "depth_scale", "span", "span_fade", "count", "delay", "amount", "from", "to", "block",
  "shape", "style", "at", "hub", "blend", "text", "dash", "fade", "same_kind", "same_depth", "kinds"].map(k => [k, EVIL]));
const each = (key, names) => names.map(n => ({ ...EV_ENTRY, [key]: n })).concat([{ ...EV_ENTRY }, { ...EV_ENTRY, [key]: names[0], kinds: [EVIL], span: [EVIL, EVIL] }, EVIL, null]);
const look = { background: EVIL, marks: each("type", ["box", "label", "dot", "points", "circle"]), connect: each("mode", ["nearest", "within", "hub", "trail"]), inside: each("type", ["reveal", "pixels", "invert"]),
  depth: each("type", ["layers", "lines", "time", "fog", "slice"]), stamp: { ...EV_ENTRY, on: true, every: EVIL, fixed: EVIL, patch: EVIL, stay: EVIL, outline: EVIL },
  states: { words: [EVIL, EVIL, EVIL, EVIL], moving: EVIL, new: EVIL, lost: EVIL }, sound: { pulse: EVIL, flash: EVIL, reach: EVIL, width: EVIL } };
for (const lk of [look, { ...look, stamp: { ...look.stamp, size: "fixed", span: [EVIL, 1] } }]) {
  who = "track draw editor"; const up = { properties: { kubakub_track: meta } };
  const el = T.drawUI(nodeWith([widget("look", JSON.stringify(lk))], { inputs: [{ name: "tracks", link: 1 }], getInputNode: () => up }));
  await attempt(() => el.kktLoad()); await tick(); await attempt(() => el.kktOpen()); await tick();
}

// ---- kubakub pointclouder: every section open
const cmeta = { W: 100, H: 100, n: 3, K: 2, fps: 25, n_out: 3, mode: "video", depth_from: "node", field: { subfolder: EVIL, n: 1 }, sound: { level: [1], low: [1], high: [1], beat: [1] },
  tracks: { filename: "a.json" }, regions: { names: [EVIL], counts: [EVIL], default: EVIL, basis: { filename: "b.png" }, fw: 1, fh: 1 }, colour: { subfolder: EVIL } };
const open = Object.fromEntries(["look", "points", "fine", "flow", "motion", "trails", "forces", "sound", "tracks"].map(k => [k, EVIL]));
for (const lk of [evil(IN.cloud), { ...evil(IN.cloud), colour: "tint", tint: [EVIL, EVIL], tracks: { ...evil(IN.cloud.tracks), lines: "within" }, camera: { shake: 1, start: EVIL, path: [[0, EVIL, 0, 0, 0, 0], EVIL] } }, EVIL, [EVIL]]) {
  who = "pointclouder"; const el = P.cloudUI(nodeWith([widget("look", JSON.stringify(lk))], { properties: { kubakub_pointcloud: cmeta, kkp_open: open, kkp_kind: EVIL } }));
  await attempt(() => el.kkpLoad()); await tick();
}

// ---- the director's panels that are written from the composition
{ who = "director";
  const box = {}, L = { ...evil({ id: 1, name: 1, blend: 1, clip: 1, prompt: 1, opacity: 1, denoise: 1 }), kind: "image", visible: true, x: 0, y: 0, w: 10, h: 10, mask: { by: "", mode: EVIL }, vinfo: { w: EVIL, h: EVIL, fps: 25, duration: 3 },
    media: { volume: EVIL, segments: [{ start: EVIL, in: EVIL, out: EVIL, speed: EVIL, length: EVIL, fill: EVIL, reverse: EVIL }] },
    motion: ["wiggle", "oscillate", "stagger", "swap", "field", "follow", "audio", "pulse", "loop", "repeat", EVIL].map(type => ({ type, ...evil({ path: 1, track: 1, amount: 1, period: 1, order: 1, wave: 1, trail: 1, from: 1, to: 1, t_start: 1, t_end: 1, trigger: 1, fade: 1 }), with: [EVIL] })),
    light: { environment: "file", hdri_file: EVIL, env_strength: EVIL, env_rotation: EVIL, exposure: EVIL, clay: EVIL, roughness: EVIL, background: EVIL, view: EVIL, samples: EVIL, resolution_scale: EVIL, projector: { on: true, source: EVIL, mode: EVIL, brightness: EVIL },
      lights: ["sun", "spot", "area", EVIL].map(type => ({ type, ...evil({ color: 1, power: 1, x: 1, height: 1, distance: 1, angle: 1, size: 1, azimuth: 1, elevation: 1 }) })), glow: [{ by: EVIL, color: EVIL, strength: EVIL }] }, status: EVIL };
  const Lt = { ...L, kind: "light" };
  const self = extra => Object.assign(Object.create(D.Director.prototype), { layers: [L, Lt], sel: 0, W: 100, H: 100, PW: 100, PH: 100, k: 1, lsel: 0, segSel: 0, clipPop: new El(), diffpop: new El(), exportpop: new El(), outpop: new El(), regpick: new El(), root: new El(), tipEl: new El(),
    views: { [EVIL]: 1 }, m: { regions: [{ name: EVIL, tags: [EVIL], group: EVIL, id: 1 }], groups: [EVIL], tracks: { n: 3, fps: 25, tracks: TRACKS.tracks }, scene: { environments: [EVIL] }, diffusion: { presets: [{ name: EVIL }], loras: [EVIL] } },
    pm: { on: true, source: "path:" + EVIL, view: EVIL, invert: EVIL, grow: EVIL, feather: EVIL }, pmOpen: true, pmNote: EVIL, node: { widgets: [widget("export_name", EVIL), widget("export", EVIL), widget("export_scale", EVIL)] },
    tl: { duration: 5, fps: EVIL, time: 0, markers: [{ t: 1, name: EVIL }], beat: null, audio: null, h3: evil({ look: 1, camera: 1, audio: 1, avoid: 1 }), clips: ["reference", "keyframes"].map(mode => ({ id: EVIL, t_start: EVIL, t_end: EVIL, mode, prompt: EVIL, audio: EVIL, refs: [EVIL] })) },
    diff: { preset: EVIL, steps: EVIL, megapixels: EVIL, seed: EVIL, band: EVIL, context: EVIL, reference: EVIL, loras: [{ name: EVIL, strength: EVIL }] }, $: id => box[id] ||= new El(), cur() { return this.layers[this.sel]; }, fillRanges() {}, thumb: () => "data:,", ...extra });
  const run = (name, d = self(), ...a) => { who = "director " + name; const n = sinks.length; try { D.Director.prototype[name].call(d, ...a); } catch (e) { console.error(`BROKE ${name}: ${e.message}`); } if (sinks.length === n) console.error(`NOTHING ${name}`); };
  run("renderClips"); run("renderMediaPanel"); run("renderMotion", self(), L); run("renderLightPanel", self({ sel: 1, lsel: 0 })); run("renderLightPanel", self({ sel: 1, lsel: 1 })); run("renderLayers"); run("renderDiffPop"); run("renderPm");
  run("renderExportPop"); run("renderViews"); run("renderOutputs");
  const S = { ...L, kind: "shape", shape: { shader: EVIL, code: "", vec: EVIL, loops: EVIL, speed: EVIL, c_a: EVIL } };
  const info = { source: "x", about: EVIL, error: EVIL, channels: [0], uses: ["kField", "kFrom"], controls: [{ name: "a", about: EVIL, min: EVIL, max: EVIL, default: 1 }, { name: "col_r", colour: "col", about: EVIL, default: 0.5 }] };
  run("renderShader", self({ shaderInfo: () => info, shaderDefaults() {}, _shPresets: [EVIL], _shTypes: [], shaderInput: () => EVIL, shaderFieldMode: () => EVIL, armed: () => null }), S);
}

const bad = sinks.filter(([, h]) => LOOSE.test(h));
for (const [w, h] of bad.slice(0, 12)) { const i = Math.max(0, h.search(LOOSE) - 90); console.error(`UNESCAPED in ${w}: ...${h.slice(i, i + 130).replace(/\s+/g, " ")}`); }
const by = {}; for (const [w, h] of sinks) if (h.includes("&lt;evil") || h.length > 400) by[w.split(" ").slice(0, 2).join(" ")] = (by[w.split(" ").slice(0, 2).join(" ")] || 0) + 1;
console.log(JSON.stringify({ sinks: sinks.length, bad: bad.length, by, looks: IN.looks.map(l => T.lookOf(l, IN.presets, IN.look)), settings: IN.rawSettings.map(s => T.like(IN.settings, s)) }));
process.exit(0);
