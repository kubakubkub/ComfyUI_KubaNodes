// kubakub director: the layer window of the Kuba nodes (KUBA_Director).
// The window edits a JSON document stored in the node's "document" widget; the node renders it at full
// size in Python (kubakub/director/render.py). Plain ES module, no build step, no network: the font
// ships with the pack (web/fonts, OFL). Look: kubakub.art (Hanken Grotesk, #f18a58 actions, #a187b7 selection).
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { pickShader, shaderPresets } from "./kubakub_shader.js";
import { RATIOS as CROP_RATIOS, ratioValue, fitRatio, dragBox, ratioName } from "./kubakub_crop.js";
import { DRAG_MIME, kindOf, fileName, sourceURL, uploadSource, packVersion } from "./kubakub_media.js";
import { DOC_VERSION, copyLayer, readLayer, saveLayer, readTimeline, extraOf, nextUid, deep, checkVersion, unknownNote, mediaSegs, mediaTime } from "./kubakub_doc.js";

const HERE = new URL(".", import.meta.url).href;
const OPS = { normal: "source-over", multiply: "multiply", screen: "screen", overlay: "overlay", darken: "darken",
  lighten: "lighten", "color dodge": "color-dodge", "color burn": "color-burn", "hard light": "hard-light",
  "soft light": "soft-light", difference: "difference", exclusion: "exclusion", hue: "hue", saturation: "saturation",
  color: "color", luminosity: "luminosity" };
const ORANGE = "#f18a58", LAV = "#a187b7";
const QUALITY = { fast: { px: 800, samples: 16 }, fine: { px: 1600, samples: 48 } };    // light previews
const LIGHT_DEF = {                                   // new lights: facade metres (x from the frame centre)
  point: { power: 400, color: "#ffb070", size: 0.3, distance: 1.5 },
  area: { power: 1500, color: "#ffd2a0", size: 4, distance: 6 },
  spot: { power: 3000, color: "#fff1dc", size: 0.2, angle: 35, distance: 8 },
  sun: { power: 3, color: "#fff4e0", azimuth: 30, elevation: 35 } };
// ---- timeline: keyframes per value path ("x", "adjust.hue", "light.lights.#p1.power" - '#id' picks from a list)
const ANIM_LAYER = ["x", "y", "w", "h", "rotation", "opacity", "visible"];
const ANIM_ADJUST = ["adjust.brightness", "adjust.contrast", "adjust.saturate", "adjust.hue", "adjust.sepia"];
const ANIM_RIG = ["light.env_strength", "light.env_rotation", "light.exposure", "light.projector.brightness"];
const ANIM_LAMP = ["x", "height", "distance", "power", "color", "size", "angle", "azimuth", "elevation", "on"];
const ANIM_GLOW = ["strength", "color", "on"];
// ---- layer effects (= kubakub/director/fx.py): blur -> sharpen -> glow -> grain, distances in delivery px
const FX_DEF = { blur: 0, sharpen: 0, sharpen_radius: 1.5, glow: 0, glow_radius: 20, glow_threshold: 0.6, grain: 0, grain_size: 1.5 };
const FX_UI = [["blur", "amount", 0, 100, 0.5, " px", "Soft focus (px of the delivery size)"],
  ["sharpen", "amount", 0, 3, 0.05, "", "Unsharp mask strength"], ["sharpen_radius", "radius", 0.3, 10, 0.1, " px", "Sharpen radius"],
  ["glow", "strength", 0, 3, 0.05, "", "The bright parts bloom outward"], ["glow_radius", "radius", 1, 200, 1, " px", "Glow size"],
  ["glow_threshold", "threshold", 0, 0.95, 0.01, "", "Only what is brighter than this glows"],
  ["grain", "amount", 0, 1, 0.01, "", "Film grain (new every frame)"], ["grain_size", "size", 0.5, 10, 0.1, " px", "Grain size"]];
const FX_GROUPS = [["blur", "Soft focus", ["blur"]], ["sharpen", "Unsharp mask", ["sharpen", "sharpen_radius"]],
  ["glow", "The bright parts bloom outward", ["glow", "glow_radius", "glow_threshold"]], ["grain", "Film grain, new every frame", ["grain", "grain_size"]]];
const fxOf = L => Object.assign({}, FX_DEF, L?.fx || {});
const fxActive = f => f.blur > 0.05 || f.sharpen > 0.001 || (f.glow > 0.001 && f.glow_radius > 0) || f.grain > 0.001;
function pathGet(o, path) {
  for (const s of path.split(".")) {
    if (o == null) return undefined;
    o = s[0] === "#" && Array.isArray(o) ? o.find(e => e && e.id === s.slice(1)) : o[s];
  }
  return o;
}
function pathSet(o, path, v) {
  const seg = path.split("."), last = seg.pop();
  for (const s of seg) { o = s[0] === "#" && Array.isArray(o) ? o.find(e => e && e.id === s.slice(1)) : o?.[s]; if (o == null) return false; }
  o[last] = v; return true;
}
const isHex = v => typeof v === "string" && /^#[0-9a-f]{6}$/i.test(v);
function mixHex(a, b, u) {
  const p = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const A = p(a), B = p(b); return "#" + A.map((x, i) => Math.round(x + (B[i] - x) * u).toString(16).padStart(2, "0")).join("");
}
function keyValue(keys, t) {                          // keys sorted by t: [{t, v, e: "smooth" | "linear" | "hold"}]
  if (!keys?.length) return undefined;
  if (t <= keys[0].t) return keys[0].v;
  const n = keys.length; if (t >= keys[n - 1].t) return keys[n - 1].v;
  let i = 0; while (i < n - 2 && keys[i + 1].t <= t) i++;
  const a = keys[i], b = keys[i + 1];
  if (a.e === "hold" || !(typeof a.v === "number" && typeof b.v === "number" || isHex(a.v) && isHex(b.v))) return a.v;
  let u = (t - a.t) / Math.max(1e-9, b.t - a.t); if (a.e !== "linear") u = u * u * (3 - 2 * u);
  return typeof a.v === "number" ? a.v + (b.v - a.v) * u : mixHex(a.v, b.v, u);
}
// ---- behaviours (= kubakub/director/motion.py, checked by tests/test_motion.py): procedural motion on top of the keyframes
const M_TYPES = ["wiggle", "oscillate", "drift", "random", "loop", "pulse", "audio", "follow", "stagger", "field", "swap", "repeat"];
// ---- follow: the layer moves (or grows) with a thing kubakub tracker followed (= director/motion.py _follow)
function followPick(b, tracks) {
  const ts = tracks?.tracks || []; if (!ts.length) return null;
  const want = String(b.track ?? "biggest");
  if (/^\d+$/.test(want)) return ts.find(tr => tr.id === +want) || null;
  const area = tr => tr.box.reduce((a, x) => a + x[2] * x[3], 0) / tr.box.length;
  return ts.reduce((m, tr) => (area(tr) > area(m) || (area(tr) === area(m) && tr.id < m.id) ? tr : m));
}
function followBox(tr, f) {
  const n = tr.box.length, k = Math.min(Math.max(f - tr.t0, 0), n - 1), i = Math.floor(k), j = Math.min(n - 1, i + 1), u = k - i;
  const [x, y, w, h] = [0, 1, 2, 3].map(q => tr.box[i][q] + (tr.box[j][q] - tr.box[i][q]) * u);
  return [x + w / 2, y + h / 2, Math.sqrt(Math.max(1e-6, w * h))];
}
function followOne(b, t, s, e, ctx) {
  const tracks = ctx?.tracks, tr = t < s ? null : followPick(b, tracks); if (!tr) return [];
  const fps = +tracks.fps || 25, [W, H] = ctx.canvas || [tracks.W, tracks.H], a = followBox(tr, s * fps), c = followBox(tr, Math.min(t, e) * fps), amt = mNum(b, "amount", 1);
  if (b.path === "position") return [["x", (c[0] - a[0]) * W / tracks.W * amt], ["y", (c[1] - a[1]) * H / tracks.H * amt]];
  if (b.path === "scale") return [["scale", (c[2] / a[2] - 1) * 100 * amt]];
  return [];
}
const M_BANDS = ["low", "mid", "high"];               // the sound in three bands (kubakub/sound.py)
const LEVEL_RATE = 100;                               // loudness curve samples per second
function levelCurve(mono, sr) {                       // RMS per 1/100 s, / its 98th percentile (= motion.level_curve)
  const hop = sr / LEVEL_RATE, n = Math.floor(mono.length / hop); if (n < 1) return [];
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) { const a = Math.floor(i * hop), b = Math.floor((i + 1) * hop); let q = 0; for (let j = a; j < b; j++) q += mono[j] * mono[j]; out[i] = Math.sqrt(q / Math.max(1, b - a)); }
  const ref = Float64Array.from(out).sort()[Math.min(n - 1, Math.floor(0.98 * (n - 1)))];
  return ref <= 1e-9 ? new Array(n).fill(0) : Array.from(out, v => Math.min(1.5, v / ref));
}
function mLevel(ctx, t, smooth, band) {
  const lv = M_BANDS.includes(band) ? ctx?.bands?.[band] : ctx?.level; if (!lv?.length) return 0;
  const i = Math.floor((t + (ctx.offset || 0)) * LEVEL_RATE), k = Math.max(0, Math.round(smooth * LEVEL_RATE));
  if (i < 0 || i - k >= lv.length) return 0;
  let best = 0;
  for (let j = Math.max(0, i - k), e = Math.min(i, lv.length - 1); j <= e; j++) { const v = lv[j] * (smooth > 0 ? Math.exp(-(i - j) / (smooth * LEVEL_RATE)) : 1); if (v > best) best = v; }
  return best;
}
function pulseEnv(b, dt) {
  const a = Math.max(0, mNum(b, "attack", 0.02)), d = Math.max(1e-3, mNum(b, "decay", 0.25));
  if (dt < 0) return 0;
  if (dt < a) { const u = dt / a; return u * u * (3 - 2 * u); }
  return Math.exp(-(dt - a) / d);
}
function mTriggers(b, ctx) {                          // trigger times of a pulse (sorted), or null for "every"
  const trig = b.trigger || "beats";
  if (trig === "every") return null;
  if (trig === "markers") return ctx?.markers || [];
  const nth = Math.max(1, Math.trunc(mNum(b, "nth", 1))) * (trig === "bars" ? 4 : 1);
  return (ctx?.beats || []).filter((_, i) => i % nth === 0);
}
function lastTrigger(b, ctx, t, s) {
  const ts = mTriggers(b, ctx);
  if (!ts) { const step = Math.max(0.02, mNum(b, "every", 0.5)); return t < s ? null : s + Math.floor((t - s) / step + 1e-9) * step; }
  let last = null;
  for (const x of ts) { if (x > t + 1e-9) break; if (x >= s - 1e-9) last = x; }
  return last;
}
function hash01(i, seed) {                            // integer hash -> [0, 1), bit-identical to motion.py
  let h = (Math.imul(i | 0, 374761393) + Math.imul(seed | 0, 668265263)) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0; h = (h ^ (h >>> 16)) >>> 0; return h / 4294967296;
}
function vnoise(x, seed) { const i = Math.floor(x), f = x - i, a = hash01(i, seed) * 2 - 1, b = hash01(i + 1, seed) * 2 - 1, u = f * f * (3 - 2 * f); return a + (b - a) * u; }
const mNoise = (x, seed) => vnoise(x, seed) * 0.72 + vnoise(x * 2.03 + 17.1, seed + 7) * 0.28;
function mWave(kind, u) {
  const frac = u - Math.floor(u);
  if (kind === "triangle") { const v = u + 0.25; return 1 - 4 * Math.abs((v - Math.floor(v)) - 0.5); }
  if (kind === "square") return frac < 0.5 ? 1 : -1;
  if (kind === "saw") return 2 * frac - 1;
  return Math.sin(2 * Math.PI * u);
}
const M_DEF = { freq: 1, seed: 1, period: 2, every: 0.5, attack: 0.02, decay: 0.25, smooth: 0.15, nth: 1, step: 0.1, hold: 0.3,
  density: 0.5, count: 1, dx: 100, cols: 4, radius: 200, threshold: 0.3, gap: 0.1,
  cycle: 2, to: 1, soft: 0.05, width: 0.2, rings: 3, noise_px: 64, cx: 0.5, cy: 0.5, steps: 1, duty: 0.5 };                           // = the defaults the engine reads with
const mDefault = (b, k) => k === "fade" ? (b.type === "stagger" ? 0.2 : 0) : k === "dy" ? ((b.layout || "line") === "grid" ? 100 : 0) : (M_DEF[k] ?? 0);
const mNum = (b, k, d) => { const v = b[k]; return typeof v === "number" && Number.isFinite(v) ? v : d; };
function mSpan(b, dur) { const s = Math.max(0, mNum(b, "t_start", 0)), e = mNum(b, "t_end", -1); return [s, e < 0 ? dur : Math.max(s, e)]; }
function mEnvelope(b, t, dur) {
  const [s, e] = mSpan(b, dur); if (t < s || t > e) return 0;
  const f = Math.max(0, mNum(b, "fade", 0)); if (f <= 0) return 1;
  const u = Math.min(1, (t - s) / f, (e - t) / f); return u * u * (3 - 2 * u);
}
function mVec(b, v) { const a = mNum(b, "angle", 0) * Math.PI / 180; return [v * Math.cos(a), v * Math.sin(a)]; }
function mOne(b, t, dur, ctx) {                            // one behaviour at t -> [[path, add]] ("position" split into x / y)
  const typ = b.type, path = String(b.path || "");
  if (!path || !M_TYPES.includes(typ) || typ === "loop" || b.on === false) return [];
  const [s, e] = mSpan(b, dur);
  if (typ === "follow") return followOne(b, t, s, e, ctx);
  if (typ === "drift") {
    if (t < s) return [];
    const v = mNum(b, "rate", 0) * (Math.min(t, e) - s);
    if (path === "position") { const [x, y] = mVec(b, v); return [["x", x], ["y", y]]; }
    return [[path, v]];
  }
  const env = mEnvelope(b, t, dur); if (env <= 0) return [];
  const tl = t - s, amt = mNum(b, "amount", 0) * env, seed = Math.trunc(mNum(b, "seed", 1));
  if (typ === "pulse" || typ === "audio") {
    let v;
    if (typ === "pulse") { const lt = lastTrigger(b, ctx, t, s); v = lt === null ? 0 : amt * pulseEnv(b, t - lt); }
    else v = amt * mLevel(ctx, t, Math.max(0, mNum(b, "smooth", 0.15)), b.band || "all");
    if (path === "position") { const [x, y] = mVec(b, v); return [["x", x], ["y", y]]; }
    return [[path, v]];
  }
  if (typ === "wiggle") {
    const fr = mNum(b, "freq", 1);
    return path === "position" ? [["x", amt * mNoise(tl * fr, seed)], ["y", amt * mNoise(tl * fr, seed + 101)]] : [[path, amt * mNoise(tl * fr, seed)]];
  }
  if (typ === "random") {
    const k = Math.floor(tl / Math.max(1e-3, mNum(b, "every", 0.5)));
    return path === "position" ? [["x", amt * (hash01(k, seed) * 2 - 1)], ["y", amt * (hash01(k, seed + 101) * 2 - 1)]] : [[path, amt * (hash01(k, seed) * 2 - 1)]];
  }
  const u = tl / Math.max(1e-3, mNum(b, "period", 2)) + mNum(b, "phase", 0), kind = b.wave || "sine";
  if (path === "position") {
    if (kind === "circle") return [["x", amt * Math.cos(2 * Math.PI * u)], ["y", amt * Math.sin(2 * Math.PI * u)]];
    const [x, y] = mVec(b, amt * mWave(kind, u)); return [["x", x], ["y", y]];
  }
  return [[path, amt * mWave(kind, u)]];
}
function motionOffsets(motion, t, dur, ctx) {
  const out = {};
  for (const b of motion || []) if (b && typeof b === "object") for (const [p, v] of mOne(b, t, dur, ctx)) out[p] = (out[p] || 0) + v;
  return out;
}
function loopModes(motion) {
  const out = {};
  for (const b of motion || []) if (b && b.type === "loop" && b.on !== false && ["cycle", "pingpong", "continue"].includes(b.mode))
    for (const p of b.path === "position" ? ["x", "y"] : [String(b.path || "")]) out[p] = b.mode;
  return out;
}
function loopTime(keys, t, mode) {
  const ts = (keys || []).filter(k => k && typeof k.t === "number").map(k => k.t).sort((a, b) => a - b);
  if (ts.length < 2 || t <= ts[ts.length - 1] || !(mode === "cycle" || mode === "pingpong")) return t;
  const t0 = ts[0], sp = ts[ts.length - 1] - t0; if (sp <= 1e-6) return t;
  const n = Math.floor((t - t0) / sp); let r = (t - t0) - n * sp;
  if (mode === "pingpong" && n % 2 === 1) r = sp - r;
  return t0 + r;
}
function keyedValue(keys, t, mode) {                  // keys sorted by t
  if (mode === "continue" && keys?.length >= 2 && t > keys[keys.length - 1].t) {
    const a = keys[keys.length - 2], b = keys[keys.length - 1];
    if (typeof a.v === "number" && typeof b.v === "number") return b.v + (b.v - a.v) / Math.max(1e-9, b.t - a.t) * (t - b.t);
  }
  return keyValue(keys, mode ? loopTime(keys, t, mode) : t);
}
// stagger (= motion.stagger_order / stagger_weights): the clip regions of a layer light up one after another
const STAGGER_ORDERS = ["left", "right", "top", "bottom", "centre", "outside", "size", "random"];
function staggerOrder(regs, order, W, H, seed) {      // regs [[id, [x, y, w, h]]] canvas px -> ids in order
  const key = ([rid, [x, y, w, h]]) => {
    const cx = x + w / 2, cy = y + h / 2, d2 = (cx - W / 2) ** 2 + (cy - H / 2) ** 2;
    return ({ right: [-cx, cy, rid], top: [cy, cx, rid], bottom: [-cy, cx, rid], centre: [d2, 0, rid], outside: [-d2, 0, rid],
      size: [-(w * h), 0, rid], random: [hash01(rid, seed), 0, rid] })[order] || [cx, cy, rid];
  };
  const ks = regs.map(r => [key(r), r[0]]);
  ks.sort((a, b) => { for (let i = 0; i < 3; i++) if (a[0][i] !== b[0][i]) return a[0][i] < b[0][i] ? -1 : 1; return 0; });
  return ks.map(k => k[1]);
}
const mRamp = u => { u = Math.min(1, Math.max(0, u)); return u * u * (3 - 2 * u); };
function staggerWeights(motion, t, dur, regs, W, H) {  // {id: 0-1} of the active stagger behaviours (multiplied), or null
  let out = null;
  for (const b of motion || []) {
    if (!b || b.type !== "stagger" || b.on === false || !regs.length) continue;
    const [s, e] = mSpan(b, dur), seed = Math.trunc(mNum(b, "seed", 1));
    const ids = staggerOrder(regs, b.order || "left", W, H, seed), n = ids.length, mode = b.mode || "sequence";
    const step = Math.max(0, mNum(b, "step", 0.1)), fade = Math.max(0, mNum(b, "fade", 0.2)), tl = Math.min(t, e) - s, w = {};
    ids.forEach((rid, r) => {
      let v;
      if (mode === "sequence") { const u = tl - r * step; v = fade > 0 ? mRamp(u / fade) : (u >= 0 ? 1 : 0); if (b.direction === "out") v = 1 - v; }
      else if (t < s || t > e) v = 1;
      else if (mode === "chase") {
        const hold = Math.max(0, mNum(b, "hold", 0.3)), cyc = Math.max(n * step, hold + 2 * fade, 1e-3); let loc = tl - r * step;
        if (b.loop !== false) loc = loc - Math.floor(loc / cyc) * cyc;
        v = loc < 0 ? 0 : loc < fade ? mRamp(loc / fade) : loc < fade + hold ? 1 : fade > 0 ? 1 - mRamp((loc - fade - hold) / fade) : 0;
      } else if (mode === "wave") v = 0.5 + 0.5 * Math.sin(2 * Math.PI * (tl - r * step) / Math.max(1e-3, mNum(b, "period", 2)));
      else { const k = Math.floor(tl / Math.max(1e-3, step > 0 ? step : 0.1)); v = hash01(k, seed + 7919 * rid) < mNum(b, "density", 0.5) ? 1 : 0; }
      w[rid] = v;
    });
    if (out) for (const k of Object.keys(w)) w[k] *= out[k] ?? 1;
    out = w;
  }
  return out;
}
// field (= motion.field_* and kubakub/maskfields.py field / along): the clip of a layer appears along a grey ramp over
// its regions, per pixel: a wipe, an iris, outlines closing in, a dissolve, a band or rings running through
const FIELD_KINDS = ["edge distance", "direction", "radial", "region order", "noise"], FIELD_PER = ["each region", "all together"];
const FIELD_EFFECTS = ["reveal", "hide", "band", "rings"], FIELD_SHAPES = ["ramp", "saw", "triangle", "sine", "square", "random", "noise"];
const FIELD_TRIGGERS = ["beats", "bars", "markers", "low", "mid", "high"], FIELD_CURVES = [...FIELD_SHAPES, "level", ...FIELD_TRIGGERS];
const EASES = ["linear", "ease in", "ease out", "ease in out"], TRAIL_STEPS = 16, NOISE_BINS = 2048;
const fieldOf = motion => (motion || []).find(b => b && b.type === "field" && b.on !== false) || null;
function mEase(u, kind) {
  u = Math.min(1, Math.max(0, u));
  return kind === "ease in" ? u * u : kind === "ease out" ? 1 - (1 - u) ** 2 : kind === "ease in out" ? u * u * (3 - 2 * u) : u;
}
function curveShape(kind, u, easing, duty, seed) {    // a time curve at u cycles -> 0..1
  const whole = Math.floor(u), part = u - whole;
  if (kind === "ramp") return mEase(u, easing);
  if (kind === "saw") return mEase(part, easing);
  if (kind === "triangle") return mEase(1 - Math.abs(2 * part - 1), easing);
  if (kind === "sine") return 0.5 - 0.5 * Math.cos(2 * Math.PI * u);
  if (kind === "square") return part < duty ? 1 : 0;
  if (kind === "random") return hash01(whole, seed);
  if (kind === "noise") return Math.min(1, Math.max(0, 0.5 + 0.65 * mNoise(u, seed)));
  return 0;
}
function fieldTriggers(b, curve, ctx, dur) {            // the times a field's ramp starts at: one on the start of its range counts
  const [s, e] = mSpan(b, dur), nth = Math.max(1, Math.trunc(mNum(b, "nth", 1))), thr = mNum(b, "threshold", 0.3), gap = Math.max(0, mNum(b, "gap", 0.1));
  const memo = (ctx._fieldTriggers ||= {}), key = JSON.stringify([s, e, curve, nth, thr, gap]);
  if (memo[key]) return memo[key];
  let ts = [];
  if (curve === "beats" || curve === "bars") { const st = curve === "bars" ? 4 : 1; ts = (ctx.beats || []).filter((_, i) => i % st === 0); }
  else if (curve === "markers") ts = ctx.markers || [];
  else { const off = ctx.offset || 0; let last = null;
    for (const h of ctx.hits?.[curve] || []) { const x = h[0] - off; if (h[1] >= thr && x >= s - 1e-9 && (last === null || x - last >= gap - 1e-9)) { ts.push(x); last = x; } } }
  return memo[key] = ts.filter(x => x >= s - 1e-9 && x <= e + 1e-9).filter((_, i) => i % nth === 0);
}
function fieldProgress(b, t, dur, ctx) {              // where the move is at t: the curve's value between from and to
  const [s, e] = mSpan(b, dur), curve = FIELD_CURVES.includes(b.curve) ? b.curve : "ramp", lo = mNum(b, "from", 0), hi = mNum(b, "to", 1);
  const cyc = Math.max(0.01, mNum(b, "cycle", 2)), easing = EASES.includes(b.easing) ? b.easing : "linear", tt = Math.min(Math.max(t, s), e);
  let v;
  if (curve === "level") v = Math.min(1, Math.max(0, mNum(b, "amount", 1) * mLevel(ctx, tt, Math.max(0, mNum(b, "smooth", 0.15)), b.band || "all")));
  else if (FIELD_TRIGGERS.includes(curve)) {
    const ts = fieldTriggers(b, curve, ctx || {}, dur); let k = 0, hi2 = ts.length;
    while (k < hi2) { const m = (k + hi2) >> 1; if (ts[m] <= tt + 1e-9) k = m + 1; else hi2 = m; }
    if (!k) v = 0;
    else {
      const run = mEase((tt - ts[k - 1]) / cyc, easing), steps = Math.max(1, Math.trunc(mNum(b, "steps", 1)));
      if (steps <= 1) v = run; else { const pos = (k - 1 + run) / steps, fr = pos - Math.floor(pos); v = fr < 1e-9 && pos > 0 ? 1 : fr; }
    }
  } else v = curveShape(curve, (tt - s) / cyc + Math.max(0, mNum(b, "phase", 0)), easing, mNum(b, "duty", 0.5), Math.trunc(mNum(b, "seed", 1)));
  return lo + v * (hi - lo);
}
function fieldValues(b, t, dur, ctx) {                // [[progress, weight]]: now and, with a trail, earlier moments fading out
  const out = [[fieldProgress(b, t, dur, ctx), 1]], trail = Math.max(0, mNum(b, "trail", 0));
  if (trail > 0) {
    const s = mSpan(b, dur)[0], dt = Math.max(0.02, 2.5 * trail / TRAIL_STEPS);
    for (let i = 1; i <= TRAIL_STEPS; i++) { if (t - i * dt < s - 1e-9) break; out.push([fieldProgress(b, t - i * dt, dur, ctx), Math.exp(-i * dt / trail)]); }
  }
  return out;
}
function fieldPruned(values, effect) {                // (= maskfields.pruned) without the entries that cannot win the per-pixel maximum
  const best = new Map();
  for (const [p, w] of values) best.set(p, Math.max(w, best.get(p) ?? 0));
  let vals = [...best.entries()].sort((a, b) => a[0] - b[0]);
  if (effect === "reveal" || effect === "hide") {
    const out = []; let top = -1;
    for (const [p, w] of effect === "reveal" ? vals.reverse() : vals) if (w > top) { out.push([p, w]); top = w; }
    vals = out;
  }
  return vals;
}
function fieldAlong(f, p, effect, s, w, n) {          // the mask value at progress p for a pixel of the ramp (= maskfields.along)
  let m;
  if (effect === "reveal" || effect === "hide") {
    m = p <= 0 ? 0 : p >= 1 ? 1 : Math.min(1, Math.max(0, (p * (1 + s) - f) / s));
    if (effect === "hide") m = 1 - m;
  } else {
    let d;
    if (effect === "band") d = Math.abs(f - (p * (1 + w + 2 * s) - w / 2 - s));
    else { let u = f * n - p; u -= Math.floor(u); d = Math.min(u, 1 - u) / n; }
    m = Math.min(1, Math.max(0, (w / 2 - d) / s + 0.5));
  }
  return m * m * (3 - 2 * m);
}
function edt1(f, n, d, v, z) {                        // squared distance transform of one line (Felzenszwalb)
  let k = 0; v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) { k--; s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]); }
    k++; v[k] = q; z[k] = s; z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; d[q] = (q - v[k]) * (q - v[k]) + f[v[k]]; }
}
// The ramp of a field behaviour over the clipped pixels: Float32Array [LW * LH], 0..1 inside the regions, 0 outside.
// rp [{ id, pos (pixel indices), box [x0, y0, x1, y1) }], pxScale = picture pixels per pixel of this map (noise)
const arrowOf = v => Array.isArray(v) && v.length === 4 && v.every(x => Number.isFinite(+x)) && Math.hypot(v[2] - v[0], v[3] - v[1]) > 1e-6 ? v.map(Number) : null;
function fieldRamp(rp, LW, LH, b, pxScale) {
  const F = new Float32Array(LW * LH), kind = FIELD_KINDS.includes(b.field) ? b.field : "edge distance", together = b.per === "all together";
  const ang = mNum(b, "angle", 0) * Math.PI / 180;
  let ca = Math.round(Math.cos(ang) * 1e9) / 1e9, sa = Math.round(Math.sin(ang) * 1e9) / 1e9, arrow = null;
  const vec = arrowOf(b.vec);                         // an arrow drawn on the picture instead of angle / centre
  if (vec && (kind === "direction" || kind === "radial")) {
    const ddx = (vec[2] - vec[0]) * (LW - 1), ddy = (vec[3] - vec[1]) * (LH - 1), len = Math.hypot(ddx, ddy);
    if (len > 1e-9) { arrow = [vec[0] * (LW - 1), vec[1] * (LH - 1), ddx, ddy, len]; ca = Math.round(ddx / len * 1e9) / 1e9; sa = Math.round(ddy / len * 1e9) / 1e9; }
  }
  const live = rp.filter(r => r.pos.length), seed = Math.trunc(mNum(b, "seed", 1));
  if (!live.length) return F;
  if (kind === "region order") {
    const ids = staggerOrder(live.map(r => [r.id, [r.box[0], r.box[1], r.box[2] - r.box[0], r.box[3] - r.box[1]]]), b.order || "left", LW, LH, seed);
    const val = new Map(ids.map((id, rank) => [id, (rank + 0.5) / ids.length]));
    for (const r of live) { const v = val.get(r.id); for (const q of r.pos) F[q] = v; }
  } else if (kind === "noise") {
    const cell = Math.max(2, mNum(b, "noise_px", 64)), hist = new Float64Array(NOISE_BINS), raw = new Float64Array(LW * LH);
    const h = (ix, iy) => hash01(ix + 7919 * iy, seed);
    let total = 0;
    for (const r of live) for (const q of r.pos) {
      const x = q % LW, y = (q - x) / LW, u = x * pxScale / cell, v = y * pxScale / cell, ix = Math.floor(u), iy = Math.floor(v);
      let fx = u - ix, fy = v - iy; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
      const big = (h(ix, iy) * (1 - fx) + h(ix + 1, iy) * fx) * (1 - fy) + (h(ix, iy + 1) * (1 - fx) + h(ix + 1, iy + 1) * fx) * fy;
      raw[q] = big; hist[Math.min(NOISE_BINS - 1, Math.floor(big * NOISE_BINS))]++; total++;
    }
    let acc = 0; for (let i = 0; i < NOISE_BINS; i++) { acc += hist[i]; hist[i] = acc / Math.max(1, total); }
    for (const r of live) for (const q of r.pos) F[q] = hist[Math.min(NOISE_BINS - 1, Math.floor(raw[q] * NOISE_BINS))];
  } else if (together && arrow) {                     // 0 at the arrow's start, 1 at its end (radial: as far out as it is long)
    const [ax, ay, ddx, ddy, len] = arrow, l2 = ddx * ddx + ddy * ddy;
    for (const r of live) for (const q of r.pos) { const x = q % LW, y = (q - x) / LW;
      F[q] = kind === "direction" ? ((x - ax) * ddx + (y - ay) * ddy) / l2 : Math.hypot(x - ax, y - ay) / len; }
  } else if (together && kind !== "edge distance") {
    const cx = mNum(b, "cx", 0.5) * (LW - 1), cy = mNum(b, "cy", 0.5) * (LH - 1);
    const at = q => { const x = q % LW, y = (q - x) / LW; return kind === "direction" ? Math.fround(Math.fround(x * ca) + Math.fround(y * sa)) : Math.hypot(x - cx, y - cy); };
    let lo = Infinity, hi = -Infinity;
    for (const r of live) for (const q of r.pos) { const v = at(q); if (v < lo) lo = v; if (v > hi) hi = v; }
    if (kind === "radial") lo = 0;
    if (hi - lo > 1e-9) for (const r of live) for (const q of r.pos) F[q] = (at(q) - lo) / (hi - lo);
  } else {
    let top = 0;
    for (const r of live) {
      const [x0, y0, x1, y1] = r.box, w = x1 - x0, h = y1 - y0;
      if (kind === "edge distance") {                 // distance to the nearest pixel outside the region, minus 1
        const pw = w + 2, ph = h + 2, g = new Float64Array(pw * ph), INF = 1e20;
        for (const q of r.pos) { const x = q % LW, y = (q - x) / LW; g[(y - y0 + 1) * pw + (x - x0 + 1)] = INF; }
        const n = Math.max(pw, ph), f = new Float64Array(n), d = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
        for (let x = 0; x < pw; x++) { for (let y = 0; y < ph; y++) f[y] = g[y * pw + x]; edt1(f, ph, d, v, z); for (let y = 0; y < ph; y++) g[y * pw + x] = d[y]; }
        for (let y = 0; y < ph; y++) { for (let x = 0; x < pw; x++) f[x] = g[y * pw + x]; edt1(f, pw, d, v, z); for (let x = 0; x < pw; x++) g[y * pw + x] = d[x]; }
        let mx = 0;
        for (const q of r.pos) { const x = q % LW, y = (q - x) / LW, dd = Math.sqrt(g[(y - y0 + 1) * pw + (x - x0 + 1)]) - 1; F[q] = dd; if (dd > mx) mx = dd; }
        if (mx > top) top = mx;
        if (!together) for (const q of r.pos) F[q] = mx > 1e-9 ? F[q] / mx : 0;
      } else if (kind === "direction") {
        let lo = Infinity, hi = -Infinity;
        const at = q => { const x = q % LW, y = (q - x) / LW; return Math.fround(Math.fround((x - x0) * ca) + Math.fround((y - y0) * sa)); };
        for (const q of r.pos) { const v = at(q); if (v < lo) lo = v; if (v > hi) hi = v; }
        for (const q of r.pos) F[q] = hi - lo > 1e-9 ? (at(q) - lo) / (hi - lo) : 0;
      } else {                                        // radial: from the region's own centre of weight
        let sx = 0, sy = 0, mx = 0;
        for (const q of r.pos) { const x = q % LW; sx += x - x0; sy += (q - x) / LW - y0; }
        const mxc = Math.fround(sx / r.pos.length), myc = Math.fround(sy / r.pos.length);
        const at = q => { const x = q % LW, y = (q - x) / LW; return Math.hypot(x - x0 - mxc, y - y0 - myc); };
        for (const q of r.pos) { const v = at(q); if (v > mx) mx = v; }
        for (const q of r.pos) F[q] = mx > 1e-9 ? at(q) / mx : 0;
      }
    }
    if (kind === "edge distance" && together && top > 1e-9) for (const r of live) for (const q of r.pos) F[q] /= top;
  }
  for (const r of live) for (const q of r.pos) { const v = Math.min(1, Math.max(0, F[q])); F[q] = b.invert ? 1 - v : v; }
  return F;
}
// swap (= motion.swap_*): the layers of a group trade their masks (clips), one step per trigger; the owner carries the
// behaviour, "with" = the ids of the other layers. The pictures stay where they are, only the masks move on.
const SWAP_ORDERS = ["loop", "pingpong", "random"], SWAP_TRIGGERS = ["beats", "bars", "markers", "every", "low", "mid", "high"];
const swapOf = motion => (motion || []).find(b => b && b.type === "swap" && b.on !== false) || null;
function swapTimes(b, ctx, dur) {                     // the times a swap steps at (after the start of its range up to its end)
  const [s, e] = mSpan(b, dur), trig = SWAP_TRIGGERS.includes(b.trigger) ? b.trigger : "beats", nth = Math.max(1, Math.trunc(mNum(b, "nth", 1)));
  const every = Math.max(0.02, mNum(b, "every", 0.5)), thr = mNum(b, "threshold", 0.3), gap = Math.max(0, mNum(b, "gap", 0.1));
  const memo = ctx ? (ctx._swapTimes ||= {}) : {}, key = JSON.stringify([s, e, trig, nth, every, thr, gap]);
  if (memo[key]) return memo[key];
  let ts = [];
  if (trig === "every") { for (let j = 1; s + j * every <= e + 1e-9 && ts.length < 20000; j++) ts.push(s + j * every); }
  else {
    if (trig === "beats" || trig === "bars") { const st = trig === "bars" ? 4 : 1; ts = (ctx?.beats || []).filter((_, i) => i % st === 0); }
    else if (trig === "markers") ts = ctx?.markers || [];
    else { const off = ctx?.offset || 0; let last = null;
      for (const h of ctx?.hits?.[trig] || []) { const x = h[0] - off; if (h[1] >= thr && x > s + 1e-9 && (last === null || x - last >= gap - 1e-9)) { ts.push(x); last = x; } } }
    ts = ts.filter(x => x > s + 1e-9 && x <= e + 1e-9).filter((_, i) => i % nth === nth - 1);
  }
  return memo[key] = ts;
}
function swapState(b, t, dur, ctx) {                  // [steps done at t, progress 0-1 of the crossfade into the last step]
  const ts = swapTimes(b, ctx, dur); let lo = 0, hi = ts.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (ts[m] <= t + 1e-9) lo = m + 1; else hi = m; }
  if (!lo) return [0, 1];
  const fade = Math.max(0, mNum(b, "fade", 0));
  return [lo, fade <= 0 ? 1 : Math.min(1, Math.max(0, (t - ts[lo - 1]) / fade))];
}
function swapPerm(n, k, order, seed, memo) {          // out[i] = the member whose mask layer i shows through after k steps
  const id = Array.from({ length: n }, (_, i) => i);
  if (n <= 1 || k <= 0) return id;
  if (order === "random") {                           // a new shuffle per step, never the same twice in a row
    const key = n + "|" + seed, chain = memo ? (memo[key] ||= [id]) : [id];
    while (chain.length <= k) {
      const j = chain.length;
      let d = id.map(i => [hash01(i, seed + 7919 * j), i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(x => x[1]);
      if (d.every((v, i) => v === i)) d = id.map(i => (i + 1) % n);
      chain.push(chain[chain.length - 1].map(x => d[x]));
    }
    return chain[k].slice();
  }
  if (order === "pingpong") { const m = k % (2 * n - 2); k = m < n ? m : 2 * n - 2 - m; }
  return id.map(i => (i + k) % n);
}
function swapMix(b, t, dur, n, ctx) {                 // [[[member, weight] ...] per layer]; layers in stack order (first on top):
  const [k, p] = swapState(b, t, dur, ctx), u = mRamp(p), order = SWAP_ORDERS.includes(b.order) ? b.order : "loop", seed = Math.trunc(mNum(b, "seed", 1));
  const memo = ctx ? (ctx._swapPerm ||= {}) : null, now = swapPerm(n, k, order, seed, memo);   // in a mask that changes hands only the upper layer fades
  if (k === 0 || p >= 1) return now.map(m => [[m, 1]]);
  const was = swapPerm(n, k - 1, order, seed, memo), comes = {}, goes = {};
  if (b.transition === "dip") return now.map((m, i) => was[i] === m ? [[m, 1]] : [[was[i], 1 - mRamp(2 * p)], [m, mRamp(2 * p - 1)]]);   // out, then in
  now.forEach((m, i) => { comes[m] = i; }); was.forEach((m, i) => { goes[m] = i; });
  return now.map((m, i) => was[i] === m ? [[m, 1]] : [[was[i], i < comes[was[i]] ? 1 - u : 1], [m, i < goes[m] ? u : 1]]);
}
function swapClips(layers, t, dur, ctx) {             // {layer id: [[clip selector, weight] ...]} of every swap group at t
  const byId = {}, index = {}, out = {};
  (layers || []).forEach((L, i) => { if (!L || typeof L !== "object") return; index[String(L.id)] = i;
    if (L.kind !== "base" && typeof L.clip === "string" && L.clip.trim()) byId[String(L.id)] = L; });
  for (const L of layers || []) {
    const b = L && typeof L === "object" ? swapOf(L.motion) : null, lid = b ? String(L.id) : "";
    if (!b || !(lid in byId) || lid in out) continue;
    const ids = [lid];
    for (const i of Array.isArray(b.with) ? b.with : []) if (typeof i === "string" && i in byId && !ids.includes(i) && !(i in out)) ids.push(i);
    if (ids.length < 2) continue;
    ids.sort((a, c) => index[a] - index[c]);
    swapMix(b, t, dur, ids.length, ctx).forEach((mix, j) => { out[ids[j]] = mix.map(([m, w]) => [byId[ids[m]].clip, w]); });
  }
  return out;
}
// repeater (= motion.repeat_of / repeat_offsets / repeat_apply): copies of a box layer
const repeatOf = motion => (motion || []).find(b => b && b.type === "repeat" && b.on !== false && Math.trunc(mNum(b, "count", 1)) > 1) || null;
const repeatCount = b => Math.max(1, Math.min(200, Math.trunc(mNum(b, "count", 1))));
function repeatOffsets(b, k) {                        // copy k -> [dx, dy, drotation, scale factor, dopacity]
  const lay = b.layout || "line"; let dx, dy, drot;
  if (lay === "radial") {
    const n = repeatCount(b), r = mNum(b, "radius", 200), a0 = mNum(b, "start", 0) * Math.PI / 180, a = a0 + 2 * Math.PI * k / n;
    dx = r * (Math.cos(a) - Math.cos(a0)); dy = r * (Math.sin(a) - Math.sin(a0)); drot = b.orient ? (a - a0) * 180 / Math.PI : 0;
  } else if (lay === "grid") { const cols = Math.max(1, Math.trunc(mNum(b, "cols", 4))); dx = (k % cols) * mNum(b, "dx", 100); dy = Math.floor(k / cols) * mNum(b, "dy", 100); drot = 0; }
  else { dx = k * mNum(b, "dx", 100); dy = k * mNum(b, "dy", 0); drot = 0; }
  return [dx, dy, drot + k * mNum(b, "rotate", 0), Math.max(0.01, 1 + k * mNum(b, "scale", 0) / 100), k * mNum(b, "opacity", 0)];
}
function repeatApply(c, b, k) {
  const [dx, dy, dr, f, dop] = repeatOffsets(b, k), w0 = c.w || 0, h0 = c.h || 0, w = w0 * f, h = h0 * f;
  c.x = (c.x || 0) + dx - (w - w0) / 2; c.y = (c.y || 0) + dy - (h - h0) / 2; c.w = Math.max(1, w); c.h = Math.max(1, h);
  c.rotation = (c.rotation || 0) + dr; c.opacity = Math.min(1, Math.max(0, (c.opacity ?? 1) + dop));
  return c;
}
function mClamp(p, v) {
  if (p === "opacity") return Math.min(1, Math.max(0, v));
  if (p === "height.value" || p === "height.relief") return Math.max(0, v);
  if (p === "w" || p === "h") return Math.max(1, v);
  if (p.startsWith("fx.") || [".power", ".size", ".feather", "env_strength", ".brightness", ".strength", ".distance"].some(e => p.endsWith(e))) return Math.max(0, v);
  return v;
}
function composeMotion(offs, get) {                   // offsets onto base values -> {path: value}; scale about the box centre
  const out = {}, num = v => typeof v === "number";
  for (const [p, a] of Object.entries(offs)) { if (p === "scale") continue; const b = get(p); if (num(b)) out[p] = mClamp(p, b + a); }
  const sc = offs.scale;
  if (sc) {
    const v = Object.fromEntries(["x", "y", "w", "h"].map(k => [k, k in out ? out[k] : get(k)]));
    if (Object.values(v).every(num)) {
      const f = Math.max(0.01, 1 + sc / 100), w = v.w * f, h = v.h * f;
      Object.assign(out, { x: v.x - (w - v.w) / 2, y: v.y - (h - v.h) / 2, w: Math.max(1, w), h: Math.max(1, h) });
    }
  }
  return out;
}
const M_PRESETS = [                                   // [label, needs a box, behaviour]
  ["wiggle position", true, { type: "wiggle", path: "position", amount: 20, freq: 1, seed: 1 }],
  ["wiggle rotation", true, { type: "wiggle", path: "rotation", amount: 5, freq: 1, seed: 2 }],
  ["breathe (scale)", true, { type: "oscillate", path: "scale", amount: 5, period: 2, phase: 0, wave: "sine" }],
  ["orbit", true, { type: "oscillate", path: "position", amount: 40, period: 4, phase: 0, wave: "circle", angle: 0 }],
  ["sway", true, { type: "oscillate", path: "rotation", amount: 6, period: 3, phase: 0, wave: "sine" }],
  ["spin", true, { type: "drift", path: "rotation", rate: 30 }],
  ["drift", true, { type: "drift", path: "position", rate: 50, angle: 0 }],
  ["flicker (opacity)", false, { type: "random", path: "opacity", amount: 0.6, every: 0.08, seed: 3 }],
  ["pulse (opacity)", false, { type: "oscillate", path: "opacity", amount: 0.5, period: 1, phase: 0, wave: "square" }],
  ["wiggle …", false, { type: "wiggle", amount: 1, freq: 1, seed: 1 }],
  ["oscillate …", false, { type: "oscillate", amount: 1, period: 2, phase: 0, wave: "sine" }],
  ["drift …", false, { type: "drift", rate: 1 }],
  ["random steps …", false, { type: "random", amount: 1, every: 0.5, seed: 1 }],
  ["pulse on beats (scale)", true, { type: "pulse", path: "scale", amount: 8, trigger: "beats", nth: 1, attack: 0.02, decay: 0.2 }],
  ["kick on markers (up)", true, { type: "pulse", path: "position", amount: 30, angle: -90, trigger: "markers", nth: 1, attack: 0.03, decay: 0.3 }],
  ["flash on bars (glow)", false, { type: "pulse", path: "fx.glow", amount: 1.5, trigger: "bars", nth: 1, attack: 0.01, decay: 0.35 }],
  ["sound → scale", true, { type: "audio", path: "scale", amount: 15, smooth: 0.15 }],
  ["sound → opacity", false, { type: "audio", path: "opacity", amount: 1, smooth: 0.1 }],
  ["pulse …", false, { type: "pulse", amount: 1, trigger: "beats", nth: 1, attack: 0.02, decay: 0.25 }],
  ["sound level …", false, { type: "audio", amount: 1, smooth: 0.15 }],
  ["loop keyframes …", false, { type: "loop", mode: "cycle" }],
  ["repeat in a row", true, { type: "repeat", path: "copies", count: 5, layout: "line", dx: 250, dy: 0, rotate: 0, scale: 0, opacity: 0, delay: 0 }],
  ["repeat as a grid", true, { type: "repeat", path: "copies", count: 12, layout: "grid", cols: 4, dx: 250, dy: 250, rotate: 0, scale: 0, opacity: 0, delay: 0 }],
  ["repeat in a ring", true, { type: "repeat", path: "copies", count: 8, layout: "radial", radius: 400, start: 0, orient: true, rotate: 0, scale: 0, opacity: 0, delay: 0 }],
  ["echo trail (delayed copies)", true, { type: "repeat", path: "copies", count: 6, layout: "line", dx: 0, dy: 0, rotate: 0, scale: 0, opacity: -0.15, delay: 0.08 }],
  ["stagger: regions on in order", false, { type: "stagger", path: "regions", mode: "sequence", order: "left", step: 0.08, fade: 0.25, direction: "in" }],
  ["stagger: chase (running light)", false, { type: "stagger", path: "regions", mode: "chase", order: "left", step: 0.1, fade: 0.08, hold: 0.3 }],
  ["stagger: wave across", false, { type: "stagger", path: "regions", mode: "wave", order: "centre", step: 0.05, period: 2 }],
  ["stagger: random flicker", false, { type: "stagger", path: "regions", mode: "random", order: "left", step: 0.12, density: 0.5, seed: 1 }],
  ["field: wipe across", false, { type: "field", path: "regions", field: "direction", per: "all together", angle: 0, effect: "reveal", curve: "ramp", cycle: 2, from: 0, to: 1, easing: "linear", soft: 0.05, trail: 0 }],
  ["field: iris from the middle", false, { type: "field", path: "regions", field: "radial", per: "all together", cx: 0.5, cy: 0.5, effect: "reveal", curve: "ramp", cycle: 2, from: 0, to: 1, easing: "ease in out", soft: 0.05, trail: 0 }],
  ["field: outlines close in", false, { type: "field", path: "regions", field: "edge distance", per: "each region", effect: "reveal", curve: "ramp", cycle: 1.5, from: 0, to: 1, easing: "ease out", soft: 0.05, trail: 0 }],
  ["field: region by region", false, { type: "field", path: "regions", field: "region order", order: "left", seed: 1, effect: "reveal", curve: "ramp", cycle: 3, from: 0, to: 1, easing: "linear", soft: 0.02, trail: 0 }],
  ["field: dissolve", false, { type: "field", path: "regions", field: "noise", noise_px: 48, seed: 1, effect: "reveal", curve: "ramp", cycle: 2, from: 0, to: 1, easing: "linear", soft: 0.1, trail: 0 }],
  ["field: running band", false, { type: "field", path: "regions", field: "direction", per: "all together", angle: 0, effect: "band", width: 0.2, curve: "saw", cycle: 2, from: 0, to: 1, easing: "linear", soft: 0.08, trail: 0.3 }],
  ["field: rings", false, { type: "field", path: "regions", field: "radial", per: "all together", cx: 0.5, cy: 0.5, effect: "rings", rings: 4, width: 0.08, curve: "saw", cycle: 1.5, from: 0, to: 1, easing: "linear", soft: 0.03, trail: 0 }],
  ["field: band on beats", false, { type: "field", path: "regions", field: "edge distance", per: "each region", effect: "band", width: 0.3, curve: "beats", nth: 1, steps: 1, cycle: 0.4, from: 0, to: 1, easing: "linear", soft: 0.1, trail: 0.2 }],
  ["field: opens with the sound", false, { type: "field", path: "regions", field: "edge distance", per: "each region", invert: true, effect: "reveal", curve: "level", band: "all", amount: 1, smooth: 0.15, cycle: 2, from: 0, to: 1, soft: 0.1, trail: 0 }],
  ["swap masks: on beats", false, { type: "swap", path: "masks", with: [], order: "loop", trigger: "beats", nth: 1 }],
  ["swap masks: on low hits (kick, bass)", false, { type: "swap", path: "masks", with: [], order: "loop", trigger: "low", nth: 1, threshold: 0.3, gap: 0.1 }],
  ["swap masks: on high hits (hats, clicks)", false, { type: "swap", path: "masks", with: [], order: "random", trigger: "high", nth: 1, threshold: 0.3, gap: 0.1, seed: 1 }],
  ["sound → opacity (low)", false, { type: "audio", path: "opacity", amount: 1, smooth: 0.1, band: "low" }],
  ["follow a tracked thing", true, { type: "follow", path: "position", track: "biggest", amount: 1 }],
  ["grow with a tracked thing", true, { type: "follow", path: "scale", track: "biggest", amount: 1 }]];
const M_PARAMS = { wiggle: [["amount", "amount"], ["freq", "per second"], ["seed", "seed"]], oscillate: [["amount", "amount"], ["period", "period s"], ["phase", "phase 0-1"]],
  drift: [["rate", "per second"]], follow: [["amount", "amount"]], random: [["amount", "amount"], ["every", "every s"], ["seed", "seed"]], loop: [],
  pulse: [["amount", "amount"], ["attack", "attack s"], ["decay", "decay s"]], audio: [["amount", "amount"], ["smooth", "release s"]],
  stagger: [["step", "step s"], ["fade", "fade s"]], field: [], swap: [],
  repeat: [["count", "copies"], ["rotate", "rotate °/copy"], ["scale", "scale %/copy"], ["opacity", "opacity/copy"], ["delay", "delay s/copy"]] };
// ---- height: a layer's picture as a height map that grows (= kubakub/heightanim.py grown / lit; tests/test_heightanim.py)
const HEIGHT_GROWS = ["all together", "peaks first", "built up in layers"], HEIGHT_LOOKS = ["height", "relief", "shading"];
const HEIGHT_DEF = { mode: "all together", value: 1, wall: 0, look: "relief", angle: 35, relief: 1 };
function heightGrown(h, v, mode) {                   // 0 = the bare wall, 1 = the whole height
  const o = new Float32Array(h.length), m = Math.max(0, v), c = 1 - Math.min(v, 1);
  if (mode === "peaks first") for (let i = 0; i < h.length; i++) o[i] = Math.max(0, h[i] - c);
  else if (mode === "built up in layers") for (let i = 0; i < h.length; i++) o[i] = Math.min(h[i], m);
  else for (let i = 0; i < h.length; i++) o[i] = h[i] * m;
  return o;
}
function heightMirror(i, n) {                        // an index beyond the edge, mirrored without the edge pixel (as OpenCV)
  if (n === 1) return 0;
  while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
  return i;
}
function heightBlur(a, w, h, sigma) {                // a Gaussian with OpenCV's kernel size for float pictures
  if (!(sigma >= 0.3)) return a;
  const r = ((Math.round(sigma * 8 + 1) | 1) - 1) / 2, k = new Float64Array(2 * r + 1), t = new Float32Array(a.length), o = new Float32Array(a.length);
  let s = 0;
  for (let i = -r; i <= r; i++) s += k[i + r] = Math.exp(-i * i / (2 * sigma * sigma));
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = 0;
    for (let i = -r; i <= r; i++) v += k[i + r] * a[y * w + (x + i >= 0 && x + i < w ? x + i : heightMirror(x + i, w))];
    t[y * w + x] = v / s; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = 0;
    for (let i = -r; i <= r; i++) v += k[i + r] * t[(y + i >= 0 && y + i < h ? y + i : heightMirror(y + i, h)) * w + x];
    o[y * w + x] = v / s; }
  return o;
}
function heightShade(h0, w, h, angle, relief, width, sigma) {   // the height as a relief lit from the side: grey 0-1, flat = 0.8
  const p = heightBlur(h0, w, h, sigma), k = relief * 0.1 * width / 8, a = angle * Math.PI / 180, e = 35 * Math.PI / 180;
  const lx = -Math.cos(a) * Math.cos(e), ly = -Math.sin(a) * Math.cos(e), lz = Math.sin(e), o = new Float32Array(p.length);
  for (let y = 0; y < h; y++) { const u = heightMirror(y - 1, h) * w, m = y * w, d = heightMirror(y + 1, h) * w;
    for (let x = 0; x < w; x++) { const l = heightMirror(x - 1, w), r = heightMirror(x + 1, w);
      const gx = (p[u + r] + 2 * p[m + r] + p[d + r] - p[u + l] - 2 * p[m + l] - p[d + l]) * k;
      const gy = (p[d + l] + 2 * p[d + x] + p[d + r] - p[u + l] - 2 * p[u + x] - p[u + r]) * k;
      o[m + x] = Math.min(1, Math.max(0, 0.75 * (-gx * lx - gy * ly + lz) / (Math.sqrt(gx * gx + gy * gy + 1) * lz) + 0.05)); } }
  return o;
}

// ---- audio: beats from a mono signal (onset envelope at 100 Hz, tempo by autocorrelation, phase by the best fit)
function analyzeBeats(x, sr) {
  const hop = Math.max(1, Math.round(sr / 100)), n = Math.floor(x.length / hop);
  if (n < 200) return null;
  const env = new Float32Array(n);
  let prev = 0;
  for (let i = 0; i < n; i++) {                       // energy of the pre-emphasised signal (kick and snare edges)
    let e = 0;
    for (let j = i * hop, end = j + hop; j < end; j++) { const y = x[j] - 0.97 * prev; prev = x[j]; e += y * y; }
    env[i] = Math.log(1e-10 + e);
  }
  const on = new Float32Array(n);
  for (let i = 1; i < n; i++) on[i] = Math.max(0, env[i] - env[i - 1]);
  const w = 25, cs = new Float64Array(n + 1);        // minus the local mean (0.5 s): only real jumps stay
  for (let i = 0; i < n; i++) cs[i + 1] = cs[i] + on[i];
  const od = new Float32Array(n);
  for (let i = 0; i < n; i++) { const a = Math.max(0, i - w), b = Math.min(n, i + w + 1); od[i] = Math.max(0, on[i] - (cs[b] - cs[a]) / (b - a)); }
  const ac = lag => { let s = 0; for (let i = 0; i + lag < n; i++) s += od[i] * od[i + lag]; return s / (n - lag); };
  let best = 0, bestLag = 50;
  const score = new Map();
  for (let lag = 33; lag <= 100; lag++) {            // 180 .. 60 BPM, a soft preference around 120
    const bpm = 6000 / lag, wgt = Math.exp(-0.5 * (Math.log2(bpm / 120) / 1.0) ** 2);
    const s = (ac(lag) + 0.5 * ac(2 * lag)) * wgt; score.set(lag, s);
    if (s > best) { best = s; bestLag = lag; }
  }
  const s0 = score.get(bestLag - 1) ?? best, s2 = score.get(bestLag + 1) ?? best, den = s0 - 2 * best + s2;
  let period = bestLag + (den < 0 ? 0.5 * (s0 - s2) / den : 0);                // parabolic refinement
  const at = t => { const i = Math.round(t); return Math.max(od[i - 1] || 0, od[i] || 0, od[i + 1] || 0); };   // ±1 frame
  const phaseOf = per => { let ph = 0, b = -1;
    for (let p = 0; p < per; p++) { let s = 0; for (let t = p; t < n; t += per) s += at(t); if (s > b) { b = s; ph = p; } } return ph; };
  let ph = phaseOf(period);
  // off-beats as strong as the beats: the real tempo is twice as fast (174 found as 87)
  let onB = 0, offB = 0; for (let t = ph; t + period / 2 < n; t += period) { onB += at(t); offB += at(t + period / 2); }
  if (offB > 0.6 * onB && 6000 / (period / 2) <= 200) { period /= 2; ph = phaseOf(period); }
  for (let it = 0; it < 3; it++) {                   // snap each beat to its onset peak, fit phase + period (least squares)
    const pts = [], r = Math.max(2, Math.round(period * 0.15));
    for (let k = 0, f = ph; f < n; k++, f = ph + k * period) {
      let bi = -1, bv = 0; for (let j = Math.max(0, Math.round(f) - r); j <= Math.min(n - 1, Math.round(f) + r); j++) if (od[j] > bv) { bv = od[j]; bi = j; }
      if (bi >= 0) pts.push([k, bi, bv]);
    }
    if (pts.length < 4) break;
    let sw = 0, sk = 0, sf = 0, skk = 0, skf = 0;
    for (const [k, f, v] of pts) { sw += v; sk += v * k; sf += v * f; skk += v * k * k; skf += v * k * f; }
    const d = sw * skk - sk * sk; if (Math.abs(d) < 1e-9) break;
    period = (sw * skf - sk * sf) / d; ph = (sf - period * sk) / sw;
  }
  ph = ((ph % period) + period) % period;
  const rate = sr / hop;                             // 100.2 at 11025 Hz: counted as 100 the grid runs 0.1 s a minute late
  return { bpm: Math.round(600 * rate / period) / 10, phase: Math.round(ph / rate * 100) / 100, confidence: best > 0 ? Math.min(1, best / (ac(0) || 1) * 4) : 0 };
}
function beatTimes(beat, offset, duration) {         // beats in timeline time (the file starts `offset` s before 0)
  if (!beat?.bpm) return [];
  const p = 60 / beat.bpm; let t = ((beat.phase - offset) % p + p) % p; const out = [];
  for (let k = 0; t <= duration + 1e-9 && out.length < 20000; k++, t += p) out.push(t);
  return out;
}
const stable = v => Array.isArray(v) ? `[${v.map(stable).join(",")}]` : v && typeof v === "object"
  ? `{${Object.keys(v).sort().map(k => JSON.stringify(k) + ":" + stable(v[k])).join(",")}}` : JSON.stringify(v ?? null);

// ------------------------------------------------------------------------------------------------ style
const CSS = `
@font-face{font-family:"Hanken Grotesk KKD";src:url("${HERE}fonts/HankenGrotesk-latin-var.woff2") format("woff2");font-weight:200 800;font-display:swap}
.kkd-root,.kkd-menu,.kkd-pop,.kkd-tip,.kkd-modal,.kkd-dropzone,.kkd-note{--paper:#ffffff;--paper2:#f6f4f3;--ink:rgba(0,0,0,.85);--muted:rgba(0,0,0,.55);--faint:rgba(0,0,0,.25);--line:rgba(0,0,0,.12);
  --orange:${ORANGE};--orange-ink:#1d0f07;--lav:${LAV};--lav-soft:rgba(161,135,183,.18);--stage:#3b3b3e;--stage-edge:#303033;--tip:#111;--tip-ink:#fff;
  color:var(--ink);font:400 14px/1.35 "Hanken Grotesk KKD","Segoe UI",system-ui,sans-serif}
.kkd-root{position:fixed;inset:0;z-index:10000;background:var(--paper);
  display:grid;grid-template-columns:48px minmax(0,1fr) var(--kkd-sw,clamp(300px,24vw,420px));grid-template-rows:auto minmax(0,1fr) auto;gap:10px;padding:12px 16px;box-sizing:border-box}
.kkd-tl{grid-column:2/3;grid-row:3;display:flex;flex-direction:column;gap:4px;min-width:0}
.kkd-tlbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:12px;color:var(--muted)}
.kkd-tlbar input{width:52px!important;padding:2px 6px!important}
.kkd-tlc{width:100%;display:block;cursor:ew-resize;touch-action:none}
.kkd-tlwrap{max-height:var(--kkd-th,140px);overflow-y:auto;overflow-x:hidden}
.kkd-split{position:relative;flex:0 0 auto;touch-action:none}.kkd-split::after{content:"";position:absolute;border-radius:2px;background:var(--line);transition:background .12s}
.kkd-split:hover::after,.kkd-split.drag::after{background:var(--lav)}
.kkd-split.h{height:10px;cursor:row-resize}.kkd-split.h::after{left:calc(50% - 18px);width:36px;top:4px;height:2px}
.kkd-split.v{position:absolute;left:-10px;top:0;bottom:0;width:10px;cursor:col-resize}.kkd-split.v::after{top:0;bottom:0;left:4px;width:2px;background:transparent}
.kkd-tl>.kkd-split.h{margin:-8px 0 -2px}
.kkd-rec{width:26px;height:26px;border-radius:50%;border:1px solid var(--line);background:transparent;cursor:pointer;display:grid;place-items:center;padding:0}
.kkd-rec::after{content:"";width:10px;height:10px;border-radius:50%;background:var(--faint)}
.kkd-rec[aria-pressed="true"]{border-color:var(--orange)}.kkd-rec[aria-pressed="true"]::after{background:var(--orange)}
@media (prefers-color-scheme:dark){.kkd-root,.kkd-menu,.kkd-pop,.kkd-tip,.kkd-modal,.kkd-dropzone,.kkd-note{color-scheme:dark;--paper:#141414;--paper2:#1c1c1d;--ink:rgba(255,255,255,.88);--muted:rgba(255,255,255,.55);
  --faint:rgba(255,255,255,.25);--line:rgba(255,255,255,.12);--lav-soft:rgba(161,135,183,.22);--stage:#2c2c2e;--stage-edge:#222224;--tip:#f4f1ee;--tip-ink:#141414}}
.kkd-root *{box-sizing:border-box}
.kkd-root [hidden],.kkd-menu[hidden],.kkd-pop[hidden],.kkd-dropzone[hidden],.kkd-note[hidden]{display:none!important}
.kkd-root button,.kkd-root input,.kkd-root select,.kkd-root textarea,.kkd-menu button,.kkd-pop button,.kkd-pop input,.kkd-pop select,.kkd-pop textarea{font:inherit;color:inherit}
.kkd-bar{grid-column:1/-1;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.kkd-logo{font-size:22px;letter-spacing:-.01em;margin-right:10px;white-space:nowrap;text-transform:lowercase}
.kkd-logo b{font-weight:800}.kkd-logo span{font-weight:200;color:var(--lav)}
.kkd-logo i{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--orange);margin-left:3px;vertical-align:2px}
.kkd-grow{flex:1}
.kkd-pill.ico{padding:4px 9px;display:inline-grid;place-items:center}.kkd-pill.ico svg{width:16px;height:16px;stroke:currentColor;fill:none;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round}
@media (max-width:1440px){.kkd-stamp{display:none}.kkd-bar{gap:6px}.kkd-logo{margin-right:4px}}
.kkd-pill{border:1px solid var(--line);background:transparent;border-radius:10em;padding:5px 12px;cursor:pointer;text-transform:lowercase;white-space:nowrap}
.kkd-pill:hover{border-color:var(--faint)}
.kkd-pill[aria-pressed="true"]{background:var(--lav-soft);border-color:var(--lav)}
.kkd-pill.accent{background:var(--orange);border-color:var(--orange);color:var(--orange-ink);font-weight:600}
.kkd-pill.lav{background:var(--lav);border-color:var(--lav);color:#fff;font-weight:600}
.kkd-pills{display:inline-flex;gap:4px;flex-wrap:wrap}
.kkd-root :focus-visible{outline:2px solid var(--orange);outline-offset:2px}
.kkd-tools{grid-column:1;grid-row:2;display:flex;flex-direction:column;gap:4px;align-items:center}
.kkd-tool{width:40px;height:40px;border-radius:10em;border:1px solid transparent;background:transparent;cursor:pointer;display:grid;place-items:center;color:var(--muted)}
.kkd-tool svg{width:19px;height:19px;stroke:currentColor;fill:none;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round}
.kkd-tool:hover{color:var(--ink);border-color:var(--line)}
.kkd-tool[aria-pressed="true"]{background:var(--orange);color:var(--orange-ink);border-color:var(--orange)}
.kkd-tool:disabled{opacity:.35;cursor:not-allowed}
.kkd-sep{width:22px;height:1px;background:var(--line);margin:4px 0}
.kkd-stage{grid-column:2;grid-row:2;position:relative;background:var(--stage);border:1px solid var(--stage-edge);overflow:hidden;min-height:0}
.kkd-stage canvas{width:100%;height:100%;display:block;touch-action:none}
.kkd-float{position:absolute;left:50%;top:10px;transform:translateX(-50%);display:flex;flex-wrap:wrap;gap:4px;align-items:center;justify-content:center;max-width:calc(100% - 20px);background:rgba(20,18,24,.88);border:1px solid rgba(161,135,183,.6);border-radius:14px;padding:5px 8px;font-size:12px;color:#e8e6e3;z-index:3}
.kkd-float[data-id=cmpbar]{top:auto;bottom:44px}
.kkd-float .kkd-pill{padding:2px 9px}
.kkd-float b{font-weight:600;color:#fff;margin:0 4px 0 2px}
.kkd-float span{color:rgba(232,230,227,.6);margin:0 4px;font-variant-numeric:tabular-nums}
.kkd-hud{position:absolute;left:10px;bottom:10px;font-size:12px;color:#e8e6e3;background:rgba(0,0,0,.45);border:1px solid rgba(161,135,183,.6);padding:3px 9px;border-radius:10em;font-variant-numeric:tabular-nums;pointer-events:none}
.kkd-brush{position:absolute;border:1px solid rgba(255,255,255,.9);box-shadow:0 0 0 1px rgba(0,0,0,.5);border-radius:50%;pointer-events:none;transform:translate(-50%,-50%)}
.kkd-busy{position:absolute;inset:0;display:grid;place-items:center;pointer-events:none;color:#eee;font-size:18px;font-weight:200;background:rgba(0,0,0,.35);text-transform:lowercase}
.kkd-side{display:flex;flex-direction:column;gap:6px;min-height:0;position:relative;grid-column:3;grid-row:2/4}
.kkd-side>[data-id=insp]{flex:1 1 auto;min-height:0;overflow:auto;padding-right:4px}
.kkd-side .kkd-layers{max-height:var(--kkd-lh,34vh);overflow:auto;padding-right:2px}
.kkd-pmhead{cursor:pointer}.kkd-pmhead .kkd-chev{display:inline-block;transition:transform .12s;color:var(--faint)}.kkd-pmhead[aria-expanded="true"] .kkd-chev{transform:rotate(90deg)}
.kkd-pmhead small{font-weight:400;letter-spacing:0;color:var(--faint);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.kkd-sec h2{font-size:12px;font-weight:600;letter-spacing:.06em;text-transform:lowercase;color:var(--muted);margin:0 0 6px;display:flex;align-items:center;gap:6px}
.kkd-layers{display:flex;flex-direction:column;gap:2px;position:relative}
.kkd-layer{display:grid;grid-template-columns:14px 20px 34px minmax(0,1fr) auto;gap:7px;align-items:center;padding:5px 6px;border-radius:8px;border:1px solid transparent;cursor:pointer;user-select:none}
.kkd-layer:hover{background:var(--paper2)}
.kkd-layer[aria-selected="true"]{background:var(--lav-soft);border-color:var(--lav)}
.kkd-layer.dragging{opacity:.4}
.kkd-grip{cursor:grab;color:var(--faint);font-size:12px;letter-spacing:-2px}
.kkd-eye{width:18px;height:18px;border-radius:50%;border:1px solid var(--line);display:grid;place-items:center;background:transparent;cursor:pointer;padding:0}
.kkd-eye.on::after{content:"";width:8px;height:8px;border-radius:50%;background:var(--ink)}
.kkd-thumb{width:34px;height:23px;background:var(--stage);border:1px solid var(--line);display:block;object-fit:contain}
.kkd-lname{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.kkd-lname small{display:block;color:var(--muted);font-size:11px;text-transform:lowercase}
.kkd-tag{font-size:11px;border-radius:10em;padding:1px 7px;white-space:nowrap;text-transform:lowercase}
.kkd-tag.front{background:rgba(241,138,88,.18)}.kkd-tag.behind{background:var(--lav);color:#fff}.kkd-tag.wall{border:1px solid var(--line);color:var(--muted)}
.kkd-drop{position:absolute;left:4px;right:4px;height:2px;background:var(--orange);border-radius:2px;pointer-events:none}
.kkd-field{display:grid;grid-template-columns:78px minmax(0,1fr) auto;gap:8px;align-items:center;margin:5px 0}
.kkd-field>span:first-child{color:var(--muted);font-size:12px;text-transform:lowercase}
.kkd-field .v{font-size:12px;min-width:34px;text-align:right;font-variant-numeric:tabular-nums;color:var(--muted)}
.kkd-root input[type=text],.kkd-root input[type=number],.kkd-root select,.kkd-root textarea,.kkd-pop input[type=text],.kkd-pop select{width:100%;background:var(--paper);border:1px solid var(--line);border-radius:8px;padding:5px 8px}
.kkd-root textarea{resize:vertical;min-height:44px;grid-column:1/-1}
.kkd-root input[type=checkbox],.kkd-pop input[type=checkbox]{accent-color:var(--lav);width:15px;height:15px}
.kkd-root input[type=range],.kkd-pop input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:18px;background:transparent;margin:0;--p:0%}
.kkd-root input[type=range]::-webkit-slider-runnable-track,.kkd-pop input[type=range]::-webkit-slider-runnable-track{height:3px;border-radius:3px;background:linear-gradient(to right,var(--orange) var(--p),var(--faint) var(--p))}
.kkd-root input[type=range]::-webkit-slider-thumb,.kkd-pop input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;margin-top:-5.5px;border-radius:50%;background:var(--orange);border:2px solid var(--paper);box-shadow:0 0 0 1px var(--orange)}
.kkd-root input[type=range]::-moz-range-track,.kkd-pop input[type=range]::-moz-range-track{height:3px;border-radius:3px;background:var(--faint)}
.kkd-root input[type=range]::-moz-range-progress,.kkd-pop input[type=range]::-moz-range-progress{height:3px;border-radius:3px;background:var(--orange)}
.kkd-root input[type=range]::-moz-range-thumb,.kkd-pop input[type=range]::-moz-range-thumb{width:12px;height:12px;border-radius:50%;background:var(--orange);border:2px solid var(--paper)}
.kkd-root input[type=range]:disabled{opacity:.4}
.kkd-root input[type=color]{width:34px;height:24px;border:1px solid var(--line);border-radius:10em;padding:0;background:none}
.kkd-seg{display:inline-flex;gap:3px;flex-wrap:wrap}.kkd-seg .kkd-pill{padding:3px 10px;font-size:13px}
.kkd-menu,.kkd-pop{position:fixed;z-index:10002;background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:6px;box-shadow:0 12px 30px rgba(0,0,0,.18)}
.kkd-menu{min-width:220px}.kkd-pop{padding:14px;width:min(430px,calc(100vw - 32px));max-height:calc(100vh - 72px);overflow:auto}
.kkd-menu button{display:flex;justify-content:space-between;gap:16px;width:100%;text-align:left;background:transparent;border:0;padding:6px 9px;border-radius:8px;cursor:pointer;text-transform:lowercase}
.kkd-menu button:hover{background:var(--paper2)}
.kkd-menu button:disabled{opacity:.4;cursor:not-allowed}
.kkd-regpick{max-height:min(360px,50vh);overflow:auto;min-width:200px}
.kkd-regpick button{text-transform:none;font-size:12px;padding:4px 9px}
.kkd-regpick button.on{background:var(--lav-soft);font-weight:700}
.kkd-regpick button.hi{outline:1px solid var(--lav)}
.kkd-regpick .none{color:var(--muted);font-style:italic}
.kkd-pop h3{margin:0 0 8px;font-weight:800;font-size:15px;text-transform:lowercase}
.kkd-root kbd,.kkd-menu kbd,.kkd-pop kbd{font:600 11px inherit;border:1px solid var(--line);border-bottom-width:2px;border-radius:5px;padding:0 5px;color:var(--muted)}
.kkd-tip{position:fixed;z-index:10003;background:var(--tip);color:var(--tip-ink);padding:6px 10px;border-radius:10px;font-size:12px;max-width:280px;pointer-events:none;opacity:0;transition:opacity .12s}
.kkd-tip kbd{border-color:rgba(127,127,127,.5);color:inherit;margin-left:6px}
.kkd-keys{display:grid;grid-template-columns:auto 1fr;gap:5px 14px;font-size:13px}.kkd-keys span:nth-child(odd){text-align:right;white-space:nowrap}
.kkd-outs{display:flex;flex-wrap:wrap;gap:5px}.kkd-outs span{font-size:12px;border-radius:10em;padding:3px 9px;background:var(--paper2)}
.kkd-dropzone{position:fixed;inset:12px;z-index:10001;border:2px dashed var(--lav);border-radius:18px;background:rgba(161,135,183,.16);display:grid;place-items:center;font-size:20px;font-weight:200;text-transform:lowercase;pointer-events:none}
.kkd-modal{position:fixed;inset:0;z-index:10005;background:rgba(0,0,0,.35);display:grid;place-items:center}
.kkd-modal>div{background:var(--paper,#fff);color:var(--ink,#111);border-radius:16px;padding:18px 20px;box-shadow:0 20px 50px rgba(0,0,0,.3);width:min(440px,calc(100vw - 32px));font:400 14px "Hanken Grotesk KKD",system-ui,sans-serif}
.kkd-modal h3{margin:0 0 6px;font-weight:800;font-size:16px;text-transform:lowercase}
.kkd-modal p{margin:0 0 12px;color:var(--muted,#666)}
.kkd-modal .row{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end;margin-top:12px}
.kkd-modal ul{list-style:none;margin:0;padding:0;max-height:300px;overflow:auto}
.kkd-modal li{display:flex;justify-content:space-between;gap:10px;padding:7px 9px;border-radius:8px;cursor:pointer}
.kkd-modal li:hover{background:var(--paper2,#f3f3f3)}
.kkd-modal li small{color:var(--muted,#888)}
.kkd-modal input{width:100%;border:1px solid var(--line,#ddd);border-radius:8px;padding:6px 9px;font:inherit;background:transparent;color:inherit}
.kkd-stamp{font-size:12px;color:var(--muted);white-space:nowrap}
.kkd-tag.light{background:rgba(241,138,88,.9);color:var(--orange-ink)}
.kkd-lights{display:flex;flex-direction:column;gap:2px;margin:4px 0 6px}
.kkd-lrow{display:grid;grid-template-columns:14px minmax(0,1fr) auto auto;gap:7px;align-items:center;padding:4px 6px;border-radius:8px;border:1px solid transparent;cursor:pointer;font-size:12px}
.kkd-lrow:hover{background:var(--paper2)}
.kkd-lrow[aria-selected="true"]{background:var(--lav-soft);border-color:var(--lav)}
.kkd-lrow.off{opacity:.45}
.kkd-dot{width:12px;height:12px;border-radius:50%;border:1px solid var(--line)}
.kkd-x{border:0;background:transparent;color:var(--muted);cursor:pointer;padding:0 4px;font-size:14px}
.kkd-x:hover{color:var(--ink)}
.kkd-mcard{border:1px solid var(--line);border-radius:10px;padding:6px 8px;margin:6px 0}.kkd-mcard.off{opacity:.55}
.kkd-mhead{display:flex;gap:6px;align-items:center}.kkd-mhead select{flex:1;min-width:0;font-size:12px}
.kkd-mgrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px 8px;margin-top:6px}
.kkd-mf{display:flex;flex-direction:column;font-size:11px;color:var(--muted);gap:2px}.kkd-mf input,.kkd-mf select{width:100%;min-width:0;font-size:12px;color:var(--ink,inherit);padding:3px 6px!important}
.kkd-x{background:transparent;border:0;cursor:pointer;font-size:16px;line-height:1;color:var(--muted);padding:0 4px}.kkd-x:hover{color:#c0392b}
.kkd-sub{font-size:11px;font-weight:600;letter-spacing:.06em;color:var(--muted);text-transform:lowercase;margin:10px 0 2px;display:flex;gap:6px;align-items:center}
.kkd-lstatus{font-size:12px;color:var(--muted);min-height:16px}
.kkd-mwith{display:flex;flex-direction:column;gap:2px;margin-top:6px;font-size:12px;color:var(--muted)}.kkd-mwith label{display:flex;gap:6px;align-items:center;min-width:0}
.kkd-mwith span{color:var(--ink,inherit);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.kkd-mwith em{font-style:normal;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1;text-align:right}
.kkd-lstatus.err{color:#c0392b}
.kkd-fxh{display:flex;align-items:center;gap:6px;font-size:12px;font-weight:600;margin:8px 0 0;text-transform:lowercase}
.kkd-fxh+.kkd-field{margin-top:2px}
.kkd-glow{display:grid;grid-template-columns:minmax(0,1fr) 34px auto;gap:6px;align-items:center;margin:4px 0}
.kkd-glow input[type=range]{grid-column:1/-1}
.kkd-note{position:fixed;left:50%;top:40%;transform:translate(-50%,-50%);z-index:10004;background:#fff;color:#111;border-radius:14px;padding:16px 20px;box-shadow:0 16px 40px rgba(0,0,0,.25);font:400 15px "Hanken Grotesk KKD",system-ui,sans-serif;max-width:420px}
`;
function injectStyle() {
  if (document.getElementById("kkd-style")) return;
  const s = document.createElement("style"); s.id = "kkd-style"; s.textContent = CSS; document.head.appendChild(s);
}

// ------------------------------------------------------------------------------------------------ helpers
const viewURL = r => api.apiURL(`/view?filename=${encodeURIComponent(r.filename)}&subfolder=${encodeURIComponent(r.subfolder || "")}&type=${encodeURIComponent(r.type || "temp")}&t=${Date.now()}`);
const stableURL = r => api.apiURL(`/view?filename=${encodeURIComponent(r.filename)}&subfolder=${encodeURIComponent(r.subfolder || "")}&type=${encodeURIComponent(r.type || "temp")}`);
const inputURL = name => { const i = name.lastIndexOf("/"); return viewURL({ filename: name.slice(i + 1), subfolder: i >= 0 ? name.slice(0, i) : "", type: "input" }); };
const loadImage = url => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error("image " + url)); im.src = url; });
const mkCanvas = (w, h) => Object.assign(document.createElement("canvas"), { width: Math.max(1, Math.round(w)), height: Math.max(1, Math.round(h)) });
const iw = im => im.videoWidth || im.naturalWidth || im.width, ih = im => im.videoHeight || im.naturalHeight || im.height;
// ---- video layers: an image layer whose source is a video file, timed by media.segments (kubakub/director/media.py)
const VIDEO_RE = /\.(mp4|mov|m4v|mkv|webm|avi|mxf|mpg|mpeg|wmv|gif)$/i;
// ---- shader fill of a shape layer: WebGL 2 draws the text the node renders with (kubakub/shadertoy.py), live
const isShader = L => L?.kind === "shape" && !!(L.shape?.shader || (L.shape?.code || "").trim());
const SHADER_SOUND = ["kLevel", "kLow", "kMid", "kHigh", "kBeat", "kBeats"];      // = shadertoy.SOUND: a shader that reads one listens
const ctlValue = (sh, c) => { const v = sh["c_" + c.name]; return v != null && v !== "" && Number.isFinite(+v) ? +v : c.default; };   // a control's value on a shape
const SHADER_VS = `#version 300 es
out vec2 v_texCoord;
void main() { vec2 v[3] = vec2[](vec2(-1, -1), vec2(3, -1), vec2(-1, 3)); v_texCoord = v[gl_VertexID] * 0.5 + 0.5; gl_Position = vec4(v[gl_VertexID], 0, 1); }`;
const SHADER_ARROW = ["kFrom", "kTo", "kDir", "kVector", "kField"];      // a shader that reads one of these follows a drawn arrow
const SHADER_REGION = ["kRegion", "kRegionUV", "kRegionEdge", "kRegionRand", "kRegions"];      // ... works on regions (= shadertoy.REGION)
const SHADER_NEW = "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n    vec2 uv = fragCoord / iResolution.xy;\n    float v = 0.5 + 0.5 * sin(uv.x * 20.0 + 6.2831853 * kLoop);\n    fragColor = vec4(vec3(v), 1.0);\n}\n";
const shaderGL = {
  gl: null, cv: null, progs: new Map(), noise: [], black: null, pic: null, ramp: null, fld: null, fldId: 0, reg: null, regId: 0,
  init() {
    if (this.gl && this.gl.isContextLost()) { this.gl = null; this.progs.clear(); this.noise = []; this.black = this.pic = this.ramp = this.fld = this.reg = null; this.fldId = this.regId = 0; }   // after a GPU reset: a new one
    if (this.gl !== null) return this.gl;
    this.cv = mkCanvas(2, 2);
    const gl = this.gl = this.cv.getContext("webgl2", { premultipliedAlpha: false, preserveDrawingBuffer: true, antialias: false }) || false;
    if (!gl) return false;
    gl.bindVertexArray(gl.createVertexArray());
    const tex = (w, h, data, wrap) => { const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + 7); gl.bindTexture(gl.TEXTURE_2D, t);
      if (data) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
      for (const [q, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, wrap], [gl.TEXTURE_WRAP_T, wrap]]) gl.texParameteri(gl.TEXTURE_2D, q, v);
      return t; };
    for (let i = 0; i < 4; i++) {                    // the built-in noise (= shader_render.noise_picture, bit for bit)
      const N = 256, seed = 7 + 2 * i, px = new Uint8Array(N * N * 4), byte = (x, y, sd) => Math.floor(hash01(((x + N) % N) + ((y + N) % N) * N, sd) * 256);
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) px.set([byte(x, y, seed), byte(x - 37, y + 17, seed), byte(x, y, seed + 1), byte(x - 37, y + 17, seed + 1)], (y * N + x) * 4);
      this.noise.push(tex(N, N, px, gl.REPEAT));
    }
    this.black = tex(1, 1, new Uint8Array([0, 0, 0, 255]), gl.CLAMP_TO_EDGE);   // a picture nothing is connected to
    this.pic = tex(1, 1, new Uint8Array([0, 0, 0, 255]), gl.CLAMP_TO_EDGE);     // the layers below, uploaded per draw
    const ramp = new Uint8Array(256 * 4); for (let i = 0; i < 256; i++) ramp.set([i, 255, 0, 255], i * 4);   // kField = left to right, kMask = 1
    this.ramp = tex(256, 1, ramp, gl.CLAMP_TO_EDGE);
    this.fld = tex(1, 1, new Uint8Array([0, 255, 0, 255]), gl.CLAMP_TO_EDGE);   // a fill's own field (the shape's edges), uploaded when it changes
    this.reg = tex(1, 1, new Uint8Array([0, 0, 0, 0]), gl.CLAMP_TO_EDGE);       // a fill's pieces as the shader's regions (kRegion): read pixel by pixel
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.activeTexture(gl.TEXTURE0 + 5); gl.bindTexture(gl.TEXTURE_2D, this.black);              // kPrev: node only
    return gl;
  },
  program(src) {                                     // compiled once per shader text; { error } when it does not compile
    let p = this.progs.get(src); if (p) return p;
    const gl = this.gl, sh = (type, text) => { const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); return s; };
    const vs = sh(gl.VERTEX_SHADER, SHADER_VS), fs = sh(gl.FRAGMENT_SHADER, src), prog = gl.createProgram();
    gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) p = { error: (gl.getShaderInfoLog(fs) || gl.getProgramInfoLog(prog) || "the shader does not compile").trim() };
    else { p = { prog, uni: [] };
      for (let i = 0, n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS); i < n; i++) { const u = gl.getActiveUniform(prog, i); p.uni.push({ name: u.name, type: u.type, loc: gl.getUniformLocation(prog, u.name) }); } }
    if (this.progs.size >= 16) { const [k, old] = this.progs.entries().next().value; if (old.prog) gl.deleteProgram(old.prog); this.progs.delete(k); }
    this.progs.set(src, p); return p;
  },
  // -> its canvas (use it before the next draw) or { error }. pictures[n] for iChannel n: a canvas (the layers below),
  // "noise" or null (nothing there), as render.shader_source binds them. field: { id, w, h, data, reg } (shaderField) or
  // null = kField runs left to right and kMask is 1 (without data), and there are no regions (without reg)
  draw(src, w, h, values, pictures = [], field = null) {
    const gl = this.init(); if (!gl) return { error: "this browser has no WebGL 2" };
    const p = this.program(src); if (p.error) return p;
    if (this.cv.width !== w || this.cv.height !== h) { this.cv.width = w; this.cv.height = h; }
    const res = new Float32Array(12);
    for (let i = 0; i < 4; i++) {
      const q = pictures[i]; gl.activeTexture(gl.TEXTURE0 + i);
      if (q === "noise") { gl.bindTexture(gl.TEXTURE_2D, this.noise[i]); res.set([256, 256, 1], i * 3); }
      else if (q && q.width) { gl.bindTexture(gl.TEXTURE_2D, this.pic); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, q); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); res.set([q.width, q.height, 1], i * 3); }
      else gl.bindTexture(gl.TEXTURE_2D, this.black);
    }
    gl.activeTexture(gl.TEXTURE0 + 4);
    if (field && field.data) { gl.bindTexture(gl.TEXTURE_2D, this.fld);
      if (this.fldId !== field.id) { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, field.w, field.h, 0, gl.RGBA, gl.FLOAT, field.data); this.fldId = field.id; } }
    else gl.bindTexture(gl.TEXTURE_2D, this.ramp);
    gl.activeTexture(gl.TEXTURE0 + 8); gl.bindTexture(gl.TEXTURE_2D, this.reg);      // = shader_render.REGION_UNIT's picture
    const rid = field && field.reg ? field.id : 0;
    if (this.regId !== rid) { if (rid) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, field.w, field.h, 0, gl.RGBA, gl.FLOAT, field.reg);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array(4)); this.regId = rid; }
    gl.viewport(0, 0, w, h); gl.useProgram(p.prog); gl.disable(gl.BLEND);
    for (const u of p.uni) {
      const m = /^iChannel(\d)$/.exec(u.name), v = values[u.name];
      if (m) gl.uniform1i(u.loc, +m[1]);
      else if (u.name === "kFieldTex") gl.uniform1i(u.loc, 4);
      else if (u.name === "kPrevTex") gl.uniform1i(u.loc, 5);
      else if (u.name === "kRegionTex") gl.uniform1i(u.loc, 8);
      else if (u.name === "iResolution") gl.uniform3f(u.loc, w, h, 1);
      else if (u.name === "iChannelResolution[0]") gl.uniform3fv(u.loc, res);
      else if (u.type === gl.INT) gl.uniform1i(u.loc, Math.round(+v || 0));
      else if (u.type === gl.FLOAT) gl.uniform1f(u.loc, +v || 0);
    }
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.drawArrays(gl.TRIANGLES, 0, 3);
    return this.cv;
  },
};
const isVideoName = n => VIDEO_RE.test(String(n || ""));
// an overlay of another tool above the window (the kubakub shelf) marks itself data-kk-own-events: its keys, pastes
// and drops are its own, the window leaves them alone
const foreign = e => !!e.target?.closest?.("[data-kk-own-events]");
const isVideo = L => L?.kind === "image" && /^(file|path):/.test(L.source || "") && isVideoName(L.source);   // path: = linked from disk
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const slug = s => String(s).replace(/[^\w.+\-]+/g, "_").replace(/^_+|_+$/g, "") || "layer";
function note(text, ms = 3200) {
  injectStyle();
  const d = document.createElement("div"); d.className = "kkd-note"; d.textContent = text; document.body.appendChild(d);
  setTimeout(() => d.remove(), ms);
}
async function contentName(blob, prefix) {       // same pixels -> same name; different workflows never clash
  const buf = new Uint8Array(await blob.arrayBuffer());
  let hex;
  if (crypto?.subtle) hex = [...new Uint8Array(await crypto.subtle.digest("SHA-1", buf))].slice(0, 10).map(b => b.toString(16).padStart(2, "0")).join("");
  else { let h = 0x811c9dc5 >>> 0; for (let i = 0; i < buf.length; i++) h = Math.imul(h ^ buf[i], 16777619) >>> 0; hex = h.toString(16) + buf.length.toString(16); }
  return `${prefix}_${hex}.png`;
}
async function upload(blob, name, overwrite, temp = false) {      // temp: only for this session (crops for diffuse) -> "temp:<name>"
  const fd = new FormData();
  fd.append("image", blob, name); fd.append("type", temp ? "temp" : "input"); fd.append("subfolder", temp ? "kuba_director/diffuse" : "kuba_director");
  if (overwrite) fd.append("overwrite", "true");
  const r = await api.fetchApi("/upload/image", { method: "POST", body: fd });
  if (r.status !== 200) throw new Error("upload failed: " + r.status);
  const j = await r.json();
  return (temp ? "temp:" : "") + (j.subfolder ? j.subfolder + "/" : "") + j.name;
}

const ICON = {
  move: '<path d="M5 3l6 16 2-7 7-2z"/>',
  pick: '<rect x="4" y="4" width="7" height="7"/><rect x="13" y="13" width="7" height="7"/><rect x="13" y="4" width="7" height="7" stroke-dasharray="2 2"/>',
  brush: '<path d="M4 20c3 0 4-2 4-4l9-9 3 3-9 9c-2 0-4 1-4 4"/>',
  erase: '<path d="M8 20h12M5 15l8-8 6 6-5 5H9z"/>',
  hand: '<path d="M8 12V6a1.5 1.5 0 013 0v5M11 11V4.5a1.5 1.5 0 013 0V11M14 11V6a1.5 1.5 0 013 0v7c0 4-2.5 7-6 7s-5-2-7-5l-1-2a1.5 1.5 0 012.6-1.4L8 14"/>',
  snap: '<path d="M6 3v7a6 6 0 0012 0V3"/><path d="M6 3h4v7a2 2 0 004 0V3h4"/><path d="M6 7h4M14 7h4"/>',
  crop: '<path d="M6 2v16h16"/><path d="M2 6h16v16"/>',
  compare: '<rect x="3" y="5" width="18" height="14" rx="1"/><path d="M12 3v18"/><path d="M15 9l2 3-2 3"/>',
  pin: '<path d="M5 6l14-2 1 15-16 1z"/><circle cx="5" cy="6" r="1.4"/><circle cx="19" cy="4" r="1.4"/><circle cx="20" cy="19" r="1.4"/><circle cx="4" cy="20" r="1.4"/>',
};
const EXPORT_FORMATS = [["png8", "PNG sequence 8 bit"], ["png16", "PNG sequence 16 bit"], ["prores4444", "ProRes 4444 (.mov, alpha)"],
  ["prores422hq", "ProRes 422 HQ (.mov)"], ["h264", "H.264 high quality (.mp4)"], ["h264_444", "H.264 4:4:4 10 bit (.mp4)"],
  ["h265", "H.265 10 bit (.mp4)"], ["preview", "preview (.mp4, half size)"]];     // director/export.py FORMATS
const KEYS = [["V", "move / scale / rotate"], ["S", "snapping on / off (hold Ctrl: off while dragging)"], ["N", "region names on / off"],
  ["Shift + corner", "scale freely"], ["Alt + handle", "scale from the centre"], ["R", "clip to region"], ["B / E", "brush / eraser"], ["[ / ]", "brush size"], ["H or Space", "pan"],
  ["Ctrl scroll", "zoom"], ["0", "fit view"], ["1 – 4", "switch view"], ["Arrows", "nudge (Shift = 10×)"], ["Ctrl ] / Ctrl [", "forward / back"],
  ["Ctrl Shift ] / [", "to front / to back"], ["Ctrl O", "import image or video (or drop / paste)"], ["Shift N", "new paint layer"], ["Shift A", "new colour grade"],
  ["Shift L", "new light layer (relight the scene)"], ["D", "diffuse the selected layer (Klein + your LoRAs)"], ["double click", "light layer: add a point light there"],
  ["C", "crop the image / video layer (Enter = done)"], ["\\", "compare: without the layer, the base, as opened"], ["Ctrl Alt G", "clip to layer below"], ["Alt I", "invert mask (cut out)"], ["Ctrl J", "duplicate"], ["Alt drag", "drag a copy"], ["Ctrl K", "cut the video at the playhead"], ["Del", "delete layer"], ["Alt H", "show / hide layer"],
  ["P", "play / pause (with the sound)"], [", / .", "previous / next frame"], ["< / >", "previous / next keyframe or marker"], ["K", "keyframe the selection now"],
  ["Shift K", "record: changes become keyframes"], ["M", "marker at the playhead (double click it to rename)"], ["Ctrl + drag", "on the timeline: no snapping"], ["Home", "back to the start"], ["Ctrl Z / Ctrl Shift Z", "undo / redo"], ["Ctrl Enter", "apply"], ["Ctrl S", "save the composition under a name"], ["Esc", "close (without apply)"], ["?", "this sheet"]];

// ------------------------------------------------------------------------------------------------ the window
class Director {
  constructor(node, manifest) {
    this.node = node; this.m = manifest;
    [this.W, this.H] = manifest.canvas; this.k = manifest.proxy_scale || 1;
    this.PW = Math.max(1, Math.round(this.W * this.k)); this.PH = Math.max(1, Math.round(this.H * this.k));
    this.view = "matrix"; this.tool = "move"; this.zoom = 1; this.panX = 0; this.panY = 0; this.sel = 0; this.space = false;
    this.undo = []; this.redo = []; this.maskCache = new Map(); this.uid = 1;
    this.comp = mkCanvas(this.PW, this.PH); this.cc = this.comp.getContext("2d");
    this.lyr = mkCanvas(this.PW, this.PH); this.lc = this.lyr.getContext("2d");
    this.msk = mkCanvas(this.PW, this.PH); this.mc = this.msk.getContext("2d");
    this.mtmp = mkCanvas(this.PW, this.PH); this.mtc = this.mtmp.getContext("2d");
    this.fxtmp = mkCanvas(this.PW, this.PH); this.fxc = this.fxtmp.getContext("2d");
    this.views = {}; this.labels = null; this.snapOn = true; this.guides = []; this.names = false;
    this.lq = "fast"; this.lsel = 0; this.dismissed = []; this.lightTimers = new Map();
    this.diff = this.diffDefaults(null); this.jobs = new Map();
    this.tl = { duration: 10, fps: 25, time: 0, markers: [], audio: null, beat: null, snap: true, clips: [], h3: { look: '', camera: '', avoid: '', audio: '' } }; this.autokey = false; this.playing = false;
    this.pm = { on: false, source: "", invert: false, grow: 0, feather: 0, view: "black" };                   // the projection mask slot (always on top of everything)
  }
  newId(prefix, list) { let i = list.length + 1; while (list.some(e => e.id === prefix + i)) i++; return prefix + i; }

  // ---- timeline (T1): keyframes on layer / light values; the layers always hold the values at this.tl.time
  animPaths(L) {
    const out = [...ANIM_LAYER.filter(p => L.kind === "image" || L.kind === "shape" || p === "opacity" || p === "visible")];
    if (L.kind === "adjust") out.push(...ANIM_ADJUST);
    if (L.kind === "shape") out.push("color", "shape.feather", ...Object.keys(L.shape || {}).filter(p => p.startsWith("c_")).map(p => "shape." + p));
    if (["image", "paint", "shape", "base", "adjust"].includes(L.kind)) out.push(...Object.keys(FX_DEF).map(k => "fx." + k));
    if (L.light_react) out.push("light_react.amount");
    if (L.height && L.kind === "image") out.push("height.value", "height.angle", "height.relief");
    if (L.kind === "light" && L.light) {
      out.push(...ANIM_RIG);
      for (const q of L.light.lights) out.push(...ANIM_LAMP.filter(f => q[f] !== undefined || f === "on").map(f => `light.lights.#${q.id}.${f}`));
      for (const g of L.light.glow) out.push(...ANIM_GLOW.map(f => `light.glow.#${g.id}.${f}`));
    }
    return out;
  }
  pathLabel(L, p) {
    const m = p.match(/^light\.(lights|glow)\.#([^.]+)\.(.+)$/);
    if (m) { const list = L.light?.[m[1]] || [], i = list.findIndex(e => e.id === m[2]), e = list[i];
      return `${m[1] === "lights" ? (e?.type || "lamp") + " " + (i + 1) : "glow " + (i + 1)} ${m[3]}`; }
    return p.replace(/^shape\.c_/, "shader ").replace(/^light\./, "").replace(/^adjust\./, "").replace("projector.brightness", "projector").replace(/_/g, " ");
  }
  syncEval() {                                       // remember what every value is now (edits are found against it)
    this.evalCache = new Map();
    for (const L of this.layers || []) { const c = {}; for (const p of this.animPaths(L)) c[p] = pathGet(L, p); this.evalCache.set(L, c); }
  }
  recordKeys() {                                     // edits since the last look: keyframes where the value animates (or auto-key)
    if (!this.layers || !this.evalCache) return;
    const t = this.tl.time;
    for (const L of this.layers) {
      let c = this.evalCache.get(L); if (!c) { c = {}; this.evalCache.set(L, c); }
      for (const p of this.animPaths(L)) {
        const v = pathGet(L, p);
        if (!(p in c)) { c[p] = v; continue; }
        if (v === c[p] || v === undefined) continue;
        const keys = L.anim?.[p];
        if (keys?.length || this.autokey) {                                  // keys hold values without the behaviours' offsets
          L.anim = L.anim || {};
          if (!keys?.length && t > 0 && c[p] !== undefined) L.anim[p] = [{ t: 0, v: this.unmoved(L, p, c[p]), e: "smooth" }];   // animate from the old value
          this.putKey(L, p, t, this.unmoved(L, p, v));
        }
        c[p] = v;
      }
    }
  }
  putKey(L, p, t, v) {
    const keys = (L.anim = L.anim || {})[p] = L.anim[p] || [];
    const k = keys.find(q => Math.abs(q.t - t) < 0.5 / this.tl.fps);
    if (k) k.v = v; else { keys.push({ t, v, e: "smooth" }); keys.sort((a, b) => a.t - b.t); }
    this.tlDirty = true;
  }
  applyTime(t) {                                     // write every animated value at time t into the layers
    this.recordKeys();
    this.tl.time = Math.max(0, Math.min(this.tl.duration, t));
    for (const L of this.layers || []) {
      const loops = L.motion?.length ? loopModes(L.motion) : {};
      for (const [p, keys] of Object.entries(L.anim || {})) {
        if (!keys.length) { delete L.anim[p]; continue; }
        const v = keyedValue(keys, this.tl.time, loops[p]); if (v !== undefined) pathSet(L, p, v);
      }
      if (L.motion?.length || L._rest || L._off) this.applyMotion(L);
    }
    this.syncEval();                                 // region masks stay cached: selectors are not animated
    this.syncVideos(this.playing);
  }
  restOf(L, p) {                                     // a behaviour's base value: moved by what the user changed since it was applied
    const cur = pathGet(L, p), r = L._rest?.[p], a = L._applied?.[p];
    if (r === undefined || a === undefined) return this.unmoved(L, p, cur);
    return typeof cur === "number" && typeof r === "number" && typeof a === "number" ? r + (cur - a) : cur === a ? r : cur;
  }
  unmoved(L, p, v) {                                 // a shown value without what the behaviours added at the last frame
    const o = L._off?.[p]; return typeof v === "number" && typeof o === "number" ? v - o : v;
  }
  motionCtx() {                                     // beats / markers / loudness for pulse and audio behaviours (cached)
    const off = this.tl.audio?.offset || 0, key = [this.tl.beat?.bpm, this.tl.beat?.phase, off, this.tl.duration, (this.tl.markers || []).map(m => m.t).join(",")].join("|");
    if (this._mctx?.key !== key) this._mctx = { key, beats: beatTimes(this.tl.beat, off, this.tl.duration), markers: (this.tl.markers || []).map(m => m.t).filter(Number.isFinite).sort((a, b) => a - b), offset: off };
    this._mctx.tracks = this.m.tracks || null; this._mctx.canvas = [this.W, this.H];
    const file = this.tl.audio?.file || "";
    const wantLevel = file && this.layers?.some(L => this.shaderListens(L) || L.motion?.some(b => b.on !== false && (b.type === "audio" || b.type === "field" && b.curve === "level")));
    if (wantLevel && this._levelFile !== file) {       // the node's own curve (motion.level_curve), so preview = render
      this._levelFile = file; this._level = null;
      api.fetchApi("/kubakub/director/level", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ file }) })
        .then(r => r.json()).then(j => { if (this._levelFile !== file || !Array.isArray(j.level) || this.closed) return;
          this._level = j.level; this.applyTime(this.tl.time); this.draw(); })
        .catch(e => console.warn("[kubakub director] level", e));
    }
    this._mctx.level = this._levelFile === file ? this._level : null;
    const wantBands = file && this.layers?.some(L => this.shaderListens(L) || L.motion?.some(b => b.on !== false && (b.type === "audio" && M_BANDS.includes(b.band) || b.type === "swap" && M_BANDS.includes(b.trigger) || b.type === "field" && (M_BANDS.includes(b.curve) || b.curve === "level" && M_BANDS.includes(b.band)))));
    if (wantBands && this._soundFile !== file) {       // loudness and hits per band (kubakub/sound.py), so preview = render
      this._soundFile = file; this._sound = null;
      api.fetchApi("/kubakub/director/level", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ file, bands: true }) })
        .then(r => r.json()).then(j => { if (this._soundFile !== file || !j.hits || this.closed) return;
          this._sound = { hits: j.hits, bands: j.bands || {} }; this.applyTime(this.tl.time); this.draw(); this.drawTimeline(); if (this.cur()) this.renderMotion(this.cur()); })
        .catch(e => console.warn("[kubakub director] bands", e));
    }
    const snd = this._soundFile === file ? this._sound : null;
    if (this._mctx.hits !== (snd?.hits || null)) { this._mctx.hits = snd?.hits || null; this._mctx.bands = snd?.bands || null; delete this._mctx._swapTimes; delete this._mctx._fieldTriggers; }
    return this._mctx;
  }
  swapNow() {                                        // {layer id: [[clip, weight] ...]} of the swap groups at the playhead (kept per frame)
    if (!this.layers?.some(L => swapOf(L.motion))) return null;
    const ctx = this.motionCtx();
    const key = `${this.tl.time}|${this.tl.duration}|${ctx.key}|${ctx.hits ? this._soundFile : ""}|` + this.layers.map(L => `${L.id}:${L.kind}:${L.clip || ""}:${(b => b ? stable(b) : "")(swapOf(L.motion))}`).join(";");
    if (this._swapNow?.key !== key) this._swapNow = { key, map: swapClips(this.layers, this.tl.time, this.tl.duration, ctx) };
    return this._swapNow.map;
  }
  swapMixOf(L) {                                     // the masks a layer shows through now, or null when it has its own
    const m = this.swapNow()?.[(L._copyOf || L).id];
    return !m || (m.length === 1 && m[0][0] === L.clip) ? null : m;
  }
  applyMotion(L) {                                   // behaviours on top of the keyed / rest values; the rest values are what is saved
    const offs = motionOffsets(L.motion || [], this.tl.time, this.tl.duration, this.motionCtx());
    const touched = new Set(Object.keys(offs).flatMap(p => p === "scale" ? ["x", "y", "w", "h"] : [p]));
    const keyed = p => !!L.anim?.[p]?.length;
    L._rest = L._rest || {}; L._applied = L._applied || {};
    for (const p of Object.keys(L._rest)) if (!touched.has(p) || keyed(p)) {         // no longer moved: back to rest
      if (!keyed(p)) pathSet(L, p, this.restOf(L, p));
      delete L._rest[p]; delete L._applied[p];
    }
    for (const p of Object.keys(L._off || {})) if (!touched.has(p) && !keyed(p)) pathSet(L, p, this.unmoved(L, p, pathGet(L, p)));
    for (const p of touched) if (!keyed(p)) { const r = this.restOf(L, p); if (typeof r === "number") { L._rest[p] = r; pathSet(L, p, r); } }
    const base = {}, off = {};
    const vals = composeMotion(offs, p => { const v = pathGet(L, p); if (!(p in base)) base[p] = v; return v; });
    for (const [p, v] of Object.entries(vals)) {
      pathSet(L, p, v); if (!keyed(p) && p in L._rest) L._applied[p] = v;
      if (typeof base[p] === "number") off[p] = v - base[p];
    }
    for (const p of Object.keys(L._rest)) if (!(p in L._applied) || !(p in vals)) { L._applied[p] = pathGet(L, p); }
    if (Object.keys(off).length) L._off = off; else delete L._off;
    if (!Object.keys(L._rest).length) { delete L._rest; delete L._applied; }
  }
  fxShown(L) {                                     // effect groups in the inspector: in use, animated, or just added
    const f = fxOf(L), added = (this._fxAdded ||= new WeakMap()).get(L) || [], mv = (L.motion || []).map(b => String(b.path || ""));
    return FX_GROUPS.filter(([name, , keys]) => f[keys[0]] > 0 || added.includes(name) || keys.some(k => mv.includes("fx." + k))).map(g => g[0]);
  }
  fillRanges() {                                   // the orange part of every slider track
    for (const el of document.querySelectorAll(".kkd-root input[type=range], .kkd-pop input[type=range]")) {
      const lo = el.min === "" ? 0 : +el.min, hi = el.max === "" ? 100 : +el.max;
      el.style.setProperty("--p", Math.max(0, Math.min(100, (+el.value - lo) / ((hi - lo) || 1) * 100)) + "%");
    }
  }
  renderMotion(L) {
    const el = this.$("g-motion"), paths = this.motionPaths(L);
    el.hidden = !paths.length; if (el.hidden) return;
    const box = L.kind === "image" || L.kind === "shape", mv = L.motion || [];
    const opt = (v, cur, label) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(label ?? v)}</option>`;
    const lbl = p => p === "position" ? "position (x y)" : p === "scale" ? "scale %" : this.pathLabel(L, p);
    const num = (b, i, k, label) => `<label class="kkd-mf"><span>${label}</span><input type="text" inputmode="decimal" data-num data-mi="${i}" data-mk="${k}" value="${+(b[k] ?? mDefault(b, k))}"></label>`;
    el.kkdHTML = `<div class="kkd-sub" data-tip="Procedural motion on top of the keyframes: wiggle, oscillate, drift, random steps, looped keyframes. Several add up; the node renders them per frame">behaviours <span class="kkd-grow"></span>
      <select data-id="m-add" style="font-size:12px;max-width:150px"><option value="">+ behaviour</option>${M_PRESETS.map(([l, needBox, pr], i) => needBox && !box ? ""
        : (pr.type === "stagger" || pr.type === "swap" || pr.type === "field") && !L.clip ? `<option value="${i}" disabled>${l} (clip to regions first)</option>` : `<option value="${i}">${l}</option>`).join("")}</select></div>` +
      mv.map((b, i) => `<div class="kkd-mcard ${b.on === false ? "off" : ""}">
        <div class="kkd-mhead"><select data-mi="${i}" data-mk="type">${M_TYPES.map(t => opt(t, b.type)).join("")}</select>
          ${b.type === "repeat" ? `<select disabled><option>copies of this layer</option></select>` : (b.type === "stagger" || b.type === "field") ? `<select disabled><option>regions (${esc(L.clip || "no clip")})</option></select>` : b.type === "swap" ? `<select disabled><option>masks (${esc(L.clip || "no clip")})</option></select>` : `<select data-mi="${i}" data-mk="path">${(pl => (pl.includes(b.path) ? "" : `<option value="" selected>— pick a value —</option>`) + pl.map(p => opt(p, b.path, lbl(p))).join(""))(b.type === "loop" ? this.loopPaths(L) : paths)}</select>`}
          <input type="checkbox" data-mi="${i}" data-mk="on" ${b.on === false ? "" : "checked"} data-tip="On / off"><button class="kkd-x" data-mdel="${i}" data-tip="Remove">×</button></div>
        <div class="kkd-mgrid">${(M_PARAMS[b.type] || []).map(([k, l]) => num(b, i, k, l)).join("")}
          ${b.type === "oscillate" ? `<label class="kkd-mf"><span>wave</span><select data-mi="${i}" data-mk="wave">${["sine", "triangle", "square", "saw", ...(b.path === "position" ? ["circle"] : [])].map(w => opt(w, b.wave || "sine")).join("")}</select></label>` : ""}
          ${b.type === "repeat" ? `<label class="kkd-mf"><span>layout</span><select data-mi="${i}" data-mk="layout">${[["line", "line"], ["grid", "grid"], ["radial", "ring"]].map(([v, l]) => opt(v, b.layout || "line", l)).join("")}</select></label>`
            + ((b.layout || "line") === "radial" ? num(b, i, "radius", "radius px") + num(b, i, "start", "start °") + `<label class="kkd-mf"><span>orient</span><input type="checkbox" data-mi="${i}" data-mk="orient" ${b.orient ? "checked" : ""}></label>`
              : num(b, i, "dx", "step x px") + num(b, i, "dy", "step y px") + (b.layout === "grid" ? num(b, i, "cols", "columns") : "")) : ""}
          ${b.type === "stagger" ? `<label class="kkd-mf"><span>mode</span><select data-mi="${i}" data-mk="mode">${[["sequence", "sequence"], ["chase", "chase"], ["wave", "wave"], ["random", "random"]].map(([v, l]) => opt(v, b.mode || "sequence", l)).join("")}</select></label>
            <label class="kkd-mf"><span>order</span><select data-mi="${i}" data-mk="order">${[["left", "left → right"], ["right", "right → left"], ["top", "top → bottom"], ["bottom", "bottom → top"], ["centre", "centre → out"], ["outside", "outside → in"], ["size", "biggest first"], ["random", "random"]].map(([v, l]) => opt(v, b.order || "left", l)).join("")}</select></label>`
            + ((b.mode || "sequence") === "sequence" ? `<label class="kkd-mf"><span>direction</span><select data-mi="${i}" data-mk="direction">${[["in", "turn on"], ["out", "turn off"]].map(([v, l]) => opt(v, b.direction || "in", l)).join("")}</select></label>` : "")
            + (b.mode === "chase" ? num(b, i, "hold", "hold s") : b.mode === "wave" ? num(b, i, "period", "period s") : b.mode === "random" ? num(b, i, "density", "on 0-1") + num(b, i, "seed", "seed") : "")
            + (b.order === "random" && b.mode !== "random" ? num(b, i, "seed", "seed") : "") : ""}
          ${b.type === "field" ? (() => { const kind = FIELD_KINDS.includes(b.field) ? b.field : "edge distance", eff = FIELD_EFFECTS.includes(b.effect) ? b.effect : "reveal", cv = FIELD_CURVES.includes(b.curve) ? b.curve : "ramp", trig = FIELD_TRIGGERS.includes(cv);
            const chk = (k, label, tip) => `<label class="kkd-mf" data-tip="${tip}"><span>${label}</span><input type="checkbox" data-mi="${i}" data-mk="${k}" ${b[k] ? "checked" : ""}></label>`;
            return `<label class="kkd-mf" data-tip="The grey ramp the move runs along. edge → middle: from each region's edge inward. direction: a wipe. from a point: an iris. region by region: one region after another. noise: a dissolve"><span>along</span><select data-mi="${i}" data-mk="field">${[["edge distance", "edge → middle"], ["direction", "direction"], ["radial", "from a point"], ["region order", "region by region"], ["noise", "noise"]].map(([v, l]) => opt(v, kind, l)).join("")}</select></label>`
            + (kind === "region order" || kind === "noise" ? "" : `<label class="kkd-mf" data-tip="each region: every region runs on its own (all windows open at once). all together: one move over all of them (a wipe across the facade)"><span>per</span><select data-mi="${i}" data-mk="per">${[["each region", "each region"], ["all together", "all together"]].map(([v, l]) => opt(v, b.per || "each region", l)).join("")}</select></label>`)
            + (kind === "direction" && !arrowOf(b.vec) ? num(b, i, "angle", "angle °") : "")
            + (kind === "radial" && b.per === "all together" && !arrowOf(b.vec) ? num(b, i, "cx", "centre x 0-1") + num(b, i, "cy", "centre y 0-1") : "")
            + (kind === "direction" || (kind === "radial" && b.per === "all together") ? `<label class="kkd-mf" data-tip="${kind === "direction" ? (b.per === "all together" ? "Drag an arrow on the picture: the move starts at its start and ends at its end (for example from one window corner to the other)" : "Drag an arrow on the picture: every region runs in its direction") : "Drag an arrow on the picture: it starts at the centre and is as long as the move reaches"}"><span>arrow</span><span style="display:flex;gap:4px"><button class="kkd-pill" data-mvec="${i}" aria-pressed="${this.armed()?.b === b}">${arrowOf(b.vec) ? "redraw" : "draw"}</button>${arrowOf(b.vec) ? `<button class="kkd-pill" data-mvecx="${i}" data-tip="Remove the arrow: angle and centre count again">clear</button>` : ""}</span></label>` : "")
            + (kind === "region order" ? `<label class="kkd-mf"><span>order</span><select data-mi="${i}" data-mk="order">${[["left", "left → right"], ["right", "right → left"], ["top", "top → bottom"], ["bottom", "bottom → top"], ["centre", "centre → out"], ["outside", "outside → in"], ["size", "biggest first"], ["random", "random"]].map(([v, l]) => opt(v, b.order || "left", l)).join("")}</select></label>` + (b.order === "random" ? num(b, i, "seed", "seed") : "") : "")
            + (kind === "noise" ? num(b, i, "noise_px", "blob px") + num(b, i, "seed", "seed") : "")
            + chk("invert", "the other way", "The move runs from white to black: from the middle out, right to left, the last region first")
            + `<label class="kkd-mf" data-tip="reveal: the clip appears along the ramp. hide: it goes. band: a stripe travels through. rings: stripes that keep running"><span>effect</span><select data-mi="${i}" data-mk="effect">${FIELD_EFFECTS.map(v => opt(v, eff)).join("")}</select></label>`
            + num(b, i, "soft", "soft edge 0-1") + (eff === "band" || eff === "rings" ? num(b, i, "width", "stripe 0-1") : "") + (eff === "rings" ? num(b, i, "rings", "rings") : "")
            + `<label class="kkd-mf" data-tip="Seconds a place keeps glowing after the move has passed. 0 = no trail">${"<span>trail s</span>"}<input type="text" inputmode="decimal" data-num data-mi="${i}" data-mk="trail" value="${+(b.trail ?? 0)}"></label>`
            + `<label class="kkd-mf" data-tip="How the move runs over time. ramp: once. saw: again and again. triangle / sine: there and back. square: on / off. random: a new place every cycle. noise: wanders. sound level: follows the loudness. beats, bars, markers, hits: each one starts a ramp"><span>curve</span><select data-mi="${i}" data-mk="curve">${[["ramp", "ramp (once)"], ["saw", "saw (repeat)"], ["triangle", "triangle"], ["sine", "sine"], ["square", "square"], ["random", "random"], ["noise", "noise"], ["level", "sound level"], ["beats", "on beats"], ["bars", "on bars"], ["markers", "on markers"], ["low", "on low hits"], ["mid", "on mid hits"], ["high", "on high hits"]].map(([v, l]) => opt(v, cv, l)).join("")}</select></label>`
            + (cv === "level" ? "" : num(b, i, "cycle", trig ? "ramp s" : "cycle s"))
            + `<label class="kkd-mf" data-tip="Where the curve starts: 0 = nothing yet, 1 = all of it"><span>from</span><input type="text" inputmode="decimal" data-num data-mi="${i}" data-mk="from" value="${+(b.from ?? 0)}"></label>` + num(b, i, "to", "to")
            + (cv === "ramp" || cv === "saw" || cv === "triangle" || trig ? `<label class="kkd-mf"><span>easing</span><select data-mi="${i}" data-mk="easing">${EASES.map(v => opt(v, b.easing || "linear")).join("")}</select></label>` : "")
            + (cv === "square" ? num(b, i, "duty", "on 0-1") : "") + ((cv === "random" || cv === "noise") && kind !== "noise" && !(kind === "region order" && b.order === "random") ? num(b, i, "seed", "seed") : "")
            + (cv === "level" ? `<label class="kkd-mf" data-tip="The whole sound, or only its low (kick, bass), mid or high (hats, clicks) frequencies"><span>listen to</span><select data-mi="${i}" data-mk="band">${[["all", "everything"], ["low", "low"], ["mid", "mid"], ["high", "high"]].map(([v, l]) => opt(v, b.band || "all", l)).join("")}</select></label><label class="kkd-mf"><span>gain</span><input type="text" inputmode="decimal" data-num data-mi="${i}" data-mk="amount" value="${+(b.amount ?? 1)}"></label><label class="kkd-mf"><span>release s</span><input type="text" inputmode="decimal" data-num data-mi="${i}" data-mk="smooth" value="${+(b.smooth ?? 0.15)}"></label>` : "")
            + (trig ? (cv === "markers" ? "" : num(b, i, "nth", "every nth")) + `<label class="kkd-mf" data-tip="1 = each beat or hit runs the whole move again. More = each one moves on by one step of that many (e.g. the number of regions with 'region by region')"><span>steps</span><input type="text" inputmode="decimal" data-num data-mi="${i}" data-mk="steps" value="${+(b.steps ?? 1)}"></label>` + (M_BANDS.includes(cv) ? num(b, i, "threshold", "hit strength 0-1") + num(b, i, "gap", "min gap s") : "") : "");
          })() : ""}
          ${b.type === "swap" ? `<label class="kkd-mf" data-tip="loop: every layer moves on to the next mask. there and back: forwards, then backwards. random: a new shuffle every step"><span>order</span><select data-mi="${i}" data-mk="order">${[["loop", "loop"], ["pingpong", "there and back"], ["random", "random"]].map(([v, l]) => opt(v, b.order || "loop", l)).join("")}</select></label>
            <label class="kkd-mf" data-tip="What makes a step: the tempo of the sound, your markers, a fixed time, or a hit in the low (kick, bass), mid or high (hats, clicks) frequencies"><span>step on</span><select data-mi="${i}" data-mk="trigger">${[["beats", "beats"], ["bars", "bars"], ["markers", "markers"], ["every", "every … s"], ["low", "low hits"], ["mid", "mid hits"], ["high", "high hits"]].map(([v, l]) => opt(v, b.trigger || "beats", l)).join("")}</select></label>`
            + (b.trigger === "every" ? num(b, i, "every", "every s") : num(b, i, "nth", "every nth"))
            + (M_BANDS.includes(b.trigger) ? num(b, i, "threshold", "hit strength 0-1") + num(b, i, "gap", "min gap s") : "")
            + (b.order === "random" ? num(b, i, "seed", "seed") : "")
            + (mNum(b, "fade", 0) > 0 ? `<label class="kkd-mf" data-tip="With a fade: crossfade = the new picture fades in over the old one. out, then in = the layer fades out of its old mask first, then into the new one. Fade 0 = it just appears"><span>fade style</span><select data-mi="${i}" data-mk="transition">${[["cross", "crossfade"], ["dip", "out, then in"]].map(([v, l]) => opt(v, b.transition || "cross", l)).join("")}</select></label>` : "") : ""}
          ${b.type === "follow" ? `<label class="kkd-mf" data-tip="Which tracked thing the layer moves with: the biggest one, or one by its id (as kubakub tracker shows it)"><span>with</span><select data-mi="${i}" data-mk="track">${opt("biggest", String(b.track ?? "biggest"), "the biggest")}${(this.m.tracks?.tracks || []).slice(0, 200).map(tr => opt(String(tr.id), String(b.track ?? ""), `${tr.id} · ${tr.label || tr.kind} (${tr.box.length} fr)`)).join("")}</select></label>` : ""}
          ${b.type === "audio" ? `<label class="kkd-mf" data-tip="The whole sound, or only its low (kick, bass), mid or high (hats, clicks) frequencies"><span>listen to</span><select data-mi="${i}" data-mk="band">${[["all", "everything"], ["low", "low"], ["mid", "mid"], ["high", "high"]].map(([v, l]) => opt(v, b.band || "all", l)).join("")}</select></label>` : ""}
          ${b.type === "pulse" ? `<label class="kkd-mf"><span>on</span><select data-mi="${i}" data-mk="trigger">${[["beats", "beats"], ["bars", "bars"], ["markers", "markers"], ["every", "every … s"]].map(([v, l]) => opt(v, b.trigger || "beats", l)).join("")}</select></label>`
            + (b.trigger === "every" ? num(b, i, "every", "every s") : b.trigger === "markers" ? "" : num(b, i, "nth", "every nth")) : ""}
          ${b.path === "position" && (b.type === "drift" || b.type === "pulse" || b.type === "audio" || b.type === "oscillate" && b.wave !== "circle") ? num(b, i, "angle", "angle °") : ""}
          ${b.type === "repeat" ? "" : b.type === "loop" ? `<label class="kkd-mf"><span>mode</span><select data-mi="${i}" data-mk="mode">${["cycle", "pingpong", "continue"].map(m => opt(m, b.mode)).join("")}</select></label>`
            : `${num(b, i, "t_start", "from s")}<label class="kkd-mf"><span>to s</span><input type="text" inputmode="decimal" data-num data-mi="${i}" data-mk="t_end" value="${mNum(b, "t_end", -1) < 0 ? "" : esc(b.t_end)}" placeholder="end"></label>${b.type === "drift" || b.type === "stagger" || b.type === "field" ? "" : num(b, i, "fade", "fade s")}`}</div>
        ${b.type === "swap" ? `<div class="kkd-mwith" data-tip="The layers that trade masks with this one. Each needs its own 'clip to'. The pictures stay where they are: each layer shows through the mask of the next one, from the top of the layer list down">` +
          (this.layers.filter(q => q !== L && q.kind !== "base").map(q => `<label><input type="checkbox" data-mi="${i}" data-mwith="${esc(q.id)}" ${(b.with || []).includes(q.id) ? "checked" : ""} ${q.clip ? "" : "disabled"}><span>${esc(q.name || q.id)}</span><em>${q.clip ? esc(q.clip) : "no clip"}</em></label>`).join("") || "no other layers yet") + `</div>` +
          (() => { const n = (b.with || []).filter(id => this.layers.some(q => q.id === id && q.clip)).length, tr = b.trigger || "beats";
            const msg = !L.clip ? "clip this layer to regions first ('clip to')" : !n ? "tick the layers that trade masks with this one"
              : M_BANDS.includes(tr) ? (!this.tl.audio?.file ? "load a sound first (♪ audio in the timeline)" : !this._sound ? "listening to the sound…" : "")
              : tr === "markers" ? (this.tl.markers?.length ? "" : "no markers yet (M in the timeline)") : tr !== "every" && !this.tl.beat?.bpm ? "no beats yet: load a sound (♪ audio) or set the tempo" : "";
            const k = msg ? 0 : swapTimes(b, this.motionCtx(), this.tl.duration).length;
            return `<div class="kkd-lstatus">${msg || (k ? `${k} steps · ${n + 1} layers` : "no step in this range: lower the hit strength or pick another 'step on'")}</div>`; })() : ""}
        ${b.type === "loop" && !b.path ? `<div class="kkd-lstatus">key a value at two times or more first, then loop it</div>` : ""}
        ${b.type === "audio" && !this.tl.audio?.file ? `<div class="kkd-lstatus">load a sound first (♪ audio in the timeline)</div>` : ""}
        ${b.type === "follow" ? `<div class="kkd-lstatus">${!this.m.tracks ? "connect kubakub tracker to the director's 'tracks' and run once" : b.path !== "position" && b.path !== "scale" ? "follow moves the position or the scale" : `from ${mNum(b, "t_start", 0)} s the layer ${b.path === "scale" ? "grows and shrinks" : "moves"} with it · tracks: ${this.m.tracks.tracks.length} things, ${(this.m.tracks.n / (this.m.tracks.fps || 25)).toFixed(1)} s`}</div>` : ""}
        ${b.type === "pulse" && (b.trigger || "beats") !== "every" && (b.trigger === "markers" ? !this.tl.markers?.length : !this.tl.beat?.bpm) ? `<div class="kkd-lstatus">${b.trigger === "markers" ? "no markers yet (M in the timeline)" : "no beats yet: load a sound (♪ audio) or set the tempo"}</div>` : ""}</div>`).join("");
  }
  layerAt(L, t) {                                    // a copy of the layer with its keys and behaviours at time t (for delayed repeats)
    const c = copyLayer(L, true);
    const loops = loopModes(L.motion || []), keyed = new Set();
    for (const [p, keys] of Object.entries(L.anim || {})) if (keys.length) { const v = keyedValue(keys, t, loops[p]); if (v !== undefined) { pathSet(c, p, v); keyed.add(p); } }
    for (const p of Object.keys(L._rest || {})) if (!keyed.has(p)) pathSet(c, p, this.restOf(L, p));
    const offs = motionOffsets(L.motion || [], t, this.tl.duration, this.motionCtx());
    for (const [p, v] of Object.entries(composeMotion(offs, p => pathGet(c, p)))) pathSet(c, p, v);
    return c;
  }
  repeatCopies(L) {                                  // [the layer, copy 1, copy 2 …] (copies drawn below it)
    const rb = (L.kind === "image" || L.kind === "shape") ? repeatOf(L.motion) : null; if (!rb) return [L];
    const out = [L], delay = mNum(rb, "delay", 0), motion = (L.motion || []).filter(b => b.type !== "repeat");
    for (let k = 1; k < repeatCount(rb); k++) {
      const c = delay && !L.media ? this.layerAt(L, this.tl.time - k * delay) : copyLayer(L, true);
      c.id = L.id + "~" + k; c.motion = motion; c._copyOf = L;
      out.push(repeatApply(c, rb, k));
    }
    return out;
  }
  motionPaths(L) {                                   // numeric values a behaviour can move (+ position / scale for boxes)
    const box = L.kind === "image" || L.kind === "shape";
    return [...(box ? ["position", "scale"] : []), ...this.animPaths(L).filter(p => p !== "visible" && (p.startsWith("fx.") || typeof pathGet(L, p) === "number"))];
  }
  loopPaths(L) {                                     // keyed values a loop can repeat (position = x / y)
    const k2 = p => (L.anim?.[p] || []).length > 1, box = L.kind === "image" || L.kind === "shape";
    return [...(box && (k2("x") || k2("y")) ? ["position"] : []), ...Object.keys(L.anim || {}).filter(k2)];
  }
  syncShader() {                                     // the shader sliders of the selected layer show its values at the playhead
    const L = this.cur(); if (!L || !isShader(L)) return;
    for (const el of this.root.querySelectorAll('[data-id="sh-box"] [data-shc]')) { const v = +L.shape["c_" + el.dataset.shc]; if (!Number.isFinite(v) || document.activeElement === el) continue;
      el.value = v; const lab = el.parentElement.querySelector("[data-shcv]"); if (lab) lab.textContent = +v.toFixed(3); }
  }
  setTime(t, quiet) {
    this.applyTime(Math.round(t * this.tl.fps) / this.tl.fps); this.syncShader();
    if (!quiet) this._panels = true;                 // rendered with the next frame (key repeat / scrubbing: once per frame)
    this.draw();
  }
  keyNow() {                                         // K: keyframe every value of the selected layer (or lamp) as it is now
    const L = this.cur(); if (!L) return; this.snap();
    const lamp = L.kind === "light" ? L.light.lights[this.lsel] : null;
    for (const p of this.animPaths(L)) {
      if (lamp && p.startsWith("light.lights.") && !p.startsWith(`light.lights.#${lamp.id}.`)) continue;
      if (L.kind === "light" && !p.startsWith("light.") && !L.anim?.[p]) continue;
      const v = this.unmoved(L, p, pathGet(L, p)); if (v !== undefined) this.putKey(L, p, this.tl.time, v);
    }
    this.syncEval(); this.drawTimeline(); this.scheduleDraft();
  }
  // ---- H3 clips (rendered by the 'kubakub keyframe clips' node after the director)
  addClip() {
    const t = this.tl.time, ms = this.tl.markers.map(m => m.t).sort((a, b) => a - b);
    let a = [...ms].reverse().find(m => m <= t + 1e-6), b = ms.find(m => m > t + 1e-6);
    if (a === undefined || b === undefined || b - a < 0.4) { a = t; b = Math.min(this.tl.duration, t + 3); }
    this.snap();
    const id = this.newId("c", this.tl.clips);
    this.tl.clips.push({ id, t_start: +a.toFixed(2), t_end: +b.toFixed(2), mode: "keyframes", prompt: "", audio: "", refs: [], raw: false, on: true });
    this.tl.clips.sort((x, y) => x.t_start - y.t_start);
    this.scheduleDraft(); this.drawTimeline(); return id;
  }
  openClips(focus) {
    if (!this.clipPop) {
      this.clipPop = document.createElement("div"); this.clipPop.className = "kkd-pop"; this.clipPop.hidden = true;
      this.clipPop.style.maxHeight = "70vh"; this.clipPop.style.overflow = "auto"; this.clipPop.style.width = "min(520px, calc(100vw - 32px))";
      this.root.appendChild(this.clipPop);
      const P = this.clipPop, C = () => this.tl.clips;
      const clipOf = el => C().find(c => c.id === el.closest("[data-cid]")?.dataset.cid);
      P.addEventListener("input", e => {
        const t = e.target, k = t.dataset.h3;
        if (k) { this.once(); this.tl.h3[k] = t.value; this.scheduleDraft(); return; }
        const c = clipOf(t), f = t.dataset.cf; if (!c || !f) return;
        if (f === "prompt" || f === "audio") { this.once(); c[f] = t.value; this.scheduleDraft(); }
      });
      P.addEventListener("change", e => {
        const t = e.target;
        if (t.dataset.pin !== undefined) {           // a marker pins its frame: H3 passes through the director's picture there
          const m = this.tl.markers[+t.dataset.pin]; if (!m) return;
          this.snap(); if (t.checked) m.anchor = true; else delete m.anchor;
          this.scheduleDraft(); this.renderClips(); this.drawTimeline(); return;
        }
        const c = clipOf(t), f = t.dataset.cf; if (!c || !f || f === "prompt" || f === "audio") return;
        this.snap();
        if (f === "t_start" || f === "t_end") { const v = parseFloat(t.value); if (Number.isFinite(v)) c[f] = Math.max(0, Math.min(this.tl.duration, v));
          if (c.t_end < c.t_start + 0.2) c.t_end = Math.min(this.tl.duration, c.t_start + 0.2); this.tl.clips.sort((x, y) => x.t_start - y.t_start); }
        if (f === "mode") c.mode = t.value;
        if (f === "ref") { const v = t.value; c.refs = t.checked ? [...new Set([...c.refs, v])] : c.refs.filter(r => r !== v); }
        this.scheduleDraft(); this.renderClips(); this.drawTimeline();
      });
      P.addEventListener("click", e => {
        const t = e.target;
        if (t.closest("[data-cadd]")) { const id = this.addClip(); this.renderClips(id); return; }
        const c = clipOf(t); if (!c) return;
        const act = t.closest("[data-cact]")?.dataset.cact; if (!act) return;
        if (act !== "go") this.snap();
        if (act === "start") c.t_start = +this.tl.time.toFixed(2);
        if (act === "end") c.t_end = +this.tl.time.toFixed(2);
        if (act === "raw") c.raw = !c.raw;
        if (act === "on") c.on = !c.on;
        if (act === "go") this.setTime(c.t_start);
        if (act === "del") this.tl.clips = this.tl.clips.filter(q => q !== c);
        if (c.t_end < c.t_start + 0.2) c.t_end = Math.min(this.tl.duration, c.t_start + 0.2);
        this.scheduleDraft(); this.renderClips(); this.drawTimeline();
      });
    }
    this.renderClips(typeof focus === "number" ? this.tl.clips[focus]?.id : null);
    const r = this.$("tl-h3").getBoundingClientRect(); this.clipPop.hidden = false;
    this.clipPop.style.left = Math.max(16, Math.min(r.left, innerWidth - this.clipPop.offsetWidth - 16)) + "px";
    this.clipPop.style.top = Math.max(16, r.top - this.clipPop.offsetHeight - 8) + "px";
  }
  renderClips(focusId) {
    const P = this.clipPop, H = this.tl.h3;
    const layers = this.layers.filter(q => q.kind === "image" || q.kind === "paint");
    const refBox = (c, v, label) => `<label style="white-space:nowrap;font-size:12px"><input type="checkbox" data-cf="ref" value="${esc(v)}" ${c.refs.includes(v) ? "checked" : ""}> ${esc(label)}</label>`;
    P.innerHTML = `<h3>h3 clips</h3>
      <div class="kkd-lstatus">Rendered by the <b>kubakub keyframe clips</b> node after <b>kubakub director sequence</b>. Keyframes: the frames at start and end, H3 animates between them (fl2va). Reference: layers / music / the sequence as references (ref2va). Named markers inside a clip become its timeline beats.</div>
      <div class="kkd-sub">for all clips</div>
      <div class="kkd-field"><span>look</span><textarea data-h3="look" placeholder="the look: light, colours, materials, mood">${esc(H.look)}</textarea></div>
      <div class="kkd-field"><span>camera</span><input type="text" data-h3="camera" value="${esc(H.camera)}" placeholder="locked-off, no camera movement (default)"><span></span></div>
      <div class="kkd-field"><span>sound</span><input type="text" data-h3="audio" value="${esc(H.audio)}" placeholder="default sound (each clip can say its own)"><span></span></div>
      <div class="kkd-field"><span>avoid</span><input type="text" data-h3="avoid" value="${esc(H.avoid)}" placeholder="no text, the architecture never changes (default)"><span></span></div>
      <div class="kkd-sub">clips <span class="kkd-grow"></span><button class="kkd-pill" style="padding:2px 8px;font-size:12px" data-cadd data-tip="A clip between the markers around the playhead, or the next 3 s">+ clip</button></div>
      ${this.tl.clips.map(c => `<div data-cid="${esc(c.id)}" style="border:1px solid ${c.id === focusId ? "var(--orange)" : "var(--line)"};border-radius:10px;padding:8px;margin:6px 0;${c.on === false ? "opacity:.5" : ""}">
        <div class="kkd-field" style="grid-template-columns:auto auto auto auto auto auto 1fr auto"><span>from</span><input type="text" data-cf="t_start" value="${esc(c.t_start)}" style="width:56px">
          <button class="kkd-pill" style="padding:1px 7px;font-size:12px" data-cact="start" data-tip="Start at the playhead">here</button>
          <span>to</span><input type="text" data-cf="t_end" value="${esc(c.t_end)}" style="width:56px">
          <button class="kkd-pill" style="padding:1px 7px;font-size:12px" data-cact="end" data-tip="End at the playhead">here</button><span></span>
          <button class="kkd-x" data-cact="del" data-tip="Remove the clip">×</button></div>
        <div class="kkd-field"><span>type</span><select data-cf="mode"><option value="keyframes" ${c.mode === "keyframes" ? "selected" : ""}>keyframes (start + end frame)</option><option value="reference" ${c.mode === "reference" ? "selected" : ""}>reference (layers, music, sequence)</option></select><span></span></div>
        <div class="kkd-field"><textarea data-cf="prompt" placeholder="what happens in this clip">${esc(c.prompt)}</textarea></div>
        <div class="kkd-field"><span>sound</span><input type="text" data-cf="audio" value="${esc(c.audio)}" placeholder="the sound of this clip (optional)"><span></span></div>
        ${c.mode !== "reference" ? (() => { const ms = this.tl.markers.map((m, i) => [m, i]).filter(([m]) => m.t > c.t_start && m.t < c.t_end);
          return ms.length ? `<div style="display:flex;flex-wrap:wrap;gap:4px 12px;margin:4px 0;font-size:12px" data-tip="A pinned marker makes H3 pass through the director's picture at that moment (a keyframe in the middle of the clip); unpinned named markers are beats in the prompt">
            <span style="color:var(--muted)">pin frames:</span>${ms.map(([m, i]) => `<label style="white-space:nowrap"><input type="checkbox" data-pin="${i}" ${m.anchor ? "checked" : ""}> ${esc(m.name || "marker")} · ${m.t.toFixed(2)} s</label>`).join("")}</div>`
            : `<div class="kkd-lstatus">add markers (M) inside the clip to pin frames in its middle</div>`; })() : ""}
        ${c.mode === "reference" ? `<div style="display:flex;flex-wrap:wrap;gap:4px 12px;margin:4px 0">${refBox(c, "sequence", "the sequence itself")}${refBox(c, "music", "the timeline music")}${layers.map(q => refBox(c, "layer:" + q.id, q.name)).join("")}</div>` : ""}
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button class="kkd-pill" style="padding:1px 8px;font-size:12px" data-cact="go">go to</button>
          <button class="kkd-pill" style="padding:1px 8px;font-size:12px" data-cact="raw" aria-pressed="${!!c.raw}" data-tip="Send the prompt exactly as written (no H3 structure, no enhancing)">raw</button>
          <button class="kkd-pill" style="padding:1px 8px;font-size:12px" data-cact="on" aria-pressed="${c.on !== false}">${c.on === false ? "off" : "on"}</button></div>
      </div>`).join("") || `<div class="kkd-lstatus">no clips yet</div>`}`;
    if (focusId) P.querySelector(`[data-cid="${focusId}"]`)?.scrollIntoView({ block: "nearest" });
  }
  togglePlay() {
    if (!this.layers) return;                        // still loading
    this.playing = !this.playing; this.$("tl-play").textContent = this.playing ? "pause" : "play";
    if (this._playRaf) { cancelAnimationFrame(this._playRaf); this._playRaf = 0; }
    const gen = this._playGen = (this._playGen || 0) + 1;     // any toggle retires the running loop
    if (!this.playing) { this.stopAudio(); this.syncVideos(false); this.renderInspector(); this.renderLayers(); this.draw(); return; }
    let last = performance.now(), clock = this.tl.time, shown = -1;
    if (this.au) this.startAudio(this.tl.time);
    const tick = now => {
      if (gen !== this._playGen || !this.playing || !this.root?.isConnected) { this._playRaf = 0; return; }
      clock = this.src ? this.audT0 + (this.actx.currentTime - this.audC0) : clock + (now - last) / 1000;   // the sound is the clock
      last = now;
      if (clock > this.tl.duration) { clock = 0; shown = -1; if (this.au) this.startAudio(0); }
      const fi = Math.floor(clock * this.tl.fps + 1e-6);                // one picture per timeline frame (= the export)
      if (fi === shown) { this._playRaf = requestAnimationFrame(tick); return; }
      shown = fi;
      try { this.applyTime(fi / this.tl.fps); this.drawNow(); this.drawTimeline(); }
      catch (e) { console.error("[kubakub director] play", e); this._playRaf = 0; this.togglePlay(); return; }
      this._playRaf = requestAnimationFrame(tick);
    };
    this._playRaf = requestAnimationFrame(tick);
  }
  // ---- sound: waveform, beats, playback in sync (Web Audio; the file lives in input/kuba_director)
  async loadAudio() {
    const a = this.tl.audio, tok = this._audTok = {}; this.au = null; this.stopAudio();
    const stale = () => this._audTok !== tok || this.tl.audio !== a || this.closed;
    if (a?.file) {
      try {
        const r = await fetch(inputURL(a.file)); if (stale()) return; if (!r.ok) throw new Error("file not found (" + r.status + ")");
        this.actx = this.actx || new (window.AudioContext || window.webkitAudioContext)();
        const ab = await this.actx.decodeAudioData(await r.arrayBuffer());
        if (stale()) return;
        const c0 = ab.getChannelData(0), c1 = ab.numberOfChannels > 1 ? ab.getChannelData(1) : c0;
        const N = 6000, per = ab.length / N, mn = new Float32Array(N), mx = new Float32Array(N);
        for (let i = 0; i < N; i++) { let lo = 0, hi = 0; for (let j = Math.floor(i * per), e = Math.min(ab.length, Math.floor((i + 1) * per)); j < e; j += 4) { const v = (c0[j] + c1[j]) / 2; if (v < lo) lo = v; if (v > hi) hi = v; } mn[i] = lo; mx[i] = hi; }
        this.au = { buffer: ab, mn, mx, N, dur: ab.duration };
        if (!this.tl.beat) {                         // tempo + grid, once per sound (saved with the composition)
          const step = Math.max(1, Math.round(ab.sampleRate / 11025)), x = new Float32Array(Math.floor(ab.length / step));
          for (let i = 0; i < x.length; i++) x[i] = (c0[i * step] + c1[i * step]) / 2;
          const r2 = analyzeBeats(x, ab.sampleRate / step); if (r2) { this.tl.beat = { bpm: r2.bpm, phase: r2.phase };
            for (const st of [...this.undo, ...this.redo]) if (st.tl.audio?.file === a.file && !st.tl.beat) st.tl.beat = { ...this.tl.beat }; }   // steps taken while it was read
        }
      } catch (e) { if (stale()) return; console.error("[kubakub director] audio", e); note("could not read the sound: " + e.message); }
    }
    this.fillTl(); this.drawTimeline();
  }
  async importAudio(file) {
    this.busy(true, "loading the sound");
    try {
      const name = await upload(file, (file.name || "sound").replace(/[^\w.\-]+/g, "_"), false);
      if (this.closed) return;
      this.snap();                                   // one step back: the sound before, with its beats and length
      const mine = this.tl.audio = { file: name, offset: 0, gain: 1 }; this.tl.beat = null;
      await this.loadAudio();
      if (this.tl.audio !== mine || this.closed) { this.busy(false); return; }     // replaced or removed meanwhile
      if (this.au) {
        const d = Math.min(600, Math.round(this.au.dur * 10) / 10);
        if (Math.abs(d - this.tl.duration) > 0.05) { this.tl.duration = d; note(`timeline length set to the sound: ${d} s${this.tl.beat ? " · " + this.tl.beat.bpm + " bpm" : ""}`); }
        this.setTime(Math.min(this.tl.time, d));
      }
      this.fillTl(); this.scheduleDraft();
    } catch (e) { note("sound import failed: " + e.message); }
    this.busy(false);
  }
  startAudio(t) {
    this.stopAudio(); if (!this.au || !this.actx) return;
    this.actx.resume?.();
    const src = this.actx.createBufferSource(), g = this.actx.createGain();
    src.buffer = this.au.buffer; g.gain.value = this.tl.audio?.gain ?? 1; src.connect(g).connect(this.actx.destination);
    const off = (this.tl.audio?.offset || 0) + t, now = this.actx.currentTime;
    if (off < this.au.dur) src.start(off < 0 ? now - off : now, Math.max(0, off));
    this.src = src; this.audT0 = t; this.audC0 = now;
  }
  stopAudio() { try { this.src?.stop(); } catch { /* not started */ } this.src = null; }
  beats() { return this.au || this.tl.beat ? beatTimes(this.tl.beat, this.tl.audio?.offset || 0, this.tl.duration) : []; }
  snapT(t, e, skip) {                                // nearest beat / marker / keyframe within 6 px (Ctrl = free)
    if (!this.tl.snap || e?.ctrlKey || e?.metaKey) return t;
    const g = this.tlGeom(), thr = 6 * g.dpr / Math.max(1, g.x1 - g.x0) * this.tl.duration;
    const cands = [0, this.tl.duration, ...this.beats(), ...this.tl.markers.filter(m => m !== skip).map(m => m.t),
      ...this.tlRows().flatMap(r => r.keys.filter(k => k !== skip).map(k => k.t))];
    let best = t, bd = thr;
    for (const c of cands) { const d = Math.abs(c - t); if (d < bd) { bd = d; best = c; } }
    return best;
  }
  tlRows() {                                         // the selected layer's animated values (keyframes, behaviours)
    const L = this.cur(); if (!L) return [];
    const rows = Object.keys(L.anim || {}).filter(p => L.anim[p]?.length && pathGet(L, p) !== undefined).map(p => ({ p, keys: L.anim[p] }));
    for (const b of L.motion || []) {
      const p = String(b.path || ""); if (!p || b.type === "loop" || b.type === "repeat") continue;
      if (!rows.some(r => r.p === p)) rows.push({ p, keys: [] });
    }
    return rows;
  }
  tlGeom() {
    const c = this.tlc, dpr = Math.min(devicePixelRatio || 1, 2), lab = 130 * dpr, pad = 8 * dpr, ruler = 22 * dpr, wave = this.au ? 30 * dpr : 0;
    const cur = this.cur(), mrow = cur?.vinfo ? 22 * dpr : 0;        // the selected video layer's clips
    return { dpr, lab, x0: lab + pad, x1: c.width - pad, ruler, wave, mrow, mtop: ruler + wave, top: ruler + wave + mrow, row: 16 * dpr };
  }
  tX(t) { const g = this.tlGeom(); return g.x0 + (g.x1 - g.x0) * t / Math.max(1e-6, this.tl.duration); }
  xT(x) { const g = this.tlGeom(); return Math.max(0, Math.min(this.tl.duration, (x - g.x0) / Math.max(1, g.x1 - g.x0) * this.tl.duration)); }
  drawTimeline() {
    const c = this.tlc; if (!c) return;
    const r = c.getBoundingClientRect(), g0 = this.tlGeom(), rows = this.tlRows();
    const h = Math.round(g0.top + (Math.max(1, rows.length) * 16 + 6) * g0.dpr);
    if (c.width !== Math.round(r.width * g0.dpr) || c.height !== h) { c.width = Math.max(10, Math.round(r.width * g0.dpr)); c.height = h; c.style.height = h / g0.dpr + "px"; }
    const g = this.tlGeom(), ctx = c.getContext("2d"), css = getComputedStyle(this.root);
    const ink = css.getPropertyValue("--muted").trim() || "#888", line = css.getPropertyValue("--line").trim() || "#ddd";
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.font = `${Math.round(11 * g.dpr)}px "Hanken Grotesk KKD", system-ui, sans-serif`; ctx.textBaseline = "middle";
    const D = this.tl.duration, step = D <= 5 ? 0.5 : D <= 20 ? 1 : D <= 60 ? 5 : D <= 300 ? 15 : 60;
    ctx.strokeStyle = line; ctx.fillStyle = ink; ctx.lineWidth = 1;
    for (let t = 0; t <= D + 1e-6; t += step) {
      const x = Math.round(this.tX(t)) + .5; ctx.beginPath(); ctx.moveTo(x, g.ruler - 6 * g.dpr); ctx.lineTo(x, c.height); ctx.stroke();
      ctx.fillText(`${+t.toFixed(1)}s`, x + 3 * g.dpr, 7 * g.dpr);
    }
    // beats (bars every 4th) on the ruler, thinned out when they get too dense
    const beats = this.beats(), px = beats.length > 1 ? this.tX(beats[1]) - this.tX(beats[0]) : 0;
    if (beats.length && px > 2 * g.dpr) {
      ctx.strokeStyle = LAV;
      beats.forEach((t, i) => { const bar = i % 4 === 0; if (!bar && px < 5 * g.dpr) return;
        const x = Math.round(this.tX(t)) + .5; ctx.lineWidth = bar ? 1.5 * g.dpr : 1; ctx.beginPath(); ctx.moveTo(x, g.ruler - (bar ? 9 : 5) * g.dpr); ctx.lineTo(x, g.ruler); ctx.stroke(); });
    }
    // waveform of the part of the sound the timeline plays
    if (this.au) {
      const a = this.au, off = this.tl.audio?.offset || 0, mid = g.ruler + g.wave / 2, amp = g.wave / 2 - 2 * g.dpr;
      ctx.fillStyle = "rgba(161,135,183,.55)";
      for (let x = Math.floor(g.x0); x < g.x1; x++) {
        const t0 = off + this.xT(x), t1 = off + this.xT(x + 1); if (t1 < 0 || t0 > a.dur) continue;
        const i0 = Math.max(0, Math.floor(t0 / a.dur * a.N)), i1 = Math.min(a.N - 1, Math.max(i0, Math.floor(t1 / a.dur * a.N)));
        let lo = 0, hi = 0; for (let i = i0; i <= i1; i++) { if (a.mn[i] < lo) lo = a.mn[i]; if (a.mx[i] > hi) hi = a.mx[i]; }
        ctx.fillRect(x, mid - hi * amp, 1, Math.max(1, (hi - lo) * amp));
      }
    }
    // H3 clips: bars across the top of the ruler
    (this.tl.clips || []).forEach(c => {
      const a = this.tX(c.t_start), b = this.tX(Math.min(c.t_end, D));
      ctx.fillStyle = c.on === false ? 'rgba(128,128,128,.35)' : c.mode === 'reference' ? 'rgba(161,135,183,.75)' : 'rgba(241,138,88,.75)';
      ctx.fillRect(a, 12 * g.dpr, Math.max(3, b - a), 5 * g.dpr);
    });
    // markers: orange flags with their names
    this.tl.markers.forEach((m, i) => {
      const x = Math.round(this.tX(m.t)) + .5, sel = this.tlMark === i;
      ctx.strokeStyle = ORANGE; ctx.lineWidth = sel ? 2 * g.dpr : 1; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, c.height); ctx.stroke();
      ctx.fillStyle = ORANGE; ctx.beginPath(); ctx.moveTo(x, g.ruler - 12 * g.dpr); ctx.lineTo(x + 7 * g.dpr, g.ruler - 8 * g.dpr); ctx.lineTo(x, g.ruler - 4 * g.dpr); ctx.fill();
      if (m.name) { ctx.fillStyle = sel ? ORANGE : ink; ctx.fillText(m.name.slice(0, 18), x + 9 * g.dpr, g.ruler - 8 * g.dpr); }
      if (m.anchor) { const s_ = 4 * g.dpr; ctx.save(); ctx.translate(x, g.ruler - 1 * g.dpr); ctx.rotate(Math.PI / 4); ctx.fillStyle = ORANGE;   // a pinned frame
        ctx.fillRect(-s_ / 2, -s_ / 2, s_, s_); ctx.restore(); }
    });
    const L = this.cur();
    if (g.mrow) this.drawClipRow(ctx, g, L, ink);
    if (L?.video?.on) {
      const a = this.tX(Math.max(0, L.video.t_start || 0)), b = this.tX(L.video.t_end >= 0 ? L.video.t_end : this.tl.duration);
      ctx.fillStyle = "rgba(241,138,88,.35)"; ctx.fillRect(a, g.ruler - 3 * g.dpr, Math.max(2, b - a), 3 * g.dpr);
    }
    ctx.fillStyle = ink;
    if (this.au) ctx.fillText((this.tl.audio?.file || "").split("/").pop().slice(0, 20), 6 * g.dpr, g.ruler + g.wave / 2);
    if (!rows.length) { ctx.fillText(this.autokey ? "recording: changes become keyframes" : "no keyframes on this layer · K keys it, ● records changes", 6 * g.dpr, g.top + g.row / 2 + 2 * g.dpr); }
    rows.forEach(({ p, keys }, i) => {                 // (a stagger row: steps over its regions)
      const y = g.top + i * g.row + g.row / 2 + 2 * g.dpr;
      const mv = (L.motion || []).filter(b => b.type !== "loop" && b.type !== "repeat" && b.path === p);
      ctx.fillStyle = ink; ctx.fillText((mv.length ? "~ " : "") + this.pathLabel(L, p).slice(0, 22), 6 * g.dpr, y);
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(g.x0, y); ctx.lineTo(g.x1, y); ctx.stroke();
      mv.forEach(b => {                              // behaviours: a wave over their range (a straight line for drift)
        const [t0, t1] = mSpan(b, D), a = this.tX(t0), e = this.tX(t1), amp = 3.5 * g.dpr;
        ctx.strokeStyle = b.on === false ? "rgba(128,128,128,.5)" : LAV; ctx.lineWidth = 1.5 * g.dpr; ctx.beginPath();
        if (b.type === "drift") { ctx.moveTo(a, y - amp); ctx.lineTo(e, y - amp); }
        else if (b.type === "stagger") { const n = Math.max(1, L._stg?.regs?.length || this.selectIds(L.clip || "").size || 1), st = Math.max(0, mNum(b, "step", 0.1));
          const k = Math.min(n, 60), e2 = Math.min(e, this.tX(t0 + n * st)); ctx.moveTo(a, y + amp);
          for (let j = 0; j < k; j++) { const x0 = a + (e2 - a) * j / k, x1 = a + (e2 - a) * (j + 1) / k, yy = y + amp - 2 * amp * (j + 1) / k; ctx.lineTo(x0, yy); ctx.lineTo(x1, yy); }
          if ((b.mode || "sequence") !== "sequence") ctx.lineTo(e, y + amp); }
        else if (b.type === "field") { const mc = this.motionCtx(), lo = Math.min(mNum(b, "from", 0), mNum(b, "to", 1)), hi = Math.max(mNum(b, "from", 0), mNum(b, "to", 1));   // its curve over its range
          const n = Math.max(8, Math.min(240, Math.round((e - a) / (2 * g.dpr))));
          for (let j = 0; j <= n; j++) { const v = (fieldProgress(b, t0 + (t1 - t0) * j / n, D, mc) - lo) / Math.max(1e-9, hi - lo), x = a + (e - a) * j / n, yy = y + amp - 3 * amp * Math.min(1, Math.max(0, v)); if (j) ctx.lineTo(x, yy); else ctx.moveTo(x, yy); } }
        else if (b.type === "swap") { for (const q of swapTimes(b, this.motionCtx(), D)) { const x = this.tX(q); ctx.moveTo(x, y + amp); ctx.lineTo(x, y - 2 * amp); } }
        else if (b.type === "pulse") { const mc = this.motionCtx(), ts = mTriggers(b, mc) || (() => { const st = Math.max(0.02, mNum(b, "every", 0.5)), o = []; for (let q = t0; q <= t1 + 1e-9 && o.length < 5000; q += st) o.push(q); return o; })();
          for (const q of ts) if (q >= t0 - 1e-9 && q <= t1) { const x = this.tX(q); ctx.moveTo(x, y + amp); ctx.lineTo(x, y - 2 * amp); } }
        else if (b.type === "audio") { const mc = this.motionCtx(), sm = Math.max(0, mNum(b, "smooth", 0.15));
          for (let x = a; x <= e; x += 2) { const v = Math.min(1.5, mLevel(mc, this.xT(x), sm)); x === a ? ctx.moveTo(x, y + amp - v * 2 * amp) : ctx.lineTo(x, y + amp - v * 2 * amp); } }
        else for (let x = a; x <= e; x += 2) { const q = (x - a) / (7 * g.dpr), v = b.type === "random" ? (Math.floor(q) % 2 ? 1 : -1) : Math.sin(q);
          x === a ? ctx.moveTo(x, y + v * amp) : ctx.lineTo(x, y + v * amp); }
        ctx.stroke();
      });
      const loop = loopModes(L.motion || [])[p];
      if (loop && keys.length > 1) {                 // looped keys: dashed after the last one
        const a = this.tX(keys[keys.length - 1].t); ctx.save(); ctx.setLineDash([4 * g.dpr, 3 * g.dpr]); ctx.strokeStyle = LAV; ctx.lineWidth = 1.5 * g.dpr;
        ctx.beginPath(); ctx.moveTo(a, y); ctx.lineTo(g.x1, y); ctx.stroke(); ctx.restore();
        ctx.fillStyle = LAV; ctx.fillText(loop === "continue" ? "→" : loop === "pingpong" ? "⇄" : "↻", Math.min(g.x1 - 12 * g.dpr, a + 6 * g.dpr), y - 5 * g.dpr);
      }
      keys.forEach((k, j) => {
        const x = this.tX(k.t), s = 6 * g.dpr, sel = this.tlSel && this.tlSel.p === p && this.tlSel.i === j;
        ctx.save(); ctx.translate(x, y); ctx.fillStyle = sel ? ORANGE : LAV;
        if (k.e === "hold") ctx.fillRect(-s / 2, -s / 2, s, s);                       // square = hold
        else { ctx.rotate(Math.PI / 4); ctx.fillRect(-s / 2, -s / 2, s, s); if (k.e === "linear") { ctx.fillStyle = "#fff"; ctx.fillRect(-s / 5, -s / 5, s / 2.5, s / 2.5); } }
        ctx.restore();
      });
    });
    const x = Math.round(this.tX(this.tl.time)) + .5;
    ctx.strokeStyle = ORANGE; ctx.lineWidth = 2 * g.dpr; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, c.height); ctx.stroke();
    const beatNo = beats.length ? beats.filter(b => b <= this.tl.time + 1e-6).length : 0;
    const t = this.$("tl-time"); if (t) t.textContent = `${this.tl.time.toFixed(2)} s · frame ${Math.round(this.tl.time * this.tl.fps)}` +
      (beatNo ? ` · bar ${Math.floor((beatNo - 1) / 4) + 1}.${(beatNo - 1) % 4 + 1}` : "");
  }
  drawClipRow(ctx, g, L, ink) {                      // video segments: solid = the file plays, faint = loop / hold fill
    const y0 = g.mtop + 3 * g.dpr, hh = g.mrow - 6 * g.dpr, D = this.tl.duration, fmt = v => (+v).toFixed(v < 10 ? 2 : 1);
    ctx.fillStyle = ink; ctx.fillText("video", 6 * g.dpr, y0 + hh / 2);
    for (const s of this.segsOf(L)) {
      const a = this.tX(Math.min(D, s.start)), n = this.tX(Math.min(D, s.start + Math.min(s.length, s.natural))), b = this.tX(Math.min(D, s.start + s.length));
      ctx.fillStyle = "rgba(161,135,183,.9)"; ctx.fillRect(a, y0, Math.max(2, n - a), hh);
      if (b > n + 0.5) { ctx.fillStyle = s.fill === "loop" ? "rgba(161,135,183,.5)" : "rgba(161,135,183,.25)"; ctx.fillRect(n, y0, b - n, hh);
        if (s.fill === "loop") { ctx.strokeStyle = "rgba(255,255,255,.5)"; ctx.lineWidth = 1;
          for (let x = n + s.natural / D * (g.x1 - g.x0); x < b - 1; x += Math.max(4, s.natural / D * (g.x1 - g.x0))) { ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y0 + hh); ctx.stroke(); } } }
      ctx.fillStyle = "rgba(0,0,0,.35)"; ctx.fillRect(a, y0, 3 * g.dpr, hh); ctx.fillRect(Math.max(a, b - 3 * g.dpr), y0, 3 * g.dpr, hh);   // grips
      const label = `${s.reverse ? "◀ " : ""}${s.speed !== 1 ? s.speed.toFixed(2).replace(/\.?0+$/, "") + "× · " : ""}${fmt(s.in)}–${fmt(s.out)} s${b > n + 0.5 ? " · " + s.fill : ""}`;
      if (b - a > ctx.measureText(label).width + 10 * g.dpr) { ctx.fillStyle = "#fff"; ctx.fillText(label, a + 6 * g.dpr, y0 + hh / 2); }
      if (this.segSel === s.i) { ctx.strokeStyle = ORANGE; ctx.lineWidth = 2 * g.dpr; ctx.strokeRect(a + g.dpr, y0 + g.dpr, Math.max(2, b - a) - 2 * g.dpr, hh - 2 * g.dpr); }
    }
  }
  dragSeg(td, rawT, e) {                             // move / trim in / trim out (Alt: speed, Shift: length with loop / hold)
    const { raw: r, s0, edge } = td, dur = td.L.vinfo.duration || s0.out, fps = this.tl.fps, dt = rawT - td.t0;
    const q = v => Math.round(v * fps) / fps, r4 = v => +(+v).toFixed(4);
    if (!edge) { r.start = r4(Math.max(0, this.snapT(q(s0.start + dt), e))); }
    else if (edge === "l") {
      const ns = this.snapT(q(s0.start > this.tl.duration ? rawT : s0.start + dt), e);
      const nin = Math.min(Math.max(0, s0.in + (ns - s0.start) * s0.speed), s0.out - 1 / fps);
      const start = s0.start + (nin - s0.in) / s0.speed;
      r.in = r4(nin); r.start = r4(Math.max(0, start));
      if (+r.length > 0) r.length = r4(Math.max(1 / fps, s0.length - (start - s0.start)));
    } else {
      const e0 = s0.start + s0.length, end = this.snapT(q(e0 > this.tl.duration ? rawT : e0 + dt), e), len = Math.max(1 / fps, end - s0.start);
      if (td.alt) { r.speed = r4(Math.min(20, Math.max(0.05, (s0.out - s0.in) / len))); r.length = -1; }
      else if (td.shift) r.length = r4(len);
      else { r.out = r4(Math.min(dur, Math.max(s0.in + 1 / fps, s0.in + len * s0.speed))); r.length = -1; }
    }
    this.applyTime(this.tl.time); this.drawNow(); this.drawTimeline();
  }
  splitVideo() {                                     // Ctrl K: cut the selected video layer at the playhead
    const L = this.cur(), t = this.tl.time; if (!L?.vinfo) { note("select a video layer to cut it"); return; }
    const at = mediaTime(this.segsOf(L), t); if (!at) { note("no video under the playhead on this layer"); return; }
    const [s, ts] = at; if (t - s.start < 1 / this.tl.fps || s.start + s.length - t < 1 / this.tl.fps) return;
    this.snap();
    const raw = L.media.segments[s.i], inFill = (t - s.start) >= s.natural - 1e-9;
    const A = { ...raw }, B = { ...raw, start: +t.toFixed(4) };
    if (!inFill && s.reverse) { A.in = +ts.toFixed(4); A.length = -1; B.out = +ts.toFixed(4); B.length = raw.length > 0 ? +(s.start + s.length - t).toFixed(4) : -1; }
    else if (!inFill) { A.out = +ts.toFixed(4); A.length = -1; B.in = +ts.toFixed(4); B.length = raw.length > 0 ? +(s.start + s.length - t).toFixed(4) : -1; }
    else {
      A.length = +(t - s.start).toFixed(4); B.length = +(s.start + s.length - t).toFixed(4);
      if (s.fill === "hold") {                       // the frozen last frame stays frozen
        const f = 1 / (L.vinfo?.fps || this.tl.fps || 25);
        B.in = +Math.max(s.in, s.out - f).toFixed(4); B.out = +s.out.toFixed(4); B.speed = 1;
      }                                              // loop: the second piece starts the loop again from 'in'
    }
    L.media.segments.splice(s.i, 1, A, B); this.segSel = s.i + 1;
    this.applyTime(t); this.renderInspector(); this.draw(); this.drawTimeline(); this.scheduleDraft();
  }
  diffDefaults(d) {                                  // the diffusion settings travel with the composition
    const pre = this.m.diffusion?.presets || [];
    const out = Object.assign({ preset: pre[0]?.name || "klein 4b", steps: pre[0]?.steps || 4, megapixels: 1, seed: -1, band: 12,
      context: 0.2, reference: true }, d || {});
    out.loras = [0, 1, 2].map(i => Object.assign({ name: "", strength: 1, on: true }, (d?.loras || [])[i] || {}));
    return out;
  }

  async open() {
    injectStyle();
    this.buildDom();
    this.busy(true, "loading");
    try {
      for (const [k, r] of Object.entries(this.m.views || {})) {
        const im = await loadImage(viewURL(r)); if (this.closed) return;
        if (k === "_labels") this.decodeLabels(im); else this.views[k] = im;
      }
      this.inputImgs = {};
      for (const inp of this.m.inputs || []) { this.inputImgs[inp.key] = await loadImage(viewURL(inp.image)); if (this.closed) return; }
      this.madeWith = await packVersion(); if (this.closed) return;
      const start = await this.pickStart(); if (this.closed) return;
      await this.loadDocument(start); if (this.closed) return;
      if (this.m.audio_in && this.tl.audio?.file !== this.m.audio_in) {   // the sound on the node's audio input is the timeline's sound
        this.tl.audio = { file: this.m.audio_in, offset: 0, gain: this.tl.audio?.gain ?? 1 }; this.tl.beat = null; }
    } catch (e) { if (this.closed) return; console.error("[kubakub director]", e); note(e.newer ? e.message : "the director could not load its images: run the workflow once more", e.newer ? 12000 : undefined); this.close(); return; }
    this.busy(false); this.ready = true;
    if (this.labels) this.views.regions = this.regionsView();
    this.fillRegionList();
    this.renderViews(); this.refresh(); this.fit(); this.fillTl(); if (this.tl.audio) this.loadAudio();
  }

  // ---- document <-> layers
  widget() { return this.node.widgets?.find(w => w.name === "document"); }
  async loadDocument(override) {
    let doc = {};
    if (override) doc = override;
    else { try { doc = JSON.parse(this.widget()?.value || "{}") || {}; } catch { doc = {}; } }
    checkVersion(doc, "this composition");
    const odd = unknownNote(doc);                    // kept as they are and saved again, only not shown here
    if (odd) { console.warn("[kubakub director]", odd); note(odd, 9000); }
    let layers = (Array.isArray(doc.layers) ? doc.layers : []).filter(l => l && typeof l === "object" && !Array.isArray(l));
    if (!layers.some(l => l.kind === "base")) layers.push({ id: "base", name: "base", kind: "base" });
    // inputs that are not in the document yet land on top, at their own size (deleted ones stay deleted)
    this.dismissed = Array.isArray(doc.dismissed) ? doc.dismissed.filter(k => typeof k === "string") : [];
    this.diff = this.diffDefaults(doc.diffusion);
    this.docExtra = extraOf(doc); this.tl = readTimeline(doc.timeline);
    this.pm = Object.assign({ on: false, source: "", invert: false, grow: 0, feather: 0, view: "black" }, doc.projection_mask && typeof doc.projection_mask === "object" ? doc.projection_mask : {});
    this.loadPm();
    const have = new Set([...layers.map(l => l.source), ...this.dismissed]);
    const fresh = (this.m.inputs || []).filter(i => !have.has(i.key)).map(i => this.inputLayer(i));
    layers = [...fresh, ...layers];
    const before = this.layers;
    this.layers = await Promise.all(layers.map(d => this.hydrate(d)));          // in parallel, order kept
    if (before) this.quietVideos(before);
    this.dropDangling();
    for (const L of this.layers) if (L.fullRender) { L.fullKey = this.lightKey(L, true); delete L.fullRender; }  // glow layers exist now
    this.syncEval();
    if (this.layers.some(L => L.motion?.length)) this.applyTime(this.tl.time);   // behaviours at the restored playhead
    this.syncVideos(false);                          // every video at its frame for the restored playhead
    this.uid = Math.max(override ? this.uid : 1, nextUid(this.layers));                   // an undo step may still hold higher ones
    this.sel = Math.max(0, this.layers.findIndex(l => l.kind !== "base"));
  }
  dropDangling() {
    const ids = new Set(this.layers.map(q => q.id)), ok = r => ids.has(String(r).slice(6));
    for (const q of this.layers) {
      if (q.mask?.by && q.mask.by !== "below" && !ids.has(q.mask.by)) q.mask.by = "";
      if (q.light) {
        if (Array.isArray(q.light.glow)) q.light.glow = q.light.glow.filter(g => !String(g.by).startsWith("layer:") || ok(g.by));
        if (q.light.projector && String(q.light.projector.source).startsWith("layer:") && !ok(q.light.projector.source)) q.light.projector.source = "below";
      }
    }
    for (const c of this.tl.clips || []) c.refs = (c.refs || []).filter(r => !String(r).startsWith("layer:") || ok(r));
  }
  quietVideos(old) {                                 // pause elements no current layer owns (undo may bring them back)
    const live = new Set((this.layers || []).map(q => q.img));
    for (const L of old || []) { const v = L.img; if (v instanceof HTMLVideoElement && !live.has(v)) { if (!v.paused) v.pause(); v.muted = true; } }
  }
  inputLayer(inp) {
    const full = inp.w === this.W && inp.h === this.H;
    const s = full ? 1 : Math.min(1, (this.W * 0.4) / inp.w, (this.H * 0.5) / inp.h);
    const w = inp.w * s, h = inp.h * s;
    return { id: "in" + inp.key.split(":")[1], name: inp.name, kind: "image", source: inp.key, x: full ? 0 : (this.W - w) / 2,
      y: full ? 0 : (this.H - h) / 2, w, h, action: inp.is_mask ? "keep" : "rediffuse", visible: !inp.is_mask };
  }
  defaults(d) {
    return Object.assign({ source: "", visible: true, opacity: 1, blend: "normal", x: 0, y: 0, w: 0, h: 0, rotation: 0, flip_h: false, flip_v: false,
      clip: "", holes: "", mask: { by: "", mode: "shape", invert: false }, action: d.kind === "image" || d.kind === "paint" ? "rediffuse" : "keep",
      prompt: "", denoise: 0.5, adjust: { brightness: 1, contrast: 1, saturate: 1, hue: 0, sepia: 0 } }, d,
      { mask: Object.assign({ by: "", mode: "shape", invert: false }, d.mask || {}),
        adjust: Object.assign({ brightness: 1, contrast: 1, saturate: 1, hue: 0, sepia: 0 }, d.adjust || {}) });
  }
  async attachVideo(L) {                             // a small proxy of the file plays in a <video>; the node renders the file itself
    const r = await api.fetchApi("/kubakub/director/media", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: L.source }) });
    const j = await r.json().catch(() => ({ error: "no answer (" + r.status + ")" }));
    if (!r.ok || j.error) throw new Error(j.error || r.status);
    if (this.closed) throw new Error("closed");      // the window went while the copy was made: no video is left behind
    const v = document.createElement("video");
    Object.assign(v, { muted: true, playsInline: true, preload: "auto", crossOrigin: "anonymous", loop: false });
    (this.videos ||= new Set()).add(v);              // every element this window made: paused when orphaned, released on close
    v.addEventListener("seeked", () => {             // undo / redo rebuild layer objects: find the owner by its element
      const q = (this.layers || []).find(z => z.img === v);
      if (q?.vpend != null) { const p = q.vpend; q.vpend = null; if (Math.abs(v.currentTime - p) > 1e-4) { v.currentTime = p; return; } }
      if (q && !this.playing) this.draw();           // while playing the tick draws every frame anyway
    });
    await new Promise((res, rej) => { v.addEventListener("loadeddata", res, { once: true }); v.addEventListener("error", () => rej(new Error("the preview copy does not play")), { once: true });
      v.src = stableURL(j.proxy); });
    L.img = v; L.vinfo = j.info; L.media = this.mediaDefaults(L.media);
    return L;
  }
  mediaDefaults(m) {
    const out = Object.assign({ volume: 1, blend_frames: false }, m && typeof m === "object" ? m : {});
    out.segments = (Array.isArray(m?.segments) && m.segments.length ? m.segments : [{ start: 0 }]).map(s => ({ start: 0, in: 0, out: -1, speed: 1, length: -1, fill: "hold", reverse: false, ...s }));
    return out;
  }
  segsOf(L) { return mediaSegs(L.media, L.vinfo?.duration || 0); }
  usedPictures() {                                   // layers other layers use as a picture: masks, projector, glow
    const layers = this.layers || [], used = new Set(), byId = id => layers.find(x => x.id === id);
    layers.forEach((q, i) => {
      if (!q.visible) return;
      const m = this.maskSource(i); if (m) used.add(m);
      if (q.kind === "light" && q.light) {
        const P = q.light.projector; if (P?.on && String(P.source).startsWith("layer:")) { const z = byId(P.source.slice(6)); if (z) used.add(z); }
        for (const g of q.light.glow || []) if (g.on !== false && String(g.by).startsWith("layer:")) { const z = byId(g.by.slice(6)); if (z) used.add(z); }
      }
    });
    return used;
  }
  syncVideos(playing) {                              // every video layer shows its frame for the timeline time
    const t = this.tl.time, layers = this.layers || [], used = this.usedPictures(), live = new Set();
    for (const L of layers) {
      const v = L.img; if (!L.vinfo || !(v instanceof HTMLVideoElement)) continue;
      live.add(v);
      const at = (L.visible || used.has(L)) ? mediaTime(this.segsOf(L), t) : null;     // a hidden matte still plays
      L.vhidden = !at || !Number.isFinite(at[1]);
      if (L.vhidden) { if (!v.paused) v.pause(); continue; }
      const [s, ts, held] = at, fps = L.vinfo.fps || 25;
      if (playing && !held && s.speed <= 16 && !s.reverse) {       // the browser plays it, nudged towards the playhead
        const drift = ts - v.currentTime;
        if (Math.abs(drift) > 0.15 * Math.max(1, s.speed) || v.currentTime > s.out + 0.02 || v.currentTime < s.in - 0.05) v.currentTime = ts;
        const rate = Math.min(16, Math.max(0.0625, s.speed * (1 + Math.max(-0.2, Math.min(0.2, drift)))));
        if (Math.abs(v.playbackRate - rate) > 0.005) v.playbackRate = rate;
        this.videoSound(v, L.visible ? Math.max(0, +(L.media?.volume ?? 1)) : 0, Math.abs(s.speed - 1) > 1e-3);
        if (v.paused) v.play().catch(() => {});
      } else {                                       // paused, held, backwards or too fast for the browser: exact frames
        if (!v.paused) v.pause(); v.muted = true;
        const fi = Math.max(0, Math.min(Math.floor(ts * fps + 1e-6), (L.vinfo.frames || 1e9) - 1));   // = media.frame_pick
        const want = (fi + 0.5) / fps;               // the middle of that frame: never lands on the one before
        if (Math.abs(v.currentTime - want) > 0.3 / fps) { if (v.seeking) L.vpend = want; else v.currentTime = want; }
      }
    }
    for (const v of this.videos || []) if (!live.has(v) && !v.paused) { v.pause(); v.muted = true; }   // deleted / undone layers stay quiet
  }
  videoSound(v, vol, silent) {                       // through a gain node: 0-200 %, as the render mixes it
    if (silent || !(vol > 0)) { v.muted = true; return; }
    try {
      this.actx = this.actx || new (window.AudioContext || window.webkitAudioContext)();
      if (!v._gain) { const src = this.actx.createMediaElementSource(v); v._gain = this.actx.createGain(); src.connect(v._gain).connect(this.actx.destination); }
      v._gain.gain.value = vol; v.volume = 1; v.muted = false; this.actx.resume?.();
    } catch { v.volume = Math.min(1, vol); v.muted = false; }
  }
  async hydrate(d) {
    const L = this.defaults(readLayer(d));
    L.source = String(L.source || "");
    if (isVideo(L)) {
      try { await this.attachVideo(L); } catch (e) { console.error("[kubakub director] video", e); L.img = null; L.vinfo = null; L.verr = e.message; }
      if (L.img && !L.w) { L.w = L.vinfo.w; L.h = L.vinfo.h; }
    } else if (L.kind === "image") {
      if (L.source.startsWith("input:")) L.img = this.inputImgs[L.source] || null;
      else if (L.source.startsWith("file:")) { try { L.img = await loadImage(inputURL(L.source.slice(5))); } catch { L.img = null; } }
      else L.img = null;
      // input previews are proxy-sized, imported files full size
      if (L.img && !L.w) { const d = L.source.startsWith("input:") ? this.k : 1; L.w = iw(L.img) / d; L.h = ih(L.img) / d; }
      if (L.img && L.remove_bg) this.cutout(L, true);
    } else if (L.kind === "paint") {
      L.canvas = mkCanvas(this.PW, this.PH); L.ver = 0;
      if (L.source.startsWith("file:")) { try { L.canvas.getContext("2d").drawImage(await loadImage(inputURL(L.source.slice(5))), 0, 0, this.PW, this.PH); } catch { /* new */ } }
      L.color = L.color || ORANGE; L.size = L.size || 60;
    } else if (L.kind === "light") {
      L.light = this.rigDefaults(L.light);
      const done = this.m.lights?.[L.id];            // the node's full-size render, if the rig has not changed since
      if (done && stable(this.rigDefaults(done.rig)) === stable(L.light)) {
        try { L.img = await loadImage(viewURL(done.image)); L.fullRender = true; L.status = "full size render from the last run"; } catch { L.img = null; }
      }
    }
    return L;
  }
  serialize() {
    const doc = { ...(this.docExtra || {}), version: DOC_VERSION, ...(this.madeWith ? { made_with: this.madeWith } : {}), canvas: [this.W, this.H],
      layers: this.layers.map(L => { const o = saveLayer(L);
        for (const p of Object.keys(L._rest || {})) {                       // saved without the behaviours (the node adds them per frame)
          const top = p.split(".")[0]; if (o[top] && typeof o[top] === "object" && o[top] === L[top]) o[top] = JSON.parse(JSON.stringify(o[top]));
          pathSet(o, p, this.restOf(L, p));
        }
        return o; }) };
    if (this.dismissed.length) doc.dismissed = [...this.dismissed];
    doc.timeline = { ...this.tl };
    doc.diffusion = JSON.parse(JSON.stringify(this.diff));
    if (this.pm.on || this.pm.source) doc.projection_mask = { ...this.pm };
    return doc;
  }

  // ---- light layers: a Cycles relight of the connected scene, rig in facade metres
  rigDefaults(r) {
    const d = this.m.scene?.defaults || {};
    const rig = Object.assign({ environment: "night", env_strength: 0.3, env_rotation: 0, exposure: 0, clay: 0.7, roughness: 0.8,
      samples: 64, background: "black", resolution_scale: 1, hdri_file: "" }, d, r || {});
    rig.lights = (Array.isArray(r?.lights) ? r.lights : [
      { type: "area", x: -this.facadeW() * 0.28, height: this.facadeTop() * 0.3, ...LIGHT_DEF.area },
      { type: "area", x: this.facadeW() * 0.28, height: this.facadeTop() * 0.3, ...LIGHT_DEF.area }])
      .filter(q => q && typeof q === "object").map((q, i) => ({ on: true, ...q, id: q.id || "p" + (i + 1) }));
    rig.glow = (Array.isArray(r?.glow) ? r.glow : []).filter(g => g && typeof g === "object").map((g, i) => ({ by: "", color: "#ffb060", strength: 20, on: true, ...g, id: g.id || "g" + (i + 1) }));
    for (const list of [rig.lights, rig.glow]) {       // ids stay unique (keyframes address lamps by id)
      const seen = new Set(); for (const e of list) { while (seen.has(e.id)) e.id += "x"; seen.add(e.id); }
    }
    rig.projector = Object.assign({ on: false, source: "below", brightness: 1, mode: "light" }, r?.projector || {});
    if (!["AgX", "Standard"].includes(rig.view)) rig.view = "AgX";
    return rig;
  }
  frame() { return this.m.scene?.frame || null; }
  facadeW() { return this.frame()?.width_m || 30; }
  facadeTop() { return this.frame()?.top_m || 20; }
  toFacade(px, py) {                                  // canvas pixel -> x along the wall (m), height above the ground (m)
    const f = this.frame(); if (!f) return [0, 0];
    return [(px / this.W - 0.5) * f.width_m, f.top_m - py / this.H * (f.top_m - f.bottom_m)];
  }
  fromFacade(x, h) {
    const f = this.frame(); if (!f) return [this.W / 2, this.H / 2];
    return [(x / f.width_m + 0.5) * this.W, (f.top_m - h) / Math.max(1e-6, f.top_m - f.bottom_m) * this.H];
  }
  lightKey(L, ignoreQuality) {                        // what the preview depends on: the rig and the glowing layers
    const deps = (L.light.glow || []).filter(g => g.on !== false && String(g.by).startsWith("layer:")).map(g => {
      const q = this.layers?.find(z => z.id === g.by.slice(6));
      return q ? this.pixDeps(q) : null;
    });
    return stable({ light: L.light, deps, cast: this.castDeps(L), q: ignoreQuality ? "" : this.lq });
  }
  pixDeps(q) {                                       // everything a layer's own pixels depend on, at the playhead
    const at = q.vinfo ? mediaTime(this.segsOf(q), this.tl.time) : null, fps = q.vinfo?.fps || 25;
    const moves = isShader(q) || q.motion?.some(b => b.on !== false && (b.type === "stagger" || b.type === "field" || b.type === "repeat" && mNum(b, "delay", 0)));
    return [q.id, q.kind, q.source, q.x, q.y, q.w, q.h, q.rotation, q.flip_h, q.flip_v, q.clip, q.clip_feather || 0, q.holes, q.ver || 0, q.img ? 1 : 0, !!q.remove_bg,
      q.kind === "shape" ? q.color : "", stable(q.shape || ""), stable(q.crop || ""), stable(q.fx || ""), stable(q.height || ""), stable(q.light_react || ""), stable(q.mask || ""),
      q.vinfo ? (at ? Math.floor(at[1] * fps + 1e-6) : "none") : "", q.motion ? stable(q.motion) : "", moves ? this.tl.time : "", stable(this.swapNow()?.[q.id] || "")];
  }
  castLayers(L) {                                    // indices of what the projector casts (null = the matrix alone)
    const P = L.light.projector; if (!P?.on) return [];
    if (P.source === "base") return null;
    if (String(P.source).startsWith("layer:")) return this.layers.map((q, i) => q.id === P.source.slice(6) ? i : -1).filter(i => i >= 0);
    const i = this.layers.indexOf(L); return this.layers.map((q, j) => j > i && q.visible ? j : -1).filter(j => j >= 0);
  }
  castDeps(L) {
    const idx = this.castLayers(L); if (idx === null) return "matrix"; if (!idx.length) return null;
    return idx.map(i => { const q = this.layers[i];
      return [...this.pixDeps(q), q.visible, q.opacity, q.blend, stable(q.adjust), q.kind === "light" ? q.imgKey || "" : ""]; });
  }
  castImage(L) {                                     // the window's own composite of what is cast, as a PNG data URL
    const idx = this.castLayers(L), P = L.light.projector;
    if (!P?.on) return null;
    const c = mkCanvas(this.PW, this.PH);
    this._forceMatrix = true;
    try {
      if (idx === null) c.getContext("2d").drawImage(this.views.matrix, 0, 0, this.PW, this.PH);
      else this.composite(c, idx, P.source !== "below");
    } finally { this._forceMatrix = false; }
    return c.toDataURL("image/png");
  }
  checkLights() {                                    // re-render light layers whose rig or glow sources changed
    if (!this.m.scene || !this.layers || this.playing) return;
    for (const L of this.layers) {
      if (L.kind !== "light" || (!L.visible && !this.reactLight(L))) continue;
      const key = this.lightKey(L);
      if (key === L.imgKey || key === L.pendingKey) continue;
      if (L.fullKey && L.fullKey === this.lightKey(L, true)) continue;      // the node's full-size render still fits
      clearTimeout(this.lightTimers.get(L.id));
      this.lightTimers.set(L.id, setTimeout(() => this.renderLight(L), 450));
    }
  }
  async renderLight(L) {
    if (!this.layers?.includes(L) || !this.root?.isConnected) return;
    const key = this.lightKey(L); if (key === L.imgKey) return;
    L.pendingKey = key; L.status = "rendering…"; L.err = false; this.updateLightStatus(L);
    const t0 = performance.now();
    try {
      if ((L.light.glow || []).some(g => String(g.by).startsWith("layer:") && this.layers.find(q => q.id === g.by.slice(6))?.kind === "paint")) await this.uploadPaint();
      const qa = QUALITY[this.lq] || QUALITY.fast;
      const r = await api.fetchApi("/kubakub/director/relight", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ node: this.m.node, layer: L.id, doc: this.serialize(), px: qa.px, samples: qa.samples, projector: this.castImage(L) }) });
      const j = await r.json().catch(() => ({ error: "no answer (" + r.status + ")" }));
      if (!r.ok || j.error) throw new Error(j.error || r.status);
      const im = await loadImage(viewURL(j.image));
      if (L.pendingKey !== key) return;                // a newer edit is on its way
      L.img = im; L.imgKey = key; L.pendingKey = null; L.fullKey = null;
      L.status = `${this.lq} preview · ${((performance.now() - t0) / 1000).toFixed(1)} s`;
    } catch (e) {
      if (L.pendingKey !== key) return;
      console.error("[kubakub director] relight", e);
      L.imgKey = key; L.pendingKey = null; L.err = true; L.status = "relight failed: " + e.message;
    }
    this.updateLightStatus(L); this.renderLayers(); this.draw();
  }
  // ---- diffusion from the window: the layer's area goes through Klein (+ LoRAs) and comes back as a layer
  diffusable(L) { return L && (L.kind === "image" && L.img || L.kind === "paint"); }
  shapeCanvas(L) {                                   // the layer alone (placement, clip), proxy size
    const c = mkCanvas(this.PW, this.PH), g = c.getContext("2d"); g.save(); this.drawContent(g, L); g.restore(); return c;
  }
  diffuseBox(L, shape) {                             // full-size box around the layer's pixels + context
    let x0, y0, x1, y1;
    if (L.kind === "image") [x0, y0, x1, y1] = this.aabb(L);
    else {
      const a = shape.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, this.PW, this.PH).data;
      x0 = this.PW; y0 = this.PH; x1 = -1; y1 = -1;
      for (let y = 0, p = 3; y < this.PH; y++) for (let x = 0; x < this.PW; x++, p += 4) if (a[p] > 8) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
      if (x1 < 0) return null;
      [x0, y0, x1, y1] = [x0 / this.k, y0 / this.k, (x1 + 1) / this.k, (y1 + 1) / this.k];
    }
    const pad = Math.max(32, this.diff.context * Math.max(x1 - x0, y1 - y0));
    x0 = Math.max(0, Math.floor(x0 - pad)); y0 = Math.max(0, Math.floor(y0 - pad));
    x1 = Math.min(this.W, Math.ceil(x1 + pad)); y1 = Math.min(this.H, Math.ceil(y1 + pad));
    return x1 - x0 >= 16 && y1 - y0 >= 16 ? { x: x0, y: y0, w: x1 - x0, h: y1 - y0 } : null;
  }
  diffGraph(image, mask, L, request, px = 1) {       // px: crop pixels in one preview pixel
    const pre = (this.m.diffusion?.presets || []).find(p => p.name === this.diff.preset) || this.m.diffusion?.presets?.[0];
    if (!pre) throw new Error("no Klein model found (flux3_image_klein_sd with qwen3vl_4b, or flux-2-klein-4b / 9b with qwen_3; and the flux2 vae)");
    const g = { u: { class_type: "UNETLoader", inputs: { unet_name: pre.unet, weight_dtype: "default" } },
      c: { class_type: "CLIPLoader", inputs: { clip_name: pre.clip, type: pre.type, device: "default" } },
      v: { class_type: "VAELoader", inputs: { vae_name: pre.vae } } };
    let model = ["u", 0];
    this.diff.loras.filter(l => l.on !== false && l.name && +l.strength !== 0).forEach((l, i) => {
      g["l" + i] = { class_type: "LoraLoaderModelOnly", inputs: { model, lora_name: l.name, strength_model: +l.strength } }; model = ["l" + i, 0]; });
    // comfy kitchen INT8 attention (core falls back to pytorch attention where it is not available)
    g.ab = { class_type: "ModelAttentionBackend", inputs: { model, attention: "comfy kitchen attention" } }; model = ["ab", 0];
    const seed = this.diff.seed >= 0 ? this.diff.seed : Math.floor(Math.random() * 2 ** 32);
    g.d = { class_type: "KUBA_DirectorDiffuse", inputs: { model, clip: ["c", 0], vae: ["v", 0], image, mask, prompt: L.prompt || "",
      mode: L.action === "edges" ? "edges" : "rediffuse", denoise: +L.denoise, steps: +this.diff.steps || pre.steps, seed,
      megapixels: +this.diff.megapixels, band_px: Math.min(512, Math.round(+this.diff.band * px)), reference: !!this.diff.reference, request } };
    return { graph: g, seed };
  }
  async fullCrop(L, box) {                           // the crop at the delivery size, cut by the node's own render -> {image, mask} or null
    if (this.k >= 1) return null;                    // the window already works at full size
    try {
      L.dstatus = "cutting at full size…"; this.updateDiffStatus(L);
      await this.uploadPaint();
      const r = await api.fetchApi("/kubakub/director/crop", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ node: this.m.node, doc: this.serialize(), layer: L.id, box: [box.x, box.y, box.w, box.h] }) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || !j.image) throw new Error(j.error || "no answer (" + r.status + ")");
      return j;
    } catch (e) { note(`diffusing from the preview (${Math.round(this.k * 100)} % size): ${e.message}`, 7000); return null; }
  }
  async diffuse(L) {
    L = L || this.cur();
    if (!this.diffusable(L)) { note("select an image or paint layer to diffuse"); return; }
    if (L.diffusing) return;
    const shape = this.shapeCanvas(L), box = this.diffuseBox(L, shape);
    if (!box) { note("the layer is empty or outside the canvas"); return; }
    L.diffusing = true; L.dstatus = "preparing…"; this.updateDiffStatus(L);
    try {
      const full = await this.fullCrop(L, box); if (this.closed) return;
      const k = this.k, sx = Math.round(box.x * k), sy = Math.round(box.y * k), sw = Math.max(16, Math.round(box.w * k)), sh = Math.max(16, Math.round(box.h * k));
      const comp = mkCanvas(this.PW, this.PH);
      this._forceMatrix = true; try { this.composite(comp); } finally { this._forceMatrix = false; }
      const crop = mkCanvas(sw, sh); crop.getContext("2d").drawImage(comp, sx, sy, sw, sh, 0, 0, sw, sh);
      const mk = mkCanvas(sw, sh), mg = mk.getContext("2d", { willReadFrequently: true });
      mg.drawImage(shape, sx, sy, sw, sh, 0, 0, sw, sh);
      const d = mg.getImageData(0, 0, sw, sh);                          // alpha -> white on black
      for (let p = 0; p < d.data.length; p += 4) { const a = d.data[p + 3]; d.data[p] = d.data[p + 1] = d.data[p + 2] = a; d.data[p + 3] = 255; }
      mg.putImageData(d, 0, 0);
      const blob = c => new Promise(r => c.toBlob(r, "image/png"));
      const cb = await blob(crop), mb = await blob(mk);
      const image = full?.image || await upload(cb, await contentName(cb, "dcrop"), true, true), mask = full?.mask || await upload(mb, await contentName(mb, "dmask"), true, true);
      const request = (crypto.randomUUID?.() || String(Date.now()) + Math.random()).slice(0, 18);
      const { graph, seed } = this.diffGraph(image, mask, L, request, full ? 1 / k : 1);
      const r = await api.fetchApi("/prompt", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: graph, client_id: api.clientId ?? api.initialClientId ?? undefined }) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || !j.prompt_id) throw new Error(j.error?.message || j.node_errors && Object.values(j.node_errors)[0]?.errors?.[0]?.details || "queue refused (" + r.status + ")");
      this.jobs.set(j.prompt_id, { id: L.id, name: L.name, prompt: L.prompt, denoise: L.denoise, box, request, seed, t0: performance.now() });
      L.dstatus = "queued"; this.updateDiffStatus(L);
    } catch (e) {
      console.error("[kubakub director] diffuse", e); L.diffusing = false; L.dstatus = "diffuse failed: " + e.message; L.derr = true; this.updateDiffStatus(L);
    }
  }
  jobLayer(j) { return this.layers?.find(q => q.id === j.id) || null; }
  async diffuseDone(job, out) {
    const { box, seed } = job; let L = this.jobLayer(job); if (L) L.diffusing = false;
    try {
      const img = await loadImage(inputURL(out.name));
      if (this.closed) return;
      L = this.jobLayer(job);                        // it may have changed while the image loaded
      this.commitReg?.(); this.snap();
      const N = this.defaults({ id: "L" + (this.uid++), name: `${L?.name ?? job.name} · diffused`, kind: "image", source: "file:" + out.name,
        x: box.x, y: box.y, w: box.w, h: box.h, action: "keep", prompt: L?.prompt ?? job.prompt, denoise: L?.denoise ?? job.denoise, seed });
      N.img = img;
      const i = L ? this.layers.indexOf(L) : -1;
      if (i >= 0) { this.layers.splice(i, 0, N); this.sel = i; } else this.insert(N);
      if (L) { L.dstatus = `done in ${out.seconds} s · seed ${seed}`; L.derr = false; }
      this.refresh();
    } catch (e) { if (L) { L.dstatus = "could not load the result: " + e.message; L.derr = true; this.updateDiffStatus(L); } }
  }
  updateDiffStatus(L) {
    if (this.cur() !== L) return;
    const s = this.$("d-status"); if (s) { s.textContent = L.dstatus || ""; s.classList.toggle("err", !!L.derr); }
    const b = this.$("d-go"); if (b) { b.disabled = !!L.diffusing; b.textContent = L.diffusing ? "diffusing…" : "diffuse"; }
  }
  renderDiffPop() {
    const D = this.diff, dm = this.m.diffusion || { presets: [], loras: [] }, pre = dm.presets.find(p => p.name === D.preset) || dm.presets[0];
    const hint = (pre?.lora_hint || "").toLowerCase();
    const fits = n => { const s = n.toLowerCase(); return s.includes(hint) && (s.includes("klein") || s.includes("flux2")); };
    const sorted = [...dm.loras.filter(fits), ...dm.loras.filter(n => !fits(n))];
    const opt = (n, cur) => `<option value="${esc(n)}" ${n === cur ? "selected" : ""}>${esc(n.replace(/\\/g, "/"))}</option>`;
    this.diffpop.innerHTML = `<h3>diffusion</h3>
      ${dm.presets.length ? "" : `<p class="kkd-lstatus err">no Klein model found in diffusion_models</p>`}
      <div class="kkd-field"><span>model</span><select data-df="preset">${dm.presets.map(p => `<option ${p.name === D.preset ? "selected" : ""}>${esc(p.name)}</option>`).join("")}</select><span></span></div>
      ${D.loras.map((l, i) => `<div class="kkd-field"><span>lora ${i + 1}</span><select data-dl="${i}"><option value="">none</option>
        ${sorted.filter(fits).length ? `<optgroup label="for ${esc(pre?.name || "")}">${sorted.filter(fits).map(n => opt(n, l.name)).join("")}</optgroup>` : ""}
        <optgroup label="all loras">${sorted.filter(n => !fits(n)).map(n => opt(n, l.name)).join("")}</optgroup></select>
        <input type="range" data-dls="${i}" min="-1" max="2" step="0.05" value="${esc(l.strength)}" style="width:70px" data-tip="LoRA strength"><span class="v" data-dlv="${i}">${(+l.strength).toFixed(2)}</span></div>`).join("")}
      <div class="kkd-field"><span>steps</span><input type="range" data-df="steps" min="1" max="20" step="1" value="${esc(D.steps)}"><span class="v">${esc(D.steps)}</span></div>
      <div class="kkd-field" data-tip="Working size of the model: bigger = more detail, slower"><span>size</span><input type="range" data-df="megapixels" min="0.25" max="2" step="0.05" value="${esc(D.megapixels)}"><span class="v">${(+D.megapixels).toFixed(2)} MP</span></div>
      <div class="kkd-field" data-tip="Extra room around the layer the model sees, as a share of its size"><span>context</span><input type="range" data-df="context" min="0" max="1" step="0.05" value="${esc(D.context)}"><span class="v">${Math.round(D.context * 100)}%</span></div>
      <div class="kkd-field" data-tip="Width of the blended edge around the shape (preview pixels)"><span>edge band</span><input type="range" data-df="band" min="0" max="64" step="1" value="${esc(D.band)}"><span class="v">${esc(D.band)} px</span></div>
      <div class="kkd-field" data-tip="-1 = a new seed every time"><span>seed</span><input type="text" data-df="seed" value="${esc(D.seed)}"><span></span></div>
      <div class="kkd-field"><span>reference</span><button class="kkd-pill" data-dref aria-pressed="${!!D.reference}" data-tip="The crop as reference latent: keeps layout, perspective and colours">${D.reference ? "on" : "off"}</button><span></span></div>`;
  }
  updateLightStatus(L) {
    if (this.cur() !== L) return;
    const s = this.$("l-status"); if (s) { s.textContent = L.status || ""; s.classList.toggle("err", !!L.err); }
  }

  // ---- regions
  decodeLabels(im) {
    const c = mkCanvas(im.naturalWidth, im.naturalHeight), g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(im, 0, 0); const d = g.getImageData(0, 0, c.width, c.height).data;
    const ids = new Int32Array(c.width * c.height);
    for (let p = 0, q = 0; q < ids.length; p += 4, q++) ids[q] = ((d[p] << 16) | (d[p + 1] << 8) | d[p + 2]) - 1;
    this.labels = { w: c.width, h: c.height, ids }; this.maskCache.clear();
  }
  selectIds(sel) {
    const regs = this.m.regions || []; const out = new Set();
    const exact = regs.filter(r => String(r.name).toLowerCase() === String(sel || "").trim().toLowerCase());
    if (exact.length) return new Set(exact.map(r => r.id));          // picked names may contain spaces or ':'
    // the plan's selector syntax (plan.py parse_rules): ',' = or, space = and, '!' negates one term
    const hit = (term, r) => {
      const low = term.toLowerCase(); if (["default", "*", "all"].includes(low)) return true;
      const i = low.indexOf(":"), kind = i < 0 ? "name" : low.slice(0, i), val = i < 0 ? low : low.slice(i + 1);
      if (kind === "id" || kind === "region") { const [a, b = a] = val.split("-").map(Number); return r.id >= a && r.id <= b; }
      const re = new RegExp("^" + val.replace(/[.+^${}()|\\]/g, "\\$&").replace(/\*/g, ".*").replace(/\?/g, ".") + "$");
      if (kind === "group") return re.test(String(r.group).toLowerCase());
      if (kind === "tag") return (r.tags || []).some(t => re.test(String(t).toLowerCase()));
      return kind === "name" && re.test(String(r.name).toLowerCase());
    };
    const alts = String(sel || "").split(",").map(a => a.trim().split(/\s+/).filter(Boolean)).filter(a => a.length);
    try {
      for (const r of regs) if (alts.some(a => a.every(t => t.startsWith("!") ? !hit(t.slice(1), r) : hit(t, r)))) out.add(r.id);
    } catch { return new Set(); }                      // unparsable pattern: nothing, like the render
    return out;
  }
  regionMask(sel, scratch) {                          // proxy-size canvas, white where the selector matches
    if (!scratch && this.maskCache.has(sel)) { const m = this.maskCache.get(sel); this.maskCache.delete(sel); this.maskCache.set(sel, m); return m; }
    let c;
    if (scratch) {                                    // hover highlight: one reused canvas, never cached
      if (this._hoverSel === sel && this._hoverMask) return this._hoverMask;
      c = this._hoverMask = this._hoverMask || mkCanvas(this.PW, this.PH); c.getContext("2d").clearRect(0, 0, this.PW, this.PH);
      this._hoverSel = sel;
    } else c = mkCanvas(this.PW, this.PH);
    if (this.labels) {
      const ids = this.selectIds(sel), t = mkCanvas(this.labels.w, this.labels.h), g = t.getContext("2d");
      const im = g.createImageData(t.width, t.height), a = im.data, L = this.labels.ids;
      for (let q = 0, p = 0; q < L.length; q++, p += 4) if (ids.has(L[q])) { a[p] = a[p + 1] = a[p + 2] = a[p + 3] = 255; }
      g.putImageData(im, 0, 0); c.getContext("2d").drawImage(t, 0, 0, this.PW, this.PH);
    }
    if (!scratch) { this.maskCache.set(sel, c); if (this.maskCache.size > 24) this.maskCache.delete(this.maskCache.keys().next().value); }
    return c;
  }
  clipMask(L) {                                      // the clip regions; with stagger behaviours each region weighted
    const mix = this.swapMixOf(L), stgOn = L.motion?.some(b => b.type === "stagger" && b.on !== false);   // swap: the masks it holds now
    const fb = fieldOf(L.motion);                    // field: the clip only as far as its move has come, per pixel
    if ((!stgOn && !mix && !fb) || !this.labels) return this.regionMask(L.clip);
    if (!stgOn && !fb && mix.length === 1) return this.regionMask(mix[0][0]);
    const lab = this.labels, owner = L._copyOf || L;  // the cache lives on the layer, its copies share it
    const sel = mix ? mix.map(m => m[0]).join("\u0001") : L.clip;
    let c = owner._stg;
    if (!c || c.sel !== sel || c.lab !== lab || c.PW !== this.PW) {  // the clipped pixels once per selection, grouped by region
      const ids = mix ? new Set(mix.flatMap(m => [...this.selectIds(m[0])])) : this.selectIds(L.clip), LW = lab.w, LH = lab.h, src = lab.ids;
      let maxId = 0; for (const id of ids) if (id > maxId) maxId = id;
      const slot = new Int32Array(maxId + 2).fill(-1), order = [], count = [];
      for (let q = 0; q < src.length; q++) { const id = src[q]; if (id <= maxId && ids.has(id)) { let k = slot[id]; if (k < 0) { k = slot[id] = order.length; order.push(id); count.push(0); } count[k]++; } }
      const start = new Uint32Array(order.length + 1); for (let k = 0; k < order.length; k++) start[k + 1] = start[k] + count[k];
      const buf = new Uint32Array(start[order.length]), fill = Uint32Array.from(start.subarray(0, order.length)), box = order.map(() => [LW, LH, 0, 0]);
      const t = mkCanvas(LW, LH), g = t.getContext("2d"), im = g.createImageData(LW, LH), D = im.data;
      for (let y = 0, q = 0; y < LH; y++) for (let x = 0; x < LW; x++, q++) {
        const id = src[q]; if (id < 0 || id > maxId) continue; const k = slot[id]; if (k < 0) continue;
        buf[fill[k]++] = q; D[q * 4] = D[q * 4 + 1] = D[q * 4 + 2] = 255;
        const b = box[k]; if (x < b[0]) b[0] = x; if (x > b[2]) b[2] = x; if (y < b[1]) b[1] = y; if (y > b[3]) b[3] = y;
      }
      const rp = order.map((id, k) => ({ id, pos: buf.subarray(start[k], start[k + 1]), box: [box[k][0], box[k][1], box[k][2] + 1, box[k][3] + 1], a: -1 }));
      const regs = (this.m.regions || []).filter(r => ids.has(r.id)).map(r => [r.id, r.bbox]);
      c = owner._stg = { sel, lab, PW: this.PW, rp, t, g, im, regs, out: mkCanvas(this.PW, this.PH) };
    }
    const fval = fb ? fieldValues(fb, this.tl.time, this.tl.duration, this.motionCtx()) : null;   // where its field move is now (and its trail)
    const stg = (L.motion || []).filter(b => b.type === "stagger" && b.on !== false), key = `${this.tl.time}|${this.tl.duration}|${this.W}x${this.H}|${stable(stg)}|${mix ? stable(mix) : ""}|${fb ? stable(fb) + stable(fval) : ""}`;
    if (c.key === key) return c.out;                 // the same weights: this frame's mask is ready
    c.key = key;
    const w = (stg.length && staggerWeights(stg, this.tl.time, this.tl.duration, c.regs, this.W, this.H)) || {}, A = c.im.data;
    let mw = null;                                   // swap: every region at the weight of the masks it is in
    if (mix) { mw = {}; for (const [q, wt] of mix) for (const id of this.selectIds(q)) mw[id] = Math.min(1, (mw[id] || 0) + wt); }
    let X0 = Infinity, Y0 = Infinity, X1 = -1, Y1 = -1;
    let F = null, fp = null, fwt = null, fe, fs, fw, fn;
    if (fb) {                                        // the ramp once per selection and field, then this frame's values
      const fk = stable([fb.field, fb.per, fb.angle, fb.cx, fb.cy, fb.order, fb.seed, fb.noise_px, !!fb.invert, arrowOf(fb.vec)]);
      if (c.fkey !== fk) { c.fkey = fk; c.F = fieldRamp(c.rp, lab.w, lab.h, fb, this.W / lab.w); }
      F = c.F; fe = FIELD_EFFECTS.includes(fb.effect) ? fb.effect : "reveal";
      const fv = fieldPruned(fval, fe); fp = fv.map(v => v[0]); fwt = fv.map(v => v[1]);
      fs = Math.max(1e-6, mNum(fb, "soft", 0.05)); fw = Math.max(1e-6, mNum(fb, "width", 0.2)); fn = Math.max(1, Math.trunc(mNum(fb, "rings", 3)));
    }
    for (const r of c.rp) {                          // only regions whose weight changed are rewritten
      const v = (w[r.id] ?? 1) * (mw ? mw[r.id] ?? 0 : 1);
      if (F) { r.a = -1;
        if (v <= 0) for (const q of r.pos) A[q * 4 + 3] = 0;
        else for (const q of r.pos) { let m = 0; for (let k = 0; k < fp.length; k++) { const x = fieldAlong(F[q], fp[k], fe, fs, fw, fn) * fwt[k]; if (x > m) m = x; } A[q * 4 + 3] = Math.round(255 * v * m); } }
      else { const a = Math.round(255 * v); if (a === r.a) continue; r.a = a; for (const q of r.pos) A[q * 4 + 3] = a; }
      if (r.box[0] < X0) X0 = r.box[0]; if (r.box[1] < Y0) Y0 = r.box[1]; if (r.box[2] > X1) X1 = r.box[2]; if (r.box[3] > Y1) Y1 = r.box[3];
    }
    if (X1 >= 0) {                                   // upload the changed rectangle, rescale the mask
      c.g.putImageData(c.im, 0, 0, X0, Y0, X1 - X0, Y1 - Y0);
      const og = c.out.getContext("2d"); og.clearRect(0, 0, this.PW, this.PH); og.drawImage(c.t, 0, 0, this.PW, this.PH);
    }
    return c.out;
  }
  regionsView() {                                     // every region in its own colour, like the names drawn on it
    const { w, h, ids } = this.labels, c = mkCanvas(w, h), g = c.getContext("2d"), im = g.createImageData(w, h), a = im.data;
    const col = id => { const t = (id * 0.618034) % 1, k = (x => Math.round(255 * x));
      const hsv = (hh, ss, vv) => { const i = Math.floor(hh * 6), f = hh * 6 - i, p = vv * (1 - ss), q = vv * (1 - f * ss), u = vv * (1 - (1 - f) * ss);
        return [[vv, u, p], [q, vv, p], [p, vv, u], [p, q, vv], [u, p, vv], [vv, p, q]][i % 6]; };
      return hsv(t, 0.45, 0.62 + 0.25 * ((id * 7) % 3) / 2).map(k); };
    const cache = new Map();
    for (let q = 0, p = 0; q < ids.length; q++, p += 4) {
      const id = ids[q]; if (id < 0) { a[p] = a[p + 1] = a[p + 2] = 20; a[p + 3] = 255; continue; }
      let cc = cache.get(id); if (!cc) { cc = col(id); cache.set(id, cc); }
      a[p] = cc[0]; a[p + 1] = cc[1]; a[p + 2] = cc[2]; a[p + 3] = 255;
    }
    g.putImageData(im, 0, 0); return c;
  }
  drawNames() {
    const show = this.names || this.view === "regions" || this.view === "ids";
    if (!show || !(this.m.regions || []).length) return;
    const ctx = this.ctx, S = this.S(), px = Math.max(10, Math.round(11 * (devicePixelRatio || 1)));
    ctx.save(); ctx.font = `600 ${px}px "Hanken Grotesk KKD", system-ui, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.lineJoin = "round"; ctx.lineWidth = Math.max(2, px / 4);
    for (const r of this.m.regions) {
      const b = this.rbox(r); if (!b) continue;
      const w = (b[2] - b[0]) * S, h = (b[3] - b[1]) * S;
      const tw = ctx.measureText(r.name).width;
      if (w < Math.min(tw * 0.9, 160) || h < px * 1.4) continue;     // too small at this zoom: hover or zoom in
      const X = this.OX() + (b[0] + b[2]) / 2 * S, Y = this.OY() + (b[1] + b[3]) / 2 * S;
      ctx.strokeStyle = "rgba(0,0,0,.75)"; ctx.strokeText(r.name, X, Y); ctx.fillStyle = "#fff"; ctx.fillText(r.name, X, Y);
    }
    ctx.restore();
  }
  rbox(r) { const b = r?.bbox; return b && b[2] > 0 && b[3] > 0 ? [b[0], b[1], b[0] + b[2], b[1] + b[3]] : null; }    // -> x0, y0, x1, y1
  regionAt(x, y) {
    if (!this.labels) return null;
    const lx = Math.floor(x / this.W * this.labels.w), ly = Math.floor(y / this.H * this.labels.h);
    if (lx < 0 || ly < 0 || lx >= this.labels.w || ly >= this.labels.h) return null;
    const id = this.labels.ids[ly * this.labels.w + lx];
    return (this.m.regions || []).find(r => r.id === id) || null;
  }

  // ---- rendering
  filterOf(a) { return `brightness(${a.brightness}) contrast(${a.contrast}) saturate(${a.saturate}) hue-rotate(${a.hue}deg) sepia(${a.sepia})`; }
  baseImage() { return (this._forceMatrix ? this.views.matrix : this.views[this.view]) || this.views.matrix; }
  drawContent(g, L) {
    const k = this.k;
    if (L.kind === "base") {
      g.drawImage(this.baseImage(), 0, 0, this.PW, this.PH);
      if (L.holes) { g.save(); g.globalCompositeOperation = "destination-out"; g.drawImage(this.regionMask(L.holes), 0, 0); g.restore(); }
    } else if (L.kind === "paint") g.drawImage(L.canvas, 0, 0);
    else if (L.kind === "light") { if (L.img) g.drawImage(L.img, 0, 0, this.PW, this.PH); }
    else if (L.kind === "image" && L.img && !L.vhidden) {
      g.save(); g.translate((L.x + L.w / 2) * k, (L.y + L.h / 2) * k); g.rotate(L.rotation * Math.PI / 180);
      g.scale(L.flip_h ? -1 : 1, L.flip_v ? -1 : 1);
      const c = L.crop && this.cropPx(L);             // = render.place: only that part of the picture, over the box
      if (c) g.drawImage(L.img, c[0], c[1], c[2] - c[0], c[3] - c[1], -L.w / 2 * k, -L.h / 2 * k, L.w * k, L.h * k);
      else g.drawImage(L.img, -L.w / 2 * k, -L.h / 2 * k, L.w * k, L.h * k);
      g.restore();
    } else if (L.kind === "shape" && L.shape) {       // = render.shape_source: the path in the box, blurred by the feather
      const w = L.w * k, h = L.h * k, sh = L.shape, f = (+sh.feather || 0) * k;
      const fill = isShader(L) ? this.shaderFill(L) : null;      // = render.shader_source: the shader seen through the shape
      const shape = (q, colour) => {
        q.save(); q.translate((L.x + L.w / 2) * k, (L.y + L.h / 2) * k); q.rotate(L.rotation * Math.PI / 180);
        q.scale(L.flip_h ? -1 : 1, L.flip_v ? -1 : 1);
        if (f > 0.5 * k) q.filter = `blur(${f}px)`;
        q.fillStyle = colour; q.beginPath();
        if (sh.type === "ellipse") q.ellipse(0, 0, Math.abs(w) / 2, Math.abs(h) / 2, 0, 0, Math.PI * 2);
        else if (sh.type === "poly" && (sh.points || []).length >= 3) sh.points.forEach(([u, v], i) => (i ? q.lineTo : q.moveTo).call(q, -w / 2 + u * w, -h / 2 + v * h));
        else q.rect(-w / 2, -h / 2, w, h);
        q.fill();
        if (fill) { q.filter = "none"; q.globalCompositeOperation = "source-in"; q.drawImage(fill, -w / 2, -h / 2, w, h); }
        q.restore();
      };
      if (!fill) shape(g, isHex(L.color) ? L.color : "#ffffff");
      else { const s = this._shc ||= mkCanvas(1, 1); if (s.width !== g.canvas.width || s.height !== g.canvas.height) { s.width = g.canvas.width; s.height = g.canvas.height; }
        const q = s.getContext("2d"); q.clearRect(0, 0, s.width, s.height); shape(q, "#ffffff"); g.drawImage(s, 0, 0); }
    }
    if (L.clip) { g.save(); g.globalCompositeOperation = "destination-in"; const cf = (+L.clip_feather || 0) * this.k / 2;   // clip feather: a blurred mask
      if (cf > 0.2) g.filter = `blur(${cf}px)`; g.drawImage(this.clipMask(L), 0, 0); g.restore(); }
  }
  shaderInfo(L) {                                    // the shader's text and controls, asked from the node once per shader
    const sh = L.shape, own = (sh.code || "").trim(), key = own ? "c:" + sh.code : "p:" + sh.shader, all = (this._shaders ||= new Map());
    let e = all.get(key);
    if (!e) { all.set(key, e = { pending: true });
      api.fetchApi("/kubakub/shader/translate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(own ? { code: sh.code } : { preset: sh.shader }) })
        .then(r => r.json()).then(j => { Object.assign(e, j, { pending: false }); if (this.closed) return; if (j.error) note("shader: " + j.error); this.renderInspector(); this.draw(); })
        .catch(err => { all.delete(key); e.pending = false; e.error = String(err); console.warn("[kubakub director] shader", err); }); }      // not kept: asked again at the next draw
    return e;
  }
  shaderListens(L) {                                 // = render.listens: only a shader that reads the sound has it analysed
    return isShader(L) && (this.shaderInfo(L).uses || []).some(u => SHADER_SOUND.includes(u));
  }
  shaderNow(sh) {                                    // = shader_render.now: the clock, the loop and the sound at the playhead
    const t = this.tl.time, D = Math.max(1e-6, this.tl.duration), c = this.motionCtx(), bt = c.beats || [];
    let n = 0; while (n < bt.length && bt[n] <= t + 1e-6) n++;
    const lv = band => Math.min(1, Math.max(0, mLevel(c, t, 0.15, band)));
    const fps = +this.tl.fps > 0 ? +this.tl.fps : 25;
    return { iTime: t * (Number.isFinite(+sh.speed) ? +sh.speed : 1), iTimeDelta: 1 / fps, iFrame: Math.round(t * fps), iFrameRate: fps, iSampleRate: 44100, kSeconds: D,
      kLoop: (t / D * Math.max(1, Math.round(+sh.loops || 1))) % 1, kLevel: lv("all"), kLow: lv("low"), kMid: lv("mid"), kHigh: lv("high"),
      kBeat: n && bt.length > 1 ? Math.max(0, 1 - (t - bt[n - 1]) / (bt[1] - bt[0])) : 0, kBeats: n };
  }
  shaderDefaults(L, info) {                         // write the controls the layer does not hold yet (their defaults)
    const miss = (info.controls || []).filter(c => { const v = L.shape["c_" + c.name]; return v == null || v === "" || !Number.isFinite(+v); });
    if (miss.length) L.shape = { ...L.shape, ...Object.fromEntries(miss.map(c => ["c_" + c.name, c.default])) };
  }
  shaderInput(L) {                                   // = render._shape: what the shader reads as its picture (image0)
    const sh = L.shape; return sh.input === "below" || sh.input === "noise" ? sh.input : (sh.code || "").trim() ? "noise" : "below";
  }
  shaderFieldMode(L, info) {                         // = render._shape: what the shader reads as its field (kField, kMask)
    const f = L.shape.field; return f === "edge" || f === "ramp" ? f : !(L.shape.code || "").trim() && info.wants_field ? "edge" : "ramp";
  }
  // = render.shader_field: the way from the shape's outline inwards (0 on the edge, 1 at the deepest point of every
  // separate piece) and the shape as a mask, in the layer's box; a layer clipped to regions has those regions as pieces
  // ... and = render.shader_pieces: the pieces as the shader's regions (kRegion and its kin), for a shader that reads them
  shaderField(L, info) {
    const wantF = this.shaderFieldMode(L, info) === "edge" && (info.uses || []).some(u => u === "kField" || u === "kMask");
    const wantR = (info.uses || []).some(u => SHADER_REGION.includes(u));
    if (!wantF && !wantR) return null;
    const sh = L.shape, bw = Math.max(1, Math.abs(L.w)), bh = Math.max(1, Math.abs(L.h)), s = Math.min(1, 512 / Math.max(bw, bh));
    const fw = Math.max(2, Math.round(bw * s)), fh = Math.max(2, Math.round(bh * s)), m = L.clip && this.labels ? this.regionMask(L.clip) : null;
    const key = JSON.stringify([sh.type, sh.type === "poly" ? sh.points : 0, fw, fh, m ? [L.clip, L.x, L.y, L.w, L.h, L.rotation, !!L.flip_h, !!L.flip_v] : 0, wantF, wantR]), e = L._fld;
    if (e && e.key === key && e.m === m) return e;
    const c = mkCanvas(fw, fh), g = c.getContext("2d", { willReadFrequently: true });
    g.fillStyle = "#fff"; g.beginPath();
    if (sh.type === "ellipse") g.ellipse(fw / 2, fh / 2, fw / 2, fh / 2, 0, 0, Math.PI * 2);
    else if (sh.type === "poly" && (sh.points || []).length >= 3) sh.points.forEach(([u, v], i) => (i ? g.lineTo : g.moveTo).call(g, u * fw, v * fh));
    else g.rect(0, 0, fw, fh);
    g.fill();
    if (m) { const k = this.k, sx = bw * k / fw * (L.flip_h ? -1 : 1), sy = bh * k / fh * (L.flip_v ? -1 : 1);   // the regions, brought into the box
      g.globalCompositeOperation = "destination-in"; g.imageSmoothingEnabled = false;
      g.translate(fw / 2, fh / 2); g.scale(1 / sx, 1 / sy); g.rotate(-(L.rotation || 0) * Math.PI / 180); g.translate(-(L.x + L.w / 2) * k, -(L.y + L.h / 2) * k);
      g.drawImage(m, 0, 0); g.setTransform(1, 0, 0, 1, 0, 0); }
    const a = g.getImageData(0, 0, fw, fh).data, n = fw * fh, seen = new Uint8Array(n), rp = [], stack = [];
    for (let p = 0; p < n; p++) {                    // every separate piece is a region of its own
      if (seen[p] || a[p * 4 + 3] < 128) continue;
      const pos = []; let x0 = fw, y0 = fh, x1 = 0, y1 = 0; seen[p] = 1; stack.push(p);
      while (stack.length) { const q = stack.pop(), x = q % fw, y = (q - x) / fw; pos.push(q);
        if (x < x0) x0 = x; if (y < y0) y0 = y; if (x >= x1) x1 = x + 1; if (y >= y1) y1 = y + 1;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= fw || yy >= fh) continue;
          const r = yy * fw + xx; if (!seen[r] && a[r * 4 + 3] >= 128) { seen[r] = 1; stack.push(r); } } }
      rp.push({ id: rp.length, pos, box: [x0, y0, x1, y1] });
    }
    const F = fieldRamp(rp, fw, fh, { field: "edge distance", per: "each region" }, 1), data = wantF ? new Float32Array(n * 4) : null;
    if (wantF) for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) { const q = y * fw + x, o = ((fh - 1 - y) * fw + x) * 4;   // GL reads rows bottom first
      data[o] = F[q]; data[o + 1] = a[q * 4 + 3] >= 128 ? 1 : 0; data[o + 3] = 1; }
    let reg = null;
    if (wantR) { reg = new Float32Array(n * 4);       // = shader_render.region_picture: number + 1, the place in the piece's box, the edge distance
      for (const r of rp) { const [x0, y0, x1, y1] = r.box, bw1 = x1 - x0 - 1, bh1 = y1 - y0 - 1;
        for (const q of r.pos) { const x = q % fw, y = (q - x) / fw, o = ((fh - 1 - y) * fw + x) * 4;
          reg[o] = r.id + 1; reg[o + 1] = bw1 > 0 ? (x - x0) / bw1 : 0; reg[o + 2] = bh1 > 0 ? 1 - (y - y0) / bh1 : 1; reg[o + 3] = F[q]; } } }
    return (L._fld = { key, m, id: (shaderGL.fieldN = (shaderGL.fieldN || 0) + 1), w: fw, h: fh, data, reg, n: rp.length });      // one count for every window: the GL pictures are shared
  }
  shaderFill(L) {                                    // the shader at the layer's box size, or null (the colour shows)
    const info = this.shaderInfo(L); if (!info.source) return null;
    if ((info.buffers || []).length) { if (!info.glError) { info.glError = "a Shadertoy with buffer tabs builds on its own last frames: it runs on the kubakub shader node only (bring its frames in as a video layer)";
        note("shader: " + info.glError); setTimeout(() => { if (!this.closed) this.renderInspector(); }, 0); } return null; }
    this.shaderDefaults(L, info);
    const k = this.k, s = Math.min(1, 4096 / Math.max(1, Math.abs(L.w) * k, Math.abs(L.h) * k));
    const w = Math.max(1, Math.round(Math.abs(L.w) * k * s)), h = Math.max(1, Math.round(Math.abs(L.h) * k * s)), u = this.shaderNow(L.shape);
    const av = arrowOf(L.shape.vec);                 // = shader_render.vector_values: a shader counts y from the bottom
    if (av) Object.assign(u, { kAx: av[0], kAy: 1 - av[1], kBx: av[2], kBy: 1 - av[3], kVector: 1, kVecField: 1 });
    for (const c of info.controls || []) u[c.name] = ctlValue(L.shape, c);
    const pictures = [null, null, null, null], below = this.shaderInput(L) === "below";
    for (const i of info.channels || []) {
      if (i === 0 && below) {                        // = render._under: the composite so far, under the layer's box
        if (!this._below) continue;
        const bw = Math.max(1, Math.round(Math.abs(L.w) * k)), bh = Math.max(1, Math.round(Math.abs(L.h) * k));
        const c = this._undc ||= mkCanvas(1, 1); if (c.width !== bw || c.height !== bh) { c.width = bw; c.height = bh; }
        const g = c.getContext("2d"); g.globalCompositeOperation = "copy"; g.fillStyle = "#000"; g.fillRect(0, 0, bw, bh); g.globalCompositeOperation = "source-over";
        g.drawImage(this._below, Math.round(Math.min(L.x, L.x + L.w) * k), Math.round(Math.min(L.y, L.y + L.h) * k), bw, bh, 0, 0, bw, bh);
        pictures[0] = c;
      } else if (!(info.optional || []).includes(i)) pictures[i] = "noise";
    }
    const fld = this.shaderField(L, info);
    if (fld && fld.reg) u.kRegions = fld.n;
    const out = shaderGL.draw(info.source, w, h, u, pictures, fld);
    if (out.error) { if (!info.glError) { const lines = out.error.split("\n").map(l => /ERROR:\s*\d+:(\d+):\s*(.*)/.exec(l)).filter(Boolean).map(m => `line ${m[1]}: ${m[2].trim()}`);
        info.glError = "the shader does not compile.\n" + (lines.slice(0, 6).join("\n") || out.error.trim()); note("shader: " + info.glError.split("\n").slice(0, 2).join(" "));
        setTimeout(() => { if (!this.closed) this.renderInspector(); }, 0); } return null; }
    return out;
  }
  maskSource(i) {
    const L = this.layers[i]; if (!L || !L.mask.by) return null;
    const s = L.mask.by === "below" ? this.layers[i + 1] : this.layers.find(q => q.id === L.mask.by);
    return s && s !== L && s.kind !== "adjust" ? s : null;
  }
  fxFilter(L) {                                      // one SVG filter per layer (blur, sharpen, glow), rebuilt when they change
    const f = fxOf(L); if (!fxActive({ ...f, grain: 0 })) return "";
    const k = this.k, id = "kkdfx_" + String(L.id).replace(/[^\w-]/g, "_"), key = stable({ ...f, grain: 0, grain_size: 0 }) + "|" + k + "|" + this.PW;
    if (!this.fxSvg) {
      this.fxSvg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      this.fxSvg.setAttribute("width", "0"); this.fxSvg.setAttribute("height", "0"); this.fxSvg.style.position = "absolute";
      document.body.appendChild(this.fxSvg); this.fxEls = new Map();
    }
    let el = this.fxEls.get(id);
    if (!el || el._key !== key) {
      if (!el) { el = document.createElementNS("http://www.w3.org/2000/svg", "filter"); el.id = id; this.fxSvg.appendChild(el); this.fxEls.set(id, el); }
      const n = v => (+v).toFixed(4), parts = [`<feOffset in="SourceGraphic" dx="0" dy="0" result="s0"/>`];
      let cur = "s0";
      if (f.blur > 0.05) { parts.push(`<feGaussianBlur in="${cur}" stdDeviation="${n(f.blur * k)}" result="s1"/>`); cur = "s1"; }
      if (f.sharpen > 0.001) { parts.push(`<feGaussianBlur in="${cur}" stdDeviation="${n(f.sharpen_radius * k)}" result="sb"/>`,
        `<feComposite in="${cur}" in2="sb" operator="arithmetic" k1="0" k2="${n(1 + f.sharpen)}" k3="${n(-f.sharpen)}" k4="0" result="s2"/>`); cur = "s2"; }
      if (f.glow > 0.001 && f.glow_radius > 0) { const th = Math.min(0.99, f.glow_threshold), sl = n(1 / (1 - th)), ic = n(-th / (1 - th));
        parts.push(`<feComponentTransfer in="${cur}" result="g0">${["R", "G", "B"].map(c => `<feFunc${c} type="linear" slope="${sl}" intercept="${ic}"/>`).join("")}</feComponentTransfer>`,
          `<feGaussianBlur in="g0" stdDeviation="${n(f.glow_radius * k)}" result="g1"/>`,
          `<feComposite in="${cur}" in2="g1" operator="arithmetic" k1="0" k2="1" k3="${n(f.glow)}" k4="0" result="s3"/>`); cur = "s3"; }
      parts.push(`<feOffset in="${cur}" dx="0" dy="0"/>`);
      el.setAttribute("filterUnits", "userSpaceOnUse"); el.setAttribute("x", "0"); el.setAttribute("y", "0");
      el.setAttribute("width", String(this.PW)); el.setAttribute("height", String(this.PH));
      el.setAttribute("color-interpolation-filters", "sRGB"); el.innerHTML = parts.join(""); el._key = key;
    }
    return `url(#${id})`;
  }
  lightFor(L) {                                      // the light layer a layer reacts to ("" = the first one)
    const by = L.light_react?.by || ""; return this.layers.find(q => q.kind === "light" && (by ? q.id === by : true)) || null;
  }
  reactLight(Lt) { return this.layers.some(q => q.light_react && +(q.light_react.amount ?? 1) > 0 && this.lightFor(q) === Lt); }
  applyHeight(lc, L, R) {                             // the layer's picture as a height map, grown so far (= render.py finish)
    const G = { ...HEIGHT_DEF, ...L.height }, PW = this.PW, PH = this.PH;
    const x = R ? Math.max(0, Math.floor(R[0])) : 0, y = R ? Math.max(0, Math.floor(R[1])) : 0;
    const w = R ? Math.min(PW, Math.ceil(R[0] + R[2])) - x : PW, h = R ? Math.min(PH, Math.ceil(R[1] + R[3])) - y : PH;
    if (w < 1 || h < 1) return;
    const im = lc.getImageData(x, y, w, h), d = im.data, n = w * h, g = new Float32Array(n), wall = Math.min(0.99, Math.max(0, +G.wall || 0));
    for (let i = 0, p = 0; i < n; i++, p += 4) g[i] = Math.min(1, Math.max(0, ((d[p] + d[p + 1] + d[p + 2]) / 765 - wall) / (1 - wall)));
    let o = heightGrown(g, +G.value, G.mode);
    for (let i = 0; i < n; i++) if (o[i] > 1) o[i] = 1;
    if (G.look !== "height") { o = heightShade(o, w, h, +G.angle || 0, Math.max(0, +G.relief || 0), PW, 3 * PW / 1920);
      if (G.look === "shading") for (let i = 0; i < n; i++) o[i] = Math.min(1, o[i] / 0.8); }   // white on the flat wall
    for (let i = 0, p = 0; i < n; i++, p += 4) d[p] = d[p + 1] = d[p + 2] = Math.round(o[i] * 255);
    lc.putImageData(im, x, y);
  }
  applyShade(lc, L) {                                 // x (light on the clay / its albedo), mixed by amount (= render.py light_react)
    const amt = Math.max(0, Math.min(1, +(L.light_react.amount ?? 1))), Lt = this.lightFor(L);
    if (!(amt > 0) || !Lt?.img) return;
    const PW = this.PW, PH = this.PH, orig = this.mtc, t = this.fxc, albedo = Math.max(0.05, +(Lt.light?.clay ?? 0.7));
    orig.clearRect(0, 0, PW, PH); orig.drawImage(this.lyr, 0, 0);
    t.clearRect(0, 0, PW, PH); t.drawImage(this.lyr, 0, 0);
    t.save(); t.globalCompositeOperation = "multiply"; t.drawImage(Lt.img, 0, 0, PW, PH); t.restore();
    t.save(); t.globalCompositeOperation = "destination-in"; t.drawImage(this.lyr, 0, 0); t.restore();
    lc.save(); lc.clearRect(0, 0, PW, PH); lc.drawImage(this.mtmp, 0, 0);
    lc.globalAlpha = amt; lc.filter = `brightness(${(1 / albedo).toFixed(4)})`; lc.drawImage(this.fxtmp, 0, 0); lc.restore();
  }
  noiseFrame(size) {                                 // grey noise (mean 0.5, sd 0.15) at the grain size: 8 frames, cycled
    const key = `${size}|${this.k}|${this.PW}`, i = ((Math.round(this.tl.time * this.tl.fps) % 8) + 8) % 8;
    return this.noiseMake(key, size, i);
  }
  noiseMake(key, size, i) {
    if (!this._noiseSets || this._noisePW !== this.PW) { this._noiseSets = new Map(); this._noisePW = this.PW; }
    let set = this._noiseSets.get(key);
    if (!set) { set = []; this._noiseSets.set(key, set); if (this._noiseSets.size > 2) this._noiseSets.delete(this._noiseSets.keys().next().value);
      const idle = window.requestIdleCallback || (f => setTimeout(f, 50)), fill = j => { if (j < 8 && this._noiseSets?.get(key) === set && !this.closed) idle(() => { this.noiseMake(key, size, j); fill(j + 1); }); };
      fill(0); }                                     // the other 7 frames in idle time: no stutter when play starts
    this._noise = set;
    if (!this._noise[i]) {
      const cell = Math.max(1, size * this.k), w = Math.max(2, Math.round(this.PW / cell)), h = Math.max(2, Math.round(this.PH / cell));   // never above the preview size
      const small = mkCanvas(w, h), sg = small.getContext("2d"), im = sg.createImageData(w, h), a = im.data;
      for (let p = 0; p < a.length; p += 4) {        // sum of 4 uniforms ~ normal (sd 0.15 like the render), cheap
        const g = (Math.random() + Math.random() + Math.random() + Math.random() - 2) * 1.7320508;
        a[p] = a[p + 1] = a[p + 2] = Math.max(0, Math.min(255, 127.5 + 38 * g)); a[p + 3] = 255;
      }
      sg.putImageData(im, 0, 0);
      const c = mkCanvas(this.PW, this.PH), cg = c.getContext("2d"); cg.imageSmoothingQuality = "high"; cg.drawImage(small, 0, 0, this.PW, this.PH);
      this._noise[i] = c;
    }
    return this._noise[i];
  }
  applyGrain(lc, f) {                                 // overlay the noise by the amount, keep the layer's own alpha (= fx.py grain)
    const t = this.fxc, PW = this.PW, PH = this.PH;
    t.clearRect(0, 0, PW, PH); t.drawImage(this.lyr, 0, 0);
    t.save(); t.globalCompositeOperation = "overlay"; t.globalAlpha = f.grain; t.drawImage(this.noiseFrame(f.grain_size), 0, 0); t.restore();
    t.save(); t.globalCompositeOperation = "destination-in"; t.drawImage(this.lyr, 0, 0); t.restore();
    lc.save(); lc.clearRect(0, 0, PW, PH); lc.drawImage(this.fxtmp, 0, 0); lc.restore();
  }
  async loadPm() {                                    // the projection mask at preview size (the node reads the file / scene)
    const P = this.pm, key = stable({ s: P.source, i: !!P.invert, g: +P.grow || 0, f: +P.feather || 0 });
    if (!P.on || !P.source) { this.pmOut = null; this.pmNote = P.source ? "off" : ""; this.renderPm?.(); this.draw(); return; }
    if (key === this.pmKey && this.pmOut) { this.renderPm?.(); this.draw(); return; }
    const tok = this._pmTok = {}; this.pmKey = key; this.pmNote = "reading the mask…"; this.renderPm?.();
    try {
      const r = await api.fetchApi("/kubakub/director/pmask", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ node: this.m.node, pm: { source: P.source, invert: !!P.invert, grow: +P.grow || 0, feather: +P.feather || 0 }, pw: this.PW, ph: this.PH }) });
      const j = await r.json().catch(() => ({ error: "no answer (" + r.status + ")" }));
      if (!r.ok || j.error) throw new Error(j.error || r.status);
      const im = await loadImage(viewURL(j.image));
      if (tok !== this._pmTok || this.closed) return;
      const bld = mkCanvas(this.PW, this.PH), bg = bld.getContext("2d");           // white = building -> alpha
      bg.filter = "url(#kkdLumA)"; bg.drawImage(im, 0, 0, this.PW, this.PH); bg.filter = "none";
      const out = mkCanvas(this.PW, this.PH), og = out.getContext("2d");          // black everywhere but the building
      og.fillStyle = "#000"; og.fillRect(0, 0, this.PW, this.PH); og.globalCompositeOperation = "destination-out"; og.drawImage(bld, 0, 0);
      this.pmOut = out; this.pmNote = (j.note || "").replace(/^projection mask: /, "");
    } catch (e) { if (tok !== this._pmTok) return; this.pmOut = null; this.pmKey = null; this.pmNote = "mask: " + e.message; }
    this.renderPm?.(); this.draw();
  }
  maskPixels(i) {                                    // what a layer gives another one as its mask -> a canvas (= render.py own[]: with its
    const L = this.layers[i], R = this.layerRect(L), f = fxOf(L), lc = this.lc, PW = this.PW, PH = this.PH;   // height, effects and light)
    const c = this._mskSrc ||= mkCanvas(PW, PH), g = c.getContext("2d");
    lc.save(); lc.clearRect(0, 0, PW, PH); this.drawContent(lc, L); lc.restore();
    if (!(isShader(L) && this.shaderInput(L) === "below")) {       // a fill that reads what is under it: only its own shape there
      const fxf = this.fxFilter(L);
      if (L.height && L.kind === "image") this.applyHeight(lc, L, R);
      if (fxf) { const t = this.fxc; t.clearRect(0, 0, PW, PH); t.filter = fxf; t.drawImage(this.lyr, 0, 0); t.filter = "none";
        lc.save(); lc.clearRect(0, 0, PW, PH); lc.drawImage(this.fxtmp, 0, 0); lc.restore(); }
      if (f.grain > 0.001 && L.kind !== "light") this.applyGrain(lc, f);
      if (L.light_react && ["image", "paint", "shape"].includes(L.kind)) this.applyShade(lc, L);
    }
    g.clearRect(0, 0, PW, PH); g.drawImage(this.lyr, 0, 0); return c;
  }
  composite(target = this.comp, only = null, solo = false) {
    // only: the layer indices to draw (the projector's source); solo: one layer as it is, even hidden
    const cc = target.getContext("2d"), lc = this.lc, mc = this.mc, PW = this.PW, PH = this.PH;
    cc.globalCompositeOperation = "source-over"; cc.globalAlpha = 1; cc.filter = "none"; cc.fillStyle = "#000"; cc.fillRect(0, 0, PW, PH);
    for (let i = this.layers.length - 1; i >= 0; i--) {
      const L0 = this.layers[i]; if (only ? !only.includes(i) : !L0.visible) continue;
      const copies = solo ? [L0] : this.repeatCopies(L0);
      for (let ci = copies.length - 1; ci >= 0; ci--) {
      const L = copies[ci], R = this.layerRect(L);
      if (R && (R[2] <= 0 || R[3] <= 0)) continue;   // entirely off the canvas
      const src = this.maskSource(i), srcPic = src && this.maskPixels(this.layers.indexOf(src));      // before lc is this layer's
      const fxf = this.fxFilter(L), clipped = [];
      const clipTo = g => { if (!R || clipped.includes(g)) return; g.save(); g.beginPath(); g.rect(R[0], R[1], R[2], R[3]); g.clip(); clipped.push(g); };
      // blurs (feather, fx filter) stay full size: the GPU blur depends on its bounds, so the picture stays identical
      const soft = R && (fxf || (+(L.shape?.feather) || 0) > 0.5);
      if (!soft) clipTo(lc);
      lc.save(); lc.clearRect(0, 0, PW, PH);
      if (L.kind === "adjust") {
        lc.filter = this.filterOf(L.adjust); lc.drawImage(target, 0, 0); lc.filter = "none";
        if (L.clip) { lc.globalCompositeOperation = "destination-in"; const cf = (+L.clip_feather || 0) * this.k / 2;
          if (cf > 0.2) lc.filter = `blur(${cf}px)`; lc.drawImage(this.clipMask(L), 0, 0); lc.filter = "none"; }
      } else { this._below = solo ? null : target;   // a shader fill may read what is under it (shaderFill)
        try { this.drawContent(lc, L); } finally { this._below = null; } }
      lc.restore();
      if (L.height && L.kind === "image") this.applyHeight(lc, L, R);
      if (fxf) {                                     // the layer's effects, before masks by other layers
        const t = this.fxc; t.clearRect(0, 0, PW, PH); t.filter = fxf; t.drawImage(this.lyr, 0, 0); t.filter = "none";
        lc.save(); lc.clearRect(0, 0, PW, PH); lc.drawImage(this.fxtmp, 0, 0); lc.restore(); }
      for (const g of [lc, this.fxc, this.mtc, mc]) clipTo(g);   // grain, shade, mask and the draw: only the box
      const fg = fxOf(L).grain; if (fg > 0.001 && L.kind !== "light") this.applyGrain(lc, fxOf(L));
      if (L.light_react && ["image", "paint", "shape"].includes(L.kind)) this.applyShade(lc, L);
      if (src) {
        mc.save(); mc.clearRect(0, 0, PW, PH);
        if (L.mask.mode === "brightness") mc.filter = "url(#kkdLumA)";       // luminance x alpha as alpha, in one GPU filter pass
        mc.drawImage(srcPic, 0, 0); mc.restore();
        lc.save(); lc.globalCompositeOperation = L.mask.invert ? "destination-out" : "destination-in"; lc.drawImage(this.msk, 0, 0); lc.restore();
      }
      cc.save(); cc.globalAlpha = solo ? 1 : L.opacity; cc.globalCompositeOperation = solo ? "source-over" : OPS[L.blend] || "source-over";
      if (R) cc.drawImage(this.lyr, R[0], R[1], R[2], R[3], R[0], R[1], R[2], R[3]); else cc.drawImage(this.lyr, 0, 0);
      cc.restore();
      for (const g of clipped) g.restore();
      }
    }
    if (target === this.comp && !only && this.pmOut && this.pm.on && this.pm.view !== "off" && !this._forceMatrix) {
      cc.save(); cc.globalAlpha = this.pm.view === "dim" ? 0.7 : 1; cc.drawImage(this.pmOut, 0, 0); cc.restore();   // the projection mask on top
    }
  }
  layerRect(L) {                                     // preview px box a shape / image layer can touch (+3 sigma of its blurs), null = all
    if (!(L.kind === "shape" || L.kind === "image")) return null;
    if (L.kind === "shape" && L.shape?.type === "poly" && (L.shape.points || []).some(([u, v]) => !(u >= 0 && u <= 1 && v >= 0 && v <= 1))) return null;
    const f = fxOf(L), k = this.k, c = this.handles(L).corners, xs = c.map(q => q[0] * k), ys = c.map(q => q[1] * k);
    const sg = (+(L.shape?.feather) || 0) + (f.blur > 0.05 ? f.blur : 0) + (f.sharpen > 0.001 ? f.sharpen_radius : 0) + (f.glow > 0.001 && f.glow_radius > 0 ? f.glow_radius : 0);
    const m = Math.ceil(3 * sg * k) + 2;
    const x0 = Math.max(0, Math.floor(Math.min(...xs)) - m), y0 = Math.max(0, Math.floor(Math.min(...ys)) - m);
    const x1 = Math.min(this.PW, Math.ceil(Math.max(...xs)) + m), y1 = Math.min(this.PH, Math.ceil(Math.max(...ys)) + m);
    if (![x0, y0, x1, y1].every(Number.isFinite)) return null;
    return [x0, y0, Math.max(0, x1 - x0), Math.max(0, y1 - y0)];
  }
  guardHTML(el) {                                    // el.kkdHTML = markup: skipped when identical to what the panel shows
    if (!el || el._kkdGuard) return;
    const g = el._kkdGuard = { html: null }, obs = new MutationObserver(() => { g.html = null; });
    obs.observe(el, { childList: true, subtree: true, characterData: true, attributes: true });
    Object.defineProperty(el, "kkdHTML", { configurable: true, set: html => {
      if (obs.takeRecords().length) g.html = null;   // changed from outside since the last render
      if (g.html === html) return;
      el.innerHTML = html; obs.takeRecords(); g.html = html;
    } });
  }
  sizeNote() { return this.k < 0.999 ? ` · preview at ${Math.round(this.k * 100)} % size` : ""; }       // the render is always full size
  S() { return this.fitScale * this.zoom; }
  OX() { return (this.cv.width - this.W * this.S()) / 2 + this.panX; }
  OY() { return (this.cv.height - this.H * this.S()) / 2 + this.panY; }
  fit() {
    const r = this.cv.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
    this.cv.width = Math.max(10, r.width * dpr); this.cv.height = Math.max(10, r.height * dpr);
    this.fitScale = Math.min(this.cv.width / this.W, this.cv.height / this.H) * 0.94; this.draw();
  }
  draw() {                                           // at most once per frame (drags, paint strokes, sliders)
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => { this._raf = 0; if (!this.root?.isConnected) return;
      if (this._panels) { this._panels = false; this.renderInspector(); this.renderLayers(); }
      this.drawNow(); this.drawTimeline(); });
  }
  drawNow() {
    if (!this.layers) return;
    this.recordKeys();
    this.checkLights();
    this.composite();
    const ctx = this.ctx; ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, this.cv.width, this.cv.height);
    ctx.imageSmoothingQuality = "high"; ctx.drawImage(this.comp, this.OX(), this.OY(), this.W * this.S(), this.H * this.S());
    if (!this.cmpShot && this.ready) { this.cmpShot = mkCanvas(this.PW, this.PH); this.cmpShot.getContext("2d").drawImage(this.comp, 0, 0); }   // as opened (= as last applied)
    if (this.cmp?.on) this.drawCompare();
    ctx.strokeStyle = "rgba(161,135,183,.8)"; ctx.lineWidth = 1; ctx.strokeRect(this.OX() + .5, this.OY() + .5, this.W * this.S(), this.H * this.S());
    this.drawNames();
    if (this.tool === "pick" && this.hoverRegion) {
      const m = this.regionMask(`region:${this.hoverRegion.id}`, true);
      ctx.save(); ctx.globalAlpha = 0.45; ctx.drawImage(this.tint(m), this.OX(), this.OY(), this.W * this.S(), this.H * this.S()); ctx.restore();
    }
    this.drawSelection();
    if (this.tool === "poly" && this.polyDraft?.length) {       // the polygon being clicked
      const ctx = this.ctx, P = this.polyDraft.map(([x, y]) => [this.OX() + x * this.S(), this.OY() + y * this.S()]);
      ctx.save(); ctx.strokeStyle = ORANGE; ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.beginPath();
      P.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = ORANGE; for (const [x, y] of P) { ctx.beginPath(); ctx.arc(x, y, 4, 0, 7); ctx.fill(); } ctx.restore();
    }
    this.drawLights();
    if (this.guides.length) {
      ctx.save(); ctx.strokeStyle = LAV; ctx.lineWidth = 1; ctx.setLineDash([6, 4]);
      for (const g of this.guides) {
        ctx.beginPath();
        if (g.x !== undefined) { const X = this.OX() + g.x * this.S(); ctx.moveTo(X, 0); ctx.lineTo(X, this.cv.height); }
        else { const Y = this.OY() + g.y * this.S(); ctx.moveTo(0, Y); ctx.lineTo(this.cv.width, Y); }
        ctx.stroke();
      }
      ctx.restore();
    }
  }
  lightSpots() {                                     // screen positions of the selected light layer's lamps
    const L = this.cur(); if (!L || L.kind !== "light" || !this.frame()) return [];
    return L.light.lights.map((q, i) => {
      if (q.type === "sun") return null;
      const [px, py] = this.fromFacade(+q.x || 0, +q.height || 0);
      return { i, q, X: this.OX() + px * this.S(), Y: this.OY() + py * this.S() };
    }).filter(Boolean);
  }
  drawLights() {
    const ctx = this.ctx, dpr = Math.min(devicePixelRatio || 1, 2);
    for (const { i, q, X, Y } of this.lightSpots()) {
      const r = 9 * dpr, sel = i === this.lsel;
      ctx.save();
      if (q.type === "area") {                       // the lamp's size on the wall, as a guide
        const s = (+q.size || 1) / this.facadeW() * this.W * this.S();
        ctx.strokeStyle = "rgba(255,255,255,.6)"; ctx.setLineDash([4, 4]); ctx.strokeRect(X - s / 2, Y - s / 2, s, s); ctx.setLineDash([]);
      }
      ctx.beginPath(); ctx.arc(X, Y, r, 0, 7);
      ctx.fillStyle = q.on === false ? "rgba(0,0,0,.35)" : q.color || "#fff"; ctx.fill();
      ctx.lineWidth = sel ? 3 : 1.5; ctx.strokeStyle = sel ? ORANGE : "#fff"; ctx.stroke();
      ctx.fillStyle = "rgba(0,0,0,.75)"; ctx.font = `700 ${Math.round(10 * dpr)}px "Hanken Grotesk KKD", system-ui, sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(q.type[0], X, Y + .5);
      ctx.font = `600 ${Math.round(11 * dpr)}px "Hanken Grotesk KKD", system-ui, sans-serif`; ctx.textAlign = "left";
      ctx.lineWidth = 3; ctx.strokeStyle = "rgba(0,0,0,.7)"; const t = `${(+q.distance || 0).toFixed(1)} m out`;
      ctx.strokeText(t, X + r + 4, Y); ctx.fillStyle = "#fff"; ctx.fillText(t, X + r + 4, Y);
      ctx.restore();
    }
  }
  aabb(L) {
    const h = this.handles(L), xs = h.corners.map(p => p[0]), ys = h.corners.map(p => p[1]);
    return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
  }
  snapTargets(except) {
    const tx = [0, this.W / 2, this.W], ty = [0, this.H / 2, this.H];
    for (const q of this.layers) {
      if (q === except || !q.visible || !this.transformable(q)) continue;
      const [x0, y0, x1, y1] = this.aabb(q); tx.push(x0, (x0 + x1) / 2, x1); ty.push(y0, (y0 + y1) / 2, y1);
    }
    for (const r of this.m.regions || []) {
      const b = this.rbox(r); if (!b) continue;
      tx.push(b[0], (b[0] + b[2]) / 2, b[2]); ty.push(b[1], (b[1] + b[3]) / 2, b[3]);
    }
    return { tx, ty };
  }
  nearest(vals, targets) {                           // best (delta, target) moving any of vals onto a target
    const thr = 8 / this.S(); let best = null;
    for (const v of vals) for (const t of targets) { const d = t - v; if (Math.abs(d) <= thr && (!best || Math.abs(d) < Math.abs(best[0]))) best = [d, t]; }
    return best;
  }
  tint(mask) {
    if (!this._tint) this._tint = mkCanvas(this.PW, this.PH);
    const g = this._tint.getContext("2d"); g.clearRect(0, 0, this.PW, this.PH); g.drawImage(mask, 0, 0);
    g.globalCompositeOperation = "source-in"; g.fillStyle = LAV; g.fillRect(0, 0, this.PW, this.PH); g.globalCompositeOperation = "source-over";
    return this._tint;
  }
  transformable(L) { return L && (L.kind === "image" && L.img || L.kind === "shape"); }
  handles(L) {
    const a = L.rotation * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), cx = L.x + L.w / 2, cy = L.y + L.h / 2;
    const P = (lx, ly) => [cx + lx * c - ly * s, cy + lx * s + ly * c];
    return { corners: [P(-L.w / 2, -L.h / 2), P(L.w / 2, -L.h / 2), P(L.w / 2, L.h / 2), P(-L.w / 2, L.h / 2)],
      edges: [P(0, -L.h / 2), P(L.w / 2, 0), P(0, L.h / 2), P(-L.w / 2, 0)],
      rot: P(0, -L.h / 2 - 90 / this.S()), top: P(0, -L.h / 2), c: [cx, cy], cos: c, sin: s };
  }
  // An arrow drawn on the picture. A field behaviour keeps it in 0-1 of the canvas (its regions do not move with
  // the layer); a shader fill keeps it in 0-1 of the layer's box, so it travels with the layer.
  boxPoint(L, x, y, back) {                          // a canvas point as 0-1 of the layer's box (its turn and flips undone), or back
    const a = L.rotation * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), cx = L.x + L.w / 2, cy = L.y + L.h / 2;
    const w = Math.max(1, Math.abs(L.w)), h = Math.max(1, Math.abs(L.h)), fx = L.flip_h ? -1 : 1, fy = L.flip_v ? -1 : 1;
    if (back) { const lx = (x - 0.5) * w * fx, ly = (y - 0.5) * h * fy; return [cx + lx * c - ly * s, cy + lx * s + ly * c]; }
    const dx = x - cx, dy = y - cy;
    return [(dx * c + dy * s) * fx / w + 0.5, (-dx * s + dy * c) * fy / h + 0.5];
  }
  armed() {                                          // the arrow that waits to be drawn, while what it belongs to is still there
    const v = this.vecDraw, L = this.layers?.[this.sel];
    if (v && !(L && L.id === v.id && (v.sh ? isShader(L) : (L.motion || []).includes(v.b) && v.b.type === "field"))) this.vecDraw = null;
    return this.vecDraw;
  }
  setArrow(L, at, p) {                               // p = [x0, y0, x1, y1] in canvas pixels; false = too short to be one
    if (Math.hypot(p[2] - p[0], p[3] - p[1]) < 2 / this.S()) return false;
    const r = v => Math.round(v * 1e5) / 1e5;
    if (at.sh) L.shape = { ...L.shape, vec: [...this.boxPoint(L, p[0], p[1]), ...this.boxPoint(L, p[2], p[3])].map(r) };
    else { at.b.vec = [r(p[0] / this.W), r(p[1] / this.H), r(p[2] / this.W), r(p[3] / this.H)]; this.applyTime(this.tl.time); }
    return true;
  }
  arrows(L) {                                        // the arrows of a layer, in canvas pixels
    const out = [];
    for (const b of L.motion || []) { const v = b.type === "field" && b.on !== false && (b.field === "direction" || b.field === "radial") && arrowOf(b.vec);
      if (v) out.push([v[0] * this.W, v[1] * this.H, v[2] * this.W, v[3] * this.H]); }
    const s = isShader(L) && arrowOf(L.shape.vec);
    if (s) out.push([...this.boxPoint(L, s[0], s[1], true), ...this.boxPoint(L, s[2], s[3], true)]);
    return out;
  }
  drawArrows() {
    const L = this.layers[this.sel]; if (!L) return;
    const ctx = this.ctx, X = x => this.OX() + x * this.S(), Y = y => this.OY() + y * this.S();
    ctx.save(); ctx.lineCap = "round";
    for (const [x0, y0, x1, y1] of this.arrows(L)) {
      const a = Math.atan2(y1 - y0, x1 - x0), hx = X(x1), hy = Y(y1);
      for (const [col, wd] of [["rgba(0,0,0,.55)", 6], [ORANGE, 3]]) {
        ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = wd;
        ctx.beginPath(); ctx.moveTo(X(x0), Y(y0)); ctx.lineTo(hx, hy); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(hx - 16 * Math.cos(a - 0.45), hy - 16 * Math.sin(a - 0.45)); ctx.lineTo(hx - 16 * Math.cos(a + 0.45), hy - 16 * Math.sin(a + 0.45)); ctx.closePath(); ctx.fill(); if (wd > 3) ctx.stroke();
        ctx.beginPath(); ctx.arc(X(x0), Y(y0), wd > 3 ? 7 : 5, 0, 7); ctx.fill();
      }
    }
    if (this.armed() && !this.vecDrag) {              // waiting for the drag: say so on the stage
      ctx.font = "600 13px 'Hanken Grotesk', sans-serif"; const t = "drag an arrow on the picture · Esc to cancel", w = ctx.measureText(t).width + 20;
      ctx.fillStyle = "rgba(20,18,24,.85)"; ctx.fillRect(this.OX() + 10, this.OY() + 10, w, 26); ctx.fillStyle = "#fff"; ctx.fillText(t, this.OX() + 20, this.OY() + 28);
    }
    ctx.restore();
  }
  drawSelection() {
    this.drawArrows();
    const L = this.layers[this.sel]; if (!L || !L.visible || !this.transformable(L)) return;
    if (this.tool === "crop" && this.croppable(L)) { this.drawCrop(L); return; }
    const ctx = this.ctx, h = this.handles(L), sx = p => this.OX() + p[0] * this.S(), sy = p => this.OY() + p[1] * this.S();
    ctx.strokeStyle = LAV; ctx.lineWidth = 2; ctx.beginPath(); h.corners.forEach((p, i) => i ? ctx.lineTo(sx(p), sy(p)) : ctx.moveTo(sx(p), sy(p))); ctx.closePath(); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(sx(h.top), sy(h.top)); ctx.lineTo(sx(h.rot), sy(h.rot)); ctx.stroke();
    ctx.fillStyle = LAV; h.corners.forEach(p => ctx.fillRect(sx(p) - 4, sy(p) - 4, 8, 8));
    ctx.fillStyle = "#fff"; ctx.strokeStyle = LAV; ctx.lineWidth = 1.5;
    h.edges.forEach(p => { ctx.fillRect(sx(p) - 3, sy(p) - 3, 6, 6); ctx.strokeRect(sx(p) - 3, sy(p) - 3, 6, 6); });
    ctx.beginPath(); ctx.arc(sx(h.rot), sy(h.rot), 5, 0, 7); ctx.fillStyle = ORANGE; ctx.fill();
  }

  // ---- crop (C): an image / video layer shows a part of its picture (L.crop = 0-1 of it, = render.crop_px).
  // The picture stays where it is on the canvas; the crop is a window over it, so dragging an edge moves only
  // that edge, and the box (x, y, w, h) follows the window.
  croppable(L) { return L?.kind === "image" && !!L.img; }
  cropPx(L) {                                        // the crop in pixels of the picture shown (= render.crop_px)
    const c = L.crop, w = iw(L.img), h = ih(L.img); if (!c || !w || !h) return null;
    const r = v => Math.floor(v + 0.5), x0 = Math.min(Math.max(r(c[0] * w), 0), w - 1), y0 = Math.min(Math.max(r(c[1] * h), 0), h - 1);
    return [x0, y0, Math.max(x0 + 1, Math.min(r((c[0] + c[2]) * w), w)), Math.max(y0 + 1, Math.min(r((c[1] + c[3]) * h), h))];
  }
  cropFrame(L) {                                     // the whole picture on the canvas: local axes along the layer's turn
    const c = L.crop || [0, 0, 1, 1], FW = L.w / c[2], FH = L.h / c[3], a = L.rotation * Math.PI / 180, cos = Math.cos(a), sin = Math.sin(a);
    const lx = (L.flip_h ? 1 - c[0] - c[2] : c[0]) * FW, ly = (L.flip_v ? 1 - c[1] - c[3] : c[1]) * FH;
    const lcx = lx + L.w / 2, lcy = ly + L.h / 2, C = [L.x + L.w / 2, L.y + L.h / 2], O = [C[0] - (lcx * cos - lcy * sin), C[1] - (lcx * sin + lcy * cos)];
    return { O, FW, FH, cos, sin, box: [lx, ly, L.w, L.h],
      toL: (x, y) => { const dx = x - O[0], dy = y - O[1]; return [dx * cos + dy * sin, -dx * sin + dy * cos]; },
      toC: (u, v) => [O[0] + u * cos - v * sin, O[1] + u * sin + v * cos] };
  }
  setCrop(L, F, b) {                                 // b = [x, y, w, h] in the frame (canvas px along the layer): kept inside the picture
    let [x, y, w, h] = b; w = Math.min(Math.max(w, 4), F.FW); h = Math.min(Math.max(h, 4), F.FH);
    x = Math.min(Math.max(x, 0), F.FW - w); y = Math.min(Math.max(y, 0), F.FH - h);
    const r5 = v => Math.round(v * 1e5) / 1e5;
    const c = [r5((L.flip_h ? F.FW - x - w : x) / F.FW), r5((L.flip_v ? F.FH - y - h : y) / F.FH), r5(w / F.FW), r5(h / F.FH)];
    if (c[0] <= 1e-4 && c[1] <= 1e-4 && c[2] >= 1 - 1e-4 && c[3] >= 1 - 1e-4) delete L.crop; else L.crop = c;
    const [cx, cy] = F.toC(x + w / 2, y + h / 2); L.w = w; L.h = h; L.x = cx - w / 2; L.y = cy - h / 2;
  }
  cropRatio(L, F) { return ratioValue(this.cropR === "canvas" ? "picture" : this.cropR || "free", F.FW, F.FH, [this.W, this.H]); }
  cropReshape(name) {                                // a ratio pill: the window takes that shape, same centre and area, inside the picture
    const L = this.cur(); if (!this.croppable(L)) return;
    this.cropR = name; const F = this.cropFrame(L), r = this.cropRatio(L, F);
    if (r) { this.snap(); const [x, y, w, h] = F.box, a = w * h; let nw = Math.sqrt(a * r), nh = nw / r; const k = Math.min(1, F.FW / nw, F.FH / nh); nw *= k; nh *= k;
      this.setCrop(L, F, [x + w / 2 - nw / 2, y + h / 2 - nh / 2, nw, nh]); }
    this.renderCropBar(); this.draw();
  }
  cropHandle(L, F, x, y) {                           // which edge / corner / inside of the crop under a canvas point
    const [u, v] = F.toL(x, y), [bx, by, bw, bh] = F.box, t = 10 / this.S();
    const nx = Math.abs(u - bx) < t ? "w" : Math.abs(u - bx - bw) < t ? "e" : "", ny = Math.abs(v - by) < t ? "n" : Math.abs(v - by - bh) < t ? "s" : "";
    const inU = u > bx - t && u < bx + bw + t, inV = v > by - t && v < by + bh + t;
    if (nx && ny) return ny + nx; if (nx && inV) return nx; if (ny && inU) return ny;
    if (u > bx && u < bx + bw && v > by && v < by + bh) return "move";
    return u >= 0 && v >= 0 && u <= F.FW && v <= F.FH ? "new" : "";
  }
  drawCrop(L) {
    const ctx = this.ctx, S = this.S(), F = this.cropFrame(L), [bx, by, bw, bh] = F.box;
    ctx.save(); ctx.translate(this.OX() + F.O[0] * S, this.OY() + F.O[1] * S); ctx.rotate(L.rotation * Math.PI / 180); ctx.scale(S, S);
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, F.FW, F.FH); ctx.rect(bx, by, bw, bh); ctx.clip("evenodd");   // the rest of the picture, faint
    ctx.globalAlpha = 0.35; ctx.translate(L.flip_h ? F.FW : 0, L.flip_v ? F.FH : 0); ctx.scale(L.flip_h ? -1 : 1, L.flip_v ? -1 : 1);
    ctx.drawImage(L.img, 0, 0, F.FW, F.FH); ctx.restore();
    ctx.lineWidth = 1 / S; ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.setLineDash([4 / S, 4 / S]); ctx.strokeRect(0, 0, F.FW, F.FH); ctx.setLineDash([]);
    ctx.strokeStyle = "rgba(255,255,255,.3)";
    for (const f of [1 / 3, 2 / 3]) { ctx.beginPath(); ctx.moveTo(bx + bw * f, by); ctx.lineTo(bx + bw * f, by + bh); ctx.moveTo(bx, by + bh * f); ctx.lineTo(bx + bw, by + bh * f); ctx.stroke(); }
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5 / S; ctx.strokeRect(bx, by, bw, bh);
    const hs = 8 / S;
    for (const [hx, hy, k] of [[bx, by, "nw"], [bx + bw, by, "ne"], [bx, by + bh, "sw"], [bx + bw, by + bh, "se"], [bx + bw / 2, by, "n"], [bx + bw / 2, by + bh, "s"], [bx, by + bh / 2, "w"], [bx + bw, by + bh / 2, "e"]]) {
      ctx.fillStyle = this.cropHover === k ? ORANGE : "#fff"; ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs); }
    ctx.restore();
  }
  renderCropBar() {
    const bar = this.$("cropbar"); if (!bar) return; this.guardHTML(bar);
    const L = this.cur(), on = this.tool === "crop";
    bar.hidden = !on; if (!on) return;
    if (!this.croppable(L)) { bar.kkdHTML = `<span>select an image or video layer to crop</span><button class="kkd-pill" data-crop-done>done</button>`; return; }
    const F = this.cropFrame(L), c = this.cropPx(L), sw = c ? c[2] - c[0] : iw(L.img), sh = c ? c[3] - c[1] : ih(L.img), name = this.cropR || "free";
    bar.kkdHTML = `<b>crop</b>` + CROP_RATIOS.map(n => n === "picture" ? "canvas" : n).map(n => `<button class="kkd-pill" data-crop-r="${n}" aria-pressed="${n === name}" data-tip="${n === "canvas" ? "The shape of the canvas (the matrix)" : n === "original" ? "The shape of the layer's picture" : n === "free" ? "Any shape" : "Window " + n}">${n}</button>`).join("")
      + `<button class="kkd-pill" data-crop-swap data-tip="Turn the window: wide ↔ tall">⇄</button><span>${esc(sw)} × ${esc(sh)} px of the picture · ${ratioName(Math.max(1, F.box[2]), Math.max(1, F.box[3]))}</span>`
      + `<button class="kkd-pill" data-crop-reset data-tip="Show all of the picture again">reset</button><button class="kkd-pill accent" data-crop-done data-tip="Back to move|Enter">done</button>`;
  }
  cropSwap() {                                       // wide <-> tall: the window turned about its centre (inside the picture)
    const L = this.cur(); if (!this.croppable(L)) return;
    const flip = { "4:5": "5:4", "5:4": "4:5", "3:2": "2:3", "2:3": "3:2", "16:9": "9:16", "9:16": "16:9" }[this.cropR];
    if (flip) { this.cropReshape(flip); return; }
    if (this.cropR && this.cropR !== "free" && this.cropR !== "1:1") this.cropR = "free";
    this.snap(); const F = this.cropFrame(L), [x, y, w, h] = F.box; let nw = h, nh = w; const k = Math.min(1, F.FW / nw, F.FH / nh); nw *= k; nh *= k;
    this.setCrop(L, F, [x + w / 2 - nw / 2, y + h / 2 - nh / 2, nw, nh]); this.renderCropBar(); this.draw();
  }
  cropReset() { const L = this.cur(); if (!this.croppable(L) || !L.crop) return; this.snap(); const F = this.cropFrame(L); this.setCrop(L, F, [0, 0, F.FW, F.FH]); this.renderCropBar(); this.draw(); }
  // ---- compare (\): the composition against B, on the stage: swipe / difference / blink / onion (= kubakub compare)
  compareB() {                                       // B at preview size, or null
    const c = this.cmp; if (!c) return null;
    if (c.b === "base") { const t = this._cmpB ||= mkCanvas(this.PW, this.PH), g = t.getContext("2d"); g.fillStyle = "#000"; g.fillRect(0, 0, this.PW, this.PH); g.drawImage(this.baseImage(), 0, 0, this.PW, this.PH); return t; }
    if (c.b === "opened") return this.cmpShot || null;
    const only = this.layers.map((L, i) => i).filter(i => this.layers[i].visible && i !== this.sel);
    const t = this._cmpB ||= mkCanvas(this.PW, this.PH); this.composite(t, only); return t;
  }
  drawCompare() {
    const B = this.compareB(); if (!B) return;
    const ctx = this.ctx, c = this.cmp, X0 = this.OX(), Y0 = this.OY(), Wd = this.W * this.S(), Hd = this.H * this.S(), D = Math.min(devicePixelRatio || 1, 2);
    ctx.save();
    if (c.mode === "difference") {
      const t = this._cmpD ||= mkCanvas(this.PW, this.PH), g = t.getContext("2d");
      g.globalCompositeOperation = "source-over"; g.drawImage(this.comp, 0, 0); g.globalCompositeOperation = "difference"; g.drawImage(B, 0, 0); g.globalCompositeOperation = "source-over";
      ctx.filter = c.gain > 1.01 ? `brightness(${c.gain})` : "none"; ctx.drawImage(t, X0, Y0, Wd, Hd); ctx.filter = "none";
    } else if (c.mode === "blink") {
      if (Math.floor(performance.now() / 500) % 2) ctx.drawImage(B, X0, Y0, Wd, Hd);
      if (!this._cmpTick) this._cmpTick = setInterval(() => { if (!this.root?.isConnected || !this.cmp?.on || this.cmp.mode !== "blink") { clearInterval(this._cmpTick); this._cmpTick = null; return; } this.draw(); }, 250);
    } else if (c.mode === "onion") { ctx.globalAlpha = c.onion; ctx.drawImage(B, X0, Y0, Wd, Hd); }
    else {                                           // swipe: the composition left of the line, B right of it
      const X = X0 + Wd * c.split;
      ctx.beginPath(); ctx.rect(X, Y0, X0 + Wd - X, Hd); ctx.clip(); ctx.drawImage(B, X0, Y0, Wd, Hd); ctx.restore(); ctx.save();
      ctx.fillStyle = "#fff"; ctx.fillRect(X - D, Y0, 2 * D, Hd); ctx.fillStyle = ORANGE; ctx.beginPath(); ctx.arc(X, Y0 + Hd / 2, 7 * D, 0, 7); ctx.fill();
    }
    ctx.restore();
  }
  renderCmpBar() {
    const bar = this.$("cmpbar"), c = this.cmp; if (!bar) return; this.guardHTML(bar);
    this.$("t-compare")?.setAttribute("aria-pressed", String(!!c?.on));
    bar.hidden = !c?.on; if (!c?.on) return;
    const Bs = [["without", "without the layer", "The composition without the selected layer (live, follows the timeline)"], ["base", "base", "The base picture alone, no layers"], ["opened", "as opened", "The composition as it was when the window opened (= as last applied), a still"]];
    const modes = ["swipe", "difference", "blink", "onion"];
    bar.kkdHTML = `<b>compare with</b>` + Bs.map(([k, t, tip]) => `<button class="kkd-pill" data-cmp-b="${k}" aria-pressed="${k === c.b}" data-tip="${tip}">${t}</button>`).join("")
      + `<span>·</span>` + modes.map(m => `<button class="kkd-pill" data-cmp-m="${m}" aria-pressed="${m === c.mode}" data-tip="${{ swipe: "Drag the line", difference: "What changed lights up · drag sideways = brighter", blink: "A and B in turn", onion: "B over the composition · drag sideways = how much" }[m]}">${m}</button>`).join("")
      + `<span>${c.mode === "difference" ? "×" + Math.round(c.gain * 10) / 10 : c.mode === "onion" ? Math.round(c.onion * 100) + " %" : ""}</span><button class="kkd-pill accent" data-cmp-off data-tip="Close the compare|\\">done</button>`;
  }
  toggleCompare(on = !this.cmp?.on) {
    this.cmp = Object.assign(this.cmp || { b: "without", mode: "swipe", split: 0.5, gain: 4, onion: 0.5 }, { on });
    this.renderCmpBar(); this.draw();
  }

  // ---- DOM
  $(id) { return this.root.querySelector(`[data-id="${id}"]`); }
  buildDom() {
    const tool = (id, tip, dis) => `<button class="kkd-tool" data-id="t-${id}" aria-pressed="${id === "move"}" ${dis ? "disabled" : ""} data-tip="${tip}"><svg viewBox="0 0 24 24">${ICON[id]}</svg></button>`;
    this.root = document.createElement("div"); this.root.className = "kkd-root"; this.root.tabIndex = -1;
    this.root.innerHTML = `
      <div class="kkd-bar">
        <div class="kkd-logo"><b>kubakub</b><span> director</span><i></i></div>
        <div class="kkd-pills" data-id="views" role="group" aria-label="view"></div>
        <span class="kkd-grow"></span>
        <span class="kkd-stamp" data-id="stamp"></span>
        <button class="kkd-pill" data-id="file" data-tip="Save the composition under a name, open a saved one, export / import as a file">file</button>
        <button class="kkd-pill lav" data-id="add" data-tip="Import an image, or a new paint / colour-grade layer · drop or paste images too|Ctrl O / Shift N / Shift A">+ layer</button>
        <button class="kkd-pill ico" data-id="undo" aria-label="undo" data-tip="Undo|Ctrl Z"><svg viewBox="0 0 24 24"><path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/></svg></button>
        <button class="kkd-pill ico" data-id="redo" aria-label="redo" data-tip="Redo|Ctrl Shift Z"><svg viewBox="0 0 24 24"><path d="m15 14 5-5-5-5"/><path d="M20 9H9.5a5.5 5.5 0 0 0 0 11H13"/></svg></button>
        <button class="kkd-pill" data-id="diffbtn" data-tip="Diffusion settings: model (Klein), your LoRAs, steps, size, seed">diffusion</button>
        <button class="kkd-pill" data-id="outputs" data-tip="What goes back into the workflow">outputs</button>
        <button class="kkd-pill" data-id="keysbtn" data-tip="All keyboard shortcuts|?">?</button>
        <button class="kkd-pill" data-id="exportbtn" data-tip="Render the whole timeline at the delivery size into a file: PNG with alpha, ProRes, high quality H.264 / H.265 (only this node runs)">export</button>
        <button class="kkd-pill" data-id="close" data-tip="Close without applying|Esc">close</button>
        <button class="kkd-pill" data-id="flow" aria-pressed="false" data-tip="What the nodes after the director do: hold = wait until you apply a composition (nothing runs on an empty one) · auto = the base passes on at every queue">hold</button>
        <button class="kkd-pill accent" data-id="apply" data-tip="Save the composition into the node and queue the workflow|Ctrl Enter">apply</button>
      </div>
      <div class="kkd-tools" role="toolbar" aria-label="tools">
        ${tool("move", "Move · drag corners to scale, the dot to rotate · scroll scales, Shift+scroll rotates|V")}
        ${tool("pick", "Clip to region: click a window or element to keep the selected layer inside it, click again to free it|R")}
        ${tool("brush", "Brush on a paint layer (made for you if needed) · [ and ] size|B")}
        ${tool("erase", "Eraser on the paint layer|E")}
        ${tool("hand", "Pan · hold Space in any tool · Ctrl+scroll zooms · 0 fits|H")}
        ${tool("crop", "Crop the selected image or video layer: drag its edges or corners (Shift keeps the shape, Alt from the centre), drag inside to slide the window over the picture, pick a ratio · double click = all of it|C / Enter")}
        <button class="kkd-tool" data-id="t-compare" aria-pressed="false" data-tip="Compare: swipe between the composition and the same without the selected layer, the base picture, or as it was when the window opened · difference, blink, onion|\\"><svg viewBox="0 0 24 24">${ICON.compare}</svg></button>
        <span class="kkd-sep"></span>
        <button class="kkd-tool" data-id="snap" aria-pressed="true" data-tip="Snapping to the canvas, other layers and region borders (windows, cornices) · hold Ctrl to drag without|S"><svg viewBox="0 0 24 24">${ICON.snap}</svg></button>
        ${tool("pin", "Corner pin for perspective (coming in step W3)", true)}
      </div>
      <div class="kkd-stage" data-id="stage"><canvas data-id="cv"></canvas><div class="kkd-brush" data-id="brush" hidden></div>
        <div class="kkd-hud" data-id="hud">x 0 · y 0${this.sizeNote()}</div><div class="kkd-float" data-id="cropbar" hidden></div><div class="kkd-float" data-id="cmpbar" hidden></div>
        <div class="kkd-busy" data-id="busy" hidden></div></div>
      <div class="kkd-tl" data-id="tl">
        <div class="kkd-split h" data-split="th" data-tip="Drag to make the timeline taller or shorter · double click resets"></div>
        <div class="kkd-tlbar">
          <button class="kkd-pill" data-id="tl-play" data-tip="Play / pause (lights re-render when you stop)|P">play</button>
          <button class="kkd-rec" data-id="tl-rec" aria-pressed="false" data-tip="Record: every change at the current time becomes a keyframe|Shift K"></button>
          <button class="kkd-pill" data-id="tl-key" data-tip="Keyframe the selected layer (or lamp) as it is now|K">◆ key</button>
          <span data-id="tl-time">0.00 s</span>
          <button class="kkd-pill" data-id="tl-mark" data-tip="A marker at the playhead (double click it on the ruler to rename, drag to move)|M">+ marker</button>
          <button class="kkd-pill" data-id="tl-h3" data-tip="H3 clips: let MiniMax H3 (or LTX) animate a stretch of the timeline between its start and end frame (keyframes) or from references (layers, music, the sequence) · needs the 'keyframe clips' node after the director">h3 clips</button>
          <button class="kkd-pill" data-id="tl-snap" aria-pressed="true" data-tip="Scrubbing and dragged keyframes / markers snap to beats, markers and keyframes · hold Ctrl to move freely">snap</button>
          <span class="kkd-grow"></span>
          <button class="kkd-pill" data-id="tl-audio" data-tip="Load a sound (mp3, wav, ogg …) · or drop it onto the window · beats are found automatically">♪ audio</button>
          <span data-id="tl-ainfo" hidden><span data-id="tl-aname"></span> <button class="kkd-x" data-id="tl-arm" data-tip="Remove the sound">×</button>
            <span>starts at</span><input type="text" data-id="tl-aoff" data-tip="Seconds into the sound file where the timeline starts"><span>s · bpm</span><input type="text" data-id="tl-bpm" data-tip="Tempo: found in the sound, type to correct">
            <button class="kkd-pill" data-id="tl-half" style="padding:2px 7px" data-tip="Half the tempo">÷2</button><button class="kkd-pill" data-id="tl-dbl" style="padding:2px 7px" data-tip="Double the tempo">×2</button>
            <button class="kkd-pill" data-id="tl-beat1" style="padding:2px 7px" data-tip="The playhead is on a beat: move the beat grid here">beat here</button></span>
          <span>length</span><input type="text" data-id="tl-dur" data-tip="Length in seconds"><span>s · fps</span><input type="text" data-id="tl-fps">
        </div>
        <div class="kkd-tlwrap"><canvas class="kkd-tlc" data-id="tlc" data-tip="Click / drag to scrub · drag a ◆ to move it in time · Alt click = smooth / linear / hold · Del removes it|, / ."></canvas></div>
      </div>
      <div class="kkd-side">
        <div class="kkd-split v" data-split="sw" data-tip="Drag to make the panel wider or narrower · double click resets"></div>
        <div class="kkd-sec" data-id="pm"></div>
        <div class="kkd-sec"><h2>layers <span class="kkd-grow"></span><span data-id="count"></span></h2><div class="kkd-layers" data-id="layers" role="listbox"></div></div>
        <div class="kkd-split h" data-split="lh" data-tip="Drag to show more or fewer layers · double click resets"></div>
        <div class="kkd-sec" data-id="insp">
          <h2 data-id="insp-title">layer</h2>
          <div class="kkd-field"><span>name</span><input type="text" data-id="i-name"><span></span></div>
          <div class="kkd-field"><span>blend</span><select data-id="i-blend"></select><span></span></div>
          <div class="kkd-field"><span>opacity</span><input type="range" data-id="i-op" min="0" max="1" step="0.01"><span class="v" data-id="i-op-v"></span></div>
          <div class="kkd-field" data-id="g-holes"><span>holes</span><input type="text" autocomplete="off" data-id="i-holes" placeholder="none" data-tip="Cut regions out of the base: layers below it show through · a name, group:NAME or W_F1_* (see the names in the regions view)"><span></span></div>
          <div class="kkd-field" data-id="g-clip"><span>clip to</span><input type="text" autocomplete="off" data-id="i-clip" placeholder="anywhere" data-tip="Keep the layer inside these regions · type a name, group:NAME or W_F1_*, or click a region with the R tool|R"><span></span></div>
          <div class="kkd-field" data-id="g-clipf" data-tip="Soft edge of the clip, in pixels of the delivery size"><span>clip feather</span><input type="range" data-id="i-clipf" min="0" max="200" step="1"><span class="v" data-id="i-clipf-v"></span></div>
          <div class="kkd-field" data-id="g-mask"><span>mask by</span><select data-id="i-mask" data-tip="Use another layer to keep or cut this one · the mask layer can stay hidden|Ctrl Alt G"></select><span></span></div>
          <div class="kkd-field" data-id="g-maskopt"><span></span><div class="kkd-seg" data-id="i-mmode">
            <button class="kkd-pill" data-m="shape" data-tip="Keep where the mask layer has pixels (its alpha)">shape</button>
            <button class="kkd-pill" data-m="brightness" data-tip="Keep where the mask layer is bright, like a black / white matte">brightness</button>
            <button class="kkd-pill" data-id="i-minv" data-tip="Cut the mask out of this layer instead of keeping it|Alt I">cut out</button></div><span></span></div>
          <div data-id="g-shape"><div class="kkd-sub">shape</div>
            <div class="kkd-field"><span>colour</span><input type="color" data-id="sh-col"><span></span></div>
            <div class="kkd-field" data-tip="Soft edge (px of the delivery size); it spreads outside the shape"><span>feather</span><input type="range" data-id="sh-f" min="0" max="200" step="1"><span class="v" data-id="sh-f-v"></span></div>
            <div class="kkd-field" data-tip="Fill the shape with a moving shader instead of the colour: a preset, or your own code (a Shadertoy works) · it plays live and renders the same"><span>fill</span><select data-id="sh-fill"></select><button class="kkd-pill" data-id="sh-pick" data-tip="Every shader as a small picture: click one">pictures</button></div>
            <div data-id="sh-box"></div>
          </div>
          <div data-id="g-paint"><div class="kkd-sub">brush</div>
            <div class="kkd-field"><span>colour</span><input type="color" data-id="i-col"><span></span></div>
            <div class="kkd-field"><span>size</span><input type="range" data-id="i-size" min="4" max="600" step="1"><span class="v" data-id="i-size-v"></span></div>
            <div class="kkd-field"><span></span><button class="kkd-pill" data-id="i-clear" data-tip="Clear everything painted on this layer">clear</button><span></span></div>
          </div>
          <div data-id="g-adj"><div class="kkd-sub">grade</div>
            ${[["brightness", "exposure", .3, 2, .01], ["contrast", "contrast", .3, 2, .01], ["saturate", "saturation", 0, 2.5, .01], ["hue", "hue", -180, 180, 1], ["sepia", "warmth", 0, 1, .01]]
              .map(([k, t, a, b, st]) => `<div class="kkd-field"><span>${t}</span><input type="range" data-id="a-${k}" min="${a}" max="${b}" step="${st}"><span class="v" data-id="a-${k}-v"></span></div>`).join("")}
          </div>
          <div data-id="g-light"></div>
          <div data-id="g-media"></div>
          <div class="kkd-field" data-id="g-bg"><span>background</span><button class="kkd-pill" data-id="i-bg" aria-pressed="false" data-tip="Cut the subject out with ComfyUI's background removal model (BiRefNet) · the full-size cutout is made on apply">remove</button><span></span></div>
          <div data-id="g-diff">
            <div class="kkd-field"><span>after apply</span><div class="kkd-seg" data-id="i-action">
              <button class="kkd-pill" data-a="rediffuse" data-tip="Region Sampler pass on this layer with its prompt">re-diffuse</button>
              <button class="kkd-pill" data-a="edges" data-tip="Only blend the outline into the facade (seam pass)">edges</button>
              <button class="kkd-pill" data-a="keep" data-tip="Leave the pixels exactly as placed">keep</button></div><span></span></div>
            <div class="kkd-field"><textarea data-id="i-prompt" placeholder="prompt for this layer"></textarea></div>
            <div class="kkd-field"><span>denoise</span><input type="range" data-id="i-den" min="0" max="1" step="0.05"><span class="v" data-id="i-den-v"></span></div>
            <div class="kkd-field"><span></span><button class="kkd-pill accent" data-id="d-go" data-tip="Diffuse this layer now with its prompt and denoise (re-diffuse = the shape, edges = only its outline) · the result comes back as a new layer above|D">diffuse</button><span></span></div>
            <div class="kkd-lstatus" data-id="d-status"></div>
            <div class="kkd-sub">animate (ltx) <span class="kkd-grow"></span><button class="kkd-pill" style="padding:2px 8px;font-size:12px" data-id="v-on" aria-pressed="false" data-tip="Let LTX animate this layer's region in the Region Video Sampler (plan: animate, video_prompt, t_start, t_end, motion)">off</button></div>
            <div data-id="v-box">
              <div class="kkd-field"><textarea data-id="v-prompt" placeholder="what happens here over time (empty = the layer prompt)"></textarea></div>
              <div class="kkd-field"><span>from</span><input type="text" data-id="v-start" data-tip="Seconds on the timeline"><button class="kkd-pill" style="padding:2px 8px;font-size:12px" data-id="v-start-here" data-tip="Start at the playhead">here</button></div>
              <div class="kkd-field"><span>to</span><input type="text" data-id="v-end" placeholder="end" data-tip="Seconds on the timeline · empty = to the end"><button class="kkd-pill" style="padding:2px 8px;font-size:12px" data-id="v-end-here" data-tip="End at the playhead">here</button></div>
              <div class="kkd-field"><span>motion</span><input type="range" data-id="v-motion" min="0" max="1" step="0.05"><span class="v" data-id="v-motion-v"></span></div>
            </div>
          </div>
          <div data-id="g-height"></div>
          <div data-id="g-react"></div>
          <div data-id="g-fx"></div>
          <div data-id="g-motion"></div>
        </div>
      </div>`;
    document.body.appendChild(this.root);
    if (!document.getElementById("kkdLumA")) {        // the brightness-mask filter (display:none would disable url() filters)
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("width", "0"); svg.setAttribute("height", "0"); svg.style.position = "absolute";
      svg.innerHTML = '<filter id="kkdLumA" color-interpolation-filters="sRGB"><feColorMatrix type="matrix" values="0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0.2126 0.7152 0.0722 0 0"/><feComposite in2="SourceGraphic" operator="in"/></filter>';
      document.body.appendChild(svg);
    }
    for (const id of ["layers", "g-motion", "g-fx", "g-react", "g-height", "i-blend", "i-mask", "sh-fill", "sh-box"]) this.guardHTML(this.$(id));
    const unguard = e => { for (let n = e.target; n && n !== this.root; n = n.parentElement) if (n._kkdGuard) n._kkdGuard.html = null; };
    this.root.addEventListener("input", unguard, true); this.root.addEventListener("change", unguard, true);
    this.menu = document.createElement("div"); this.menu.className = "kkd-menu"; this.menu.hidden = true;
    this.menu.innerHTML = `<button data-new="import">import image or video… <kbd>Ctrl O</kbd></button><button data-new="linkvideo" data-tip="Big files (over 100 MB): the video stays where it is on disk">video from a path…</button><button data-new="paint">paint layer <kbd>Shift N</kbd></button>
      <button data-new="adjust">colour grade <kbd>Shift A</kbd></button>
      <button data-new="solid" data-tip="A layer of one colour over the whole canvas (clip it to regions, mask it, blend it)">solid colour</button>
      <button data-new="rect">rectangle</button><button data-new="ellipse">ellipse</button>
      <button data-new="poly" data-tip="Click the corners on the canvas · Enter or double click finishes · Esc cancels">polygon (click points)</button>
      <button data-new="light" ${this.m.scene ? "" : "disabled"} data-tip="${this.m.scene ? "Relight the 3D scene: HDRI, lamps placed on the facade, glowing layers" : "Connect a scene (kubakub scene render) to the director and run once"}">light (relight the scene) <kbd>Shift L</kbd></button>
      <button data-new="dup">duplicate selection <kbd>Ctrl J</kbd></button>
      <button data-new="inputs" data-id="m-inputs" hidden>bring back deleted node inputs</button>`;
    this.filemenu = document.createElement("div"); this.filemenu.className = "kkd-menu"; this.filemenu.hidden = true;
    this.filemenu.innerHTML = `<button data-f="save">save as… <kbd>Ctrl S</kbd></button><button data-f="open">open…</button>
      <button data-f="export">export as file</button><button data-f="import">import a file…</button>
      <button data-f="clean" data-tip="Paint layers and crops this window saved that nothing uses any more: lists them and asks before it deletes">clean up…</button>`;
    this.docfile = Object.assign(document.createElement("input"), { type: "file", accept: ".json,application/json", hidden: true });
    this.keypop = document.createElement("div"); this.keypop.className = "kkd-pop"; this.keypop.hidden = true;
    this.keypop.innerHTML = `<h3>shortcuts</h3><div class="kkd-keys">${KEYS.map(([k, d]) => `<span>${k.split(" / ").map(x => x.split(" ").map(y => `<kbd>${y}</kbd>`).join(" ")).join(" / ")}</span><span>${d}</span>`).join("")}</div>`;
    this.outpop = document.createElement("div"); this.outpop.className = "kkd-pop"; this.outpop.hidden = true;
    this.diffpop = document.createElement("div"); this.diffpop.className = "kkd-pop"; this.diffpop.hidden = true;
    this.exportpop = document.createElement("div"); this.exportpop.className = "kkd-pop"; this.exportpop.hidden = true;
    this.regpick = document.createElement("div"); this.regpick.className = "kkd-menu kkd-regpick"; this.regpick.hidden = true;
    this.tipEl = document.createElement("div"); this.tipEl.className = "kkd-tip";
    this.dropzone = document.createElement("div"); this.dropzone.className = "kkd-dropzone"; this.dropzone.hidden = true; this.dropzone.textContent = "drop images, videos or a sound";
    this.file = Object.assign(document.createElement("input"), { type: "file", accept: "image/*,video/*,.mov,.mxf,.mkv,.avi", multiple: true, hidden: true });
    for (const el of [this.menu, this.filemenu, this.docfile, this.keypop, this.outpop, this.exportpop, this.regpick, this.tipEl, this.dropzone, this.file]) document.body.appendChild(el);
    this.root.appendChild(this.diffpop);                // inside the root: its fields use the window's styles
    this.cv = this.$("cv"); this.ctx = this.cv.getContext("2d"); this.tlc = this.$("tlc");
    this.bind();
    this.ro = new ResizeObserver(() => this.fit()); this.ro.observe(this.$("stage"));
    this.root.focus();
  }
  busy(on, text) { const b = this.$("busy"); b.hidden = !on; if (text) b.textContent = text; }
  renderViews() {
    const names = Object.keys(this.views).filter(k => !k.startsWith("_"));
    const tips = { matrix: "The base image", clay: "Clay render from the projector camera", depth: "Depth: warm = close to the audience",
      ids: "ID shelves of the 3D scene, with the region names", regions: "Every region in its own colour with its name · use the names in clip to / holes" };
    this.$("views").innerHTML = names.map((v, i) => `<button class="kkd-pill" data-view="${esc(v)}" aria-pressed="${v === this.view}" data-tip="${esc(tips[v] || v)}|${i + 1}">${esc(v)}</button>`).join("");
  }
  setView(v) { if (!this.views[v]) return; this.view = v; this.renderViews(); this.draw(); this.renderLayers(); }
  setTool(t) {
    this.tool = t; for (const k of ["move", "pick", "brush", "erase", "hand", "crop"]) this.$("t-" + k).setAttribute("aria-pressed", String(k === t));
    this.cv.style.cursor = t === "hand" ? "grab" : t === "pick" || t === "poly" || t === "crop" ? "crosshair" : (t === "brush" || t === "erase") ? "none" : "default";
    this.renderCropBar();
    if (t !== "poly") this.polyDraft = null;
    this.$("brush").hidden = !(t === "brush" || t === "erase"); this.draw();
  }
  thumb(L) {                                         // cached until the layer's pixels change
    const key = L.kind === "base" ? this.baseImage() : L.kind === "paint" ? "v" + (L.ver || 0) : L.kind === "adjust" ? "adj" : L.kind === "shape" ? "s" + L.color + L.shape?.type + (isShader(L) ? "~" : "") : L.img;
    if (L._thumb && L._thumbKey === key) return L._thumb;
    const c = mkCanvas(68, 46), g = c.getContext("2d"); g.fillStyle = "#3b3b3e"; g.fillRect(0, 0, 68, 46);
    if (L.kind === "base") g.drawImage(this.baseImage(), 0, 0, 68, 46);
    else if (L.kind === "paint") g.drawImage(L.canvas, 0, 0, 68, 46);
    else if (L.kind === "light") { if (L.img) g.drawImage(L.img, 0, 0, 68, 46); else { g.fillStyle = ORANGE; g.beginPath(); g.arc(34, 23, 7, 0, 7); g.fill(); } }
    else if (L.kind === "shape") { g.fillStyle = isHex(L.color) ? L.color : "#fff";
      if (isShader(L)) { const gr = g.createLinearGradient(12, 8, 56, 38); gr.addColorStop(0, LAV); gr.addColorStop(1, ORANGE); g.fillStyle = gr; }
      g.beginPath();
      if (L.shape?.type === "ellipse") g.ellipse(34, 23, 22, 15, 0, 0, 7); else if (L.shape?.type === "poly") { g.moveTo(14, 38); g.lineTo(54, 38); g.lineTo(34, 8); } else g.rect(12, 8, 44, 30); g.fill(); }
    else if (L.kind === "adjust") { const gr = g.createLinearGradient(0, 0, 68, 0); gr.addColorStop(0, "#222"); gr.addColorStop(1, ORANGE); g.fillStyle = gr; g.fillRect(8, 16, 52, 14); }
    else if (L.img) { const k = Math.min(60 / iw(L.img), 40 / ih(L.img)); g.drawImage(L.img, 34 - iw(L.img) * k / 2, 23 - ih(L.img) * k / 2, iw(L.img) * k, ih(L.img) * k); }
    L._thumbKey = key; return (L._thumb = c.toDataURL());
  }
  maskLabel(i) {
    const L = this.layers[i], s = this.maskSource(i); if (!s) return "";
    return ` · ${L.mask.invert ? "cut by" : "masked by"} ${L.mask.by === "below" ? "layer below" : esc(s.name)}`;
  }
  relTag(i) {
    const b = this.layers.findIndex(q => q.kind === "base"), L = this.layers[i];
    if (L.kind === "base") return `<span class="kkd-tag wall">base</span>`;
    if (L.kind === "adjust") return `<span class="kkd-tag wall">grade</span>`;
    if (L.kind === "light") return `<span class="kkd-tag light">light</span>`;
    return i < b ? "" : `<span class="kkd-tag behind" data-tip="Under the base: shows only through its holes">behind</span>`;
  }
  renderLayers() {
    if (this.tool === "crop") this.renderCropBar();
    this.$("layers").kkdHTML = this.layers.map((L, i) => `
      <div class="kkd-layer" role="option" tabindex="0" aria-selected="${i === this.sel}" data-i="${i}">
        <span class="kkd-grip" data-tip="Drag to change what is in front|Ctrl ] / Ctrl [">⋮⋮</span>
        <button class="kkd-eye ${L.visible ? "on" : ""}" data-eye="${i}" aria-label="show or hide" data-tip="Show / hide|Alt H"></button>
        <img class="kkd-thumb" alt="" src="${this.thumb(L)}">
        <span class="kkd-lname">${L.mask.by === "below" ? "↳ " : ""}${esc(L.name)}<small>${L.kind === "image" ? (L.blend !== "normal" ? esc(L.blend) : isVideo(L) ? "video" : "image") : isShader(L) ? "shader: " + esc((L.shape.code || "").trim() ? "own code" : L.shape.shader) : L.kind === "shape" ? (L.w >= this.W * 0.98 && L.h >= this.H * 0.98 && L.shape?.type === "rect" ? "solid" : esc(L.shape?.type || "shape")) : esc(L.kind)}${L.clip ? " · in " + esc(L.clip) : ""}${this.maskLabel(i)}${L.kind === "image" && !L.img ? (isVideo(L) ? " · video not loaded" : " · missing file") : ""}${L.video?.on ? " · ltx" : ""}${L.kind === "light" ? " · " + esc(L.pendingKey ? "rendering…" : L.err ? "failed" : L.img ? L.light.environment + ", " + L.light.lights.filter(q => q.on !== false).length + " lights" : "not rendered") : ""}</small></span>
        ${this.relTag(i)}
      </div>`).join("");
    this.$("count").textContent = this.layers.length;
    if (this._selShown !== this.sel) { this._selShown = this.sel; this.$("layers").querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" }); }
  }
  fillRegionList() {                                  // entries for the clip to / holes picker
    // groups (windows, columns …), tags (left / centre / right, floors, other tag passes), handy combinations
    // ('tag:left group:windows' = the windows of the left section), then every single region
    const regs = this.m.regions || [], groups = this.m.groups || [];
    const tags = [...new Set(regs.flatMap(r => r.tags || []))].sort();
    const isSection = t => /^(left|right)(_\d+)?$|^centre$/.test(t), isFloor = t => /^(ground_floor|floor_\d+|roof)$/.test(t);
    const has = (t, g) => regs.some(r => r.group === g && (r.tags || []).includes(t));
    const combos = [...tags.filter(isSection).flatMap(t => groups.filter(g => has(t, g)).map(g => `tag:${t} group:${g}`)),
      ...tags.filter(isFloor).flatMap(t => groups.filter(g => g === "windows" && has(t, g)).map(g => `tag:${t} group:${g}`))];
    this.regEntries = [...groups.map(g => "group:" + g), ...tags.map(t => "tag:" + t), ...combos, ...regs.map(r => r.name)];
  }
  openRegPick(input, filter) {                        // every region, filtered only by what was typed since opening
    const cur = input.value.trim(), f = (filter || "").toLowerCase(), all = this.regEntries || [];
    const hits = f ? all.filter(n => n.toLowerCase().includes(f)) : all;
    const none = input.dataset.id === "i-holes" ? "none" : "anywhere";
    this.regpick.innerHTML = (f ? "" : `<button data-v="" class="none${cur ? "" : " on"}">${none}</button>`) +
      hits.slice(0, 400).map(n => `<button data-v="${esc(n)}"${n === cur ? ' class="on"' : ""}>${esc(n)}</button>`).join("") +
      (hits.length > 400 ? `<button disabled class="none">${hits.length - 400} more · type to filter</button>` : "") +
      (!hits.length && f ? (n => `<button disabled class="none">${n ? `"${esc(filter)}" is a pattern: ${n} region${n > 1 ? "s" : ""} match${n > 1 ? "" : "es"} · Enter keeps it` : `no region matches · Enter keeps "${esc(filter)}" as a pattern`}</button>`)(
        /[*?]/.test(f) ? (re => (this.m.regions || []).filter(r => re.test(String(r.name || "").toLowerCase())).length)(new RegExp("^" + f.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*").replace(/\?/g, ".") + "$")) : 0) : "");
    const r = input.getBoundingClientRect();
    Object.assign(this.regpick.style, { top: (r.bottom + 4) + "px", left: r.left + "px", minWidth: r.width + "px" });
    this.regpick.hidden = false; this.regpick.dataset.for = input.dataset.id; this.regHi = -1;
    this.regpick.querySelector(".on")?.scrollIntoView({ block: "nearest" });
  }
  renderShader(L) {                                  // the fill menu of a shape and, for a shader, its loops, code and controls
    const $ = id => this.$(id); let sh = L.shape || {}; const own = !!(sh.code || "").trim(), on = isShader(L);
    if (!this._shPresets) { this._shPresets = [];
      shaderPresets().then(j => { this._shNodeOnly = j.node_only || []; this._shTypes = j.types || []; this._shType = j.type || {}; this._shPresets = (j.presets || []).filter(p => !this._shNodeOnly.includes(p)); if (!this.closed) this.renderInspector(); }).catch(e => { this._shPresets = null; console.warn("[kubakub director] shader presets", e); }); }     // null: asked again next time
    $("sh-fill").kkdHTML = `<option value="" ${on ? "" : "selected"}>colour</option>` + (types => types.map(([title, ps]) => (title ? `<optgroup label="${esc(title)}">` : "") + ps.map(p => `<option value="${esc(p)}" ${!own && sh.shader === p ? "selected" : ""}>${esc(p)}</option>`).join("") + (title ? "</optgroup>" : "")).join(""))(
        (this._shTypes || []).length ? this._shTypes.map(t => [t.title, this._shPresets.filter(p => (this._shType || {})[p] === t.key)]).filter(q => q[1].length) : [["", this._shPresets]])
      + `<option value="~code" ${own ? "selected" : ""}>own code…</option>`;
    if (!on) { $("sh-box").kkdHTML = ""; return; }
    const info = this.shaderInfo(L); this.shaderDefaults(L, info); sh = L.shape;
    const num = (name, d) => ctlValue(sh, { name, default: d });
    $("sh-box").kkdHTML = (info.about && !own ? `<div style="font-size:11px;opacity:.7;margin:2px 0 6px">${esc(info.about)}</div>` : "")
      + (own ? `<textarea data-id="sh-code" rows="8" spellcheck="false" style="font-family:monospace;font-size:11px" data-tip="The Image tab of a Shadertoy, or a GLSL fragment shader · click outside to apply">${esc(sh.code)}</textarea>` : "")
      + (info.error || info.glError ? `<div style="font-size:11px;margin:2px 0 6px;color:${ORANGE};white-space:pre-wrap">${esc(info.error || info.glError)} · the layer shows its colour until this is fixed</div>` : "")
      + `<div class="kkd-field" data-tip="How many times the shader runs through on the timeline (presets loop without a jump)"><span>loops</span><input type="number" data-id="sh-loops" min="1" max="1000" step="1" value="${Math.max(1, Math.round(+sh.loops || 1))}"><span></span></div>`
      + ((info.channels || []).includes(0) ? `<div class="kkd-field" data-tip="What the shader works on (its image0): the layers below this one, so it is an effect on them · or the built-in noise, which most pasted Shadertoys expect"><span>picture</span><select data-id="sh-input"><option value="below" ${this.shaderInput(L) === "below" ? "selected" : ""}>the layers below</option><option value="noise" ${this.shaderInput(L) === "noise" ? "selected" : ""}>built-in noise</option></select><span></span></div>` : "")
      + ((info.uses || []).some(u => SHADER_ARROW.includes(u)) ? `<div class="kkd-field" data-tip="Drag an arrow on the layer: the shader runs from its start to its end, takes its direction, or starts at its start (what this shader does with it is in the line above)"><span>arrow</span><span style="display:flex;gap:4px"><button class="kkd-pill" data-id="sh-vec" aria-pressed="${this.armed()?.sh === true}">${arrowOf(sh.vec) ? "redraw" : "draw"}</button>${arrowOf(sh.vec) ? `<button class="kkd-pill" data-id="sh-vecx" data-tip="Remove the arrow">clear</button>` : ""}</span><span></span></div>` : "")
      + ((info.uses || []).includes("kField") ? `<div class="kkd-field" data-tip="The ramp the shader runs along (its field): left to right · or from the outline of the shape inwards, every separate piece for itself; a layer clipped to regions then has every region as a piece (extrude and region contours need this)"><span>field</span><select data-id="sh-fieldsrc"><option value="ramp" ${this.shaderFieldMode(L, info) === "ramp" ? "selected" : ""}>left to right</option><option value="edge" ${this.shaderFieldMode(L, info) === "edge" ? "selected" : ""}>the shape's edges</option></select><span></span></div>` : "")
      + (own ? `<div class="kkd-field" data-tip="How fast the shader's clock (iTime) runs"><span>speed</span><input type="number" data-id="sh-speed" step="0.1" value="${Number.isFinite(+sh.speed) ? +sh.speed : 1}"><span></span></div>` : "")
      + ((info.uses || []).some(u => SHADER_REGION.includes(u)) ? `<div style="font-size:11px;opacity:.7;margin:2px 0 6px">${L.clip && this.labels ? "every region the layer is clipped to is a region of its own for this shader" : "this shader treats every region on its own: clip the layer to regions (the whole shape is one region now)"}</div>` : "")
      + `<div class="kkd-field" data-tip="A material of several shaders: a copy of this layer on top, with the same shape and the same regions · pick its shader under 'fill' and how it is laid over this one under 'blend'"><span>stack</span><span><button class="kkd-pill" data-id="sh-stack">+ shader on top</button></span><span></span></div>`
      + (info.controls || []).filter(c => c.colour && c.name.endsWith("_r")).map(c => `<div class="kkd-field" data-tip="${esc(c.about || c.colour)} · a colour of the shader; its red, green and blue can have keyframes of their own"><span>${esc(c.colour.replace(/_/g, " "))}</span><input type="color" data-shcol="${esc(c.colour)}" value="#${["r", "g", "b"].map(ch => Math.round(Math.min(1, Math.max(0, num(`${c.colour}_${ch}`, (info.controls.find(q => q.name === `${c.colour}_${ch}`) || c).default))) * 255).toString(16).padStart(2, "0")).join("")}"><span></span></div>`).join("")
      + (info.controls || []).filter(c => !c.colour).map(c => `<div class="kkd-field" data-tip="${esc(c.about || c.name)} · ${esc(c.min)} to ${esc(c.max)}, ${esc(c.default)} at the start"><span>${esc(c.name.replace(/_$/, ""))}</span><input type="range" data-shc="${esc(c.name)}" min="${esc(c.min)}" max="${esc(c.max)}" step="any" value="${esc(num(c.name, c.default))}"><span class="v" data-shcv="${esc(c.name)}">${+num(c.name, c.default).toFixed(3)}</span></div>`).join("");
  }
  renderInspector() {
    const L = this.layers[this.sel]; if (!L) return; const $ = id => this.$(id);
    $("insp-title").textContent = L.name;
    $("i-name").value = L.name;
    $("i-blend").kkdHTML = (this.m.blend_modes || Object.keys(OPS)).map(b => `<option ${b === L.blend ? "selected" : ""}>${esc(b)}</option>`).join("");
    $("i-op").value = L.opacity; $("i-op-v").textContent = Math.round(L.opacity * 100) + "%";
    const typing = el => el === document.activeElement && this.regLayer === L;      // do not overwrite what is being typed
    $("g-holes").hidden = L.kind !== "base"; if (!typing($("i-holes"))) $("i-holes").value = L.holes || "";
    $("g-clip").hidden = L.kind === "base"; if (!typing($("i-clip"))) $("i-clip").value = L.clip || "";
    $("g-clipf").hidden = L.kind === "base" || !L.clip; $("i-clipf").value = +L.clip_feather || 0; $("i-clipf-v").textContent = (+L.clip_feather || 0) + " px";
    const opts = [["", "none"], ["below", "layer below (clipping)"], ...this.layers.filter(q => q !== L && q.kind !== "adjust").map(q => [q.id, q.name + (q.visible ? "" : " (hidden)")])];
    $("i-mask").kkdHTML = opts.map(([v, t]) => `<option value="${esc(v)}" ${L.mask.by === v ? "selected" : ""}>${esc(t)}</option>`).join("");
    $("g-mask").hidden = L.kind === "base"; $("g-maskopt").hidden = !L.mask.by || L.kind === "base";
    this.root.querySelectorAll("[data-m]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.m === L.mask.mode)));
    $("i-minv").setAttribute("aria-pressed", String(!!L.mask.invert));
    $("g-diff").hidden = !(L.kind === "image" || L.kind === "paint") || isVideo(L);
    $("g-media").hidden = !isVideo(L); if (isVideo(L)) this.renderMediaPanel(); else $("g-media").innerHTML = "";
    if (!$("g-diff").hidden) {
      const V = L.video || {}; $("v-on").setAttribute("aria-pressed", String(!!V.on)); $("v-on").textContent = V.on ? "on" : "off"; $("v-box").hidden = !V.on;
      $("v-prompt").value = V.prompt || ""; $("v-start").value = +(V.t_start || 0).toFixed(2); $("v-end").value = V.t_end >= 0 ? +(+V.t_end).toFixed(2) : "";
      $("v-motion").value = V.motion ?? 1; $("v-motion-v").textContent = (+(V.motion ?? 1)).toFixed(2);
    }
    if (!$("g-diff").hidden) { $("d-status").textContent = L.dstatus || ""; $("d-status").classList.toggle("err", !!L.derr);
      $("d-go").disabled = !!L.diffusing; $("d-go").textContent = L.diffusing ? "diffusing…" : "diffuse"; }
    $("g-bg").hidden = L.kind !== "image" || isVideo(L); $("i-bg").setAttribute("aria-pressed", String(!!L.remove_bg));
    $("i-bg").textContent = L.remove_bg ? "removed" : "remove";
    this.root.querySelectorAll("[data-a]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.a === L.action)));
    $("i-prompt").value = L.prompt; $("i-den").value = L.denoise; $("i-den-v").textContent = (+L.denoise).toFixed(2);
    $("g-height").hidden = L.kind !== "image";
    if (!$("g-height").hidden) { const G = L.height ? { ...HEIGHT_DEF, ...L.height } : null, relief = G && G.look !== "height";
      const row = (key, label, lo, hi, st, unit, tip) => `<div class="kkd-field" data-tip="${esc(tip)}"><span>${label}</span><input type="range" data-hg="${key}" min="${lo}" max="${hi}" step="${st}" value="${+G[key]}"><span class="v" data-hgv="${key}">${+(+G[key]).toFixed(2)}${unit}</span></div>`;
      $("g-height").kkdHTML = `<div class="kkd-field" data-tip="Read this picture as a height map (black = the wall, white = stands furthest out: kubakub form height, or a depth map) and let it grow out of the wall. Set a keyframe on 'grown' or give it a behaviour"><span>height</span>
        <select data-id="hg-mode"><option value="off" ${G ? "" : "selected"}>a plain picture</option>${HEIGHT_GROWS.map(m => `<option value="${m}" ${G?.mode === m ? "selected" : ""}>grows ${m}</option>`).join("")}</select><span></span></div>` + (G ?
        row("value", "grown", 0, 1, 0.01, "", "0 = the bare wall, 1 = the whole height") +
        `<div class="kkd-field" data-tip="height: the grown height as grey (a mask for other layers, a depth for shaders). relief: lit from the side, as clay. shading: the same with the flat wall white; set blend to multiply and it shades the picture under it"><span>look</span><select data-id="hg-look">${HEIGHT_LOOKS.map(m => `<option value="${m}" ${G.look === m ? "selected" : ""}>${m}</option>`).join("")}</select><span></span></div>` +
        row("wall", "wall", 0, 0.99, 0.01, "", "The grey that counts as the wall. 0 for kubakub form height; raise it for a depth map of a whole picture") +
        (relief ? row("angle", "light from", -180, 180, 1, "°", "Where the light comes from: 0 = left, 90 = above, 180 = right") +
          row("relief", "relief", 0, 5, 0.05, "", "How deep the relief reads") : "") : ""); }
    const lights = this.layers.filter(q => q.kind === "light");
    $("g-react").hidden = !["image", "paint", "shape"].includes(L.kind) || !lights.length;
    if (!$("g-react").hidden) { const R = L.light_react;
      $("g-react").kkdHTML = `<div class="kkd-field" data-tip="Shade this layer with the lamps of a light layer: brighter where they hit, darker in shadow, tinted by coloured lamps (the light layer can stay hidden)"><span>light</span>
        <select data-id="r-by"><option value="off" ${R ? "" : "selected"}>no reaction</option>${lights.map(q => `<option value="${esc(q.id)}" ${R && (R.by || lights[0].id) === q.id ? "selected" : ""}>shaded by ${esc(q.name)}</option>`).join("")}</select><span></span></div>
        ${R ? `<div class="kkd-field"><span>amount</span><input type="range" data-id="r-amt" min="0" max="1" step="0.01" value="${+(R.amount ?? 1)}"><span class="v" data-id="r-amt-v">${Math.round(+(R.amount ?? 1) * 100)}%</span></div>` : ""}`; }
    $("g-fx").hidden = !["image", "paint", "shape", "base", "adjust"].includes(L.kind);
    if (!$("g-fx").hidden) { const f = fxOf(L), shown = this.fxShown(L), rest = FX_GROUPS.filter(g => !shown.includes(g[0]));
      $("g-fx").kkdHTML = `<div class="kkd-sub">effects <span class="kkd-grow"></span>${rest.length ? `<select data-id="fx-add" style="font-size:12px;max-width:130px"><option value="">+ effect</option>${rest.map(g => `<option value="${g[0]}">${g[0]}</option>`).join("")}</select>` : ""}${shown.length ? `<button class="kkd-pill" style="padding:2px 8px;font-size:12px" data-fxreset data-tip="All effects off">reset</button>` : ""}</div>` +
        FX_GROUPS.filter(g => shown.includes(g[0])).map(([name, tip, keys]) => `<div class="kkd-fxh" data-tip="${esc(tip)}">${name}<span class="kkd-grow"></span><button class="kkd-x" data-fxdel="${name}" data-tip="Remove ${name}">×</button></div>` +
          keys.map(key => { const [, label, lo, hi, st, unit, t] = FX_UI.find(x => x[0] === key);
            return `<div class="kkd-field" data-tip="${esc(t)}"><span>${label}</span><input type="range" data-fx="${key}" min="${lo}" max="${hi}" step="${st}" value="${esc(f[key])}"><span class="v" data-fxv="${key}">${+(+f[key]).toFixed(2)}${unit}</span></div>`; }).join("")).join(""); }
    this.renderMotion(L);
    $("g-shape").hidden = L.kind !== "shape";
    if (L.kind === "shape") { $("sh-col").value = isHex(L.color) ? L.color : "#ffffff"; $("sh-f").value = +L.shape?.feather || 0; $("sh-f-v").textContent = (+L.shape?.feather || 0) + " px"; this.renderShader(L); }
    $("g-paint").hidden = L.kind !== "paint"; if (L.kind === "paint") { $("i-col").value = L.color; $("i-size").value = L.size; $("i-size-v").textContent = L.size + " px"; }
    $("g-adj").hidden = L.kind !== "adjust";
    if (L.kind === "adjust") for (const k of Object.keys(L.adjust)) { $("a-" + k).value = L.adjust[k]; $("a-" + k + "-v").textContent = k === "hue" ? L.adjust[k] + "°" : (+L.adjust[k]).toFixed(2); }
    $("g-light").hidden = L.kind !== "light";
    if (L.kind === "light") this.renderLightPanel(); else $("g-light").innerHTML = "";
    this.fillRanges();
  }

  // ---- the projection mask slot: the building's silhouette at the delivery size, always on top
  renderPm() {
    const box = this.$("pm"); if (!box) return;
    const P = this.pm, srcName = P.source === "scene" ? "the 3D scene" : P.source ? P.source.replace(/^(file|path):/, "").split(/[\\/]/).pop() : "none";
    const open = !!this.pmOpen;
    box.innerHTML = `<h2 class="kkd-pmhead" data-pm="toggle" aria-expanded="${open}" data-tip="Show / hide the projection mask settings"><span class="kkd-chev">›</span>projection mask ${open ? "" : `<small>${esc(P.source ? srcName : "none")}</small>`}<span class="kkd-grow"></span><button class="kkd-pill" data-pm="on" aria-pressed="${!!P.on}" style="padding:2px 10px;font-size:12px"
        data-tip="Everything outside the building is black: in the window, the render, the sequence and the export (transparent with alpha)">${P.on ? "on" : "off"}</button></h2>
      ${open ? `<div class="kkd-field"><span>source</span><div class="kkd-seg">
        <button class="kkd-pill" data-pm="scene" aria-pressed="${P.source === "scene"}" ${this.views._silhouette ? "" : "disabled"} data-tip="${this.views._silhouette ? "The silhouette of the connected 3D scene" : "Connect a scene (kubakub scene render) and run once"}">scene</button>
        <button class="kkd-pill" data-pm="file" aria-pressed="${String(P.source).startsWith("file:")}" data-tip="The template's mask image (PNG with alpha, or white building on black)">file…</button>
        <button class="kkd-pill" data-pm="path" aria-pressed="${String(P.source).startsWith("path:")}" data-tip="A mask image on disk, read where it is">path…</button></div><span></span></div>
      <div class="kkd-lstatus${String(this.pmNote || "").startsWith("mask:") ? " err" : ""}">${esc(srcName)}${this.pmNote ? " · " + esc(this.pmNote) : ""}</div>
      ${P.source ? `<div class="kkd-field"><span>view</span><div class="kkd-seg">${[["black", "As projected: black outside"], ["dim", "Outside darkened: see what you place over the edge"], ["off", "Not shown while working (still applied on apply and export)"]]
        .map(([v, t]) => `<button class="kkd-pill" data-pmv="${v}" aria-pressed="${P.view === v}" data-tip="${t}">${v}</button>`).join("")}</div><span></span></div>
      <div class="kkd-field"><span>invert</span><button class="kkd-pill" data-pm="invert" aria-pressed="${!!P.invert}" data-tip="Swap building and outside">${P.invert ? "inverted" : "normal"}</button><span></span></div>
      <div class="kkd-field" data-tip="Grow (+) or shrink (-) the building by pixels of the delivery size"><span>grow</span><input type="range" data-pmr="grow" min="-50" max="50" step="1" value="${+P.grow || 0}"><span class="v" data-pmv-v="grow">${+P.grow || 0} px</span></div>
      <div class="kkd-field" data-tip="Soft edge width in pixels of the delivery size"><span>feather</span><input type="range" data-pmr="feather" min="0" max="100" step="1" value="${+P.feather || 0}"><span class="v" data-pmv-v="feather">${+P.feather || 0} px</span></div>` : ""}` : ""}`;
    this.fillRanges();
  }
  async setPmSource(kind) {
    if (kind === "scene") { this.snap(); Object.assign(this.pm, { source: "scene", on: true }); this.loadPm(); return; }
    if (kind === "path") {
      const p = await this.ask("mask from a path", "The full path of the template's mask image (PNG with alpha, or white building on black). It is read where it is.",
        [["cancel", "cancel"], ["ok", "use", "accent"]], String(this.pm.source).startsWith("path:") ? this.pm.source.slice(5) : "");
      if (!p) return; this.snap(); Object.assign(this.pm, { source: "path:" + p.replace(/^"|"$/g, ""), on: true }); this.loadPm(); return;
    }
    this.pmFile.click();                             // file: upload into input/kuba_director
  }

  // ---- the video panel (inspector of a video layer)
  renderMediaPanel() {
    const L = this.cur(), box = this.$("g-media"), I = L.vinfo;
    if (!I) { box.innerHTML = `<div class="kkd-lstatus err">video not loaded: ${esc(L.verr || "run the workflow once")}</div>`; return; }
    // L.media is never replaced here: a timeline drag holds on to its segments
    const M = L.media || (L.media = this.mediaDefaults(null)), fmt = v => (+v).toFixed(3).replace(/\.?0+$/, "") || "0";
    const num = (i, k, v, tip) => `<input type="text" data-ms="${i}" data-mk="${k}" value="${esc(v)}" data-tip="${esc(tip)}" style="width:100%;padding:2px 6px">`;
    box.innerHTML = `
      <div class="kkd-sub">video <span class="kkd-grow"></span><span style="font-weight:400;letter-spacing:0;text-transform:none">${esc(I.w)}×${esc(I.h)} · ${fmt((+I.fps).toFixed(2))} fps · ${(+I.duration).toFixed(2)} s${I.alpha ? " · alpha" : ""}${I.audio ? " · sound" : ""}</span></div>
      ${M.segments.map((q, i) => `<div data-msi="${i}" style="border:1px solid ${i === this.segSel ? "var(--orange)" : "var(--line)"};border-radius:10px;padding:6px 8px;margin:4px 0;font-size:12px;display:grid;grid-template-columns:auto minmax(0,1fr) auto minmax(0,1fr);gap:4px 6px;align-items:center">
        <span>at</span>${num(i, "start", fmt(q.start), "Where it starts on the timeline (s) · drag the clip on the timeline")}
        <span>speed</span>${num(i, "speed", fmt(q.speed), "2 = twice as fast, 0.5 = slow motion · Alt-drag the clip end on the timeline")}
        <span>in</span>${num(i, "in", fmt(q.in), "From this second of the file · drag the clip start on the timeline")}
        <span>out</span>${num(i, "out", q.out < 0 ? "" : fmt(q.out), "To this second of the file (empty = its end) · drag the clip end on the timeline")}
        <span>length</span>${num(i, "length", q.length < 0 ? "" : fmt(q.length), "Time on the timeline (empty = as long as in → out plays) · Shift-drag the clip end")}
        <select data-ms="${i}" data-mk="fill" style="padding:2px 6px" data-tip="After out, until the length is over"><option value="hold" ${q.fill !== "loop" ? "selected" : ""}>then hold</option><option value="loop" ${q.fill === "loop" ? "selected" : ""}>then loop</option></select>
        <button class="kkd-x" data-mdel="${i}" data-tip="Remove this piece (Del on the timeline)">×</button>
        <span></span><button class="kkd-pill" style="padding:1px 8px;font-size:12px;grid-column:span 3;justify-self:start" data-mrev="${i}" aria-pressed="${!!q.reverse}" data-tip="Play this piece backwards (from out to in, the sound too)">${q.reverse ? "◀ backwards" : "forwards"}</button></div>`).join("")}
      <div class="kkd-field"><span>cut</span><div class="kkd-seg"><button class="kkd-pill" data-id="m-split" data-tip="Cut the clip at the playhead|Ctrl K">at playhead</button>
        <button class="kkd-pill" data-id="m-tl" data-tip="Timeline length = the end of this video">timeline = video</button></div><span></span></div>
      <div class="kkd-field"><span>fit</span><div class="kkd-seg">${[["canvas", "The whole matrix"], ["regions", "The box around the regions of 'clip to' (windows, a floor …)"], ["native", "The video's own pixel size"]]
        .map(([v, tip]) => `<button class="kkd-pill" data-mfit="${v}" data-tip="${tip}">${v}</button>`).join("")}</div><span></span></div>
      <div class="kkd-field"><span>sound</span><input type="range" data-id="m-vol" min="0" max="2" step="0.05" value="${esc(M.volume)}"><span class="v" data-id="m-vol-v">${Math.round(M.volume * 100)}%</span></div>
      <div class="kkd-field"><span>frames</span><button class="kkd-pill" data-id="m-blend" aria-pressed="${!!M.blend_frames}" data-tip="In the render: blend neighbouring frames (smooth slow motion, other fps) or take the nearest one · the window shows the nearest">${M.blend_frames ? "blended" : "nearest"}</button><span></span></div>`;
  }
  fitVideo(how) {
    const L = this.cur(); if (!L?.vinfo) return;
    let box;
    if (how === "canvas") box = [0, 0, this.W, this.H];
    else if (how === "native") { const cx = L.x + L.w / 2, cy = L.y + L.h / 2; box = [cx - L.vinfo.w / 2, cy - L.vinfo.h / 2, cx + L.vinfo.w / 2, cy + L.vinfo.h / 2]; }
    else {
      if (!L.clip) { note("choose regions in 'clip to' first (a floor, the windows …)"); return; }
      const ids = this.selectIds(L.clip), bb = (this.m.regions || []).filter(r => ids.has(r.id)).map(r => this.rbox(r)).filter(Boolean);
      if (!bb.length) { note("no region matches '" + L.clip + "'"); return; }
      box = [Math.min(...bb.map(b => b[0])), Math.min(...bb.map(b => b[1])), Math.max(...bb.map(b => b[2])), Math.max(...bb.map(b => b[3]))];
    }
    this.snap(); Object.assign(L, { x: box[0], y: box[1], w: box[2] - box[0], h: box[3] - box[1], rotation: 0 }); this.refresh();
  }

  // ---- the light panel (inspector of a light layer)
  renderLightPanel() {
    const L = this.cur(), R = L.light, box = this.$("g-light"), f = this.frame() || { width_m: 30, top_m: 20, bottom_m: 0 };
    this.lsel = Math.min(this.lsel, R.lights.length - 1);
    const q = R.lights[this.lsel];
    const range = (key, label, min, max, step, val, unit, tip) => `<div class="kkd-field"${tip ? ` data-tip="${esc(tip)}"` : ""}><span>${label}</span>
      <input type="range" data-l="${key}" min="${min}" max="${max}" step="${step}" value="${esc(val)}"><span class="v" data-v="${key}">${esc(this.fmtL(val, unit))}</span></div>`;
    const envs = (this.m.scene?.environments || ["none", "night"]).map(e => `<option ${e === R.environment ? "selected" : ""}>${esc(e)}</option>`).join("");
    const reach = Math.ceil(f.width_m / 2 + 10);
    let lamp = "";
    if (q) {
      lamp = `<div class="kkd-field"><span>colour</span><input type="color" data-l="q.color" value="${esc(q.color || "#ffffff")}"><span></span></div>`;
      if (q.type === "sun") {
        lamp += range("q.power", "strength", 0, 20, 0.1, +q.power || 0, "", "Sun strength (W/m²; 3 = soft daylight)")
          + range("q.azimuth", "direction", -180, 180, 1, +q.azimuth || 0, "°", "0 = from the audience side, + = from the right")
          + range("q.elevation", "elevation", -10, 90, 1, +q.elevation || 0, "°", "Height of the sun above the horizon");
      } else {
        const pmax = { point: 5000, area: 20000, spot: 30000 }[q.type];
        lamp += range("q.power", "power", 0, pmax, 10, +q.power || 0, " W")
          + range("q.x", "across", -reach, reach, 0.1, +q.x || 0, " m", "Along the wall from the centre of the projector frame · or drag the dot on the facade")
          + range("q.height", "height", -2, Math.ceil(f.top_m + 10), 0.1, +q.height || 0, " m", "Above the ground · or drag the dot on the facade")
          + range("q.distance", "out", -2, 60, 0.1, +q.distance || 0, " m", "Distance in front of the wall, towards the audience (negative = inside the building)")
          + (q.type === "spot" ? range("q.angle", "cone", 5, 160, 1, +q.angle || 45, "°") : "")
          + range("q.size", q.type === "area" ? "size" : "softness", q.type === "area" ? 0.1 : 0.01, q.type === "area" ? 30 : 3, 0.01, +q.size || 0.3, " m",
            q.type === "area" ? "Side of the square lamp: bigger = softer shadows" : "Radius of the lamp: bigger = softer shadows");
      }
    }
    const layerOpts = this.layers.filter(z => z !== L && (z.kind === "image" || z.kind === "paint" || z.kind === "base")).map(z => ["layer:" + z.id, z.name]);
    const glow = R.glow.map((g, i) => {
      const isLayer = String(g.by).startsWith("layer:");
      const opts = [...layerOpts, ["", "regions…"]].map(([v, t]) => `<option value="${esc(v)}" ${(isLayer ? g.by === v : v === "") ? "selected" : ""}>${esc(t)}</option>`).join("");
      return `<div class="kkd-glow" data-g="${i}"><select data-l="g.src" data-tip="What glows: a layer's shape or regions">${opts}</select>
        <input type="color" data-l="g.color" value="${esc(g.color)}"><button class="kkd-x" data-lx="glow" data-tip="Remove this glow">×</button>
        ${isLayer ? "" : `<input type="text" data-l="g.by" value="${esc(g.by)}" placeholder="group:Windows or W_F1_*" style="grid-column:1/-1">`}
        <input type="range" data-l="g.strength" min="0" max="300" step="1" value="${+g.strength}" data-tip="Glow strength (the faces light the stone around them)"></div>`;
    }).join("");
    box.innerHTML = `
      <div class="kkd-sub">render <span class="kkd-grow"></span><div class="kkd-seg">
        ${Object.keys(QUALITY).map(k => `<button class="kkd-pill" data-lq="${k}" aria-pressed="${k === this.lq}" data-tip="${k === "fast" ? "Quick previews (800 px, 16 samples)" : "Sharper previews (1600 px, 48 samples), slower"}">${k}</button>`).join("")}</div></div>
      <div class="kkd-lstatus${L.err ? " err" : ""}" data-id="l-status">${esc(L.status || "")}</div>
      <div class="kkd-sub">environment</div>
      <div class="kkd-field"><span>hdri</span><select data-l="environment" data-tip="Blender's built-in HDRIs · file = your own .hdr / .exr">${envs}</select><span></span></div>
      ${R.environment === "file" ? `<div class="kkd-field"><span>file</span><input type="text" data-l="hdri_file" value="${esc(R.hdri_file)}" placeholder="path of an .hdr / .exr file"><span></span></div>` : ""}
      ${range("env_strength", "strength", 0, 5, 0.05, R.env_strength, "")}
      ${range("env_rotation", "rotation", -180, 180, 1, R.env_rotation, "°")}
      ${range("exposure", "exposure", -5, 5, 0.1, R.exposure, "")}
      <div class="kkd-sub">lamps <span class="kkd-grow"></span>${["point", "area", "spot", "sun"].map(t => `<button class="kkd-pill" style="padding:2px 8px;font-size:12px" data-ladd="${t}" data-tip="Add a ${t} light${t === "sun" ? "" : " · or double click the facade for a point light"}">+ ${t}</button>`).join("")}</div>
      <div class="kkd-lights">${R.lights.map((z, i) => `<div class="kkd-lrow${z.on === false ? " off" : ""}" data-li="${i}" aria-selected="${i === this.lsel}">
        <span class="kkd-dot" style="background:${isHex(z.color) ? z.color : "#fff"}"></span>
        <span>${esc(z.type)} <small style="color:var(--muted)">${z.type === "sun" ? `${Math.round(+z.azimuth || 0)}° / ${Math.round(+z.elevation || 0)}°` : `${(+z.x || 0).toFixed(1)} · ${(+z.height || 0).toFixed(1)} · ${(+z.distance || 0).toFixed(1)} m`}</small></span>
        <button class="kkd-eye ${z.on === false ? "" : "on"}" data-lon="${i}" data-tip="Lamp on / off"></button>
        <button class="kkd-x" data-lx="lamp" data-tip="Remove this lamp">×</button></div>`).join("") || `<div class="kkd-lstatus">no lamps: environment light only</div>`}</div>
      ${lamp}
      <div class="kkd-sub">glow <span class="kkd-grow"></span><button class="kkd-pill" style="padding:2px 8px;font-size:12px" data-ladd="glow" data-tip="Make a layer or regions glow (emissive faces)">+ glow</button></div>
      ${glow}
      <div class="kkd-sub">projector <span class="kkd-grow"></span><button class="kkd-pill" style="padding:2px 8px;font-size:12px" data-lpj aria-pressed="${!!R.projector.on}" data-tip="The matrix as light: cast from the projection camera onto the model, with falloff, surface angle and bounce light">${R.projector.on ? "on" : "off"}</button></div>
      ${R.projector.on ? `<div class="kkd-field"><span>casts</span><select data-l="projector.source" data-tip="What the projector shows · a single layer is cast even when it is hidden">
          ${[["below", "layers below this one"], ["base", "the matrix (base)"], ...this.layers.filter(z => z !== L && z.kind !== "adjust").map(z => ["layer:" + z.id, z.name])]
            .map(([v, t]) => `<option value="${esc(v)}" ${R.projector.source === v ? "selected" : ""}>${esc(t)}</option>`).join("")}</select><span></span></div>
        <div class="kkd-field"><span>as</span><div class="kkd-seg">${[["light", "light", "Cast from the projection camera like the real projector"],
          ["paint", "paint", "Your layers become the building's colour (textures, masks), lit by the lamps and the HDRI with their shadows"]]
          .map(([v, t, tip]) => `<button class="kkd-pill" data-lpm="${v}" aria-pressed="${R.projector.mode === v}" data-tip="${tip}">${t}</button>`).join("")}</div><span></span></div>
        ${R.projector.mode === "paint" ? "" : range("projector.brightness", "brightness", 0, 4, 0.05, R.projector.brightness, "×", "1 = the image lands at about its own brightness on a frontal wall")}` : ""}
      <div class="kkd-sub">material</div>
      ${range("clay", "clay", 0, 1, 0.01, R.clay, "", "Brightness of the model's clay material")}
      ${range("roughness", "roughness", 0, 1, 0.01, R.roughness, "")}
      <div class="kkd-field"><span>outside</span><div class="kkd-seg">${["black", "environment", "transparent"].map(b => `<button class="kkd-pill" data-lbg="${b}" aria-pressed="${b === R.background}" data-tip="${{ black: "Black where there is no building", environment: "The HDRI where there is no building", transparent: "Layers below show where there is no building" }[b]}">${b}</button>`).join("")}</div><span></span></div>
      <div class="kkd-field"><span>tone</span><div class="kkd-seg">${["AgX", "Standard"].map(b => `<button class="kkd-pill" data-lview="${b}" aria-pressed="${b === R.view}" data-tip="${b === "AgX" ? "Soft highlights: lamps and glow look natural" : "Colours as they are: the projected matrix keeps its colours"}">${b.toLowerCase()}</button>`).join("")}</div><span></span></div>
      <div class="kkd-sub">on apply (full size)</div>
      ${range("samples", "samples", 8, 512, 8, R.samples, "", "Cycles samples for the full-size render when you apply (denoised)")}
      ${range("resolution_scale", "resolution", 0.25, 1, 0.05, R.resolution_scale, "×", "Render smaller on apply and scale up: faster for 10k matrices")}`;
  }
  fmtL(v, unit) { v = +v; return (Math.abs(v) >= 100 ? Math.round(v) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2).replace(/\.?0+$/, "") || "0") + (unit || ""); }
  renderOutputs() {
    const placed = this.layers.filter(q => q.visible && (q.kind === "image" || q.kind === "paint"));
    this.outpop.innerHTML = `<h3>back into the workflow</h3><div class="kkd-outs">${[["image", `${esc(this.W)}×${esc(this.H)}`], ["layer masks", placed.length],
      ["changed", "re-diffused + edge bands"], ["regions", `${(this.m.regions || []).length} + ${placed.length}`], ["plan rules", "text"], ["document", "json"]]
      .map(([a, b]) => `<span><b>${a}</b> ${b}</span>`).join("")}</div>`;
  }
  refresh() {
    this.renderPm();
    this.renderLayers(); this.renderInspector(); this.renderOutputs(); this.draw();     // region masks stay cached
    const mi = this.menu?.querySelector("[data-id=m-inputs]"); if (mi) mi.hidden = !(this.m.inputs || []).some(i => this.dismissed.includes(i.key));
  }

  // ---- history and layer operations
  paintPix(L) {                                      // copy-on-write: snapshots share pixels until the layer is painted on
    if (!L._pix || L._pixVer !== (L.ver || 0)) { L._pix = L.canvas.getContext("2d").getImageData(0, 0, this.PW, this.PH); L._pixVer = L.ver || 0; }
    return L._pix;
  }
  state() {
    const { time, ...tl } = this.tl;
    return { layers: this.layers.map(L => ({ ...copyLayer(L), pix: L.kind === "paint" ? this.paintPix(L) : null })), dismissed: [...this.dismissed],
      tl: deep(tl), pm: { ...this.pm }, diff: deep(this.diff), docExtra: this.docExtra, savedName: this.savedName };
  }
  restore(st) {
    const old = this.layers;
    this.dismissed = [...st.dismissed]; this.diff = deep(st.diff); this.docExtra = st.docExtra; this.savedName = st.savedName;
    { const same = stable(st.pm) === stable(this.pm); this.pm = { ...st.pm }; if (!same) this.loadPm(); }
    const was = this.tl.audio, tl = deep(st.tl), sameSound = (was?.file || "") === (tl.audio?.file || "");
    if (was && tl.audio && sameSound) tl.audio = Object.assign(was, tl.audio);      // the sound being read stays the one it belongs to
    this.tl = { ...tl, time: Math.min(this.tl.time, tl.duration) };
    this.tlMark = null; if (!sameSound) this.loadAudio(); this.fillTl?.();
    this.layers = st.layers.map(s => { const L = copyLayer(s);
      const prev = old?.find(q => q.id === L.id); if (prev?._stg) L._stg = prev._stg; else delete L._stg;   // still checked per selection
      if (s.kind === "paint") { L.canvas = mkCanvas(this.PW, this.PH); L.canvas.getContext("2d").putImageData(s.pix, 0, 0); L.dirty = !!s.dirty || !s.source; L._pix = s.pix; L._pixVer = L.ver || 0; }
      delete L.pix; delete L.pendingKey; delete L.dstatus; delete L.derr; delete L._cutTok;
      L.diffusing = [...this.jobs.values()].some(j => j.id === L.id) || undefined;       // a run still going keeps its state
      return L; });
    this.uid = Math.max(this.uid, nextUid(this.layers));                                  // another document's layers may be back
    this.quietVideos(old);
    for (const L of this.layers) if (isVideo(L) && !(L.img instanceof HTMLVideoElement) && !L.verr)   // e.g. a copy undone before it loaded
      this.attachVideo(L).then(() => { if (this.layers.includes(L)) { this.syncVideos(false); this.refresh(); } })
        .catch(e => { L.verr = e.message; if (this.layers.includes(L)) this.refresh(); });
    this.sel = Math.min(this.sel, this.layers.length - 1); this.syncEval(); this.applyTime(this.tl.time); this.refresh(); this.drawTimeline();
    if (this.clipPop && !this.clipPop.hidden) this.renderClips();
    if (this.diffpop && !this.diffpop.hidden) { this.renderDiffPop(); this.fillRanges(); }
  }
  snap() { this.undo.push(this.state()); if (this.undo.length > 30) this.undo.shift(); this.redo.length = 0; this.scheduleDraft(); }
  commit(st) {                                       // push a state taken before a drag, once the drag really changed something
    if (!st) return null;
    this.undo.push(st); if (this.undo.length > 30) this.undo.shift(); this.redo.length = 0; this.scheduleDraft(); return null;
  }
  once() { if (!this._once) { this.snap(); this._once = true; setTimeout(() => this._once = false, 600); } }
  doUndo() { if (!this.undo.length) return; this.redo.push(this.state()); this.restore(this.undo.pop()); }
  doRedo() { if (!this.redo.length) return; this.undo.push(this.state()); this.restore(this.redo.pop()); }
  cur() { return this.layers?.[this.sel]; }         // no layers yet while the window loads
  insert(L) { const b = this.layers.findIndex(q => q.kind === "base"); const at = Math.max(0, Math.min(this.sel, b)); this.layers.splice(at, 0, L); this.sel = at; }
  addShape(type) {                                   // solid = a rect over the whole canvas; others in the middle
    this.snap();
    const id = "L" + (this.uid++), full = type === "solid";
    const w = full ? this.W : this.W * 0.3, h = full ? this.H : this.H * 0.3;
    const L = this.defaults({ id, name: `${full ? "solid" : type} ${id}`, kind: "shape", action: "keep", color: full ? "#202020" : ORANGE,
      shape: { type: full ? "rect" : type, points: [], feather: 0 }, x: (this.W - w) / 2, y: (this.H - h) / 2, w, h });
    this.insert(L); this.setTool("move"); this.refresh(); return L;
  }
  finishPoly() {                                     // the clicked points -> a polygon shape layer in their box
    const pts = (this.polyDraft || []).filter((p, i, a) => !i || Math.hypot(p[0] - a[i - 1][0], p[1] - a[i - 1][1]) > 2 / this.S());
    this.polyDraft = null; this.setTool("move");
    if (pts.length < 3) { note("a polygon needs at least 3 points"); this.draw(); return; }
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), x0 = Math.min(...xs), y0 = Math.min(...ys);
    const w = Math.max(1, Math.max(...xs) - x0), h = Math.max(1, Math.max(...ys) - y0);
    this.snap();
    const id = "L" + (this.uid++);
    const L = this.defaults({ id, name: `polygon ${id}`, kind: "shape", action: "keep", color: ORANGE, x: x0, y: y0, w, h,
      shape: { type: "poly", points: pts.map(([x, y]) => [+((x - x0) / w).toFixed(5), +((y - y0) / h).toFixed(5)]), feather: 0 } });
    this.insert(L); this.refresh();
  }
  addLayer(kind) {
    this.snap();
    const id = "L" + (this.uid++);
    if (kind === "light") {                          // on top: it is the look of the whole building
      if (!this.m.scene) { note("connect a scene (kubakub scene render) to the director and run once"); this.undo.pop(); return null; }
      const L = this.defaults({ id, name: `light ${id}`, kind: "light", action: "keep" });
      L.light = this.rigDefaults(null); this.layers.unshift(L); this.sel = 0; this.lsel = 0; this.setTool("move"); this.refresh(); return L;
    }
    const L = this.defaults(kind === "paint" ? { id, name: `paint ${id}`, kind: "paint", source: "", action: "keep" } : { id, name: `colour grade ${id}`, kind: "adjust" });
    if (kind === "paint") { L.canvas = mkCanvas(this.PW, this.PH); L.color = ORANGE; L.size = 60; L.dirty = true; L.ver = 0; }
    this.insert(L); this.refresh(); return L;
  }
  duplicate(offset = true) {                         // offset = false: the copy lands on the original (Alt drag)
    const L = this.cur(); if (!L || L.kind === "base") return null; this.snap();
    const c = Object.assign(copyLayer(L), { id: "L" + (this.uid++), name: L.name + " copy" });
    delete c._stg;
    delete c._pix; delete c._thumb; delete c.pendingKey; delete c.diffusing; delete c.dstatus; delete c.derr; delete c._cutTok;
    if (!c.remove_bg) delete c.imgOrig;
    if (L.vinfo) { c.img = null; this.attachVideo(c).then(() => {
      if (this.closed) { c.img?.pause?.(); return; }
      if (this.layers.includes(c)) { this.syncVideos(this.playing); this.refresh(); } }).catch(e => { c.verr = e.message; note("video copy failed: " + e.message); }); }
    if (L.kind === "paint") { c.canvas = mkCanvas(this.PW, this.PH); c.canvas.getContext("2d").drawImage(L.canvas, 0, 0); c.dirty = true; c.source = ""; c.ver = 0; }
    if (c.kind === "image" && offset) { c.x += 60; c.y += 60; }
    this.layers.splice(this.sel, 0, c); this.refresh();
    return c;
  }
  removeSel() {
    const L = this.cur(); if (!L || L.kind === "base") return; this.snap();
    if (L.source?.startsWith("input:") && !this.layers.some(q => q !== L && q.source === L.source)) this.dismissed.push(L.source);
    this.layers.splice(this.sel, 1); this.sel = Math.min(this.sel, this.layers.length - 1);
    this.dropDangling(); this.quietVideos([L]); this.refresh();
  }
  restoreInputs() {                                  // the node's layer inputs that were deleted in the window
    const back = (this.m.inputs || []).filter(i => this.dismissed.includes(i.key)); if (!back.length) return;
    this.snap(); this.dismissed = this.dismissed.filter(k => !back.some(i => i.key === k));
    for (const i of back) { const L = this.defaults(this.inputLayer(i)); L.img = this.inputImgs[i.key] || null; this.insert(L); }
    this.refresh();
  }
  moveSel(to) { to = Math.max(0, Math.min(this.layers.length - 1, to)); if (to === this.sel) return; this.snap(); const [L] = this.layers.splice(this.sel, 1); this.layers.splice(to, 0, L); this.sel = to; this.refresh(); }
  // a {source} dragged from the kubakub shelf or the timeline's renders: a file already in input/ is used as it is;
  // a render in output/ is copied into input/kuba_director first (layers read input/ or a path), streamed, any size
  async importSource(source, at) {
    const kind = kindOf(source), name = fileName(source);
    if (!kind) { note("the director takes pictures, videos and sounds"); return; }
    try {
      if (!source.startsWith("file:")) {
        this.busy(true, `copying ${name}`);
        try {
          const r = await fetch(sourceURL(source));
          if (!r.ok) throw new Error(`${name} is not there any more`);
          source = await uploadSource(new File([await r.blob()], name), name);
        } finally { this.busy(false); }
      }
      if (kind === "image") return await this.importImage(source.slice(5), name, at);
      if (kind === "video") return await this.importVideo(null, null, at, source);
      const r = await fetch(sourceURL(source));                     // a sound: the director keeps its own copy
      await this.importAudio(new File([await r.blob()], name, { type: "audio/" + name.split(".").pop() }));
    } catch (e) { note("import failed: " + e.message); }
  }

  async importFile(file, at) {
    if (file?.type?.startsWith("audio/") || /\.(mp3|wav|ogg|flac|m4a|aac)$/i.test(file?.name || "")) return this.importAudio(file);
    if (file?.type?.startsWith("video/") || isVideoName(file?.name)) return this.importVideo(file, null, at);
    if (!file || !file.type.startsWith("image/")) return;
    let name;
    this.busy(true, "importing");
    try { name = await upload(file, (file.name || "pasted.png").replace(/[^\w.\-]+/g, "_"), false); }
    catch (e) { console.error("[kubakub director]", e); note("import failed: " + e.message); return; }
    finally { this.busy(false); }
    return this.importImage(name, file.name || "pasted image", at);
  }

  async importImage(name, label, at) {               // a picture in input/ (its name there) as a new layer
    this.busy(true, "importing");
    try {
      const img = await loadImage(inputURL(name));
      if (this.closed) return;
      const w0 = img.naturalWidth, h0 = img.naturalHeight, s = Math.min(1, (this.W * 0.4) / w0, (this.H * 0.5) / h0);
      const [cx, cy] = at || [this.W / 2, this.H / 2];
      this.snap();
      const L = this.defaults({ id: "L" + (this.uid++), name: label.replace(/\.[^.]+$/, "").toLowerCase(), kind: "image",
        source: "file:" + name, x: cx - w0 * s / 2, y: cy - h0 * s / 2, w: w0 * s, h: h0 * s });
      L.img = img; this.insert(L); this.setTool("move"); this.refresh();
    } catch (e) { console.error("[kubakub director]", e); note("import failed: " + e.message); }
    this.busy(false);
  }

  async importVideo(file, path, at, given) {         // an uploaded file (input/kuba_director), one linked by its path, or a source already in input/
    this.busy(true, "importing the video · making a preview copy");
    try {
      let source = given;
      if (source) { /* already there */ }
      else if (path) source = "path:" + path.trim().replace(/^"|"$/g, "");
      else {
        if (file.size > 95 * 1024 * 1024) throw new Error(`${(file.size / 2 ** 20).toFixed(0)} MB is over ComfyUI's upload limit: use + layer → video from a path`);
        source = "file:" + await upload(file, (file.name || "video.mp4").replace(/[^\w.\-]+/g, "_"), false);
      }
      const base = source.split(/[\\/:]/).pop().replace(/\.[^.]+$/, "").toLowerCase();
      const L = this.defaults({ id: "L" + (this.uid++), name: base || "video", kind: "image", source, action: "keep",
        media: { segments: [{ start: +this.tl.time.toFixed(3), in: 0, out: -1, speed: 1, length: -1, fill: "hold" }], volume: 1, blend_frames: false } });
      await this.attachVideo(L);
      if (this.closed) { L.img?.pause?.(); return; }
      const { w: w0, h: h0, duration } = L.vinfo;
      const same = Math.abs(w0 / h0 - this.W / this.H) < 0.02;         // made for this building: fill the canvas
      const s = same ? this.W / w0 : Math.min((this.W * 0.8) / w0, (this.H * 0.8) / h0);
      const [cx, cy] = same || !at ? [this.W / 2, this.H / 2] : at;
      Object.assign(L, { x: cx - w0 * s / 2, y: cy - h0 * s / 2, w: w0 * s, h: h0 * s });
      this.snap();
      const end = L.media.segments[0].start + duration;
      if (end > this.tl.duration + 0.05 && !this.tl.audio) { this.tl.duration = Math.min(3600, Math.ceil(end * 100) / 100); this.fillTl(); note(`timeline length set to ${this.tl.duration} s for the video`); }
      this.insert(L); this.setTool("move"); this.applyTime(this.tl.time); this.refresh();
    } catch (e) { console.error("[kubakub director] video", e); note("video import failed: " + e.message); }
    this.busy(false);
  }
  async linkVideo() {
    const p = await this.ask("video from a path", "The full path of a video on this computer (ProRes, HAP, DNxHD, H.264 …). It is read where it is, never copied; the window plays a small preview copy.",
      [["cancel", "cancel"], ["ok", "add", "accent"]], this.lastVideoPath ?? "");
    if (!p) return; this.lastVideoPath = p; await this.importVideo(null, p);
  }

  // ---- background removal (preview; the node makes the full-size cutout)
  imageRef(L) {
    if (L.source.startsWith("input:")) return (this.m.inputs || []).find(i => i.key === L.source)?.image;
    if (L.source.startsWith("file:")) { const n = L.source.slice(5), i = n.lastIndexOf("/"); return { filename: n.slice(i + 1), subfolder: i >= 0 ? n.slice(0, i) : "", type: "input" }; }
    return null;
  }
  async cutout(L, quiet) {
    const ref = this.imageRef(L); if (!ref || !L.img) return;
    const tok = L._cutTok = {};                       // a newer toggle / undo makes this answer stale
    const stale = () => L._cutTok !== tok || !this.layers?.includes(L) || this.closed;
    if (!quiet) this.busy(true, "removing background");
    try {
      const r = await api.fetchApi("/kubakub/director/remove_bg", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image: ref }) });
      const j = await r.json(); if (!r.ok || j.error) throw new Error(j.error || r.status);
      const m = await loadImage(viewURL(j.mask)), src = L.imgOrig || L.img;
      if (stale()) { if (!quiet) this.busy(false); return; }
      const c = mkCanvas(iw(src), ih(src)), g = c.getContext("2d");
      const mc = mkCanvas(iw(src), ih(src)), mg = mc.getContext("2d", { willReadFrequently: true });
      mg.drawImage(m, 0, 0, mc.width, mc.height);                    // grey mask -> alpha
      const d = mg.getImageData(0, 0, mc.width, mc.height); for (let p = 0; p < d.data.length; p += 4) { d.data[p + 3] = d.data[p]; }
      mg.putImageData(d, 0, 0);
      g.drawImage(src, 0, 0); g.globalCompositeOperation = "destination-in"; g.drawImage(mc, 0, 0);
      L.imgOrig = src; L.img = c; L.remove_bg = true;
    } catch (e) { console.error("[kubakub director]", e); if (!stale()) { note("background removal failed: " + e.message); L.remove_bg = false; } }
    if (!quiet) { this.busy(false); this.refresh(); } else if (this.layers) { this.renderLayers(); this.draw(); }
  }
  toggleSnap() { this.snapOn = !this.snapOn; this.$("snap").setAttribute("aria-pressed", String(this.snapOn)); }

  // ---- drafts (autosave) and saved compositions: ComfyUI user data (user/default/kubakub_director/)
  draftFile() {
    const p = this.node.properties = this.node.properties || {};
    // properties travel with copy / paste and clones: a draft id that belongs to another node starts fresh
    if (!p.kkd_draft_id || (p.kkd_draft_node != null && p.kkd_draft_node !== this.node.id)) {
      p.kkd_draft_id = (crypto.randomUUID?.() || String(Date.now()) + Math.random().toString(16).slice(2)).slice(0, 18);
      p.kkd_draft = null;
    }
    p.kkd_draft_node = this.node.id;
    return `kubakub_director/drafts/${p.kkd_draft_id}.json`;
  }
  scheduleDraft() {
    if (!this.layers || this.closed) return;
    clearTimeout(this.draftTimer); this.draftPending = true;
    this.draftTimer = setTimeout(() => { this.draftPending = false; this.saveDraft().catch(e => console.warn("[kubakub director] draft", e)); }, 2500);
  }
  async uploadPaint() {                              // paint layers get their content-named file before any save
    for (const L of this.layers) {
      if (L.kind !== "paint" || (!L.dirty && L.source)) continue;
      const ver = L.ver || 0, blob = await new Promise(r => L.canvas.toBlob(r, "image/png"));
      L.source = "file:" + await upload(blob, await contentName(blob, "paint"), true); if ((L.ver || 0) === ver) L.dirty = false;
    }
  }
  async saveDraft() {
    await this.uploadPaint();
    const doc = this.serialize(), payload = { doc, time: Date.now(), applied: this.widget()?.value || "" };
    this.node.properties.kkd_draft = JSON.stringify(payload);          // also travels with the workflow
    await api.storeUserData(this.draftFile(), payload, { overwrite: true, stringify: true, throwOnError: false });
    this.$("stamp").textContent = "draft saved " + new Date(payload.time).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }
  async readDraft() {
    let best = null;
    try { const r = await api.getUserData(this.draftFile()); if (r.ok) best = await r.json(); } catch { /* none */ }
    try { const p = JSON.parse(this.node.properties?.kkd_draft || "null"); if (p && (!best || p.time > best.time)) best = p; } catch { /* none */ }
    return best;
  }
  async dropDraft() {
    if (this.node.properties) this.node.properties.kkd_draft = null;
    try { await api.deleteUserData(this.draftFile()); } catch { /* none */ }
  }
  async pickStart() {                                // null = the applied document from the node
    const d = await this.readDraft();
    const applied = this.widget()?.value || "";
    if (!d || !d.doc || JSON.stringify(d.doc) === applied) return null;
    const when = new Date(d.time).toLocaleString([], { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
    const n = (d.doc.layers || []).length;
    const choice = await this.ask("continue where you left off?",
      `There is a draft from ${when} with ${n} layers that was not applied yet.`,
      [["applied", "use the applied composition"], ["draft", "continue the draft", "accent"]]);
    if (choice === "draft") return d.doc;
    return null;
  }
  ask(title, text, buttons, withInput) {
    const hasInput = typeof withInput === "string";
    return new Promise(resolve => {
      const m = document.createElement("div"); m.className = "kkd-modal";
      m.innerHTML = `<div><h3>${esc(title)}</h3><p>${esc(text)}</p>${hasInput ? `<input type="text" value="${esc(withInput)}">` : ""}
        <div class="row">${buttons.map(([v, t, cls]) => `<button class="kkd-pill ${cls || ""}" data-v="${esc(v)}">${esc(t)}</button>`).join("")}</div></div>`;
      document.body.appendChild(m);
      const inp = m.querySelector("input"); m.tabIndex = -1;
      if (inp) { inp.focus(); inp.select(); } else (m.querySelector(".kkd-pill.accent") || m).focus();   // keys go to the dialog
      const done = v => { m.remove(); this.root?.focus(); resolve(hasInput ? (v ? inp.value.trim() : null) : v); };
      m.addEventListener("click", e => { const b = e.target.closest("[data-v]"); if (b) done(b.dataset.v === "cancel" ? null : b.dataset.v); else if (e.target === m) done(null); });
      m.addEventListener("keydown", e => { e.stopPropagation(); if (e.key === "Enter") done(buttons[buttons.length - 1][0]); if (e.key === "Escape") done(null); });
    });
  }
  openText() {                                       // every document still open in this browser: what the clean up must not touch
    const parts = [this.serialize(), ...[...this.undo, ...this.redo].map(s => s.layers.map(l => l.source)), this.widget()?.value, app.graph?.serialize?.()];
    for (const w of app.extensionManager?.workflow?.openWorkflows || []) parts.push(w.activeState, w.changeTracker?.activeState, w.content);
    return parts.map(p => { try { return typeof p === "string" ? p : JSON.stringify(p) || ""; } catch { throw new Error("an open workflow could not be read"); } }).join("\n");
  }
  async cleanUp() {
    const post = async body => { const r = await api.fetchApi("/kubakub/director/unused", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const j = await r.json().catch(() => ({})); if (!r.ok || j.error) throw new Error(j.error || r.status); return j; };
    try {
      const { files } = await post({ open: this.openText() });
      if (!files.length) { note("nothing to clean up: every saved paint layer and crop is used, or newer than a day"); return; }
      const mb = files.reduce((s, f) => s + f[1], 0) / 2 ** 20, paint = files.filter(f => f[0].startsWith("paint_")).length;
      const list = files.slice(0, 12).map(f => f[0]).join(", ") + (files.length > 12 ? ` and ${files.length - 12} more` : "");
      const go = await this.ask("clean up", `${files.length} files in input/kuba_director (${mb.toFixed(mb < 10 ? 1 : 0)} MB) are not used by any workflow, draft or composition saved in ComfyUI: ${paint} paint layers, ${files.length - paint} crops for diffuse. A workflow you only kept somewhere else (another folder, inside a rendered picture) may still need its paint layers. ${list}`,
        [["delete", "delete them"], ["keep", "keep them", "accent"]]);
      if (go !== "delete") return;
      const { deleted } = await post({ open: this.openText(), delete: files.map(f => f[0]) });
      note(`${deleted} files deleted`);
    } catch (e) { note("clean up failed, nothing more was deleted: " + e.message); }
  }
  async saveAs() {
    const name = await this.ask("save composition", "A name for this composition (saved in ComfyUI's user folder):",
      [["cancel", "cancel"], ["save", "save", "accent"]], this.savedName || this.node.title || "composition");
    if (!name) return;
    this.busy(true, "saving");
    try {
      await this.uploadPaint();
      const file = `kubakub_director/compositions/${slug(name)}.json`;
      await api.storeUserData(file, { name, time: Date.now(), canvas: [this.W, this.H], doc: this.serialize() }, { overwrite: true, stringify: true });
      this.savedName = name; note(`saved as ${name}`);
    } catch (e) { note("saving failed: " + e.message); }
    this.busy(false);
  }
  async openSaved() {
    let files = [];
    try { files = (await api.listUserDataFullInfo("kubakub_director/compositions")) || []; } catch { files = []; }
    files = files.filter(f => String(f.path || f).endsWith(".json")).sort((a, b) => (b.modified || 0) - (a.modified || 0));
    if (!files.length) { note("no saved compositions yet (file → save as…)"); return; }
    const m = document.createElement("div"); m.className = "kkd-modal";
    m.innerHTML = `<div><h3>open composition</h3><ul>${files.map((f, i) => `<li data-i="${i}"><span>${esc(String(f.path || f).replace(/\.json$/, ""))}</span>
      <small>${f.modified ? new Date(f.modified * (f.modified < 1e12 ? 1000 : 1)).toLocaleString([], { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" }) : ""}</small></li>`).join("")}</ul>
      <div class="row"><button class="kkd-pill" data-v="cancel">cancel</button></div></div>`;
    document.body.appendChild(m); m.tabIndex = -1; m.focus();
    m.addEventListener("keydown", e => { e.stopPropagation(); if (e.key === "Escape") { m.remove(); this.root.focus(); } });
    m.addEventListener("click", async e => {
      if (e.target === m || e.target.closest("[data-v=cancel]")) { m.remove(); return; }
      const li = e.target.closest("li"); if (!li) return;
      m.remove();
      const f = files[+li.dataset.i];
      try {
        const r = await api.getUserData(`kubakub_director/compositions/${String(f.path || f)}`);
        const d = await r.json(); await this.useDocument(d.doc); this.savedName = d.name; note(`opened ${d.name}`);
      } catch (err) { note("could not open it: " + err.message); }
    });
  }
  exportFile() {
    const blob = new Blob([JSON.stringify({ name: this.savedName || "composition", time: Date.now(), canvas: [this.W, this.H], doc: this.serialize() }, null, 1)], { type: "application/json" });
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: `${slug(this.savedName || "composition")}.kubakub.json` });
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  async useDocument(doc) {
    if (!doc || !Array.isArray(doc.layers)) throw new Error("no layers in it");
    doc = { ...doc, layers: doc.layers.filter(l => l && typeof l === "object" && !Array.isArray(l)) };
    this.snap(); this.busy(true, "loading");
    try { await this.loadDocument(doc); }
    catch (e) { const st = this.undo.pop(); if (st) this.restore(st); throw e; }
    finally { this.busy(false); }
    this.refresh(); this.fillTl(); this.loadAudio();
  }

  // ---- apply / close
  async apply() {
    if (this.applying) return;
    this.applying = true; this.$("apply").disabled = true;
    this.busy(true, "saving");
    try {
      await this.saveToNode();
      // a second Ctrl Enter right after would reach ComfyUI's own shortcut once the window is gone: swallow it briefly
      const swallow = e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.stopPropagation(); e.preventDefault(); } };
      window.addEventListener("keydown", swallow, true); setTimeout(() => window.removeEventListener("keydown", swallow, true), 800);
      this.close();
      app.queuePrompt(0, 1);
    } catch (e) { console.error("[kubakub director]", e); note("saving failed: " + e.message); this.busy(false); this.applying = false; this.$("apply").disabled = false; }
  }
  async saveToNode() {                               // paint layers uploaded, the composition into the node's document widget
    for (const L of this.layers) {
      if (L.kind !== "paint" || (!L.dirty && L.source)) continue;
      const ver = L.ver || 0, blob = await new Promise(r => L.canvas.toBlob(r, "image/png"));
      const name = await upload(blob, await contentName(blob, "paint"), true);
      L.source = "file:" + name; if ((L.ver || 0) === ver) L.dirty = false;
    }
    const w = this.widget();
    if (w) { w.value = JSON.stringify(this.serialize()); w.callback?.(w.value); }
    clearTimeout(this.draftTimer); this.draftPending = false; await this.dropDraft();
    this.node.setDirtyCanvas?.(true, true);
  }
  renderExportPop() {
    const wv = n => this.node.widgets?.find(w => w.name === n)?.value;
    const x = this.exportSet ||= { format: wv("export") && wv("export") !== "none" ? wv("export") : "prores422hq",
      scale: +wv("export_scale") || 1, alpha: !!wv("export_alpha"), name: wv("export_name") || "director" };
    const withAlpha = ["png8", "png16", "prores4444"].includes(x.format);
    const W = Math.round(this.W * x.scale / 2) * 2, H = Math.round(this.H * x.scale / 2) * 2;
    const dur = this.tl?.duration || 0, fps = this.tl?.fps || 25;
    this.exportpop.innerHTML = `<h3>export</h3>
      <div class="kkd-field"><span>format</span><select data-ex="format">${EXPORT_FORMATS.map(([k, l]) => `<option value="${k}" ${k === x.format ? "selected" : ""}>${l}</option>`).join("")}</select><span></span></div>
      <div class="kkd-field"><span>size</span><select data-ex="scale">${[1, 0.75, 0.5, 0.25].map(v => `<option value="${v}" ${v === x.scale ? "selected" : ""}>${v === 1 ? "delivery (matrix)" : Math.round(v * 100) + " %"}</option>`).join("")}</select><span style="color:var(--muted);font-size:12px">${x.format === "preview" ? "half of it" : W + " × " + H}</span></div>
      <div class="kkd-field"><span>alpha</span><label style="font-size:13px"><input type="checkbox" data-ex="alpha" ${x.alpha ? "checked" : ""} ${withAlpha ? "" : "disabled"}> layers only, transparent outside ${withAlpha ? "" : "(png / prores 4444)"}</label><span></span></div>
      <div class="kkd-field"><span>name</span><input type="text" data-ex="name" value="${esc(x.name)}"><span></span></div>
      <div class="kkd-lstatus">${dur.toFixed(2)} s at ${esc(fps)} fps = ${Math.max(1, Math.round(dur * fps))} frames, Rec.709, with the timeline sound. Only this node runs (not the H3 / LTX nodes after it); the composition is saved into the node first. Into output/kubakub_director/&lt;name&gt;_&lt;time&gt;/.</div>
      <div style="display:flex;gap:8px;align-items:center;margin-top:10px"><button class="kkd-pill accent" data-ex-go ${this.exportJob ? "disabled" : ""}>render and export</button>
      <span data-id="ex-status" class="kkd-lstatus" style="margin:0">${esc(this.exportMsg || "")}</span></div>`;
  }
  exportStatus(msg, err) {
    this.exportMsg = msg; note(msg);
    const el = this.exportpop?.querySelector("[data-id=ex-status]"); if (el) { el.textContent = msg; el.style.color = err ? "#c0392b" : ""; }
    const go = this.exportpop?.querySelector("[data-ex-go]"); if (go) go.disabled = !!this.exportJob;
  }
  async exportNow() {
    if (this.exportJob) return;
    const x = this.exportSet, id = String(this.node.id);
    try {
      this.exportStatus("saving and queueing…", false);
      await this.saveToNode();
      const p = await app.graphToPrompt();
      const n = p.output?.[id];
      if (!n) throw new Error("the director node is bypassed or muted");
      Object.assign(n.inputs, { export: x.format, export_scale: x.scale, export_alpha: x.alpha && ["png8", "png16", "prores4444"].includes(x.format), export_name: x.name || "director" });
      const r = await api.fetchApi("/prompt", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: p.output, client_id: api.clientId ?? api.initialClientId ?? undefined,
          extra_data: { extra_pnginfo: { workflow: p.workflow } }, partial_execution_targets: [id] }) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || !j.prompt_id) throw new Error(j.error?.message || j.node_errors && Object.values(j.node_errors)[0]?.errors?.[0]?.details || "queue refused (" + r.status + ")");
      this.exportJob = j.prompt_id;
      this.exportStatus("exporting… (the window can stay open)", false);
    } catch (e) { console.error("[kubakub director] export", e); this.exportJob = null; this.exportStatus("export failed: " + e.message, true); }
  }
  close() {
    clearTimeout(this.draftTimer);                   // save a pending draft now: a reopened window reads it at once
    if (this.draftPending) { this.draftPending = false; this.saveDraft().catch(e => console.warn("[kubakub director] draft", e)); }
    this.closed = true;                              // async work finishing later must not snapshot, save or insert
    if (this._playRaf) { cancelAnimationFrame(this._playRaf); this._playRaf = 0; }
    window.removeEventListener("blur", this.onBlur);
    for (const t of this.lightTimers.values()) clearTimeout(t);
    if (this._raf) { cancelAnimationFrame(this._raf); this._raf = 0; }
    this.ro?.disconnect();
    window.removeEventListener("keydown", this.onKey, true); window.removeEventListener("keyup", this.onKeyUp, true);
    for (const t of ["dragenter", "dragleave", "dragover", "drop", "paste"]) document.removeEventListener(t, this[`on_${t}`], true);
    document.removeEventListener("pointerover", this.onTip, true);
    for (const el of [this.root, this.menu, this.filemenu, this.docfile, this.keypop, this.outpop, this.diffpop, this.exportpop, this.regpick, this.tipEl, this.dropzone, this.file, this.pmFile, this.fxSvg]) el?.remove();
    for (const [t, f] of this.apiEvents || []) api.removeEventListener(t, f);
    this.playing = false; this.stopAudio(); this.actx?.close?.().catch(() => {}); this.afile?.remove();
    for (const v of this.videos || []) { v.pause(); v.removeAttribute("src"); v.load(); }     // incl. deleted / undone layers
    this.videos?.clear(); this.undo = []; this.redo = [];
    if ([...this.jobs.values()].length) note("diffusion still running: the result lands in input/kuba_director; reopen and import it");
    document.querySelectorAll(".kkd-modal").forEach(m => m.remove());
    Director.current = null;
  }

  // ---- events
  bind() {
    const $ = id => this.$(id);
    const popAt = (pop, btn) => { const r = btn.getBoundingClientRect(); pop.hidden = !pop.hidden; pop.style.top = (r.bottom + 6) + "px";
      pop.style.left = Math.max(16, Math.min(r.right - pop.offsetWidth, innerWidth - pop.offsetWidth - 16)) + "px"; this.fillRanges(); };
    this.root.addEventListener("click", e => {
      const v = e.target.closest("[data-view]"); if (v) return this.setView(v.dataset.view);
      if (e.target.closest("[data-id=snap]")) return this.toggleSnap();
      if (e.target.closest("[data-id=t-compare]")) return this.toggleCompare();
      const cb = e.target.closest("[data-crop-r],[data-crop-swap],[data-crop-reset],[data-crop-done]");
      if (cb) { if (cb.dataset.cropR) this.cropReshape(cb.dataset.cropR); else if ("cropSwap" in cb.dataset) this.cropSwap();
        else if ("cropReset" in cb.dataset) this.cropReset(); else this.setTool("move"); return; }
      const qb = e.target.closest("[data-cmp-b],[data-cmp-m],[data-cmp-off]");
      if (qb) { if (qb.dataset.cmpB) this.cmp.b = qb.dataset.cmpB; else if (qb.dataset.cmpM) this.cmp.mode = qb.dataset.cmpM; else this.cmp.on = false;
        this.renderCmpBar(); this.draw(); return; }
      const t = e.target.closest(".kkd-tool"); if (t && !t.disabled) return this.setTool(t.dataset.id.slice(2));
    });
    $("undo").onclick = () => this.doUndo(); $("redo").onclick = () => this.doRedo();
    const LAY = "kubakub-director-layout";
    let lay = {}; try { lay = JSON.parse(localStorage.getItem(LAY) || "{}") || {}; } catch (e) {}
    const applyLay = () => { for (const k of ["sw", "lh", "th"]) { if (lay[k]) this.root.style.setProperty("--kkd-" + k, lay[k] + "px"); else this.root.style.removeProperty("--kkd-" + k); } };
    this.saveLayout = patch => { Object.assign(lay, patch || {}); try { localStorage.setItem(LAY, JSON.stringify(lay)); } catch (e) {} };
    this.pmOpen = !!lay.pm; applyLay();
    const SPLIT = {
      sw: { start: () => this.root.querySelector(".kkd-side").getBoundingClientRect().width, at: (a, dx) => Math.max(260, Math.min(Math.min(720, innerWidth * 0.45), a - dx)) },
      lh: { start: () => $("layers").getBoundingClientRect().height, at: (a, dx, dy) => Math.max(48, Math.min(innerHeight * 0.7, a + dy)) },
      th: { start: () => parseFloat(getComputedStyle(this.root.querySelector(".kkd-tlwrap")).maxHeight) || 140, at: (a, dx, dy) => Math.max(40, Math.min(innerHeight * 0.6, a - dy)) } };
    for (const el of this.root.querySelectorAll("[data-split]")) {
      const S = SPLIT[el.dataset.split], k = el.dataset.split;
      el.addEventListener("pointerdown", e => { if (e.button) return; e.preventDefault(); e.stopPropagation(); el.setPointerCapture(e.pointerId); el.classList.add("drag");
        const x0 = e.clientX, y0 = e.clientY, a = S.start();
        const mv = ev => { lay[k] = Math.round(S.at(a, ev.clientX - x0, ev.clientY - y0)); applyLay(); if (k === "th") this.drawTimeline(); };
        const up = () => { el.removeEventListener("pointermove", mv); el.removeEventListener("pointerup", up); el.removeEventListener("pointercancel", up); el.classList.remove("drag"); this.saveLayout(); };
        el.addEventListener("pointermove", mv); el.addEventListener("pointerup", up); el.addEventListener("pointercancel", up); });
      el.addEventListener("dblclick", () => { delete lay[k]; applyLay(); this.saveLayout(); if (k === "th") this.drawTimeline(); });
    }
    this.root.addEventListener("input", e => { if (e.target.type === "range") this.fillRanges(); }, true);
    $("apply").onclick = () => this.apply(); $("close").onclick = () => this.close();
    const flowW = () => this.node.widgets?.find(w => w.name === "flow");
    const showFlow = () => { const auto = flowW()?.value === "always", b = $("flow"); b.textContent = auto ? "auto" : "hold";
      b.setAttribute("aria-pressed", String(auto)); b.hidden = !flowW(); };
    $("flow").onclick = () => { const w = flowW(); if (!w) return; w.value = w.value === "always" ? "hold until apply" : "always";
      w.callback?.(w.value); this.node.setDirtyCanvas?.(true, true); showFlow(); };
    showFlow();
    $("add").onclick = e => { e.stopPropagation(); popAt(this.menu, $("add")); };
    $("outputs").onclick = e => { e.stopPropagation(); this.keypop.hidden = true; popAt(this.outpop, $("outputs")); };
    $("keysbtn").onclick = e => { e.stopPropagation(); this.outpop.hidden = true; popAt(this.keypop, $("keysbtn")); };
    this.menu.onclick = e => { const b = e.target.closest("button"); if (!b) return; this.menu.hidden = true;
      const k = b.dataset.new;
      if (k === "solid" || k === "rect" || k === "ellipse") { this.addShape(k); return; }
      if (k === "poly") { this.polyDraft = []; this.setTool("poly"); note("click the corners · Enter or double click to finish · Esc to cancel"); return; }
      k === "dup" ? this.duplicate() : k === "import" ? this.file.click() : k === "linkvideo" ? this.linkVideo() : k === "inputs" ? this.restoreInputs() : this.addLayer(k); };
    this.file.onchange = e => { [...e.target.files].forEach(f => this.importFile(f)); e.target.value = ""; };
    $("file").onclick = e => { e.stopPropagation(); popAt(this.filemenu, $("file")); };
    this.filemenu.onclick = e => { const b = e.target.closest("button"); if (!b) return; this.filemenu.hidden = true;
      ({ save: () => this.saveAs(), open: () => this.openSaved(), export: () => this.exportFile(), import: () => this.docfile.click(), clean: () => this.cleanUp() })[b.dataset.f](); };
    this.docfile.onchange = async e => { const f = e.target.files[0]; e.target.value = ""; if (!f) return;
      try { const d = JSON.parse(await f.text()); await this.useDocument(d.doc || d); note("composition imported"); } catch (err) { note("not a composition file: " + err.message); } };
    this.root.addEventListener("pointerdown", e => { for (const p of [this.menu, this.filemenu, this.keypop, this.outpop, this.diffpop, this.exportpop, this.clipPop].filter(Boolean)) if (!p.hidden && !p.contains(e.target) && !e.target.closest("[data-id=add],[data-id=outputs],[data-id=keysbtn],[data-id=file],[data-id=diffbtn],[data-id=exportbtn],[data-id=tl-h3],[data-id=tlc]")) p.hidden = true; });
    // delivery export: only this node runs, with the export settings in the queued prompt (the node's widgets stay as they are)
    $("exportbtn").onclick = e => { e.stopPropagation(); this.keypop.hidden = this.outpop.hidden = this.diffpop.hidden = true; this.renderExportPop(); popAt(this.exportpop, $("exportbtn")); };
    this.exportpop.addEventListener("change", e => { const t = e.target, x = this.exportSet;
      if (t.dataset.ex === "alpha") x.alpha = t.checked; else if (t.dataset.ex === "scale") x.scale = +t.value; else if (t.dataset.ex) x[t.dataset.ex] = t.value;
      if (t.dataset.ex === "format" || t.dataset.ex === "scale") this.renderExportPop(); });
    this.exportpop.addEventListener("click", e => { if (e.target.closest("[data-ex-go]")) this.exportNow(); });
    // diffusion settings and runs
    $("diffbtn").onclick = e => { e.stopPropagation(); this.keypop.hidden = this.outpop.hidden = true; this.renderDiffPop(); popAt(this.diffpop, $("diffbtn")); };
    this.diffpop.addEventListener("input", e => {
      const t = e.target; if (t.type !== "range") return; this.once(); const D = this.diff;
      if (t.dataset.df) { D[t.dataset.df] = +t.value; t.nextElementSibling.textContent = t.dataset.df === "megapixels" ? (+t.value).toFixed(2) + " MP" : t.dataset.df === "context" ? Math.round(t.value * 100) + "%" : t.dataset.df === "band" ? t.value + " px" : t.value; }
      if (t.dataset.dls !== undefined) { D.loras[+t.dataset.dls].strength = +t.value; this.diffpop.querySelector(`[data-dlv="${t.dataset.dls}"]`).textContent = (+t.value).toFixed(2); }
      this.scheduleDraft();
    });
    this.diffpop.addEventListener("change", e => {
      const t = e.target, D = this.diff;
      if (t.type === "range") return;
      this.snap();
      if (t.dataset.df === "preset") { D.preset = t.value; D.steps = (this.m.diffusion?.presets || []).find(p => p.name === t.value)?.steps || D.steps; this.renderDiffPop(); }
      else if (t.dataset.df === "seed") { const v = parseInt(t.value, 10); D.seed = Number.isFinite(v) ? Math.max(-1, v) : -1; t.value = D.seed; }
      else if (t.dataset.dl !== undefined) D.loras[+t.dataset.dl].name = t.value;
      this.scheduleDraft();
    });
    this.diffpop.addEventListener("click", e => { if (e.target.closest("[data-dref]")) { this.snap(); this.diff.reference = !this.diff.reference; this.renderDiffPop(); this.scheduleDraft(); } });
    $("d-go").onclick = () => this.diffuse();
    const V = () => { const q = L(); q.video = q.video || { on: false, prompt: "", t_start: 0, t_end: -1, motion: 1 }; return q.video; };
    $("v-on").onclick = () => { this.snap(); V().on = !V().on; this.renderInspector(); this.renderLayers(); this.drawTimeline(); };
    $("v-prompt").oninput = e => { this.once(); V().prompt = e.target.value; };
    $("v-start").onchange = e => { const v = parseFloat(e.target.value); this.snap(); V().t_start = Number.isFinite(v) ? Math.max(0, v) : 0; this.renderInspector(); this.drawTimeline(); };
    $("v-end").onchange = e => { const v = parseFloat(e.target.value); this.snap(); V().t_end = Number.isFinite(v) && v >= 0 ? v : -1; this.renderInspector(); this.drawTimeline(); };
    $("v-start-here").onclick = () => { this.snap(); V().t_start = this.tl.time; this.renderInspector(); this.drawTimeline(); };
    $("v-end-here").onclick = () => { this.snap(); V().t_end = this.tl.time; this.renderInspector(); this.drawTimeline(); };
    $("v-motion").oninput = e => { this.once(); V().motion = +e.target.value; $("v-motion-v").textContent = (+e.target.value).toFixed(2); };
    const job = e => this.jobs.get(e.detail?.prompt_id);
    this.apiEvents = [
      ["executing", e => { const j = job(e), q = j && this.jobLayer(j); if (q && q.dstatus === "queued") { q.dstatus = "loading the model…"; this.updateDiffStatus(q); } }],
      ["progress", e => { const j = job(e), q = j && this.jobLayer(j); if (q) { q.dstatus = `diffusing ${e.detail.value} / ${e.detail.max}`; this.updateDiffStatus(q); } }],
      ["executed", e => { const j = job(e), out = e.detail?.output?.kuba_diffuse?.[0];
        if (j && out && out.request === j.request) { this.jobs.delete(e.detail.prompt_id); this.diffuseDone(j, out); } }],
      ["execution_error", e => { const j = job(e); if (j) { this.jobs.delete(e.detail.prompt_id); const q = this.jobLayer(j);
        if (q) { q.diffusing = false; q.derr = true; q.dstatus = "diffuse failed: " + (e.detail.exception_message || "error"); this.updateDiffStatus(q); } } }],
      ["execution_interrupted", e => { const j = job(e); if (j) { this.jobs.delete(e.detail.prompt_id); const q = this.jobLayer(j);
        if (q) { q.diffusing = false; q.dstatus = "interrupted"; this.updateDiffStatus(q); } } }],
    ];
    const exp = e => this.exportJob && e.detail?.prompt_id === this.exportJob;
    this.apiEvents.push(
      ["execution_success", e => { if (exp(e)) { this.exportJob = null; this.exportStatus("written: output/kubakub_director/" + this.exportSet.name + "_…", false); } }],
      ["execution_error", e => { if (exp(e)) { this.exportJob = null; this.exportStatus("export failed: " + (e.detail.exception_message || "error"), true); } }],
      ["execution_interrupted", e => { if (exp(e)) { this.exportJob = null; this.exportStatus("export interrupted", true); } }]);
    for (const [t, f] of this.apiEvents) api.addEventListener(t, f);
    // inspector
    const L = () => this.cur();
    $("i-name").oninput = e => { this.once(); L().name = e.target.value; this.renderLayers(); $("insp-title").textContent = L().name; };
    $("i-blend").onchange = e => { this.snap(); L().blend = e.target.value; this.refresh(); };
    $("i-op").oninput = e => { this.once(); L().opacity = +e.target.value; $("i-op-v").textContent = Math.round(L().opacity * 100) + "%"; this.draw(); };
    $("i-clipf").oninput = e => { this.once(); const v = +e.target.value; if (v > 0) L().clip_feather = v; else delete L().clip_feather;
      $("i-clipf-v").textContent = v + " px"; this.fillRanges(); this.draw(); this.scheduleDraft(); };
    const setReg = (input, v) => { v = v.trim(); input.value = v; const key = input.dataset.id === "i-holes" ? "holes" : "clip";
      const q = this.regLayer && this.layers.includes(this.regLayer) ? this.regLayer : L();
      if ((q[key] || "") !== v) { this.snap(); q[key] = v; this.refresh(); } };
    this.commitReg = () => {                         // the selection changes while typing: commit to the old layer, leave the field
      const el = document.activeElement; if (el !== $("i-clip") && el !== $("i-holes")) return;
      setReg(el, el.value); this.regLayer = null; this.regpick.hidden = true; el.blur();
    };
    for (const input of [$("i-holes"), $("i-clip")]) {
      input.onfocus = () => { this.regLayer = L(); input.select(); this.openRegPick(input, ""); };
      input.onclick = () => { if (this.regpick.hidden) this.openRegPick(input, ""); };
      input.oninput = () => this.openRegPick(input, input.value.trim());
      input.onchange = () => setReg(input, input.value);
      input.onblur = () => setTimeout(() => { if (document.activeElement !== input) { this.regpick.hidden = true; this.regLayer = null; } }, 150);
    }
    this.regKey = (input, e) => {                     // called from the captured key handler (fields never see keydown)
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault(); if (this.regpick.hidden) this.openRegPick(input, "");
        const bs = [...this.regpick.querySelectorAll("button[data-v]")];
        this.regHi = Math.max(0, Math.min(bs.length - 1, (this.regHi ?? -1) + (e.key === "ArrowDown" ? 1 : -1)));
        bs.forEach((b, i) => b.classList.toggle("hi", i === this.regHi)); bs[this.regHi]?.scrollIntoView({ block: "nearest" });
        return true;
      }
      if (e.key === "Enter") {
        e.preventDefault(); const b = this.regpick.hidden ? null : this.regpick.querySelectorAll("button[data-v]")[this.regHi];
        setReg(input, b ? b.dataset.v : input.value); this.regpick.hidden = true; return true;
      }
      if (e.key === "Escape" && !this.regpick.hidden) {
        e.preventDefault(); this.regpick.hidden = true; input.value = L()[input.dataset.id === "i-holes" ? "holes" : "clip"] || ""; return true;
      }
      return false;
    };
    this.regpick.addEventListener("pointerdown", e => e.preventDefault());   // keep focus in the field
    this.regpick.onclick = e => { const b = e.target.closest("button[data-v]"); if (!b) return;
      const input = $(this.regpick.dataset.for); setReg(input, b.dataset.v); this.regpick.hidden = true; input.blur(); };
    $("i-mask").onchange = e => { this.snap(); L().mask.by = e.target.value; this.refresh(); };
    $("i-mmode").onclick = e => { const b = e.target.closest("button"); if (!b) return; this.snap();
      if (b.dataset.id === "i-minv") L().mask.invert = !L().mask.invert; else L().mask.mode = b.dataset.m; this.refresh(); };
    $("i-action").onclick = e => { const b = e.target.closest("button"); if (!b) return; this.snap(); L().action = b.dataset.a; this.refresh(); };
    $("i-bg").onclick = async () => { const q = L(); if (q.kind !== "image") return; this.snap();
      if (q.remove_bg) { q.remove_bg = false; q._cutTok = null; if (q.imgOrig) q.img = q.imgOrig; this.refresh(); } else await this.cutout(q, false); };
    $("i-prompt").oninput = e => { this.once(); L().prompt = e.target.value; };
    $("i-den").oninput = e => { this.once(); L().denoise = +e.target.value; $("i-den-v").textContent = L().denoise.toFixed(2); };
    $("i-col").oninput = e => { L().color = e.target.value; };
    $("g-height").addEventListener("change", e => { const id = e.target.dataset.id; if (id !== "hg-mode" && id !== "hg-look") return; this.snap(); const q = L();
      if (id === "hg-look") q.height = { ...HEIGHT_DEF, ...q.height, look: e.target.value };
      else if (e.target.value === "off") delete q.height; else q.height = { ...HEIGHT_DEF, ...q.height, mode: e.target.value };
      this.renderInspector(); this.renderLayers(); this.draw(); });
    $("g-height").addEventListener("input", e => { const k = e.target.dataset.hg; if (!k) return; this.once(); const q = L();
      q.height = { ...HEIGHT_DEF, ...q.height, [k]: +e.target.value };
      const v = $("g-height").querySelector(`[data-hgv="${k}"]`); if (v) v.textContent = +(+e.target.value).toFixed(2) + (k === "angle" ? "°" : ""); this.draw(); });
    $("g-react").addEventListener("change", e => { if (e.target.dataset.id !== "r-by") return; this.snap(); const q = L();
      if (e.target.value === "off") delete q.light_react; else q.light_react = { by: e.target.value, amount: +(q.light_react?.amount ?? 1) };
      this.renderInspector(); this.renderLayers(); this.draw(); });
    $("g-react").addEventListener("input", e => { if (e.target.dataset.id !== "r-amt") return; this.once(); L().light_react.amount = +e.target.value;
      $("r-amt-v").textContent = Math.round(e.target.value * 100) + "%"; this.draw(); });
    $("g-fx").addEventListener("input", e => { const k = e.target.dataset.fx; if (!k) return; this.once(); const q = L();
      q.fx = { ...fxOf(q), [k]: +e.target.value }; const u = FX_UI.find(x => x[0] === k)?.[5] || "";
      const v = $("g-fx").querySelector(`[data-fxv="${k}"]`); if (v) v.textContent = +(+e.target.value).toFixed(2) + u; this.draw(); });
    const MV = e => { const i = e.target.dataset.mi; return i === undefined ? null : L().motion?.[+i]; };
    const motionChanged = () => { this.applyTime(this.tl.time); this.draw(); this.drawTimeline(); this.scheduleDraft(); };
    $("g-motion").addEventListener("input", e => { const b = MV(e), k = e.target.dataset.mk; if (!b || !e.target.hasAttribute("data-num")) return;
      this.once(); const v = parseFloat(String(e.target.value).replace(",", "."));
      if (k === "t_end" && !Number.isFinite(v)) b.t_end = -1; else if (Number.isFinite(v)) b[k] = k === "seed" ? Math.round(v) : v;
      if (b.type === "swap" && k === "fade") {       // the fade style shows with a fade (after the edit, the field keeps its focus)
        clearTimeout(this._swapFadeT); this._swapFadeT = setTimeout(() => { if (!this.closed && document.activeElement?.dataset?.mk !== "fade") this.renderInspector(); }, 600); }
      motionChanged(); });
    $("g-motion").addEventListener("change", e => { const q = L();
      if (e.target.dataset.id === "m-add") { const pr = M_PRESETS[+e.target.value]; if (!pr) return; this.snap();
        const b = { id: this.newId("m", q.motion || []), on: true, t_start: 0, t_end: -1, fade: 0, ...JSON.parse(JSON.stringify(pr[2])) };
        if (b.path && b.type !== "loop" && b.type !== "stagger" && b.type !== "field" && b.type !== "swap" && b.type !== "repeat" && !this.motionPaths(q).includes(b.path)) b.path = "";
        if (!b.path) b.path = b.type === "loop" ? (this.loopPaths(q)[0] || "") : this.motionPaths(q).find(p => p !== "position" && p !== "scale") || this.motionPaths(q)[0];
        if (String(b.path).startsWith("fx.") && !q.fx) q.fx = { ...fxOf(q) };
        (q.motion = q.motion || []).push(b); this.renderInspector(); motionChanged(); return; }
      const b = MV(e), k = e.target.dataset.mk; if (!b || e.target.hasAttribute("data-num")) return; this.snap();
      if (e.target.dataset.mwith !== undefined) {    // swap masks: the layers that take part
        const id = e.target.dataset.mwith, w = (Array.isArray(b.with) ? b.with : []).filter(x => x !== id && this.layers.some(z => z.id === x));
        if (e.target.checked) w.push(id); b.with = w; this.renderInspector(); motionChanged(); return; }
      if (k === "on" || k === "orient" || k === "invert") b[k] = e.target.checked; else b[k] = e.target.value;
      if (k === "type") {                            // a valid path, mode and the type's defaults
        const T = b.type, pr = (M_PRESETS.find(x => x[2].type === T && !x[2].path) || M_PRESETS.find(x => x[2].type === T))[2];
        for (const [dk, dv] of Object.entries(pr)) if (b[dk] === undefined && dk !== "path") b[dk] = dv;
        if (T === "repeat") b.path = "copies";
        else if (T === "field") { b.path = "regions"; delete b.mode; }
        else if (T === "stagger") { b.path = "regions"; if (!["sequence", "chase", "wave", "random"].includes(b.mode)) b.mode = "sequence"; }
        else if (T === "swap") { b.path = "masks"; delete b.mode; if (!SWAP_ORDERS.includes(b.order)) b.order = "loop"; if (!SWAP_TRIGGERS.includes(b.trigger)) b.trigger = "beats"; if (!Array.isArray(b.with)) b.with = []; }
        else if (T === "loop") { b.mode = ["cycle", "pingpong", "continue"].includes(b.mode) ? b.mode : "cycle"; b.path = this.loopPaths(q).includes(b.path) ? b.path : this.loopPaths(q)[0] || ""; }
        else { delete b.mode; if (!this.motionPaths(q).includes(b.path)) b.path = this.motionPaths(q).find(p => p !== "position" && p !== "scale") || this.motionPaths(q)[0]; }
        if (String(b.path).startsWith("fx.") && !q.fx) q.fx = { ...fxOf(q) };
      }
      if (k === "path" && String(b.path).startsWith("fx.") && !q.fx) q.fx = { ...fxOf(q) };
      if (k === "type" || k === "path" || k === "wave" || k === "trigger" || k === "mode" || k === "order" || k === "layout" || k === "band" || k === "field" || k === "per" || k === "effect" || k === "curve") this.renderInspector();
      motionChanged(); });
    $("g-motion").addEventListener("click", e => {                // a field's arrow: draw it on the picture, or remove it
      const dr = e.target.closest("[data-mvec]"), cl = e.target.closest("[data-mvecx]"), q = L();
      if (dr) { const b = q.motion?.[+dr.dataset.mvec]; this.vecDraw = !b || this.armed()?.b === b ? null : { id: q.id, b }; this.setTool("move"); this.renderInspector(); this.draw(); }
      else if (cl && q.motion?.[+cl.dataset.mvecx]) { this.snap(); delete q.motion[+cl.dataset.mvecx].vec; this.vecDraw = null; this.renderInspector(); motionChanged(); } });
    $("g-motion").addEventListener("click", e => { const d = e.target.closest("[data-mdel]"); if (!d) return; this.snap();
      const q = L(); q.motion.splice(+d.dataset.mdel, 1); if (!q.motion.length) delete q.motion; this.renderInspector(); motionChanged(); });
    $("g-fx").addEventListener("click", e => { const q = L(), del = e.target.closest("[data-fxdel]");
      if (del) { const g = FX_GROUPS.find(x => x[0] === del.dataset.fxdel); this.snap();
        const f = fxOf(q); for (const k of g[2]) f[k] = FX_DEF[k]; q.fx = f;
        const a = this._fxAdded?.get(q); if (a) this._fxAdded.set(q, a.filter(n => n !== g[0]));
        if (q.motion) { q.motion = q.motion.filter(b => !g[2].some(k => b.path === "fx." + k)); if (!q.motion.length) delete q.motion; this.applyTime(this.tl.time); this.drawTimeline(); }
        this.renderInspector(); this.draw(); return; }
      if (!e.target.closest("[data-fxreset]")) return; this.snap(); delete q.fx; this._fxAdded?.delete(q); this.renderInspector(); this.draw(); });
    $("g-fx").addEventListener("change", e => { if (e.target.dataset.id !== "fx-add" || !e.target.value) return; const q = L(), name = e.target.value;
      (this._fxAdded ||= new WeakMap()).set(q, [...(this._fxAdded.get(q) || []), name]); this.renderInspector(); });
    $("sh-col").oninput = e => { this.once(); L().color = e.target.value; this.renderLayers(); this.draw(); };
    $("sh-f").oninput = e => { this.once(); const q = L(); q.shape = { ...q.shape, feather: +e.target.value }; $("sh-f-v").textContent = e.target.value + " px"; this.draw(); };
    $("sh-fill").onchange = e => { this.snap(); const q = L(), v = e.target.value, keep = { type: q.shape.type, points: q.shape.points || [], feather: +q.shape.feather || 0 };
      q.shape = !v ? keep : v === "~code" ? { ...keep, shader: "", code: (q.shape.code || "").trim() ? q.shape.code : SHADER_NEW, loops: q.shape.loops || 1, speed: 1 }
        : { ...keep, shader: v, code: "", loops: q.shape.loops || 1, speed: 1 };      // another shader has other controls: they start at their defaults
      for (const p of Object.keys(q.anim || {})) if (p.startsWith("shape.c_")) delete q.anim[p];          // and the old ones' keys and behaviours go
      if (q.motion) { q.motion = q.motion.filter(b => !String(b.path || "").startsWith("shape.c_")); if (!q.motion.length) delete q.motion; }
      for (const p of Object.keys(q._rest || {})) if (p.startsWith("shape.c_")) delete q._rest[p];
      this.applyTime(this.tl.time);
      this.renderInspector(); this.renderLayers(); this.drawTimeline(); this.draw(); };
    $("sh-pick").onclick = e => pickShader(e.currentTarget, (L().shape?.code || "").trim() ? "" : L().shape?.shader || "", name => {
      const s = $("sh-fill"); if (![...s.options].some(o => o.value === name)) return; s.value = name; s.dispatchEvent(new Event("change")); }, this._shNodeOnly || []);
    $("sh-box").addEventListener("input", e => { const q = L(), d = e.target.dataset; if (!q?.shape) return;
      if (d.shcol && /^#[0-9a-f]{6}$/i.test(e.target.value)) { this.once(); q.shape = { ...q.shape, ...Object.fromEntries(["r", "g", "b"].map((ch, i) => [`c_${d.shcol}_${ch}`, parseInt(e.target.value.slice(1 + 2 * i, 3 + 2 * i), 16) / 255])) }; this.draw(); }
      if (d.shc) { this.once(); q.shape = { ...q.shape, ["c_" + d.shc]: +e.target.value }; const v = $("sh-box").querySelector(`[data-shcv="${d.shc}"]`); if (v) v.textContent = +(+e.target.value).toFixed(3); this.draw(); }
      else if (d.id === "sh-loops") { this.once(); q.shape = { ...q.shape, loops: Math.max(1, Math.round(+e.target.value || 1)) }; this.draw(); }
      else if (d.id === "sh-speed") { this.once(); q.shape = { ...q.shape, speed: Number.isFinite(+e.target.value) ? +e.target.value : 1 }; this.draw(); } });
    $("sh-box").addEventListener("click", e => { const q = L(), id = e.target.closest("[data-id]")?.dataset.id; if (!q?.shape) return;
      if (id === "sh-stack") { const c = this.duplicate(false); if (c) { c.name = q.name + " +"; c.blend = "screen"; this.refresh(); this.renderInspector();
          note("a second shader on top: pick it under 'fill', and how it is laid over the one below under 'blend'"); } }
      else if (id === "sh-vec") { this.vecDraw = this.armed()?.sh ? null : { id: q.id, sh: true }; this.setTool("move"); this.renderInspector(); this.draw(); }
      else if (id === "sh-vecx") { this.snap(); const { vec, ...rest } = q.shape; q.shape = rest; this.vecDraw = null; this.renderInspector(); this.draw(); } });
    $("sh-box").addEventListener("change", e => { const q = L(), id = e.target.dataset.id; if (!q?.shape) return;
      if (id === "sh-input") { this.snap(); q.shape = { ...q.shape, input: e.target.value === "noise" ? "noise" : "below" }; this.draw(); }
      else if (id === "sh-fieldsrc") { this.snap(); q.shape = { ...q.shape, field: e.target.value === "edge" ? "edge" : "ramp" }; this.draw(); }
      else if (id === "sh-code" && e.target.value !== q.shape.code) { this.snap(); q.shape = { ...q.shape, code: e.target.value }; this.renderInspector(); this.draw(); } });
    $("i-size").oninput = e => { L().size = +e.target.value; $("i-size-v").textContent = L().size + " px"; };
    $("i-clear").onclick = () => { this.snap(); const q = L(); q.canvas.getContext("2d").clearRect(0, 0, this.PW, this.PH); q.dirty = true; q.ver = (q.ver || 0) + 1; this.refresh();
      (window.requestIdleCallback || (f => setTimeout(f, 50)))(() => { if (this.layers?.includes(q)) this.paintPix(q); }); };
    for (const k of ["brightness", "contrast", "saturate", "hue", "sepia"]) $("a-" + k).oninput = e => { this.once(); L().adjust[k] = +e.target.value;
      $("a-" + k + "-v").textContent = k === "hue" ? L().adjust[k] + "°" : (+L().adjust[k]).toFixed(2); this.draw(); };
    // projection mask slot
    this.pmFile = Object.assign(document.createElement("input"), { type: "file", accept: "image/*", hidden: true });
    document.body.appendChild(this.pmFile);
    this.pmFile.onchange = async e => { const f = e.target.files[0]; e.target.value = ""; if (!f) return;
      try { const name = await upload(f, (f.name || "mask.png").replace(/[^\w.\-]+/g, "_"), false); if (this.closed) return;
        this.snap(); Object.assign(this.pm, { source: "file:" + name, on: true }); this.loadPm(); } catch (err) { note("mask upload failed: " + err.message); } };
    const pmBox = $("pm");
    pmBox.addEventListener("click", e => {
      const b = e.target.closest("[data-pm],[data-pmv]"); if (!b || b.disabled) return;
      if (b.dataset.pm === "toggle") { if (e.target.closest("[data-pm=on]")) return; this.pmOpen = !this.pmOpen; this.saveLayout?.({ pm: this.pmOpen }); this.renderPm(); return; }
      if (b.dataset.pmv) { this.snap(); this.pm.view = b.dataset.pmv; this.renderPm(); this.draw(); return; }
      const k = b.dataset.pm;
      if (k === "on") { if (!this.pm.source) { this.setPmSource(this.views._silhouette ? "scene" : "file"); return; } this.snap(); this.pm.on = !this.pm.on; this.loadPm(); return; }
      if (k === "invert") { this.snap(); this.pm.invert = !this.pm.invert; this.loadPm(); return; }
      this.setPmSource(k);
    });
    pmBox.addEventListener("input", e => {
      const k = e.target.dataset.pmr; if (!k) return; this.once(); this.pm[k] = +e.target.value;
      const v = pmBox.querySelector(`[data-pmv-v="${k}"]`); if (v) v.textContent = e.target.value + " px";
      clearTimeout(this._pmTimer); this._pmTimer = setTimeout(() => this.loadPm(), 250);
    });
    // video panel
    const mp = $("g-media");
    mp.addEventListener("change", e => {
      const el = e.target.closest("[data-ms]"), V = L(); if (!el || !V?.media) return;
      const q = V.media.segments[+el.dataset.ms], k = el.dataset.mk; if (!q) return;
      this.snap();
      if (k === "fill") q.fill = el.value;
      else {
        const v = parseFloat(el.value), dur = V.vinfo?.duration || 0;
        if (k === "out" || k === "length") q[k] = Number.isFinite(v) && v > 0 ? v : -1;
        else if (Number.isFinite(v)) q[k] = k === "speed" ? Math.min(20, Math.max(0.05, v)) : k === "in" ? Math.min(Math.max(0, v), Math.max(0, dur - 0.01)) : Math.max(0, v);
      }
      this.segSel = +el.dataset.ms; this.applyTime(this.tl.time); this.renderInspector(); this.draw(); this.drawTimeline();
    });
    mp.addEventListener("input", e => { if (e.target.dataset.id !== "m-vol") return; this.once(); L().media.volume = +e.target.value; $("m-vol-v").textContent = Math.round(e.target.value * 100) + "%"; });
    mp.addEventListener("click", e => {
      const t = e.target, V = L(); if (!V?.media) return;
      if (t.closest("[data-id=m-split]")) { this.splitVideo(); return; }
      if (t.closest("[data-id=m-tl]")) { const end = Math.max(...this.segsOf(V).map(q => q.start + q.length));
        if (end > 0) { this.snap(); this.tl.duration = Math.min(3600, Math.ceil(end * 100) / 100); this.fillTl(); this.setTime(Math.min(this.tl.time, this.tl.duration)); this.scheduleDraft(); } return; }
      const fit = t.closest("[data-mfit]"); if (fit) { this.fitVideo(fit.dataset.mfit); return; }
      if (t.closest("[data-id=m-blend]")) { this.snap(); V.media.blend_frames = !V.media.blend_frames; this.renderInspector(); return; }
      const rev = t.closest("[data-mrev]");
      if (rev) { const q = V.media.segments[+rev.dataset.mrev]; if (q) { this.snap(); q.reverse = !q.reverse; this.applyTime(this.tl.time); this.renderInspector(); this.draw(); this.drawTimeline(); } return; }
      const del = t.closest("[data-mdel]");
      if (del) { if (V.media.segments.length < 2) { note("the last piece of a video: delete the layer instead"); return; }
        this.snap(); V.media.segments.splice(+del.dataset.mdel, 1); this.segSel = null; this.applyTime(this.tl.time); this.renderInspector(); this.draw(); this.drawTimeline(); return; }
      const row = t.closest("[data-msi]"); if (row && !t.closest("input,select")) { this.segSel = +row.dataset.msi; this.renderMediaPanel(); this.drawTimeline(); }
    });
    // timeline
    const fillTl = () => {
      $("tl-dur").value = this.tl.duration; $("tl-fps").value = this.tl.fps;
      $("tl-snap").setAttribute("aria-pressed", String(!!this.tl.snap));
      $("tl-ainfo").hidden = !this.tl.audio;
      if (this.tl.audio) {
        $("tl-aname").textContent = this.tl.audio.file.split("/").pop().replace(/_/g, " ").slice(0, 24) + (this.au ? "" : " (loading…)");
        $("tl-aoff").value = +(this.tl.audio.offset || 0).toFixed(3); $("tl-bpm").value = this.tl.beat?.bpm ?? "";
      }
    };
    this.fillTl = fillTl;
    this.afile = Object.assign(document.createElement("input"), { type: "file", accept: "audio/*", hidden: true });
    document.body.appendChild(this.afile);
    this.afile.onchange = e => { const f = e.target.files[0]; e.target.value = ""; if (f) this.importAudio(f); };
    $("tl-audio").onclick = () => this.afile.click();
    $("tl-arm").onclick = () => { this.snap(); this._audTok = null; this.stopAudio(); this.tl.audio = null; this.tl.beat = null; this.au = null; fillTl(); this.drawTimeline(); this.scheduleDraft(); };
    $("tl-aoff").onchange = e => { const v = parseFloat(e.target.value); if (Number.isFinite(v) && this.tl.audio && v !== this.tl.audio.offset) { this.snap(); this.tl.audio.offset = v; this.scheduleDraft(); } fillTl(); this.drawTimeline(); };
    const setBpm = v => { if (!(v >= 20 && v <= 400)) { fillTl(); return; } this.snap(); this.tl.beat = { bpm: Math.round(v * 10) / 10, phase: this.tl.beat?.phase || 0 }; fillTl(); this.drawTimeline(); this.scheduleDraft(); };
    $("tl-bpm").onchange = e => setBpm(parseFloat(e.target.value));
    $("tl-half").onclick = () => this.tl.beat && setBpm(this.tl.beat.bpm / 2);
    $("tl-dbl").onclick = () => this.tl.beat && setBpm(this.tl.beat.bpm * 2);
    $("tl-beat1").onclick = () => { if (!this.tl.beat) return; this.snap();                    // the beat grid goes through the playhead
      const p = 60 / this.tl.beat.bpm, t = this.tl.time + (this.tl.audio?.offset || 0); this.tl.beat.phase = ((t % p) + p) % p; this.drawTimeline(); this.scheduleDraft(); };
    $("tl-h3").onclick = e => { e.stopPropagation(); if (this.clipPop && !this.clipPop.hidden) { this.clipPop.hidden = true; return; } this.openClips(); };
    $("tl-snap").onclick = () => { this.snap(); this.tl.snap = !this.tl.snap; fillTl(); this.scheduleDraft(); };
    this.addMarker = () => { const n = this.tl.markers.length + 1; this.snap(); this.segSel = null;
      this.tl.markers.push({ t: this.tl.time, name: `marker ${n}` }); this.tl.markers.sort((x, y) => x.t - y.t);
      this.tlMark = this.tl.markers.findIndex(m => m.t === this.tl.time); this.tlFocus = true; this.drawTimeline(); this.scheduleDraft(); };
    $("tl-mark").onclick = () => this.addMarker();
    $("tl-play").onclick = () => this.togglePlay();
    $("tl-rec").onclick = () => { this.autokey = !this.autokey; $("tl-rec").setAttribute("aria-pressed", String(this.autokey)); this.drawTimeline(); };
    $("tl-key").onclick = () => this.keyNow();
    $("tl-dur").onchange = e => { const v = Math.max(0.5, Math.min(3600, parseFloat(e.target.value))); if (v > 0 && v !== this.tl.duration) { this.snap(); this.tl.duration = v; this.setTime(this.tl.time); this.scheduleDraft(); } fillTl(); };
    $("tl-fps").onchange = e => { const v = Math.min(120, Math.round(parseFloat(e.target.value))); if (v > 0 && v !== this.tl.fps) { this.snap(); this.tl.fps = v; this.scheduleDraft(); } fillTl(); };
    const tlc = this.tlc; let td = null;
    const hitAt = e => {                               // a ◆ or a marker under the pointer
      const r = tlc.getBoundingClientRect(), g = this.tlGeom(), x = (e.clientX - r.left) * g.dpr, y = (e.clientY - r.top) * g.dpr;
      if (y < g.ruler) { const mi = this.tl.markers.findIndex(m => { const dx = x - this.tX(m.t); return dx > -3 * g.dpr && dx < 9 * g.dpr; }); if (mi >= 0) return { x, marker: mi }; }
      if (y >= 10 * g.dpr && y <= 19 * g.dpr) { const t = this.xT(x); const ci = (this.tl.clips || []).findIndex(c => t >= c.t_start && t <= c.t_end); if (ci >= 0) return { x, clip: ci }; }
      if (g.mrow && y >= g.mtop && y < g.top) {          // the video clip row: a segment, its left / right grip
        const tol = 6 * g.dpr, L = this.cur(), D = this.tl.duration, segs = this.segsOf(L);
        let best = null;                               // the nearest grip over all pieces
        for (const s of segs) {
          const a = this.tX(Math.min(D, s.start)), b = this.tX(Math.min(D, s.start + s.length));
          for (const [edge, ex] of [["l", a], ["r", b]]) {
            const d = Math.abs(x - ex); if (d > tol) continue;
            const side = (edge === "r") === (x < ex) ? 0 : 1;      // at a cut: left of it the left piece's end, right of it the right piece's start
            if (!best || d < best.d - 0.5 || (Math.abs(d - best.d) <= 0.5 && side < best.side)) best = { d, side, seg: s.i, edge };
          }
        }
        if (best) return { x, seg: best.seg, edge: best.edge };
        for (const s of [...segs].reverse()) {
          const a = this.tX(Math.min(D, s.start)), b = this.tX(Math.min(D, s.start + s.length));
          if (x >= a && x <= b) return { x, seg: s.i, edge: "" };
        }
        return { x, segRow: true };
      }
      const rows = this.tlRows(), i = Math.floor((y - g.top) / g.row);
      if (y < g.top || i < 0 || i >= rows.length) return { x };
      const j = rows[i].keys.findIndex(k => Math.abs(this.tX(k.t) - x) < 6 * g.dpr);
      return j >= 0 ? { x, p: rows[i].p, i: j } : { x };
    };
    tlc.addEventListener("pointerdown", e => {
      const fa = document.activeElement;             // a field being typed in commits before anything re-renders it
      if (fa && fa !== document.body && this.root.contains(fa) && fa.matches("input,select,textarea")) fa.blur();
      tlc.setPointerCapture(e.pointerId); this.tlFocus = true; if (this.playing) this.togglePlay();
      const h = hitAt(e), L = this.cur();
      if (h.clip !== undefined) { this.openClips(h.clip); return; }
      if (h.seg !== undefined) {
        this.segSel = h.seg; this.tlSel = null; this.tlMark = null;
        const s0 = this.segsOf(L).find(q => q.i === h.seg);
        td = { mode: "seg", L, raw: L.media.segments[h.seg], s0, edge: h.edge, t0: this.xT(h.x), alt: e.altKey, shift: e.shiftKey, before: this.state() };
        this.renderInspector(); this.drawTimeline(); return;
      }
      this.segSel = null;                            // any other click: no piece selected (Del acts on what was clicked)
      if (h.marker !== undefined) { this.tlMark = h.marker; this.tlSel = null; td = { mode: "marker", m: this.tl.markers[h.marker], before: this.state() }; this.setTime(td.m.t, true); return; }
      this.tlMark = null;
      if (h.p) {
        const k = L.anim[h.p][h.i];
        if (e.altKey) { this.snap(); k.e = { smooth: "linear", linear: "hold", hold: "smooth" }[k.e] || "linear"; this.setTime(this.tl.time); return; }
        this.tlSel = { p: h.p, i: h.i }; td = { mode: "key", k, keys: L.anim[h.p], before: this.state() }; this.setTime(k.t); return;
      }
      this.tlSel = null; td = { mode: "scrub" }; this.setTime(this.snapT(this.xT(h.x), e), true);
    });
    tlc.addEventListener("pointermove", e => {
      if (!td) return;
      const g = this.tlGeom(), x = (e.clientX - tlc.getBoundingClientRect().left) * g.dpr;
      const raw = this.xT(x), t = this.snapT(Math.round(raw * this.tl.fps) / this.tl.fps, e, td.k || td.m);
      if (td.mode === "scrub") { this.setTime(t, true); return; }
      if (td.mode === "seg") { const was = JSON.stringify(td.raw); this.dragSeg(td, raw, e); if (JSON.stringify(td.raw) !== was) td.before = this.commit(td.before); return; }
      if (td.mode === "marker") { if (t !== td.m.t) td.before = this.commit(td.before);
        td.m.t = t; this.tl.markers.sort((p, q) => p.t - q.t); this.tlMark = this.tl.markers.indexOf(td.m); this.setTime(t, true); return; }
      if (t !== td.k.t) td.before = this.commit(td.before);
      td.k.t = t; td.keys.sort((p, q) => p.t - q.t); this.tlSel.i = td.keys.indexOf(td.k);
      this.syncEval(); this.setTime(t, true);
    });
    tlc.addEventListener("dblclick", async e => {       // rename a marker
      const h = hitAt(e); if (h.marker === undefined) return;
      const m = this.tl.markers[h.marker];
      const name = await this.ask("marker", `At ${m.t.toFixed(2)} s:`, [["cancel", "cancel"], ["ok", "rename", "accent"]], m.name || "marker");
      if (name !== null && name !== m.name) { this.snap(); m.name = name; this.drawTimeline(); this.scheduleDraft(); }
    });
    const tlEnd = () => { if (td) { if (td.mode === "key") { const ks = td.keys, k = td.k;       // two keys on one frame: the moved one wins
        for (let i = ks.length - 1; i >= 0; i--) if (ks[i] !== k && Math.abs(ks[i].t - k.t) < 0.5 / this.tl.fps) ks.splice(i, 1);
        this.tlSel.i = ks.indexOf(k); }
      if (td.mode !== "scrub" && !td.before) this.scheduleDraft();       // before still set: it was only a click
      td = null; this.renderInspector(); this.renderLayers(); this.draw(); } };
    tlc.addEventListener("pointerup", tlEnd); tlc.addEventListener("pointercancel", tlEnd);
    this.stepFrame = (dir, toKey) => {
      if (this.playing) this.togglePlay();
      if (!toKey) { this.setTime(this.tl.time + dir / this.tl.fps); return; }
      const ts = [...new Set([...this.tlRows().flatMap(r => r.keys.map(k => k.t)), ...this.tl.markers.map(m => m.t)])].sort((p, q) => p - q);
      const t = dir > 0 ? ts.find(v => v > this.tl.time + 1e-6) : ts.reverse().find(v => v < this.tl.time - 1e-6);
      if (t !== undefined) this.setTime(t);
    };
    this.deleteKey = () => {
      const V = this.cur();
      if (V?.vinfo && this.segSel !== null && this.segSel !== undefined && V.media.segments[this.segSel]) {
        if (V.media.segments.length < 2) { note("the last piece of a video: delete the layer instead"); return true; }
        this.snap(); V.media.segments.splice(this.segSel, 1); this.segSel = null; this.applyTime(this.tl.time); this.renderInspector(); this.draw(); this.drawTimeline(); this.scheduleDraft(); return true;
      }
      if (this.tlMark !== null && this.tlMark !== undefined && this.tl.markers[this.tlMark]) {
        this.snap(); this.tl.markers.splice(this.tlMark, 1); this.tlMark = null; this.drawTimeline(); this.scheduleDraft(); return true; }
      const L = this.cur(), s = this.tlSel; if (!s || !L?.anim?.[s.p]?.[s.i]) return false;
      this.snap(); L.anim[s.p].splice(s.i, 1); if (!L.anim[s.p].length) delete L.anim[s.p];
      this.tlSel = null; this.setTime(this.tl.time); this.scheduleDraft(); return true;
    };
    // light panel (rebuilt on structure changes; sliders update in place so they keep the focus)
    const lp = $("g-light");
    const lampSum = (z) => z.type === "sun" ? `${Math.round(+z.azimuth || 0)}° / ${Math.round(+z.elevation || 0)}°` : `${(+z.x || 0).toFixed(1)} · ${(+z.height || 0).toFixed(1)} · ${(+z.distance || 0).toFixed(1)} m`;
    this.syncLamp = () => {                           // after dragging a lamp on the canvas
      const R = L()?.light, z = R?.lights[this.lsel]; if (!z) return;
      for (const k of ["x", "height"]) { const i = lp.querySelector(`[data-l="q.${k}"]`); if (i) { i.value = z[k]; lp.querySelector(`[data-v="q.${k}"]`).textContent = this.fmtL(z[k], " m"); } }
      const s = lp.querySelector(`[data-li="${this.lsel}"] small`); if (s) s.textContent = lampSum(z);
    };
    const setL = (el, final) => {
      const R = L().light, key = el.dataset.l, raw = el.type === "range" ? +el.value : el.value;
      if (key.startsWith("q.")) {
        const z = R.lights[this.lsel]; if (!z) return; z[key.slice(2)] = raw;
        if (key === "q.color") { const d = lp.querySelector(`[data-li="${this.lsel}"] .kkd-dot`); if (d) d.style.background = raw; }
        const s = lp.querySelector(`[data-li="${this.lsel}"] small`); if (s) s.textContent = lampSum(z);
      } else if (key.startsWith("g.")) {
        const g = R.glow[+el.closest("[data-g]").dataset.g]; if (!g) return;
        if (key === "g.src") { g.by = raw; this.renderLightPanel(); }
        else if (key === "g.by") { if (final) g.by = raw.trim(); }
        else g[key.slice(2)] = raw;
      } else if (key.startsWith("projector.")) {
        R.projector[key.slice(10)] = raw;
      } else {
        R[key] = raw;
        if (key === "environment") this.renderLightPanel();
      }
      const v = lp.querySelector(`[data-v="${key}"]`); if (v) v.textContent = this.fmtL(raw, { "q.power": R.lights[this.lsel]?.type === "sun" ? "" : " W", "q.x": " m", "q.height": " m", "q.distance": " m", "q.size": " m", "q.angle": "°", "q.azimuth": "°", "q.elevation": "°", env_rotation: "°", resolution_scale: "×" }[key] || "");
      this.renderLayers(); this.draw();
    };
    lp.addEventListener("input", e => { const el = e.target.closest("[data-l]"); if (!el || el.tagName === "SELECT" || el.dataset.l === "g.by" || el.dataset.l === "hdri_file") return; this.once(); setL(el, false); });
    lp.addEventListener("change", e => { const el = e.target.closest("[data-l]"); if (!el) return;
      if (el.tagName === "SELECT" || el.dataset.l === "g.by" || el.dataset.l === "hdri_file") { this.snap(); setL(el, true); } });
    lp.addEventListener("click", e => {
      const t = e.target, R = L()?.light; if (!R) return;
      const q = t.closest("[data-lq]"); if (q) { this.lq = q.dataset.lq; this.renderLightPanel(); this.draw(); return; }
      const add = t.closest("[data-ladd]");
      if (add) {
        this.snap(); const kind = add.dataset.ladd;
        if (kind === "glow") { const first = this.layers.find(z => z !== L() && (z.kind === "image" || z.kind === "paint")); R.glow.push({ id: this.newId("g", R.glow), by: first ? "layer:" + first.id : "", color: "#ffb060", strength: 20, on: true }); }
        else { R.lights.push({ id: this.newId("p", R.lights), type: kind, on: true, x: 0, height: this.facadeTop() * 0.4, ...LIGHT_DEF[kind] }); this.lsel = R.lights.length - 1; }
        this.renderLightPanel(); this.renderLayers(); this.draw(); return;
      }
      const on = t.closest("[data-lon]"); if (on) { this.snap(); const z = R.lights[+on.dataset.lon]; z.on = z.on === false; this.renderLightPanel(); this.renderLayers(); this.draw(); return; }
      const x = t.closest("[data-lx]");
      if (x) { this.snap();
        if (x.dataset.lx === "glow") R.glow.splice(+x.closest("[data-g]").dataset.g, 1);
        else { R.lights.splice(+x.closest("[data-li]").dataset.li, 1); this.lsel = Math.max(0, Math.min(this.lsel, R.lights.length - 1)); }
        this.renderLightPanel(); this.renderLayers(); this.draw(); return; }
      if (t.closest("[data-lpj]")) { this.snap(); R.projector.on = !R.projector.on;
        if (R.projector.on && R.view === "AgX" && !R.lights.some(z => z.on !== false)) R.view = "Standard";   // projector alone: true colours
        this.renderLightPanel(); this.renderLayers(); this.draw(); return; }
      const pm = t.closest("[data-lpm]"); if (pm) { this.snap(); R.projector.mode = pm.dataset.lpm; this.renderLightPanel(); this.draw(); return; }
      const vw = t.closest("[data-lview]"); if (vw) { this.snap(); R.view = vw.dataset.lview; this.renderLightPanel(); this.draw(); return; }
      const bgb = t.closest("[data-lbg]"); if (bgb) { this.snap(); R.background = bgb.dataset.lbg; this.renderLightPanel(); this.draw(); return; }
      const row = t.closest("[data-li]"); if (row) { this.lsel = +row.dataset.li; this.renderLightPanel(); this.draw(); }
    });
    // layer list: select, eye, drag to reorder
    const list = $("layers"); let ld = null;
    list.addEventListener("pointerdown", e => {
      this.tlFocus = false; this.tlSel = null;
      const eye = e.target.closest("[data-eye]");
      if (eye) { this.snap(); const q = this.layers[+eye.dataset.eye]; q.visible = !q.visible; this.refresh(); return; }
      const row = e.target.closest(".kkd-layer"); if (!row) return;
      if (this.sel !== +row.dataset.i) this.segSel = null;
      this.commitReg?.();                              // text typed into clip to / holes belongs to the layer that is left
      this.sel = +row.dataset.i; this.renderInspector(); this.draw();
      list.querySelectorAll(".kkd-layer").forEach(r => r.setAttribute("aria-selected", String(r === row)));
      ld = { from: this.sel, y0: e.clientY, row, active: false }; list.setPointerCapture(e.pointerId);
    });
    list.addEventListener("pointermove", e => {
      if (!ld) return; if (!ld.active && Math.abs(e.clientY - ld.y0) < 5) return;
      ld.active = true; ld.row.classList.add("dragging");
      const rows = [...list.querySelectorAll(".kkd-layer")]; let to = rows.length;
      for (let i = 0; i < rows.length; i++) { const r = rows[i].getBoundingClientRect(); if (e.clientY < r.top + r.height / 2) { to = i; break; } }
      ld.to = to; let line = list.querySelector(".kkd-drop"); if (!line) { line = document.createElement("div"); line.className = "kkd-drop"; list.appendChild(line); }
      const host = list.getBoundingClientRect(), ref = rows[Math.min(to, rows.length - 1)].getBoundingClientRect();
      line.style.top = ((to < rows.length ? ref.top : ref.bottom) - host.top + list.scrollTop - 1) + "px";     // the list scrolls on its own
      if (e.clientY < host.top + 24) list.scrollTop -= 10; else if (e.clientY > host.bottom - 24) list.scrollTop += 10;
    });
    list.addEventListener("pointerup", () => {
      if (ld && ld.active && ld.to !== undefined) { let to = ld.to; if (to > ld.from) to--; this.moveSel(to); } else if (ld) this.refresh();
      ld = null; list.querySelector(".kkd-drop")?.remove();
    });
    list.addEventListener("pointercancel", () => { if (ld) { ld = null; list.querySelector(".kkd-drop")?.remove(); this.renderLayers(); } });
    // canvas
    const cv = this.cv;
    const toM = e => { const r = cv.getBoundingClientRect(), d = cv.width / r.width; return [((e.clientX - r.left) * d - this.OX()) / this.S(), ((e.clientY - r.top) * d - this.OY()) / this.S()]; };
    this.toM = toM;
    const inside = (q, x, y) => { const a = -q.rotation * Math.PI / 180, cx = q.x + q.w / 2, cy = q.y + q.h / 2, dx = x - cx, dy = y - cy;
      const lx = dx * Math.cos(a) - dy * Math.sin(a), ly = dx * Math.sin(a) + dy * Math.cos(a); return Math.abs(lx) <= q.w / 2 && Math.abs(ly) <= q.h / 2; };
    let drag = null;
    const paint = (q, x0, y0, x1, y1) => {
      const g = q.canvas.getContext("2d"); g.save(); g.globalCompositeOperation = this.tool === "erase" ? "destination-out" : "source-over";
      g.strokeStyle = q.color; g.lineWidth = q.size * this.k; g.lineCap = "round"; g.lineJoin = "round";
      g.beginPath(); g.moveTo(x0 * this.k, y0 * this.k); g.lineTo(x1 * this.k, y1 * this.k); g.stroke(); g.restore(); q.dirty = true; q.ver = (q.ver || 0) + 1; this.draw();
    };
    const screen = e => { const r = cv.getBoundingClientRect(), d = cv.width / r.width; return [(e.clientX - r.left) * d, (e.clientY - r.top) * d]; };
    const lampAt = e => { const [sx, sy] = screen(e), tol = 14 * Math.min(devicePixelRatio || 1, 2);
      return this.lightSpots().filter(s => Math.hypot(sx - s.X, sy - s.Y) < tol).pop(); };
    cv.addEventListener("pointerdown", e => {
      const [x, y] = toM(e); cv.setPointerCapture(e.pointerId); this.tlFocus = false;
      if (this.tool === "hand" || this.space || e.button === 1) { drag = { mode: "pan", sx: e.clientX, sy: e.clientY, px: this.panX, py: this.panY }; cv.style.cursor = "grabbing"; return; }
      if (this.tool === "poly") { (this.polyDraft ||= []).push([x, y]); this.draw(); return; }
      if (this.cmp?.on && e.button === 0) {          // compare: the swipe line, or the difference / onion amount
        const X = this.OX() + this.W * this.S() * this.cmp.split, [sx] = screen(e);
        if (this.cmp.mode === "swipe" && Math.abs(sx - X) < 14 * Math.min(devicePixelRatio || 1, 2)) { drag = { mode: "cmpline" }; return; }
        if (this.cmp.mode === "difference" || this.cmp.mode === "onion") { drag = { mode: "cmpval", sx, gain: this.cmp.gain, onion: this.cmp.onion }; return; }
      }
      if (this.tool === "crop") {
        const q = this.cur(); if (!this.croppable(q)) { note("select an image or video layer to crop"); return; }
        const F = this.cropFrame(q), h = this.cropHandle(q, F, x, y); if (!h) return;
        const [u, v] = F.toL(x, y);
        drag = { mode: "crop", q, F, handle: h === "new" ? "se" : h, fresh: h === "new", start: [u, v], b0: h === "new" ? [u, v, 0, 0] : [...F.box], pending: this.state(), sx: e.clientX, sy: e.clientY };
        return;
      }
      if (this.armed()) {                            // an arrow for a field behaviour or a shader fill of the selected layer
        const q = this.cur(), at = this.vecDraw;
        drag = { mode: "vec", q, at, x0: x, y0: y, old: at.sh ? q.shape.vec : at.b.vec, drawn: false }; this.vecDrag = [x, y, x, y];
        this.vecAbort = () => { if (drag?.mode !== "vec") return;         // Esc while dragging: the arrow as it was
          if (drag.drawn) { if (at.sh) { const { vec, ...rest } = q.shape; q.shape = drag.old ? { ...rest, vec: drag.old } : rest; }
            else if (drag.old) at.b.vec = drag.old; else delete at.b.vec;
            this.applyTime(this.tl.time); }
          drag = null; this.vecDrag = null; };
        this.draw(); return;
      }
      if (this.tool === "move") {                    // lamps of the selected light layer: drag them over the facade
        const s = lampAt(e);
        if (s) { this.lsel = s.i; this.renderLightPanel(); drag = { mode: "lamp", q: s.q, x, y, lx: +s.q.x || 0, lh: +s.q.height || 0, pending: this.state(), sx: e.clientX, sy: e.clientY }; this.draw(); return; }
      }
      if (this.tool === "pick") { const r = this.regionAt(x, y), q = this.cur();
        if (r && q && q.kind !== "base") { this.snap(); q.clip = q.clip === r.name ? "" : r.name; this.refresh(); } return; }
      if (this.tool === "brush" || this.tool === "erase") { let q = this.cur(); if (!q || q.kind !== "paint") q = this.addLayer("paint");
        this.snap(); drag = { mode: "paint", q, last: [x, y] }; paint(q, x, y, x, y); return; }
      const q = this.cur(), tol = 10 / this.S();
      if (q && this.transformable(q) && q.visible) {
        const h = this.handles(q);
        const lazy = { pending: this.state(), sx: e.clientX, sy: e.clientY };
        if (Math.hypot(x - h.rot[0], y - h.rot[1]) < tol * 1.5) { drag = { mode: "rot", q, a0: Math.atan2(y - h.c[1], x - h.c[0]), r0: q.rotation, ...lazy }; return; }
        const SG = [[-1, -1], [1, -1], [1, 1], [-1, 1]], EG = [[0, -1], [1, 0], [0, 1], [-1, 0]];
        const ci = h.corners.findIndex(p => Math.hypot(x - p[0], y - p[1]) < tol * 1.5);
        if (ci >= 0) { drag = { mode: "corner", q, sg: SG[ci], anchor: h.corners[(ci + 2) % 4], c0: h.c, w0: q.w, h0: q.h, targets: this.snapTargets(q), ...lazy }; return; }
        const ei = h.edges.findIndex(p => Math.hypot(x - p[0], y - p[1]) < tol * 1.3);
        if (ei >= 0) { drag = { mode: "edge", q, sg: EG[ei], anchor: h.edges[(ei + 2) % 4], c0: h.c, w0: q.w, h0: q.h, targets: this.snapTargets(q), ...lazy }; return; }
      }
      const full = q => q.w >= this.W * 0.98 && q.h >= this.H * 0.98;
      let idx = this.layers.findIndex(q => q.visible && this.transformable(q) && !full(q) && inside(q, x, y));
      if (idx < 0) idx = this.layers.findIndex(q => q.visible && this.transformable(q) && inside(q, x, y));
      if (idx >= 0) { if (this.sel !== idx) { this.commitReg?.(); this.segSel = null; } this.sel = idx; let q2 = this.layers[idx];
        drag = { mode: "move", altCopy: e.altKey && q2.kind !== "base", q: q2, x, y, lx: q2.x, ly: q2.y, targets: this.snapTargets(q2), pending: this.state(), sx: e.clientX, sy: e.clientY }; this.refresh(); }
    });
    cv.addEventListener("pointermove", e => {
      const [x, y] = toM(e), r = cv.getBoundingClientRect();
      const reg = this.regionAt(x, y);
      this.$("hud").textContent = `x ${Math.round(x)} · y ${Math.round(y)} px${reg ? " · " + reg.name : ""} · ${Math.round(this.zoom * 100)}%${this.sizeNote()}`;
      if (this.tool === "pick" && reg?.id !== this.hoverRegion?.id) { this.hoverRegion = reg; this.draw(); }
      if (this.tool === "brush" || this.tool === "erase") { const q = this.cur(), sz = (q && q.kind === "paint" ? q.size : 60) * this.S() / (cv.width / r.width);
        Object.assign(this.$("brush").style, { left: (e.clientX - r.left) + "px", top: (e.clientY - r.top) + "px", width: sz + "px", height: sz + "px" }); }
      if (!drag && this.tool === "crop" && this.croppable(this.cur())) {
        const h = this.cropHandle(this.cur(), this.cropFrame(this.cur()), x, y);
        if (h !== this.cropHover) { this.cropHover = h; this.cv.style.cursor = { n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize", ne: "nesw-resize", sw: "nesw-resize", nw: "nwse-resize", se: "nwse-resize", move: "move" }[h] || "crosshair"; this.draw(); }
      }
      if (!drag) return;
      if (drag.mode === "pan") { const d = cv.width / r.width; this.panX = drag.px + (e.clientX - drag.sx) * d; this.panY = drag.py + (e.clientY - drag.sy) * d; this.draw(); return; }
      if (drag.mode === "paint") { paint(drag.q, drag.last[0], drag.last[1], x, y); drag.last = [x, y]; return; }
      if (drag.pending) {
        if (Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) < 3) return;
        if (drag.altCopy) { const c = this.duplicate(false); if (c) { drag.q = c; drag.pending = null; } drag.altCopy = false; }   // Alt drag: the copy moves (one undo step), a plain Alt click copies nothing
        if (drag.pending) drag.pending = this.commit(drag.pending);
      }
      if (drag.mode === "vec") { this.vecDrag = [drag.x0, drag.y0, x, y];
        if (!drag.drawn && Math.hypot(x - drag.x0, y - drag.y0) >= 2 / this.S()) { this.snap(); drag.drawn = true; }      // one undo step, and only for a real arrow
        if (drag.drawn) this.setArrow(drag.q, drag.at, this.vecDrag);
        this.draw(); return; }
      if (drag.mode === "cmpline") { const R = this.W * this.S(), [sx] = screen(e); this.cmp.split = Math.max(0, Math.min(1, (sx - this.OX()) / (R || 1))); this.draw(); return; }
      if (drag.mode === "cmpval") { const [sx] = screen(e), u = (sx - drag.sx) / Math.max(80, cv.width * 0.5);
        if (this.cmp.mode === "difference") this.cmp.gain = Math.max(1, Math.min(16, drag.gain * Math.pow(16, u))); else this.cmp.onion = Math.max(0, Math.min(1, drag.onion + u));
        this.renderCmpBar(); this.draw(); return; }
      if (drag.mode === "crop") {
        const q = drag.q, F = drag.F, [u, v] = F.toL(x, y);
        if (drag.handle === "move") { const b = drag.b0; this.setCrop(q, F, [b[0] + u - drag.start[0], b[1] + v - drag.start[1], b[2], b[3]]); }
        else {
          const r = this.cropRatio(q, F) || (e.shiftKey ? (drag.b0[2] && drag.b0[3] ? drag.b0[2] / drag.b0[3] : F.FW / F.FH) : null);
          let b = dragBox(drag.b0, drag.handle, Math.min(Math.max(u, 0), F.FW), Math.min(Math.max(v, 0), F.FH), r, e.altKey && !drag.fresh, 4);
          const x0 = Math.max(0, b[0]), y0 = Math.max(0, b[1]), x1 = Math.min(F.FW, b[0] + b[2]), y1 = Math.min(F.FH, b[1] + b[3]);
          b = r ? fitRatio(x0, y0, x1 - x0, y1 - y0, r) : [x0, y0, x1 - x0, y1 - y0];      // inside the picture, the shape kept
          this.setCrop(q, F, b);
        }
        this.renderCropBar(); this.draw(); return;
      }
      if (drag.mode === "lamp") {
        const [ax, ah] = this.toFacade(drag.x, drag.y), [bx, bh] = this.toFacade(x, y);
        drag.q.x = +(drag.lx + bx - ax).toFixed(2); drag.q.height = +(drag.lh + bh - ah).toFixed(2);
        this.syncLamp(); this.draw(); return;
      }
      const q = drag.q;
      const snapping = this.snapOn && !(e.ctrlKey || e.metaKey);
      this.guides = [];
      if (drag.mode === "move") {
        q.x = drag.lx + (x - drag.x); q.y = drag.ly + (y - drag.y);
        if (snapping) {
          const [x0, y0, x1, y1] = this.aabb(q);
          const bx = this.nearest([x0, (x0 + x1) / 2, x1], drag.targets.tx), by = this.nearest([y0, (y0 + y1) / 2, y1], drag.targets.ty);
          if (bx) { q.x += bx[0]; this.guides.push({ x: bx[1] }); }
          if (by) { q.y += by[0]; this.guides.push({ y: by[1] }); }
        }
      }
      if (drag.mode === "corner" || drag.mode === "edge") {
        let px = x, py = y;
        if (snapping) {
          const bx = this.nearest([px], drag.targets.tx), by = this.nearest([py], drag.targets.ty);
          if (bx) { px += bx[0]; this.guides.push({ x: bx[1] }); }
          if (by) { py += by[0]; this.guides.push({ y: by[1] }); }
        }
        const a = q.rotation * Math.PI / 180, c = Math.cos(a), s_ = Math.sin(a), alt = e.altKey;
        const o = alt ? drag.c0 : drag.anchor, dx = px - o[0], dy = py - o[1];
        const lx = dx * c + dy * s_, ly = -dx * s_ + dy * c, mul = alt ? 2 : 1;
        let w = drag.w0, h = drag.h0;
        if (drag.mode === "corner") {
          w = Math.abs(lx) * mul; h = Math.abs(ly) * mul;
          if (!e.shiftKey) { const k = Math.max(w / drag.w0, h / drag.h0); w = drag.w0 * k; h = drag.h0 * k; }
        } else if (drag.sg[0]) { w = Math.abs(lx) * mul; if (e.shiftKey) h = drag.h0 * w / drag.w0; }
        else { h = Math.abs(ly) * mul; if (e.shiftKey) w = drag.w0 * h / drag.h0; }
        w = Math.max(w, 4); h = Math.max(h, 4);
        let cx = drag.c0[0], cy = drag.c0[1];
        if (!alt) {                                    // the opposite corner / edge stays where it was
          const hx = drag.sg[0] * w / 2, hy = drag.sg[1] * h / 2;
          cx = drag.anchor[0] + hx * c - hy * s_; cy = drag.anchor[1] + hx * s_ + hy * c;
          if (drag.mode === "edge") {                  // anchor is an edge midpoint: offset only along the moved axis
            const ex = drag.sg[0] ? drag.sg[0] * w / 2 : 0, ey = drag.sg[1] ? drag.sg[1] * h / 2 : 0;
            cx = drag.anchor[0] + ex * c - ey * s_; cy = drag.anchor[1] + ex * s_ + ey * c;
          }
        }
        q.w = w; q.h = h; q.x = cx - w / 2; q.y = cy - h / 2;
      }
      if (drag.mode === "rot") { let a = drag.r0 + (Math.atan2(y - (q.y + q.h / 2), x - (q.x + q.w / 2)) - drag.a0) * 180 / Math.PI; if (e.shiftKey) a = Math.round(a / 15) * 15; q.rotation = a; }
      this.draw();
    });
    const idlePix = q => (window.requestIdleCallback || (f => setTimeout(f, 50)))(() => { if (this.layers?.includes(q) && q.kind === "paint") this.paintPix(q); });
    const endDrag = () => { if (drag?.mode === "paint" && drag.q) idlePix(drag.q);
      if (drag?.mode === "vec") { this.vecDrag = null; if (drag.drawn) { this.vecDraw = null; this.scheduleDraft(); } this.renderInspector(); }   // a click without a drag: still armed
      if (drag?.mode === "paint" || drag?.mode === "lamp") this.renderLayers(); if (drag && !drag.pending) this.scheduleDraft(); drag = null; this.guides = []; this.setTool(this.tool); };
    cv.addEventListener("pointerup", endDrag);
    cv.addEventListener("pointercancel", endDrag);
    cv.addEventListener("lostpointercapture", () => { if (drag) endDrag(); });
    cv.addEventListener("dblclick", e => {             // light layer selected: a point light where you click
      if (this.tool === "poly") { this.finishPoly(); return; }
      if (this.tool === "crop") { this.cropReset(); return; }
      const L = this.cur(); if (!L || L.kind !== "light" || !this.frame() || this.tool !== "move" || lampAt(e)) return;
      const [x, y] = toM(e); if (x < 0 || y < 0 || x > this.W || y > this.H) return;
      const [fx, fh] = this.toFacade(x, y);
      this.snap(); L.light.lights.push({ id: this.newId("p", L.light.lights), type: "point", on: true, x: +fx.toFixed(2), height: +fh.toFixed(2), ...LIGHT_DEF.point });
      this.lsel = L.light.lights.length - 1; this.renderLightPanel(); this.renderLayers(); this.draw();
    });
    cv.addEventListener("pointerleave", () => { if (!drag) this.$("brush").hidden = true; });
    cv.addEventListener("pointerenter", () => { this.$("brush").hidden = !(this.tool === "brush" || this.tool === "erase"); });
    cv.addEventListener("wheel", e => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) { this.zoom = Math.max(0.2, Math.min(10, this.zoom * (e.deltaY > 0 ? 0.9 : 1.1))); this.draw(); return; }
      const q = this.cur(); if (!q || !this.transformable(q)) return; this.once();
      if (e.shiftKey) q.rotation += e.deltaY > 0 ? 2 : -2;
      else { const s = e.deltaY > 0 ? 0.95 : 1.05, cx = q.x + q.w / 2, cy = q.y + q.h / 2; q.w *= s; q.h *= s; q.x = cx - q.w / 2; q.y = cy - q.h / 2; }
      this.draw();
    }, { passive: false });
    // keyboard (captured, so ComfyUI's own shortcuts stay quiet while the window is open)
    this.onKey = e => {
      if (!this.root.isConnected || foreign(e)) return;
      if (document.querySelector(".kkd-modal")) {    // a dialog of the window is open: its own keys only
        if (!e.target.closest?.(".kkd-modal")) e.stopPropagation();
        return;
      }
      if (!this.ready) { e.stopPropagation(); if (e.key === "Escape") this.close(); return; }     // still loading
      const typing = e.target.matches?.("textarea, input:not([type=range]):not([type=color]):not([type=checkbox]):not([type=file])");
      const k = e.key, ctrl = e.ctrlKey || e.metaKey;
      if (k === "Escape" && document.querySelector(".kks-pick")) return;      // the shader pictures are open: Esc closes them, not the window
      if (e.target.matches?.("select")) {              // a dropdown that still has the focus: its own keys are its own, any other is a shortcut again
        if (k.startsWith("Arrow") || ["Home", "End", "PageUp", "PageDown", " ", "Enter"].includes(k)) { e.stopPropagation(); return; }
        if (k !== "Escape" && k !== "Tab") e.target.blur();
      }
      if (e.target.matches?.("input[type=range]") && (k.startsWith("Arrow") || ["Home", "End", "PageUp", "PageDown"].includes(k))) { e.stopPropagation(); return; }   // the slider moves
      if (typing && /^i-(clip|holes)$/.test(e.target.dataset?.id || "") && this.regKey?.(e.target, e)) { e.stopPropagation(); return; }
      if (this.tool === "poly" && (k === "Escape" || k === "Enter")) { e.stopPropagation(); e.preventDefault();
        if (k === "Enter") this.finishPoly(); else { this.polyDraft = null; this.setTool("move"); } return; }
      if (typing && k === "Escape") { e.stopPropagation(); e.preventDefault(); this.fillTl?.(); e.target.blur(); this.root.focus?.(); return; }   // leave the field, keep the window
      if (k === "Escape" && this.vecDraw) { e.stopPropagation(); e.preventDefault(); this.vecAbort?.(); this.vecDraw = null; this.renderInspector(); this.draw(); return; }
      if (k === "Escape") { e.stopPropagation(); const open = [this.menu, this.filemenu, this.keypop, this.outpop, this.diffpop, this.exportpop, this.clipPop].filter(Boolean).find(p => !p.hidden); if (open) open.hidden = true; else if (this.tool === "crop") this.setTool("move"); else if (this.cmp?.on) this.toggleCompare(false); else this.close(); return; }
      if (typing) { e.stopPropagation(); if (ctrl && k === "Enter") { e.preventDefault(); this.apply(); }
        else if (ctrl && ["s", "o", "j"].includes(k.toLowerCase())) e.preventDefault();      // not the browser's save / open / downloads
        return; }
      e.stopPropagation();
      if (k === "Enter" && e.target.matches?.("input[type=checkbox],button,select")) return;   // the control's own key
      if (k === " " && e.target.matches?.("input[type=checkbox],select")) return;              // (Space on a button pans: a clicked tool keeps the focus)
      if (k === " ") { this.space = true; this.cv.style.cursor = "grab"; e.preventDefault(); return; }
      if (ctrl && k.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? this.doRedo() : this.doUndo(); return; }
      if (ctrl && k.toLowerCase() === "y") { e.preventDefault(); this.doRedo(); return; }
      if (ctrl && k === "Enter") { e.preventDefault(); this.apply(); return; }
      if (ctrl && k.toLowerCase() === "j") { e.preventDefault(); this.duplicate(); return; }
      if (ctrl && k.toLowerCase() === "k") { e.preventDefault(); this.splitVideo(); return; }
      if (ctrl && k.toLowerCase() === "s") { e.preventDefault(); this.saveAs(); return; }
      if (ctrl && k.toLowerCase() === "o") { e.preventDefault(); this.file.click(); return; }
      if (ctrl && e.altKey && k.toLowerCase() === "g") { e.preventDefault(); const q = this.cur(); if (q && q.kind !== "base") { this.snap(); q.mask.by = q.mask.by === "below" ? "" : "below"; this.refresh(); } return; }
      if (ctrl && (k === "]" || k === "}")) { e.preventDefault(); this.moveSel(e.shiftKey ? 0 : this.sel - 1); return; }
      if (ctrl && (k === "[" || k === "{")) { e.preventDefault(); this.moveSel(e.shiftKey ? this.layers.length - 1 : this.sel + 1); return; }
      if (ctrl) return;
      if (e.shiftKey && k.toLowerCase() === "n") { this.addLayer("paint"); return; }
      if (e.shiftKey && k.toLowerCase() === "a") { this.addLayer("adjust"); return; }
      if (e.shiftKey && k.toLowerCase() === "l") { this.addLayer("light"); return; }
      if (k.toLowerCase() === "d" && !e.shiftKey && !e.altKey) { this.diffuse(); return; }
      if (e.altKey && k.toLowerCase() === "i") { const q = this.cur(); if (q?.mask.by) { this.snap(); q.mask.invert = !q.mask.invert; this.refresh(); } return; }
      if (e.altKey && k.toLowerCase() === "h") { const q = this.cur(); if (q) { this.snap(); q.visible = !q.visible; this.refresh(); } return; }
      if (k.toLowerCase() === "s" && !e.altKey && !e.shiftKey) { this.toggleSnap(); return; }
      if (k.toLowerCase() === "c" && !e.altKey && !e.shiftKey) { this.setTool(this.tool === "crop" ? "move" : "crop"); return; }
      if (k === "Enter" && this.tool === "crop") { this.setTool("move"); return; }
      if (k === "\\") { this.toggleCompare(); return; }
      const t = { v: "move", r: "pick", b: "brush", e: "erase", h: "hand" }[k.toLowerCase()]; if (t && !e.altKey) { this.setTool(t); return; }
      if (/^[1-9]$/.test(k)) { const v = Object.keys(this.views).filter(n => !n.startsWith("_"))[+k - 1]; if (v) this.setView(v); return; }
      if (k === "0") { this.zoom = 1; this.panX = this.panY = 0; this.draw(); return; }
      if (k.toLowerCase() === "n" && !e.shiftKey) { this.names = !this.names; this.draw(); return; }
      if (k === "?") { this.$("keysbtn").click(); return; }
      if (k === "Delete" || k === "Backspace") { if (this.tlFocus) { if (!this.deleteKey()) note("select a key, marker or video piece to delete it"); return; } this.removeSel(); return; }
      if (k === "," || k === ".") { this.stepFrame(k === "." ? 1 : -1, false); return; }
      if (k === "<" || k === ">") { this.stepFrame(k === ">" ? 1 : -1, true); return; }
      if (k.toLowerCase() === "p" && !e.shiftKey) { if (!e.repeat) this.togglePlay(); return; }
      if (k.toLowerCase() === "m" && !e.shiftKey && !e.altKey) { this.addMarker(); return; }
      if (k.toLowerCase() === "k") { if (e.shiftKey) this.$("tl-rec").click(); else this.keyNow(); return; }
      if (k === "Home") { this.setTime(0); return; }
      if (k === "[" || k === "]") { const q = this.cur(); if (q?.kind === "paint") { q.size = Math.max(4, Math.min(600, Math.round(q.size * (k === "]" ? 1.2 : 1 / 1.2)))); this.renderInspector(); } return; }
      if (k.startsWith("Arrow")) { const q = this.cur(); if (!this.transformable(q)) return; e.preventDefault(); this.once();
        const d = e.shiftKey ? 20 : 2; if (k === "ArrowLeft") q.x -= d; if (k === "ArrowRight") q.x += d; if (k === "ArrowUp") q.y -= d; if (k === "ArrowDown") q.y += d; this.draw(); }
    };
    this.onKeyUp = e => { if (foreign(e)) return; if (e.key === " ") { this.space = false; this.setTool(this.tool); } if (this.root.isConnected) e.stopPropagation(); };
    window.addEventListener("keydown", this.onKey, true); window.addEventListener("keyup", this.onKeyUp, true);
    this.onBlur = () => { if (this.space) { this.space = false; this.setTool(this.tool); } };   // Space released in another app
    window.addEventListener("blur", this.onBlur);
    // drop / paste images
    // files from the desktop, and {source} drags (the kubakub shelf, the timeline's renders); events inside an overlay
    // marked data-kk-own-events (the shelf) are that overlay's own
    let depth = 0; const hasFiles = e => !foreign(e) && [...(e.dataTransfer?.types || [])].some(t => t === "Files" || t === DRAG_MIME);
    this.on_dragenter = e => { if (!hasFiles(e)) return; depth++; this.dropzone.hidden = false; };
    this.on_dragleave = e => { if (!hasFiles(e)) return; if (--depth <= 0) { depth = 0; this.dropzone.hidden = true; } };
    this.on_dragover = e => { if (hasFiles(e)) { e.preventDefault(); e.stopPropagation(); } };
    this.on_drop = e => { if (!hasFiles(e)) return; e.preventDefault(); e.stopPropagation(); depth = 0; this.dropzone.hidden = true;
      const at = e.target === this.cv ? toM(e) : null, own = e.dataTransfer.getData(DRAG_MIME);
      if (own) { const p = JSON.parse(own); if (p.source) this.importSource(p.source, at); else note("a director goes on the timeline"); return; }
      [...e.dataTransfer.files].forEach((f, i) => this.importFile(f, at && [at[0] + i * 80, at[1] + i * 80])); };
    this.on_paste = e => {                              // never reaches the graph behind the window (it would paste nodes)
      if (!this.root.isConnected || foreign(e) || e.target.matches?.("input,textarea")) return;
      e.preventDefault(); e.stopPropagation();
      const f = [...(e.clipboardData?.items || [])].find(i => i.type.startsWith("image/"));
      if (f) this.importFile(f.getAsFile());
    };
    for (const t of ["dragenter", "dragleave", "dragover", "drop", "paste"]) document.addEventListener(t, this[`on_${t}`], true);
    // hover helpers
    let timer = null;
    this.onTip = e => {
      const t = e.target.closest?.("[data-tip]"); clearTimeout(timer);
      const pop = [this.menu, this.filemenu, this.keypop, this.outpop, this.exportpop, this.diffpop, this.regpick].find(m => m && !m.hidden);
      if (!t || !(this.root.contains(t) || this.menu.contains(t)) || (pop && !pop.contains(t))) { this.tipEl.style.opacity = 0; return; }
      timer = setTimeout(() => {
        const [txt, key] = t.dataset.tip.split("|"); this.tipEl.innerHTML = `<b>${esc(txt)}</b>${key ? key.split(" / ").map(x => `<kbd>${esc(x)}</kbd>`).join("") : ""}`;
        const r = t.getBoundingClientRect(); this.tipEl.style.opacity = 1;
        this.tipEl.style.left = Math.min(innerWidth - this.tipEl.offsetWidth - 8, Math.max(8, r.left + r.width / 2 - this.tipEl.offsetWidth / 2)) + "px";
        this.tipEl.style.top = (r.bottom + 8 + this.tipEl.offsetHeight > innerHeight ? r.top - this.tipEl.offsetHeight - 8 : r.bottom + 8) + "px";
      }, 350);
    };
    document.addEventListener("pointerover", this.onTip, true);
  }
}

function openDirector(node) {
  const m = node.kkdManifest || node.properties?.kuba_director_manifest;   // the full one of this session, else the saved one
  if (!m) { note("run the workflow once, then open the director - it needs the node's images"); return; }
  if (Director.current) Director.current.close();
  Director.current = new Director(node, m);
  Director.current.open();
}
window.kubakubDirector = () => Director.current;     // the open window (automated UI tests, the browser console)

function hideWidget(w) {
  if (!w) return;
  w.hidden = true; w.computeSize = () => [0, -4];
  if (w.element) w.element.style.display = "none";
  if (w.inputEl) w.inputEl.style.display = "none";
}

app.registerExtension({
  name: "kubakub.director",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "KUBA_Director") return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      hideWidget(this.widgets?.find(w => w.name === "document"));
      const btn = this.addWidget("button", "open director", null, () => openDirector(this));
      btn.serialize = false;                     // a button has no value to save in the workflow
      this.properties = this.properties || {};
      return r;
    };
    const configured = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = configured?.apply(this, arguments);
      hideWidget(this.widgets?.find(w => w.name === "document"));
      return r;
    };
    const executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (msg) {
      const r = executed?.apply(this, arguments);
      const m = msg?.kuba_director?.[0];
      if (m) {
        this.kkdManifest = m;                    // not saved: it lists this computer's LoRA folder
        this.properties = this.properties || {};
        // the copy that travels with the workflow has no file listing (the LoRA list comes back with the next run)
        this.properties.kuba_director_manifest = m.diffusion ? { ...m, diffusion: { ...m.diffusion, loras: [] } } : m;
      }
      return r;
    };
  },
});
