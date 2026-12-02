// The camera path of kubakub splat flight, the same formulas as kubakub/splat.py (path, steadied, ramp, replay,
// axes, upright, relevel, pose, first_view, own_views, views_of, recording_of, level_of): keep both in step (tests/test_splat.py compares them). No imports, so the test can run this file on its own.

export const MAX_VIEWS = 64, MAX_KEYS = 600;
export const MAX_HOLD = 0.9;                                 // the holds take at most this part of the flight
const COLS = [0, 1, 2, 3, 4];                         // x, y, z, yaw, pitch
const cam = k => ({ p: [k[0], k[1], k[2]], yaw: k[3], pitch: k[4] });

function slopes(h, d) {                               // PCHIP: the curve never leaves the range of the two views around it
  const n = d.length + 1;
  if (n === 2) return [d[0], d[0]];
  const m = new Array(n).fill(0);
  for (let i = 1; i < n - 1; i++) if (d[i - 1] * d[i] > 0) {
    const a = 2 * h[i] + h[i - 1], b = h[i] + 2 * h[i - 1];
    m[i] = (a + b) / (a / d[i - 1] + b / d[i]);
  }
  const end = (h0, h1, d0, d1) => { const s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    return s * d0 <= 0 ? 0 : d0 * d1 < 0 && Math.abs(s) > 3 * Math.abs(d0) ? 3 * d0 : s; };
  m[0] = end(h[0], h[1], d[0], d[1]);
  m[n - 1] = end(h[n - 2], h[n - 3], d[n - 2], d[n - 3]);
  return m;
}

function unwrap(K) {                                  // the yaw of every row the short way round from the one before
  for (let i = 1; i < K.length; i++) { const t = K[i][3] - K[i - 1][3] + 180; K[i][3] = K[i - 1][3] + (((t % 360) + 360) % 360) - 180; }
  return K;
}

function curve(u, K, soft) {                          // x (0..1) => the camera on the curve through the rows of K at the times u
  const h = u.slice(1).map((v, i) => v - u[i]);
  const m = COLS.map(c => slopes(h, h.map((w, i) => (K[i + 1][c] - K[i][c]) / w)));
  if (soft) for (const c of m) c[0] = c[c.length - 1] = 0;
  return x => {
    let lo = 0, hi = h.length - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (u[mid] <= x) lo = mid; else hi = mid - 1; }
    const i = lo, s = (x - u[i]) / h[i], s2 = s * s, s3 = s2 * s;
    return cam(COLS.map(c => (2 * s3 - 3 * s2 + 1) * K[i][c] + (s3 - 2 * s2 + s) * h[i] * m[c][i]
      + (3 * s2 - 2 * s3) * K[i + 1][c] + (s3 - s2) * h[i] * m[c][i + 1]));
  };
}

const num = (v, d = 0, lo = -1e6, hi = 1e6) => {        // as splat._num
  const x = typeof v === "number" || typeof v === "boolean" ? +v : typeof v === "string" && v.trim() ? Number(v) : NaN;
  return Number.isFinite(x) ? Math.min(hi, Math.max(lo, x)) : d;
};
const isDict = v => !!v && typeof v === "object" && !Array.isArray(v);

// the node's plan (the views widget) -> {views, path: {keys, seconds, steady} or null, use, level}; read with the same
// limits as the render (splat.views_of, recording_of, level_of); the path is kept also when the views are used
export function readPlan(text) {
  let v = null; try { v = typeof text === "string" && text.trim() ? JSON.parse(text) : null; } catch { v = null; }
  const raw = Array.isArray(v) ? v : isDict(v) ? v.views : null, r = isDict(v) ? v.path : null;
  const views = (Array.isArray(raw) ? raw : []).filter(x => isDict(x) && Array.isArray(x.p) && x.p.length === 3).map(x => {
    const hold = num(x.hold, 0, 0, 30), pace = num(x.pace, 1, 0.25, 4);
    return { p: x.p.map(c => num(c)), yaw: num(x.yaw), pitch: num(x.pitch, 0, -89, 89), ...(hold ? { hold } : {}), ...(pace !== 1 ? { pace } : {}) };
  }).slice(0, MAX_VIEWS);
  const keys = (isDict(r) && Array.isArray(r.keys) ? r.keys.slice(0, MAX_KEYS) : []).filter(k => Array.isArray(k) && k.length === 5)
    .map(k => [...k.slice(0, 4).map(c => num(c)), num(k[4], 0, -89, 89)]);
  const path = keys.length > 1 ? { keys, seconds: num(r.seconds, 5, 0.1, 120), steady: num(r.steady, 0.3, 0, 2) } : null;
  const l = isDict(v) ? v.level : null, level = Array.isArray(l) && l.length === 2 ? l.map(x => num(x, 0, -180, 180)) : [0, 0];
  return { views, path, use: path && v.use === "recorded" ? "recorded" : "views", level };
}

// views [{p: [x, y, z], yaw, pitch, hold, pace}] -> a function (0..1 of the flight) => the camera there; its .times =
// when (0..1) the flight comes to each view
export function flight(views, ease = "smooth", size = 1, seconds = 5) {
  const K = unwrap(views.map(v => [...v.p, v.yaw, v.pitch])), rows = [K[0]], parts = [], at = [];
  views.forEach((v, i) => {
    if (i) {
      const a = K[i - 1], b = K[i];
      const w = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / Math.max(size, 1e-6) + Math.hypot(b[3] - a[3], b[4] - a[4]) / 180;
      if (w > 1e-6) { rows.push(b); parts.push([false, w / (v.pace || 1)]); }
    }
    at.push(rows.length - 1);
    if (v.hold > 0) {
      if (parts.length && parts[parts.length - 1][0]) parts[parts.length - 1][1] += v.hold;
      else { rows.push(rows[rows.length - 1]); parts.push([true, v.hold]); }
    }
  });
  const sum = hold => parts.reduce((s, [h, w]) => s + (h === hold ? w : 0), 0), way = sum(false), wait = sum(true);
  let fn;
  if (way <= 0) { fn = () => cam(rows[0]); fn.times = at.map(() => 0); return fn; }
  const share = Math.min(wait / Math.max(seconds, 1e-6), MAX_HOLD);
  let u = [0];
  for (const [hold, w] of parts) u.push(u[u.length - 1] + (hold ? w / wait * share : w / way * (1 - share)));
  const end = u[u.length - 1]; u = u.map(v => v / end);
  const c = curve(u, rows, ease === "smooth");
  fn = a => c(Math.min(1, Math.max(0, a)));
  fn.times = at.map(i => u[i]);
  return fn;
}

function steadied(keys, seconds, steady) {            // without the shake of the hand; the first and last key stay
  const K = unwrap(keys.map(k => [...k])), n = K.length, sigma = steady / seconds * (n - 1);
  if (sigma < 0.05) return K;
  const r = Math.min(n - 1, Math.ceil(3 * sigma)), w = [];
  for (let j = -r; j <= r; j++) w.push(Math.exp(-0.5 * (j / sigma) ** 2));
  const sum = w.reduce((a, b) => a + b, 0);
  const val = (i, c) => (i < 0 ? 2 * K[0][c] - K[-i][c] : i > n - 1 ? 2 * K[n - 1][c] - K[2 * (n - 1) - i][c] : K[i][c]);
  return K.map((_, i) => COLS.map(c => { let s = 0; for (let j = -r; j <= r; j++) s += w[j + r] * val(i + j, c); return s / sum; }));
}

function ramp(a, r = 0.1) {                           // a soft start and stop, an even speed between
  a = Math.min(1, Math.max(0, a)); const v = 1 / (1 - r);
  return a < r ? v * a * a / (2 * r) : a > 1 - r ? 1 - v * (1 - a) ** 2 / (2 * r) : v * (a - r / 2);
}

// a recorded flight {keys: [[x, y, z, yaw, pitch], ...] evenly spaced in time, seconds, steady} -> (0..1) => the camera
export function recorded(rec, ease = "smooth") {
  const K = steadied(rec.keys, rec.seconds, rec.steady), c = curve(K.map((_, i) => i / (K.length - 1)), K, false);
  return a => c(ease === "smooth" ? ramp(a) : Math.min(1, Math.max(0, a)));
}

// [right, up, forward] in the world; yaw > 0 turns right, pitch > 0 looks up
export function axes(cam) {
  const y = cam.yaw * Math.PI / 180, p = cam.pitch * Math.PI / 180;
  const f = [Math.sin(y) * Math.cos(p), Math.sin(p), -Math.cos(y) * Math.cos(p)], r = [Math.cos(y), 0, Math.sin(y)];
  return [r, [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]], f];
}

// level = [degrees around x, around z]: the rows of the matrix from the file's world to the level one
export function upright(level) {
  const a = level[0] * Math.PI / 180, b = level[1] * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
  return [[cb, -sb * ca, sb * sa], [sb, cb * ca, -cb * sa], [0, sa, ca]];
}
const turn = (T, v) => T.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
const back = (T, v) => [0, 1, 2].map(i => T[0][i] * v[0] + T[1][i] * v[1] + T[2][i] * v[2]);

// the same place and direction in the world of another level (a roll is lost); hold and pace stay
export function relevel(cam, old, now) {
  const A = upright(old), B = upright(now), go = v => turn(B, back(A, v)), f = go(axes(cam)[2]), deg = 180 / Math.PI;
  return { ...cam, p: go(cam.p), yaw: Math.atan2(f[0], -f[2]) * deg, pitch: Math.max(-89, Math.min(89, Math.asin(Math.max(-1, Math.min(1, f[1]))) * deg)) };
}

// the whole splat from the front; first and size are the render's for level 0 (splat.first_view)
export function whole({ first, size }, level) {
  const q = turn(upright(level), [first.p[0], first.p[1], first.p[2] - 1.3 * size]);
  return { p: [q[0], q[1], q[2] + 1.3 * size], yaw: 0, pitch: 0 };
}

// no view saved: the render's own flight (meta.sample = meta.views are that flight, else slowly towards the splat)
export function ownViews(meta, level) {
  if (meta.sample) return meta.views.map(v => relevel(v, [0, 0], level));
  const v = whole(meta, level);
  return [v, { ...v, p: [v.p[0], v.p[1], v.p[2] - 0.5 * meta.size] }];
}

// [position, right, up, forward] of a camera of the level world, in the file's world
export function pose(cam, level) {
  const T = upright(level);
  return [back(T, cam.p), ...axes(cam).map(v => back(T, v))];
}
