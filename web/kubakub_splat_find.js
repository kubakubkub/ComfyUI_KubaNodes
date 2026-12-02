// kubakub splat flight: finds the floor of a splat and a place inside it, from the splats of the live view (12 floats
// each, see splat.preview_bytes). T = upright(level), the rows of the matrix from the file's world to the level
// one. No imports, so tests/test_splat.py can run this file on its own. The same splat always gives the same answer.

const STEP = 12, BUDGET = 2500000;                    // BUDGET = points at most in one go (bounds the memory)
const dice = (seed = 1) => () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
const quantile = (sorted, q) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];

// about `most` points on the solid splats, in the level world; a splat gives more than one point when it is wider than
// `cell` (0 = always one), spread over its own size, so a wall of few large splats has no holes
function points(data, T, most, cell = 0) {
  const n = Math.floor(data.length / STEP), skip = Math.max(1, Math.floor(n / most)), out = [], rnd = dice(7);
  const bell = () => rnd() + rnd() + rnd() + rnd() - 2;                      // about -1.2 .. 1.2
  const want = j => { const w = cell ? Math.sqrt(Math.max(0, data[j + 4] + data[j + 7] + data[j + 9])) / cell : 0; return w > 0.5 ? Math.min(1024, 16 * w * w) : 1; };
  let all = 0;
  for (let i = 0; i < n; i += skip) if (data[i * STEP + 3] >= 0.5) all += want(i * STEP);
  const part = Math.min(1, BUDGET / Math.max(1, all));
  for (let i = 0; i < n; i += skip) {
    const j = i * STEP; if (!(data[j + 3] >= 0.5)) continue;
    const xx = data[j + 4], xy = data[j + 5], xz = data[j + 6], yy = data[j + 7], yz = data[j + 8], zz = data[j + 9];
    const times = Math.max(1, Math.ceil(want(j) * part));
    const a = Math.sqrt(Math.max(xx, 1e-12)), b = xy / a, c = xz / a, d = Math.sqrt(Math.max(yy - b * b, 1e-12)), e = (yz - b * c) / d, f = Math.sqrt(Math.max(zz - c * c - e * e, 0));
    for (let k = 0; k < times; k++) {
      const u = times > 1 ? bell() * 1.7 : 0, v = times > 1 ? bell() * 1.7 : 0, w = times > 1 ? bell() * 1.7 : 0;
      const x = data[j] + a * u, y = data[j + 1] + b * u + d * v, z = data[j + 2] + c * u + e * v + f * w;
      for (const r of T) out.push(r[0] * x + r[1] * y + r[2] * z);
    }
  }
  return out;
}

function box(P) {                                     // without the outer 2 % on every side
  const lo = [], hi = [];
  for (let c = 0; c < 3; c++) { const v = []; for (let i = c; i < P.length; i += 3) v.push(P[i]); v.sort((a, b) => a - b); lo.push(quantile(v, 0.02)); hi.push(quantile(v, 0.98)); }
  return [lo, hi];
}

// the level (degrees around x and z) that makes the floor flat, or null. The floor = the plane with the most points,
// within 50 degrees of flat as it stands now, with nearly nothing under it.
export function findFloor(data, T) {
  const P = points(data, T, 20000), n = P.length / 3; if (n < 200) return null;
  const [lo, hi] = box(P), size = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), thick = 0.0025 * size, rnd = dice(3);
  const pick = () => Math.floor(rnd() * n) * 3, count = (u, h) => {
    let on = 0, under = 0;
    for (let i = 0; i < P.length; i += 3) { const d = P[i] * u[0] + P[i + 1] * u[1] + P[i + 2] * u[2] - h; if (d < -4 * thick) under++; else if (Math.abs(d) < thick) on++; }
    return [on, under];
  };
  let best = 0, up = null, at = 0;
  for (let k = 0; k < 2000; k++) {
    const a = pick(), b = pick(), c = pick();
    const p = [0, 1, 2].map(i => P[b + i] - P[a + i]), q = [0, 1, 2].map(i => P[c + i] - P[a + i]);
    let u = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
    const l = Math.hypot(...u) * (u[1] < 0 ? -1 : 1); if (Math.abs(l) < 1e-9 * size * size) continue;
    u = u.map(v => v / l); if (u[1] < Math.cos(50 * Math.PI / 180)) continue;
    const h = P[a] * u[0] + P[a + 1] * u[1] + P[a + 2] * u[2], [on, under] = count(u, h);
    if (on > best && under < 0.08 * n) { best = on; up = u; at = h; }
  }
  if (!up || best < 0.03 * n) return null;
  for (let turn = 0; turn < 3; turn++) {                                      // the best plane through its points: y = a x + b z + c
    let sx = 0, sy = 0, sz = 0; const on = [];
    for (let i = 0; i < P.length; i += 3) if (Math.abs(P[i] * up[0] + P[i + 1] * up[1] + P[i + 2] * up[2] - at) < thick) { on.push(i); sx += P[i]; sy += P[i + 1]; sz += P[i + 2]; }
    const m = on.length; if (m < 10) return null;
    sx /= m; sy /= m; sz /= m;
    let xx = 0, xz = 0, zz = 0, xy = 0, zy = 0;
    for (const i of on) { const x = P[i] - sx, y = P[i + 1] - sy, z = P[i + 2] - sz; xx += x * x; xz += x * z; zz += z * z; xy += x * y; zy += z * y; }
    const det = xx * zz - xz * xz; if (!(det > 1e-9 * xx * zz)) return null;
    const a = (xy * zz - zy * xz) / det, b = (zy * xx - xy * xz) / det, l = Math.hypot(a, 1, b);
    up = [-a / l, 1 / l, -b / l]; at = sx * up[0] + sy * up[1] + sz * up[2];
  }
  const w = [0, 1, 2].map(i => T[0][i] * up[0] + T[1][i] * up[1] + T[2][i] * up[2]);      // the floor's up in the file's world
  const deg = 180 / Math.PI;
  return [Math.atan2(-w[2], w[1]) * deg, Math.atan2(w[0], Math.hypot(w[1], w[2])) * deg].map(v => +v.toFixed(1) + 0);
}

// a camera inside (level world), looking along the longest free way, or null. Inside = an open place that meets
// something in nearly every direction; of those the one with the most room around it. Where less than 8 % of the
// splat's box is inside, it is a hollow thing (a statue) and not a place.
export function findInside(data, T, N = 40) {
  let P = points(data, T, 60000); if (P.length < 600) return null;
  const [lo, hi] = box(P), cell = Math.max(...hi.map((v, i) => v - lo[i])) / N; if (!(cell > 0)) return null;
  P = points(data, T, 400000, cell);
  const dim = hi.map((v, i) => Math.max(1, Math.ceil((v - lo[i]) / cell)) + 2), org = lo.map(v => v - cell);       // one empty cell around it
  const id = (x, y, z) => (z * dim[1] + y) * dim[0] + x, hits = new Uint16Array(dim[0] * dim[1] * dim[2]);
  for (let i = 0; i < P.length; i += 3) {
    const c = [0, 1, 2].map(k => Math.floor((P[i + k] - org[k]) / cell));
    if (c.every((v, k) => v >= 0 && v < dim[k])) { const k = id(...c); if (hits[k] < 65535) hits[k]++; }
  }
  const full = [...hits].filter(v => v).sort((a, b) => a - b), need = Math.max(2, quantile(full, 0.5) * 0.15);       // thin haze is not a wall
  const dirs = [];
  for (let x = -1; x < 2; x++) for (let y = -1; y < 2; y++) for (let z = -1; z < 2; z++) if (x || y || z) dirs.push([x, y, z, Math.hypot(x, y, z)]);
  const ray = (x, y, z, d) => {                                               // how far it is free (cells), below 0 = it leaves the splat
    for (let k = 1; ; k++) {
      const a = x + d[0] * k, b = y + d[1] * k, c = z + d[2] * k;
      if (a < 0 || b < 0 || c < 0 || a >= dim[0] || b >= dim[1] || c >= dim[2]) return -k * d[3];
      if (hits[id(a, b, c)] >= need) return k * d[3];
    }
  };
  let best = 0, at = null, inside = 0;
  for (let z = 1; z < dim[2] - 1; z++) for (let y = 1; y < dim[1] - 1; y++) for (let x = 1; x < dim[0] - 1; x++) {
    if (hits[id(x, y, z)] >= need) continue;
    let open = 0, room = Infinity, sum = 0;
    for (const d of dirs) { const r = ray(x, y, z, d); if (r < 0 && ++open > 4) break; room = Math.min(room, Math.abs(r)); sum += Math.abs(r); }
    if (open > 4 || room < 2) continue;
    inside++;
    const score = room + 0.01 * sum / dirs.length - 0.2 * open;
    if (score > best) { best = score; at = [x, y, z]; }
  }
  if (!at || inside < 0.08 * (dim[0] - 2) * (dim[1] - 2) * (dim[2] - 2)) return null;
  let far = 0, look = dirs[0];
  for (const d of dirs) if (!d[1]) { const r = ray(...at, d); if (r > far) { far = r; look = d; } }                // along the floor, and not out
  return { p: at.map((v, k) => +(org[k] + (v + 0.5) * cell).toFixed(5)), yaw: +(Math.atan2(look[0], -look[2]) * 180 / Math.PI).toFixed(2), pitch: 0 };
}
