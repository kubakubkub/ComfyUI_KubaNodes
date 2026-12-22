// kubakub pointclouder on the node: the cloud live in WebGL2, from the frames, depth (and field / tracks) of the last
// run. Drag = look around, Shift-drag = move, wheel = nearer; 'start = view' / 'end = view' set the camera move,
// 'see the move' plays it. The look lives in the hidden 'look' widget (JSON, = kubakub/pointcloud.py look()).
// Every point is drawn from its index alone (gl_VertexID): grid, pcg hash, depth, motion - the same formulas as
// pointcloud.points(), so the render is what plays here. Plain ES module, no build step, no network.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { inputSource, isOld, nodeWide, oldNote } from "./kubakub_panel.js";
import { LAV, ORANGE, PALETTE, delaunayEdges, esc, frameURL, hexOr, hideWidget, like, mstEdges, numOr, renderWithSavers, stop, tidyRows, viewURL } from "./kubakub_track.js";
import { CAM_KEYS, basis, cameraAt, curvesOf, forceField, gridSize, gridUV, morphAt, project, rankPerm, regionKinds, trackEdges, trackWorld, trailStride,
  BANDS, BLINK, ROW, CLOSED, CURL_SCALE, CURL_SPEED, CURVE_KINDS, FLOW_STEPS, FINE, LUMA, MAX_CURVE_PTS, MAX_CURVES, MAX_TRACKED, REGION_KINDS, TRAIL_STEPS, WAVES, WHERE } from "./kubakub_pointcloud_math.js";

const HERE = new URL(".", import.meta.url).href;
const MAX_POINT = 64, RING = 14;                 // = pointcloud.MAX_POINT, RING
const COLOURS = ["true", "mono", "tint", "negative"], BLENDS = ["glow", "ink", "solid"];   // = pointcloud.COLOURS, BLENDS (uniform = index)
const EASES = ["smooth", "linear", "still"], LINES = ["off", "within", "network", "tree"];

// ------------------------------------------------------------------------------------------ shaders
// the shared part of both programs: every point at a time, = pointcloud.points() (keep in step)
const COMMON = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D; precision highp sampler2D;
uniform sampler2D uColA, uDepA, uColB, uDepB, uField, uForceTex;
uniform usampler2D uPerm;
uniform int uGW, uGH, uColour, uHasField, uMorphOn, uFlip, uHasForces, uHasCurl, uStride, uWhere, uNTrk, uBlend;
uniform float uJitter, uDepth, uFarCut, uSize, uOpacity, uT, uDrift, uBreathe, uWind, uCurl, uPush, uScan, uS, uSwarm, uAspect, uOutAspect, uH, uMaxPoint;
uniform float uForce, uReach, uLevel, uLow, uHigh, uBeat, uSBurst, uSSwell, uSSparkle, uSMotion, uTrail, uTrailOp;
uniform float uFlow, uSwirl, uLife, uFlowing, uShiver, uDropout, uRows, uSSpec, uSSweep, uSShiver, uSFill;
uniform float uBands[${BANDS}];
uniform vec2 uTrk[${MAX_TRACKED}];
uniform vec3 uTintA, uTintB, uCamC, uCamR, uCamU, uCamF;
out vec3 vCol; out float vA; out float vSize;
uint pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
// = pointcloud.blink: 0..1 of point i in the blink step t
float blink(uint i, uint t) { return float(pcg(i * 1664525u + t * 1013904223u)) / 4294967295.0; }
float rnd(uint i, uint k) { return float(pcg(i * 8u + k)) / 4294967295.0; }
vec2 gridUV(uint i) { uint gw = uint(uGW); float gx = float(i % gw), gy = float(i / gw);
  return vec2((gx + 0.5 + (rnd(i, 0u) - 0.5) * uJitter) / float(uGW), (gy + 0.5 + (rnd(i, 1u) - 0.5) * uJitter) / float(uGH)); }
float depthAt(sampler2D t, vec2 uv) { float d = texture(t, uv).r; return uFlip == 1 ? 1.0 - d : d; }
float distOf(float d) { return 1.0 + uDepth * 2.0 * (1.0 - d); }
vec2 rowAt(vec2 uv) { if (uRows <= 0.0) return uv; float vr = (floor(uv.y * float(uGH) / ${ROW}.0) + 0.5) * ${ROW}.0 / float(uGH); return vec2(uv.x, uv.y + (vr - uv.y) * uRows); }
vec3 placeAt(vec2 uv, float d) { float di = distOf(d); return vec3((uv.x - 0.5) * uAspect * di, (0.5 - uv.y) * di, -di); }
vec3 dirOf(uint i) { vec3 q = vec3(rnd(i, 5u) - 0.5, rnd(i, 6u) - 0.5, rnd(i, 7u) - 0.5); return q / (length(q) + 1e-6); }
// = pointcloud.swirl: the curl of a stream function of a few waves (picture heights a second, y down; vz near)
vec2 swirl(vec2 q, float t, float sp, out float vz) {
  float K = 6.2831853 / uSwirl; vec2 v = vec2(0.0); vz = 0.0;
  ${WAVES.map(([ang, f, a, w]) => `{ float g = (${Math.cos(ang).toFixed(9)} * q.x + ${Math.sin(ang).toFixed(9)} * q.y) * (${f.toFixed(4)} * K) + ${w.toFixed(4)} * t + ${(3.7 * ang).toFixed(6)};
    float cs = cos(g) * ${(a * f / WAVES.reduce((s, x) => s + x[2] * x[1], 0)).toFixed(9)}; v += vec2(cs * ${Math.sin(ang).toFixed(9)}, -cs * ${Math.cos(ang).toFixed(9)}); vz += sin(g) * ${(a / WAVES.reduce((s, x) => s + x[2], 0)).toFixed(9)}; }`).join("\n  ")}
  vz *= sp * 0.5; return v * sp;
}
// = pointcloud.forces_at: the force field of the curves and regions (vx, vy, curl, near), made by forceField()
vec4 forcesAt(vec2 q) { return texture(uForceTex, vec2(q.x / uAspect, q.y)); }
// = pointcloud.zone: where the flow and the beat act
float zoneAt(vec2 q) {
  if (uWhere == 1) return uHasField == 1 ? clamp(texture(uField, vec2(q.x / uAspect, q.y)).r, 0.0, 1.0) : 0.0;
  if (uWhere == 3) return uHasForces == 1 ? clamp(forcesAt(q).a, 0.0, 1.0) : 0.0;
  if (uWhere == 2) { float w = 0.0;
    for (int n = 0; n < ${MAX_TRACKED}; n++) { if (n >= uNTrk) break;
      float e = clamp(1.0 - length(q - vec2(uTrk[n].x * uAspect, uTrk[n].y)) / uReach, 0.0, 1.0); w = max(w, e * e * (3.0 - 2.0 * e)); }
    return w; }
  return 1.0;
}
bool cloudPoint(uint i, float tt, out vec3 P, out vec3 c, out float dist, out float fade) {
  vec2 uv = gridUV(i);
  c = texture(uColA, uv).rgb; float d = depthAt(uDepA, uv);
  dist = distOf(d);
  P = placeAt(rowAt(uv), d);                         // = pointcloud: scan lines
  if (uMorphOn == 1 && uS > 0.0) {
    uint j = texelFetch(uPerm, ivec2(int(i % uint(uGW)), int(i / uint(uGW))), 0).r;
    vec2 uv2 = gridUV(j); vec3 c2 = texture(uColB, uv2).rgb; float d2 = depthAt(uDepB, uv2);
    float dist2 = distOf(d2); vec3 P2 = placeAt(rowAt(uv2), d2);
    P = P + (P2 - P) * uS; c = c + (c2 - c) * uS; d = d + (d2 - d) * uS; dist = dist + (dist2 - dist) * uS;
    P += dirOf(i) * (uSwarm * sin(3.14159265 * uS) * 0.1 * dist);
  }
  float r2 = rnd(i, 2u), r3 = rnd(i, 3u), r4 = rnd(i, 4u), tau = 6.2831853, m = 1.0 + uSMotion * uLevel;
  float cell = 1.0 / float(uGH);    // = pointcloud.points: each point on its own in point spacings, neighbours together in the height
  bool alive = true; fade = 1.0;
  vec3 ray = P / max(length(P), 1e-6);              // = pointcloud.points: the line of sight, the fine motion
  if (uShiver > 0.0) { float fq = 2.0 + 5.0 * r4, sv = 0.6 * sin(tau * (fq * tt + r2)) + 0.4 * sin(tau * (1.7 * fq * tt + r3));
    P += ray * (uShiver * 2.0 * cell * dist * (1.0 + uSShiver * uHigh) * sv); }
  if (uDropout > 0.0 && blink(i, uint(int(floor(tt * ${BLINK.toFixed(1)} + r2 * 7.0)))) < uDropout * (1.0 - uSFill * uLevel)) alive = false;
  if (uDrift > 0.0) P += vec3(sin(0.8 * tt + tau * r2), sin(0.7 * tt + tau * r3), sin(0.6 * tt + tau * r4)) * (uDrift * 4.0 * cell * m * dist);
  if (uBreathe > 0.0) P *= 1.0 + uBreathe * 0.025 * m * sin(1.6 * tt - d * 6.0);
  if (uWind > 0.0) { P.x += uWind * m * dist * 0.02 * sin(1.3 * tt + uv.y * 9.0 + uv.x * 2.0);
                     P.y += uWind * m * dist * 0.007 * sin(1.7 * tt + uv.x * 7.0 + uv.y * 3.0); }
  if (uCurl > 0.0) { float ph = tau * (0.5 + 0.5 * sin(5.3 * uv.x + 3.1 * sin(4.1 * uv.y))), w = 0.9 * tt;
                     P += vec3(cos(w + ph) + 0.45 * cos(2.7 * w + 1.7 * ph), sin(w + ph) + 0.45 * sin(2.7 * w + 1.7 * ph), 0.5 * sin(0.6 * w + 2.0 * ph)) * (uCurl * 0.008 * m * dist); }
  bool forcesOn = uHasForces == 1;
  if ((uFlow > 0.0 || forcesOn) && uFlowing > 0.0 && r3 < uFlowing) {   // = pointcloud.flow_path: born at its place, it flows, fades, is born again
    float cyc = tt / uLife + r4, life = floor(cyc), age = (cyc - life) * uLife, born = tt - age, h = uLife / float(${FLOW_STEPS});
    vec2 q0 = vec2(uv.x * uAspect, uv.y), q = q0; float z = 0.0;
    for (int k = 0; k < ${FLOW_STEPS}; k++) { float dt = clamp(age - float(k) * h, 0.0, h); if (dt <= 0.0) break;
      vec2 mv = vec2(0.0); float mz = 0.0, near = 0.0;
      if (forcesOn) { vec4 F = forcesAt(q); mv = F.rg * uForce; near = F.a;
        if (uHasCurl == 1) { float cz; vec2 cv = swirl(q * ${CURL_SCALE.toFixed(4)}, born + float(k) * h, ${CURL_SPEED.toFixed(4)} * uForce, cz); mv += F.b * cv; mz = F.b * cz; } }
      if (uFlow > 0.0) { float vz; vec2 v = swirl(q, born + float(k) * h, uFlow * 0.35, vz); float w = uWhere == 3 ? clamp(near, 0.0, 1.0) : zoneAt(q); mv += v * w; mz += vz * w; }
      q += mv * dt; z += mz * dt; }
    float near0 = forcesOn ? forcesAt(q0).a : 0.0;
    float a = age / uLife, w0 = uFlow > 0.0 ? (uWhere == 3 ? clamp(near0, 0.0, 1.0) : zoneAt(q0)) : 0.0;
    if (forcesOn) w0 = max(w0, near0);
    fade = 1.0 - clamp(w0, 0.0, 1.0) * (1.0 - smoothstep(0.0, 0.08, a) * (1.0 - smoothstep(0.55, 1.0, a)));
    alive = floor(uT / uLife + r4) == life;           // a trail's earlier point of another life is not drawn
    P += vec3(q.x - q0.x, q0.y - q.y, z) * dist; }
  if (uHasField == 1 && uPush > 0.0) { float f = texture(uField, uv).r; P += dirOf(i) * (uPush * f * 0.3 * dist * (0.4 + r2)); }
  if (uSSwell > 0.0 && uLow > 0.0) P *= 1.0 + uSSwell * 0.06 * uLow;
  if (uSBurst > 0.0 && uBeat > 0.0) { vec2 q = vec2(uv.x * uAspect, uv.y); float b = uSBurst * uBeat * uBeat * uBeat * zoneAt(q), vz;   // = pointcloud.points: where the forces act, pop + a kick along the swirls
    vec2 v = swirl(q, tt, 0.35, vz); vec3 k3 = vec3(v.x, -v.y, vz); k3 = k3 / (length(k3) + 1e-6) * (0.6 + 0.4 * r2);
    P += (vec3((uv.x - 0.5) * uAspect, 0.5 - uv.y, 0.5 * d) * 0.06 + k3 * 0.05) * (b * dist); }
  if (uSSpec > 0.0) { float x = clamp(d, 0.0, 1.0) * float(${BANDS - 1}); int b0 = clamp(int(floor(x)), 0, ${BANDS - 2});
    float e = uBands[b0] + (uBands[b0 + 1] - uBands[b0]) * (x - float(b0));
    P -= ray * (uSSpec * e * e * 0.05 * dist); c = c + (1.0 - clamp(c, 0.0, 1.0)) * min(uSSpec * e * e * 0.35, 1.0); }
  if (uSSweep > 0.0 && uBeat > 0.05) { float w = max(0.0, 1.0 - abs(d - uBeat) / 0.035) * uSSweep;
    c = c + (1.0 - clamp(c, 0.0, 1.0)) * min(w * 0.7, 1.0); P -= ray * (w * 0.012 * dist); }
  c = clamp(c, 0.0, 1.0);
  float lum = dot(c, vec3(${LUMA.join(", ")}));
  if (uColour == 1) c = vec3(lum); else if (uColour == 2) c = uTintA + (uTintB - uTintA) * lum; else if (uColour == 3) c = 1.0 - c;
  if (uScan > 0.0) { float sc = 1.0 - fract(tt * 0.25); float w = max(0.0, 1.0 - abs(d - sc) / 0.04) * uScan;
                     c = c + (1.0 - c) * min(w * 0.8, 1.0); P += dirOf(i) * (w * 0.02 * dist); }
  if (uSSparkle > 0.0 && uHigh > 0.0) c = c + (1.0 - c) * clamp((fract(r2 + r3) - (1.0 - uSSparkle * uHigh * 0.3)) / 0.02, 0.0, 1.0);
  return alive && d >= uFarCut;
}
vec4 clipOf(vec3 P, out float z) { vec3 q = P - uCamC; z = dot(q, uCamF);
  return vec4(dot(q, uCamR) / (max(z, 1e-6) * 0.5 * uOutAspect), dot(q, uCamU) / (max(z, 1e-6) * 0.5), clamp(z / 50.0, 0.0, 1.0) * 2.0 - 1.0, 1.0); }
`;
const VS = COMMON + `
void main() {
  vec3 P, c; float dist, z, fade;
  bool alive = cloudPoint(uint(gl_VertexID), uT, P, c, dist, fade);
  vec4 g = clipOf(P, z); vCol = c;
  if (!alive || z <= 0.05 || fade <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vA = 0.0; vSize = 0.0; return; }
  gl_Position = g;
  float px = uSize * (uH / float(uGH)) * dist / z;
  vA = min(1.0, uOpacity * px * px) * fade;
  // = pointcloud.splat: a point smaller than FINE pixels is a soft 2 px sprite sharing its light by where it falls
  if (px < ${FINE} && uBlend != 2) { vSize = -1.0; gl_PointSize = 2.0; } else { vSize = clamp(px, 1.0, uMaxPoint); gl_PointSize = vSize; }
}`;
// the trails: TRAIL_STEPS straight pieces per chosen point, its way over the last uTrail (time) - pointcloud.trail_lines.
// vSize carries 'this end is alive and in front': a piece with one dead end is discarded whole (the value is < 1 all
// along it), as the render leaves such a piece out
const VS_LINES = COMMON + `
void main() {
  int S = ${TRAIL_STEPS}, e = gl_VertexID % (2 * S), seg = e / 2, k = seg + e % 2;
  uint b = uint(gl_VertexID / (2 * S)), i = uStride > 1 ? min(b * uint(uStride) + uint(floor(rnd(b, 3u) * float(uStride))), uint(uGW * uGH - 1)) : b;   // = pointcloud.trail_points
  vec3 P, c, P0, c0; float dist, z, f0, f;
  cloudPoint(i, uT, P0, c0, dist, f0);
  bool alive = cloudPoint(i, uT - uTrail * float(k) / float(S), P, c, dist, f);
  gl_Position = clipOf(P, z); vCol = c0;
  vSize = alive && z > 0.05 ? 1.0 : 0.0;
  vA = uTrailOp * min(uOpacity, 1.0) * (1.0 - float(seg) / float(S)) * f0;
}`;
const FS = `#version 300 es
precision highp float; precision highp int;
in vec3 vCol; in float vA; in float vSize; uniform int uBlend; out vec4 o;
void main() {
  float a = vA;
  if (vSize < 0.0) { vec2 q = abs(gl_PointCoord - 0.5) * 2.0; a *= max(0.0, 1.0 - q.x) * max(0.0, 1.0 - q.y); }
  else if (vSize >= 2.5) { float r = length(gl_PointCoord - 0.5) * 2.0; if (r > 1.0) discard; a *= 1.0 - smoothstep(0.6, 1.0, r); }
  if (uBlend == 0) o = vec4(vCol * a, 1.0); else if (uBlend == 1) o = vec4(1.0 - a * (1.0 - vCol), 1.0); else o = vec4(vCol, 1.0);
}`;
const FS_LINES = `#version 300 es
precision highp float; precision highp int;
in vec3 vCol; in float vA; in float vSize; uniform int uBlend; out vec4 o;
void main() {
  if (vSize < 0.999) discard;
  if (uBlend == 0) o = vec4(vCol * vA, 1.0); else if (uBlend == 1) o = vec4(1.0 - vA * (1.0 - vCol), 1.0); else o = vec4(vCol, vA);
}`;

// ------------------------------------------------------------------------------------------ UI helpers
let styled_ = false;
function style() {
  if (styled_) return; styled_ = true;
  const s = document.createElement("style");
  s.textContent = `
@font-face{font-family:"Hanken Grotesk KKD";src:url("${HERE}fonts/HankenGrotesk-latin-var.woff2") format("woff2");font-weight:200 800;font-display:swap}
.kkp{display:flex;flex-direction:column;gap:5px;width:100%;height:100%;font-family:"Hanken Grotesk KKD",system-ui,sans-serif;font-size:11px;color:rgba(255,255,255,.85);text-transform:lowercase;box-sizing:border-box}
.kkp-stage{flex:1;min-height:320px;position:relative;background:#0b0b0c;border-radius:6px;overflow:hidden;cursor:grab}
.kkp-stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;outline:none}
.kkp-stage .msg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;text-align:center;padding:16px;color:rgba(255,255,255,.55);pointer-events:none}
.kkp-row{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
.kkp-row:has(>.kv){flex-wrap:nowrap;align-items:flex-start}
.kkp-row>.k{color:rgba(255,255,255,.45);min-width:62px;flex:none;line-height:18px}
.kkp-row>.kv{display:flex;flex-wrap:wrap;gap:4px;align-items:center;flex:1;min-width:0}
.kkp-row input[type=range], .kkp-row .kv input[type=range]{flex:1;min-width:60px;max-width:170px;accent-color:${ORANGE}}
.kkp-row input[type=color]{width:22px;height:18px;border:none;padding:0;background:none;cursor:pointer}
.kkp-row .v{min-width:36px;color:rgba(255,255,255,.6);font-variant-numeric:tabular-nums}
.kkp-row .time{min-width:70px;color:rgba(255,255,255,.6);font-variant-numeric:tabular-nums;text-align:right}
.kkp button{font:inherit;text-transform:lowercase;border:1px solid rgba(255,255,255,.14);background:#1d1b20;color:rgba(255,255,255,.8);border-radius:999px;padding:1px 8px;cursor:pointer;line-height:16px}
.kkp button:hover{border-color:${ORANGE};color:#fff}
.kkp button[aria-pressed=true]{background:${LAV};border-color:${LAV};color:#141414}
.kkp button.act{border-color:${ORANGE};color:${ORANGE}}
.kkp button.sw{width:16px;height:16px;padding:0;border-radius:50%}
.kkp-hint{color:rgba(255,255,255,.5);min-height:14px}
.kkp-panel{display:flex;flex-direction:column;gap:3px;overflow:auto;max-height:40%}
.kkp-sec{display:flex;flex-direction:column;gap:3px}
.kkp-panel h4{margin:2px 0 0;font-size:11px;font-weight:700;color:#fff;letter-spacing:.04em;cursor:pointer;user-select:none}
.kkp-panel h4:hover{color:${ORANGE}}`;
  document.head.appendChild(s);
}
const hex01 = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
const clone = o => JSON.parse(JSON.stringify(o));
const setIn = (o, path, fn) => { const ks = path.split("."); for (const k of ks.slice(0, -1)) o = o[k] ||= {}; const k = ks[ks.length - 1]; o[k] = fn(o[k]); };

let DEFAULTS = null;                                  // = pointcloud.DEFAULT_LOOK, from the node file
async function defaults() {
  if (DEFAULTS) return DEFAULTS;
  try { DEFAULTS = await (await api.fetchApi("/kubakub/pointcloud/defaults")).json(); } catch { DEFAULTS = null; }
  return DEFAULTS;
}
function merged(raw, def) {                           // the look on the widget over the defaults (pointcloud.look() clamps on the server)
  const out = clone(def || {}); let j = {};
  try { j = raw ? JSON.parse(raw) : {}; } catch { j = {}; }
  if (!j || typeof j !== "object" || Array.isArray(j)) j = {};
  for (const [k, v] of Object.entries(j)) {            // every value takes the kind of its default: the look can come from anyone
    if (!def) { out[k] = v; continue; }                // no defaults (the server did not answer): as it is, the rows escape
    if (!Object.hasOwn(out, k)) continue;
    if (k === "tint") { if (Array.isArray(v) && v.length === 2) out.tint = out.tint.map((d, i) => hexOr(v[i], d)); }
    else if (k === "regions") out.regions = v && typeof v === "object" && !Array.isArray(v) ? v : null;       // names -> kinds, checked by regionKinds()
    else if (k === "camera") { out.camera = like(out.camera, v);
      out.camera.path = out.camera.path.filter(p => Array.isArray(p) && p.length === 6 && p.every(x => numOr(x) !== undefined)); }
    else if (k !== "curves") out[k] = like(out[k], v);
  }
  out.curves = curvesOf({ curves: j.curves, forces: j.forces }); delete out.forces;       // older looks, read once as pointcloud.look() does
  if (out.where === "arrows") out.where = "forces";
  return out;
}

// ------------------------------------------------------------------------------------------ images of the last run
class Frames {
  constructor(onLoad) { this.onLoad = onLoad; this.cache = new Map(); }
  img(side, i) {
    if (!side) return null; i = Math.min(Math.max(0, i), side.n - 1);
    const key = side.subfolder + "|" + i; let im = this.cache.get(key);
    if (!im) { im = new Image(); im.crossOrigin = "anonymous"; im.onload = () => this.onLoad(); im.src = frameURL(side, i); this.cache.set(key, im);
      if (this.cache.size > 600) this.cache.delete(this.cache.keys().next().value); }
    return im.complete && im.naturalWidth ? im : null;
  }
}

// ------------------------------------------------------------------------------------------ the GL view
class Cloud {
  constructor(canvas) {
    this.cv = canvas;
    const gl = this.gl = canvas.getContext("webgl2", { antialias: false, alpha: false, premultipliedAlpha: false, preserveDrawingBuffer: true });
    if (!gl) { this.err = "this browser has no WebGL2"; return; }
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const program = (vs, fs) => {
      const p = gl.createProgram();
      gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      const loc = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
      for (let k = 0; k < n; k++) { const u = gl.getActiveUniform(p, k); loc[u.name.replace(/\[0\]$/, "")] = gl.getUniformLocation(p, u.name); }
      return { p, loc };
    };
    this.points = program(VS, FS);
    try { this.lines = program(VS_LINES, FS_LINES); } catch (e) { this.lines = null; console.error("[kubakub pointclouder] trails:", e); }   // the points still play
    this.vao = gl.createVertexArray();
    this.tex = {}; this.uploaded = {};
    for (const [name, unit] of [["uColA", 0], ["uDepA", 1], ["uColB", 2], ["uDepB", 3], ["uField", 4]]) { this.tex[name] = this.texture(); this.tex[name].unit = unit; this.blank(name); }
    this.forceTex = this.texture(); this.forceKey = null;
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 1, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array(4));
    this.permTex = gl.createTexture(); this.permKey = null;
    gl.bindTexture(gl.TEXTURE_2D, this.permTex); this.nearest();
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32UI, 1, 1, 0, gl.RED_INTEGER, gl.UNSIGNED_INT, new Uint32Array([0]));
    this.maxPoint = Math.min(MAX_POINT, gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE)[1] || MAX_POINT);
  }
  nearest() { const gl = this.gl; for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v); }
  texture() { const gl = this.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t; }
  blank(name) { const gl = this.gl; gl.bindTexture(gl.TEXTURE_2D, this.tex[name]); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255])); this.uploaded[name] = null; }
  put(name, img, key) {                              // an image into a texture (only when it is another one)
    if (!img || this.uploaded[name] === key) return; const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.tex[name]); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img); this.uploaded[name] = key;
  }
  forces(ff, key) {                                  // the force field (forceField()) as a half float texture
    if (this.forceKey === key) return; const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.forceTex); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, ff.fw, ff.fh, 0, gl.RGBA, gl.FLOAT, ff.data); this.forceKey = key;
  }
  perm(data, gw, gh, key) {
    if (this.permKey === key) return; const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.permTex); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32UI, gw, gh, 0, gl.RED_INTEGER, gl.UNSIGNED_INT, data); this.permKey = key;
  }
  uniforms(prog, u) {
    const gl = this.gl, L = prog.loc;
    gl.useProgram(prog.p);
    for (const [name, t] of Object.entries(this.tex)) gl.uniform1i(L[name], t.unit);
    gl.uniform1i(L.uPerm, 5); gl.uniform1i(L.uForceTex, 6);
    for (const k of ["uGW", "uGH", "uColour", "uHasField", "uMorphOn", "uFlip", "uHasForces", "uHasCurl", "uStride", "uWhere", "uNTrk"]) gl.uniform1i(L[k], u[k] | 0);
    gl.uniform1i(L.uBlend, u.blend);
    for (const k of ["uJitter", "uDepth", "uFarCut", "uSize", "uOpacity", "uT", "uDrift", "uBreathe", "uWind", "uCurl", "uPush", "uScan", "uS", "uSwarm",
      "uAspect", "uOutAspect", "uH", "uForce", "uReach", "uLevel", "uLow", "uHigh", "uBeat", "uSBurst", "uSSwell", "uSSparkle", "uSMotion", "uTrail", "uTrailOp", "uFlow", "uSwirl", "uLife", "uFlowing", "uShiver", "uDropout", "uRows", "uSSpec", "uSSweep", "uSShiver", "uSFill"]) gl.uniform1f(L[k], u[k] || 0);
    if (L.uBands) gl.uniform1fv(L.uBands, u.uBands);
    gl.uniform1f(L.uMaxPoint, this.maxPoint);
    if (L.uTrk) gl.uniform2fv(L.uTrk, u.uTrk);
    for (const k of ["uTintA", "uTintB", "uCamC", "uCamR", "uCamU", "uCamF"]) gl.uniform3fv(L[k], u[k]);
  }
  draw(u, view) {                                    // u = uniforms, view = [x, y, w, h] of the picture in the canvas
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.cv.width, this.cv.height);
    const bg = u.blend === 1 ? 1 : 0; gl.clearColor(bg, bg, bg, 1); gl.clearDepth(1); gl.disable(gl.SCISSOR_TEST);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.viewport(view[0], this.cv.height - view[1] - view[3], view[2], view[3]);
    gl.bindVertexArray(this.vao);
    for (const t of Object.values(this.tex)) { gl.activeTexture(gl.TEXTURE0 + t.unit); gl.bindTexture(gl.TEXTURE_2D, t); }
    gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, this.permTex);
    gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, this.forceTex);
    this.uniforms(this.points, u);
    if (u.blend === 0) { gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_COLOR); gl.disable(gl.DEPTH_TEST); }
    else if (u.blend === 1) { gl.enable(gl.BLEND); gl.blendFunc(gl.ZERO, gl.SRC_COLOR); gl.disable(gl.DEPTH_TEST); }
    else { gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); }
    gl.drawArrays(gl.POINTS, 0, u.uGW * u.uGH);
    if (this.lines && u.uTrail > 0 && u.uTrailOp > 0) {             // the trails over the points (on solid: alpha over, like the render)
      this.uniforms(this.lines, u);
      if (u.blend === 2) { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.disable(gl.DEPTH_TEST); }
      const n = Math.ceil(u.uGW * u.uGH / Math.max(1, u.uStride));
      gl.drawArrays(gl.LINES, 0, n * 2 * TRAIL_STEPS);
    }
    gl.bindVertexArray(null);
  }
}

// brightness of every point of a picture (for the morph): the picture at grid size, each point's pixel
let uvGrid = null;                                     // the grid places of every point, for one grid
function gridPlaces(gw, gh, jitter) {
  const key = `${gw}|${gh}|${jitter}`; if (uvGrid?.key === key) return uvGrid;
  const n = gw * gh, u = new Float32Array(n), v = new Float32Array(n);
  for (let i = 0; i < n; i++) [u[i], v[i]] = gridUV(i, gw, gh, jitter);
  return (uvGrid = { key, u, v });
}
export const fieldFrame = (m, f) => Math.min(m.mode === "video" && m.field.n <= m.n ? f % m.n : f, m.field.n - 1);   // = nodes_pointcloud.py: the field starts again with a looped video
function pointLum(img, gw, gh, jitter) {
  const c = document.createElement("canvas"); c.width = img.naturalWidth; c.height = img.naturalHeight;
  const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0);
  const px = g.getImageData(0, 0, c.width, c.height).data, { u, v } = gridPlaces(gw, gh, jitter), out = new Float32Array(gw * gh);
  for (let i = 0; i < out.length; i++) {
    const x = Math.min(c.width - 1, Math.max(0, Math.floor(u[i] * c.width))), y = Math.min(c.height - 1, Math.max(0, Math.floor(v[i] * c.height))), o = (y * c.width + x) * 4;
    out[i] = (px[o] * LUMA[0] + px[o + 1] * LUMA[1] + px[o + 2] * LUMA[2]) / 255;
  }
  return out;
}

// the forces' words on the node
const KIND_LABEL = { off: "off", wind: "wind", attract: "attract", repel: "repel", "curl+": "curl +", "curl-": "curl −" };
const KIND_TIP = { wind: "the points near it stream along it, the way you drew it", attract: "the points near it are pulled onto it",
  repel: "the points near it are pushed away from it", "curl+": "the points near it turn round it anticlockwise, with small eddies (a loop: round its middle)",
  "curl-": "the points near it turn round it clockwise, with small eddies (a loop: round its middle)" };
const REGION_TIP = { off: "this group does nothing", attract: "the flowing points near these regions stream into them and gather there",
  repel: "the flowing points leave these regions and keep away", "curl+": "the flowing points turn round each region anticlockwise",
  "curl-": "the flowing points turn round each region clockwise" };
// the regions' basis (pointcloud.region_basis, written by the node as one PNG: the groups one under the other, each
// two cells wide) -> { file, names, default, q: [Uint8Array (fh * fw * 6)] }
async function regionBasis(R) {
  try {
    const im = new Image(); im.crossOrigin = "anonymous"; im.src = viewURL(R.basis); await im.decode();
    const c = document.createElement("canvas"); c.width = im.naturalWidth; c.height = im.naturalHeight;
    const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(im, 0, 0);
    const px = g.getImageData(0, 0, c.width, c.height).data, { fw, fh } = R, q = [];
    for (let n = 0; n < R.names.length; n++) {
      const a = new Uint8Array(fw * fh * 6);
      for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) for (let k = 0; k < 6; k++) {
        const o = ((n * fh + y) * 2 * fw + x + (k < 3 ? 0 : fw)) * 4 + (k % 3); a[(y * fw + x) * 6 + k] = px[o]; }
      q.push(a);
    }
    return { file: R.basis.filename, names: R.names, default: R.default, q };
  } catch (e) { console.error("[kubakub pointclouder] regions:", e); return null; }
}

// ------------------------------------------------------------------------------------------ the node
function cloudUI(node) {
  style();
  const el = document.createElement("div"); el.className = "kkp"; tidyRows(el);
  el.innerHTML = `<div class="kkp-stage"><canvas data-gl></canvas><canvas data-ov></canvas><div class="msg">run the node once (queue) - then the cloud plays here: drag to look around, shift-drag to move, wheel to go nearer</div></div>
<div class="kkp-row"><button data-play>play</button><input type="range" data-scrub min="0" max="0" step="1" value="0" style="max-width:none"><span class="time"></span></div>
<div class="kkp-row" data-camrow></div>
<div class="kkp-row" data-presets></div>
<div class="kkp-hint"></div>
<div class="kkp-row"><button data-all title="Unfold or fold every setting below">settings ▾</button><span style="flex:1"></span><button data-render class="act" title="Render the cloud at full size, and whatever saves it after this node (Create Video, Save ...); nothing else in the workflow runs">render</button></div>
<div class="kkp-panel"></div>`;
  stop(el);
  const stage = el.querySelector(".kkp-stage"), cvGL = el.querySelector("[data-gl]"), cvOv = el.querySelector("[data-ov]"), msg = el.querySelector(".msg");
  const hint = el.querySelector(".kkp-hint"), panel = el.querySelector(".kkp-panel"), camrow = el.querySelector("[data-camrow]"), presets = el.querySelector("[data-presets]");
  const scrub = el.querySelector("[data-scrub]"), timeEl = el.querySelector(".time"), playBtn = el.querySelector("[data-play]"), allBtn = el.querySelector("[data-all]");
  const ov = cvOv.getContext("2d");
  const W_ = n => node.widgets?.find(w => w.name === n);
  const st = { meta: null, def: null, f: 0, bands: new Float32Array(BANDS), playing: false, free: null, follow: true, tracks: null, perms: new Map(), lums: new Map(), view: [0, 0, 1, 1],
    rec: null, drawing: false, stroke: null, kind: "wind", reg: null, ff: null, audio: null, hear: true };
  let cloud = null;
  const makeCloud = () => { try { cloud = new Cloud(cvGL); if (cloud.err) { msg.textContent = cloud.err; cloud = null; } }
    catch (e) { console.error("[kubakub pointclouder]", e); msg.textContent = "the live view could not start (WebGL2): " + e.message; cloud = null; } };
  makeCloud();
  // the browser drops a WebGL view when the graphics card is too busy (a depth model running, very many points):
  // say so, and start again when it comes back
  cvGL.addEventListener("webglcontextlost", e => { e.preventDefault(); cloud = null; st.lost = true; paint(); });
  cvGL.addEventListener("webglcontextrestored", () => { st.lost = false; makeCloud(); paint(); });
  let asked = false;
  const frames = new Frames(() => { if (st.playing || asked) return; asked = true; requestAnimationFrame(() => { asked = false; paint(); }); });
  let lookKey = null, lookVal = null;
  const getLook = () => { const raw = W_("look")?.value || ""; if (raw !== lookKey || lookVal?.def !== st.def) { lookKey = raw; lookVal = { def: st.def, lk: merged(raw, st.def) }; } return lookVal.lk; };          // read only: changes go through a copy (setLook)
  function setLook(fn) {
    const lk = clone(getLook()); fn(lk); const w = W_("look"); if (w) { w.value = JSON.stringify(lk); w.callback?.(w.value); }
    node.setDirtyCanvas?.(true, true); buildCam(); buildPanel(); paint();
  }
  const setPath = (path, val) => setLook(lk => setIn(lk, path, () => val));

  // ---- time, sound and camera
  const nOut = () => st.meta?.n_out || 1, fps = () => st.meta?.fps || 24;
  const STILL = { yaw: 0, pitch: 0, dolly: 0, x: 0, y: 0 };
  const camNow = lk => st.free && !st.follow ? st.free : cameraAt(lk.camera, nOut() > 1 ? st.f / (nOut() - 1) : 0, st.f / fps());
  const heard = () => { const s = st.meta?.sound; if (!s) return null; const f = Math.min(st.f, (s.level?.length || 1) - 1);
    return { level: s.level[f] || 0, low: s.low[f] || 0, high: s.high[f] || 0, beat: s.beat[f] || 0, bands: s.bands?.[f] || null }; };
  function layout() {
    const d = Math.min(devicePixelRatio || 1, 2), w = Math.max(10, Math.round(stage.clientWidth * d)), h = Math.max(10, Math.round(stage.clientHeight * d));
    for (const c of [cvGL, cvOv]) if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const asp = st.meta ? st.meta.W / st.meta.H : 16 / 9;
    let vw = w, vh = Math.round(w / asp); if (vh > h) { vh = h; vw = Math.round(h * asp); }
    st.view = [Math.round((w - vw) / 2), Math.round((h - vh) / 2), vw, vh];
  }
  function paint() {                                 // any error shows on the node (and in the console), never a silent black view
    try { paintNow(); }
    catch (e) { console.error("[kubakub pointclouder]", e); hint.textContent = "the live view stopped: " + (e?.message || e); }
  }
  function paintNow() {
    if (!el.isConnected) return;
    layout(); ov.clearRect(0, 0, cvOv.width, cvOv.height);
    const m = st.meta; msg.style.display = m && cloud ? "none" : "flex";
    if (st.lost) msg.textContent = "the graphics card dropped the live view (busy, or very many points): it comes back by itself - lower 'points' if it happens again";
    timeEl.textContent = `${(st.f / fps()).toFixed(2)} / ${(nOut() / fps()).toFixed(2)} s`;
    if (!m || !cloud) return;
    const lk = getLook(), t = st.f / fps(), [gw, gh] = gridSize(lk.density, m.W, m.H);
    let src = 0, k = 0, s = 0;
    if (m.mode === "video") src = st.f % m.n; else [k, s] = morphAt(t, m.T, m.K);
    const a = m.mode === "video" ? src : k;
    const ca = frames.img(m.colour, a), da = frames.img(m.depth, a);
    if (!ca || !da) { hint.textContent = "loading the frames…"; return; }
    cloud.put("uColA", ca, m.colour.subfolder + a); cloud.put("uDepA", da, m.depth.subfolder + a);
    let morphOn = 0;
    if (s > 0) {
      const cb = frames.img(m.colour, k + 1), db = frames.img(m.depth, k + 1);
      if (cb && db) {
        const key = `${m.colour.subfolder}|${k}|${gw}|${gh}|${lk.jitter}`;
        let perm = st.perms.get(key);
        const lum = j => { const lkey = `${m.colour.subfolder}|${j}|${gw}|${gh}|${lk.jitter}`; let l = st.lums.get(lkey);
          if (!l) { l = pointLum(frames.img(m.colour, j), gw, gh, lk.jitter); st.lums.set(lkey, l); if (st.lums.size > 8) st.lums.delete(st.lums.keys().next().value); } return l; };
        if (!perm) { perm = rankPerm(lum(k), lum(k + 1)); st.perms.set(key, perm); if (st.perms.size > 6) st.perms.delete(st.perms.keys().next().value); }
        cloud.put("uColB", cb, m.colour.subfolder + (k + 1)); cloud.put("uDepB", db, m.depth.subfolder + (k + 1)); cloud.perm(perm, gw, gh, key); morphOn = 1;
      }
    }
    let hasField = 0;
    if (m.field) { const j = fieldFrame(m, st.f), fi = frames.img(m.field, j); if (fi) { cloud.put("uField", fi, m.field.subfolder + j); hasField = 1; } }
    if (m.mode === "video" && m.n > 1) for (let j = 1; j <= 8; j++) { frames.img(m.colour, (src + j) % m.n); frames.img(m.depth, (src + j) % m.n); }
    if (st.rec && st.playing) st.rec.keys.push([nOut() > 1 ? st.f / (nOut() - 1) : 0, ...CAM_KEYS.map(k2 => round(st.free[k2]))]);
    const cam = st.drawing ? STILL : camNow(lk), B = basis(cam, lk.depth), vw = st.view[2], vh = st.view[3];
    const flip = m.depth_from === "node" && lk.near !== m.near ? 1 : 0;
    const sn = heard(), so = lk.sound, ff = lk.force > 0 ? fieldNow(lk) : null;   // strength 0 = no forces (= pointcloud.force_field)
    st.bands.fill(0); if (sn?.bands) st.bands.set(sn.bands);
    if (ff) cloud.forces(ff.ff, ff.key);
    const tf = st.tracks?.frames?.length ? (m.mode === "pictures" ? st.f % st.tracks.frames.length : Math.min(st.f % m.n, st.tracks.frames.length - 1)) : -1;
    const trk = (tf >= 0 ? st.tracks.frames[tf] || [] : []).slice(0, MAX_TRACKED), TK = new Float32Array(2 * MAX_TRACKED);
    trk.forEach((p, n) => TK.set([p[1], p[2]], n * 2));
    cloud.draw({ uGW: gw, uGH: gh, uColour: COLOURS.indexOf(lk.colour), uHasField: hasField, uMorphOn: morphOn, uFlip: flip,
      blend: BLENDS.indexOf(lk.blend), uJitter: lk.jitter, uDepth: lk.depth, uFarCut: lk.far_cut,
      uSize: lk.size * (sn ? 1 + so.size * sn.level : 1), uOpacity: lk.opacity,
      uT: t * lk.speed, uDrift: lk.drift, uBreathe: lk.breathe, uWind: lk.wind, uCurl: lk.curl, uPush: lk.push, uScan: lk.scan, uS: morphOn ? s : 0, uSwarm: lk.swarm,
      uHasForces: ff ? 1 : 0, uHasCurl: ff?.ff.curly ? 1 : 0, uForce: lk.force, uReach: lk.reach,
      uLevel: sn?.level, uLow: sn?.low, uHigh: sn?.high, uBeat: sn?.beat, uSBurst: so.burst, uSSwell: so.swell, uSSparkle: so.sparkle, uSMotion: so.motion,
      uTrail: lk.trails * lk.speed, uTrailOp: lk.trail_opacity, uStride: trailStride(lk.trail_share),
      uShiver: lk.shiver, uDropout: lk.dropout, uRows: lk.rows,
      uSSpec: sn ? so.spectrum : 0, uSSweep: sn ? so.sweep : 0, uSShiver: so.shiver, uSFill: so.fill, uBands: st.bands,
      uFlow: lk.flow, uSwirl: lk.swirl, uLife: lk.life, uFlowing: lk.flowing, uWhere: Math.max(0, WHERE.indexOf(lk.where)), uNTrk: trk.length, uTrk: TK,
      uAspect: m.W / m.H, uOutAspect: vw / vh, uH: vh, uTintA: hex01(lk.tint[0]), uTintB: hex01(lk.tint[1]),
      uCamC: B[0], uCamR: B[1], uCamU: B[2], uCamF: B[3] }, st.view);
    if (tf >= 0) drawTracks(lk, B, tf);
    if (st.drawing) drawCurves(lk, ff);
    hint.textContent = st.rec ? "recording: drag (and the wheel) to steer the camera - it records until the end of the clip (record again stops it)"
      : st.drawing ? `draw: drag a curve on the picture - ${KIND_TIP[st.kind]} (up to ${MAX_CURVES}; a curve that ends where it began is a loop) · done = back to the move`
      : `${(gw * gh).toLocaleString()} points · ${m.mode === "video" ? `video, ${m.n} frames` : m.K > 1 ? `${m.K} pictures that morph` : "a picture"}`
      + (m.depth_from === "light" ? " · no depth connected: a relief from the brightness" : m.depth_from === "sample" ? " · the sample facade" : "")
      + (lk.camera.path?.length ? " · your recorded move" : "")
      + (st.follow ? " · the camera move" : " · your view (start = view / end = view keep it)");
  }
  function drawTracks(lk, B, tf) {
    const pts = st.tracks.frames[tf] || [], m = st.meta, [vx, vy, vw, vh] = st.view, tl = lk.tracks, asp = m.W / m.H;
    if (!pts.length) return;
    const xy = pts.map(p => { const q = project(trackWorld(p, asp, lk.depth), B, vw, vh); return q[2] > 0.05 ? [vx + q[0], vy + q[1]] : null; });
    const unit = vh / 1080, lw = Math.max(1, Math.round(1.2 * unit));
    ov.save(); ov.globalAlpha = tl.opacity; ov.strokeStyle = tl.colour; ov.lineWidth = lw;
    ov.beginPath(); ov.rect(vx, vy, vw, vh); ov.clip();
    ov.beginPath();
    for (const [a, b] of trackEdges(pts, tl, asp, delaunayEdges, mstEdges)) if (xy[a] && xy[b]) { ov.moveTo(...xy[a]); ov.lineTo(...xy[b]); }
    ov.stroke();
    if (tl.marks) { ov.beginPath(); for (const q of xy) if (q) { ov.moveTo(q[0] + RING * tl.size * unit, q[1]); ov.arc(q[0], q[1], RING * tl.size * unit, 0, Math.PI * 2); } ov.stroke(); }
    ov.restore();
  }
  // the force field of the curves and regions, made again only when they change (= pointcloud.force_field)
  function fieldNow(lk) {
    const m = st.meta, reg = st.reg?.file === m?.regions?.basis?.filename ? st.reg : null;
    const key = JSON.stringify([lk.curves, regionKinds(lk, reg), lk.reach, m.W / m.H, reg?.file || ""]);
    if (st.ff?.key !== key) st.ff = { key, ff: forceField(lk, m.W / m.H, reg), shown: null };
    return st.ff.ff ? st.ff : null;
  }
  function drawCurves(lk, ff) {                      // the forces, on the picture's own view (the camera holds there while drawing)
    const [vx, vy, vw, vh] = st.view, d = Math.min(devicePixelRatio || 1, 2);
    if (ff) {                                          // where they act, lit faintly
      if (!ff.shown) { const { fw, fh, data } = ff.ff, c = document.createElement("canvas"); c.width = fw; c.height = fh;
        const g = c.getContext("2d"), im = g.createImageData(fw, fh);
        for (let o = 0; o < fw * fh; o++) { im.data.set([241, 138, 88, Math.round(Math.min(1, data[o * 4 + 3]) * 70)], o * 4); }
        g.putImageData(im, 0, 0); ff.shown = c; }
      ov.drawImage(ff.shown, vx, vy, vw, vh);
    }
    const list = [...lk.curves, ...(st.stroke?.length > 1 ? [{ kind: st.kind, pts: st.stroke }] : [])];
    ov.save(); ov.lineCap = "round"; ov.lineJoin = "round";
    for (const c of list) {
      const P = c.pts.map(p => [vx + p[0] * vw, vy + p[1] * vh]), n = P.length;
      ov.strokeStyle = c.kind === "repel" ? LAV : ORANGE; ov.lineWidth = 2 * d; ov.setLineDash(c.kind.startsWith("curl") ? [6 * d, 4 * d] : []);
      ov.beginPath(); P.forEach((p, k) => k ? ov.lineTo(...p) : ov.moveTo(...p)); ov.stroke(); ov.setLineDash([]);
      const [x1, y1] = P[n - 1], [x0, y0] = P[Math.max(0, n - 3)], ang = Math.atan2(y1 - y0, x1 - x0), hd = 12 * d;
      if (c.kind === "wind") { ov.beginPath(); ov.moveTo(x1, y1); ov.lineTo(x1 - hd * Math.cos(ang - 0.45), y1 - hd * Math.sin(ang - 0.45));
        ov.moveTo(x1, y1); ov.lineTo(x1 - hd * Math.cos(ang + 0.45), y1 - hd * Math.sin(ang + 0.45)); ov.stroke(); }
      ov.fillStyle = ov.strokeStyle; ov.font = `${11 * d}px "Hanken Grotesk KKD", sans-serif`;
      ov.fillText(KIND_LABEL[c.kind], P[0][0] + 6 * d, P[0][1] - 6 * d);
    }
    ov.restore();
  }

  // ---- playing (with the sound when there is one: then the sound is the clock)
  function soundOn() { return st.audio && st.hear && st.meta?.audio; }
  function play(on = !st.playing) {
    st.playing = on && nOut() > 1; playBtn.textContent = st.playing ? "pause" : "play"; playBtn.setAttribute("aria-pressed", st.playing);
    if (!st.playing) { st.audio?.pause(); if (st.rec) finishRec(); return; }
    if (soundOn()) { st.audio.currentTime = st.f / fps(); st.audio.play().catch(() => {}); }
    const run = st.run = (st.run || 0) + 1;            // a new play ends the loop before it (no two loops at once)
    let prev = performance.now(), acc = 0;
    const step = now => { if (run !== st.run) return; if (!st.playing || !el.isConnected) { st.audio?.pause(); return; }
      let f = st.f;
      if (soundOn() && !st.audio.paused) f = Math.floor(st.audio.currentTime * fps());
      else { acc += (now - prev) / 1000 * fps(); if (acc >= 1) { f = st.f + Math.floor(acc); acc %= 1; } }
      prev = now;
      if (f !== st.f) {
        if (f >= nOut()) {                            // the end of the clip: a recording ends, else it loops
          if (st.rec) { st.f = nOut() - 1; paint(); finishRec(); return; }
          f %= nOut(); if (soundOn()) { st.audio.currentTime = f / fps(); st.audio.play().catch(() => {}); }
        }
        st.f = f; scrub.value = st.f; paint();
      }
      requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }
  playBtn.addEventListener("click", () => play());
  scrub.addEventListener("input", () => { st.f = +scrub.value; if (st.playing && soundOn()) st.audio.currentTime = st.f / fps(); paint(); });

  // ---- recording the camera: drag while it plays, the path is kept in the look
  function startRec() {
    const lk = getLook();
    st.free = { ...(st.free && !st.follow ? st.free : cameraAt({ ...lk.camera, shake: 0 }, 0)) }; st.follow = false; st.drawing = false;
    st.rec = { keys: [] }; st.f = 0; scrub.value = 0; buildCam(); play(true);
  }
  function finishRec() {
    const keys = st.rec?.keys || []; st.rec = null;
    if (keys.length < 2) { buildCam(); paint(); return; }
    const last = keys[keys.length - 1]; if (last[0] < 1) keys.push([1, ...last.slice(1)]);
    const path = keys.length <= 600 ? keys : Array.from({ length: 600 }, (_, k) => keys[Math.round(k * (keys.length - 1) / 599)]);   // = pointcloud.look()
    st.follow = true; st.free = null;
    play(false); setPath("camera.path", path);
  }

  // ---- looking around / drawing curves
  let drag = null;
  const toPic = e => { const r = cvOv.getBoundingClientRect(), [vx, vy, vw, vh] = st.view;
    return [((e.clientX - r.left) * cvOv.width / r.width - vx) / vw, ((e.clientY - r.top) * cvOv.height / r.height - vy) / vh]; };
  cvOv.addEventListener("pointerdown", e => { if (!st.meta) return; e.preventDefault(); e.stopPropagation(); cvOv.setPointerCapture(e.pointerId);
    if (st.drawing) { st.stroke = [toPic(e)]; drag = { stroke: true }; return; }
    const lk = getLook(); if (st.follow) { st.free = { ...camNow(lk) }; st.follow = false; buildCam(); }
    drag = { x: e.clientX, y: e.clientY, cam: { ...st.free }, pan: e.shiftKey || e.button === 1 || e.button === 2 }; stage.style.cursor = "grabbing"; });
  cvOv.addEventListener("pointermove", e => { if (!drag) return; e.stopPropagation();
    if (drag.stroke) { const p = toPic(e), q = st.stroke[st.stroke.length - 1]; if (Math.hypot(p[0] - q[0], p[1] - q[1]) > 0.004) { st.stroke.push(p); paint(); } return; }
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y, h = Math.max(50, stage.clientHeight);
    if (drag.pan) { st.free.x = drag.cam.x - dx / h; st.free.y = drag.cam.y + dy / h; }
    else { st.free.yaw = Math.max(-180, Math.min(180, drag.cam.yaw + dx * 0.25)); st.free.pitch = Math.max(-89, Math.min(89, drag.cam.pitch - dy * 0.25)); }
    if (!st.playing) paint(); });
  const end = e => { if (!drag) return;
    if (drag.stroke) { const pts = smoothStroke(st.stroke); st.stroke = null;
      if (pts.length >= 2) setLook(lk => { lk.curves = [...lk.curves, { kind: st.kind, pts }].slice(-MAX_CURVES); }); else paint(); }
    drag = null; stage.style.cursor = ""; try { cvOv.releasePointerCapture(e.pointerId); } catch { /* gone */ } };
  cvOv.addEventListener("pointerup", end); cvOv.addEventListener("pointercancel", end);
  cvOv.addEventListener("contextmenu", e => e.preventDefault());
  cvOv.addEventListener("wheel", e => { if (!st.meta || st.drawing) return; e.preventDefault(); e.stopPropagation();
    const lk = getLook(); if (st.follow) { st.free = { ...camNow(lk) }; st.follow = false; buildCam(); }
    st.free.dolly = Math.max(-3, Math.min(0.95, st.free.dolly - e.deltaY * 0.0008)); if (!st.playing) paint(); }, { passive: false });

  // a drawn stroke -> at most MAX_CURVE_PTS points evenly along it (a loop is closed exactly), = pointcloud.look()
  function smoothStroke(raw) {
    const len = [0]; for (let k = 1; k < raw.length; k++) len.push(len[k - 1] + Math.hypot(raw[k][0] - raw[k - 1][0], raw[k][1] - raw[k - 1][1]));
    const L = len[len.length - 1]; if (L < 0.02) return [];
    const n = Math.min(MAX_CURVE_PTS, Math.max(2, Math.ceil(L / 0.015) + 1)), out = [];
    for (let k = 0, j = 0; k < n; k++) { const at = L * k / (n - 1); while (j < len.length - 2 && len[j + 1] < at) j++;
      const f = (at - len[j]) / Math.max(len[j + 1] - len[j], 1e-9);
      out.push([0, 1].map(c => round(Math.min(1.5, Math.max(-0.5, raw[j][c] + (raw[j + 1][c] - raw[j][c]) * f))))); }
    const aspect = st.meta ? st.meta.W / st.meta.H : 1;
    if (n >= 4 && Math.hypot((out[0][0] - out[n - 1][0]) * aspect, out[0][1] - out[n - 1][1]) < CLOSED * 1.5) out[n - 1] = [...out[0]];
    return out;
  }

  // ---- the camera: the move, presets, record
  const round = v => Math.round(v * 1000) / 1000;
  const PRESETS = {
    "push in": [v => v, v => ({ ...v, dolly: Math.min(0.9, v.dolly + 0.45) }), "The camera goes towards the picture"],
    "pull out": [v => ({ ...v, dolly: Math.min(0.9, v.dolly + 0.45) }), v => v, "The camera goes back from the picture"],
    "pan": [v => ({ ...v, x: v.x - 0.25 }), v => ({ ...v, x: v.x + 0.25 }), "The camera slides sideways, left to right"],
    "tilt": [v => ({ ...v, pitch: v.pitch + 10 }), v => ({ ...v, pitch: v.pitch - 10 }), "The camera turns from above to below"],
    "orbit": [v => ({ ...v, yaw: v.yaw - 25 }), v => ({ ...v, yaw: v.yaw + 25 }), "The camera goes round the cloud"],
    "crane": [v => ({ ...v, y: v.y - 0.2, pitch: v.pitch + 6 }), v => ({ ...v, y: v.y + 0.25, pitch: v.pitch - 8 }), "The camera rises and looks down"],
  };
  function buildCam() {
    const lk = getLook(), rec = lk.camera.path?.length;
    camrow.innerHTML = `<span class="k">camera</span><button data-cam="follow" aria-pressed="${st.follow}" title="The camera goes from start to end over the render">see the move</button>`
      + `<button data-cam="start" title="The move starts from the view you see">start = view</button><button data-cam="end" title="The move ends at the view you see">end = view</button>`
      + `<button data-cam="reset" title="Back to the picture's own view">picture view</button>`
      + EASES.map(o => `<button data-ease="${o}" aria-pressed="${!rec && lk.camera.ease === o}">${o}</button>`).join("");
    presets.innerHTML = `<span class="k">moves</span>` + Object.entries(PRESETS).map(([k, p]) => `<button data-preset="${k}" title="${p[2]}, from the view you see">${k}</button>`).join("")
      + `<button data-hand aria-pressed="${lk.camera.shake > 0}" title="A little shake, like a camera in the hand (on top of any move)">handheld</button>`
      + (lk.camera.shake > 0 ? `<input type="range" data-shake min="0.05" max="2" step="0.05" value="${esc(lk.camera.shake)}" title="How much it shakes" style="max-width:70px">` : "")
      + `<button data-rec class="${st.rec ? "act" : ""}" aria-pressed="${!!st.rec}" title="Plays the clip and records how you drag and scroll on the picture; that is the camera move then">${st.rec ? "■ stop" : "● record"}</button>`
      + (rec ? `<button data-forget title="Forget the recorded move (back to start → end)">forget the recording</button>` : "");
  }
  camrow.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; e.stopPropagation(); const lk = getLook();
    if (b.dataset.ease) return setLook(l => { l.camera.ease = b.dataset.ease; l.camera.path = []; });
    const c = b.dataset.cam;
    st.drawing = false;
    if (c === "follow") { st.follow = true; st.free = null; }
    else if (c === "reset") { st.free = { ...STILL }; st.follow = false; }
    else if (c === "start" || c === "end") { const v = {}; for (const k of CAM_KEYS) v[k] = round(camNow({ ...lk, camera: { ...lk.camera, shake: 0 } })[k]);
      st.follow = true; st.free = null; return setLook(l => { l.camera[c] = v; l.camera.path = []; }); }
    buildCam(); buildPanel(); paint(); });
  presets.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; e.stopPropagation(); const lk = getLook();
    if (b.dataset.rec !== undefined) return st.rec ? finishRec() : startRec();
    if (b.dataset.forget !== undefined) return setLook(l => { l.camera.path = []; });
    if (b.dataset.hand !== undefined) return setLook(l => { l.camera.shake = l.camera.shake > 0 ? 0 : 0.35; });
    const p = PRESETS[b.dataset.preset]; if (!p) return;
    const v = st.free && !st.follow ? { ...st.free } : { ...lk.camera.start };
    st.follow = true; st.free = null; st.drawing = false;
    setLook(l => { l.camera.start = Object.fromEntries(CAM_KEYS.map(k => [k, round(p[0](v)[k])])); l.camera.end = Object.fromEntries(CAM_KEYS.map(k => [k, round(p[1](v)[k])]));
      l.camera.ease = "smooth"; l.camera.path = []; }); });
  presets.addEventListener("input", e => { if (e.target.dataset.shake === undefined) return; const lk = clone(getLook()); lk.camera.shake = +e.target.value;
    const w = W_("look"); if (w) w.value = JSON.stringify(lk); paint(); });
  presets.addEventListener("change", e => { if (e.target.dataset.shake !== undefined) { const w = W_("look"); w?.callback?.(w.value); node.setDirtyCanvas?.(true, true); } });

  // ---- the settings, in sections that fold
  const pills = (path, label, opts, v) => `<div class="kkp-row"><span class="k">${label}</span>${opts.map(o => `<button data-set="${path}" data-val="${esc(o)}" aria-pressed="${String(v) === String(o)}">${esc(o)}</button>`).join("")}</div>`;
  const range = (path, label, min, max, step, v, tip = "") => `<div class="kkp-row" title="${esc(tip)}"><span class="k">${label}</span><input type="range" data-in="${path}" min="${min}" max="${max}" step="${step}" value="${esc(v)}"><span class="v">${esc(v)}</span></div>`;
  const opened = () => (node.properties ||= {}).kkp_open ||= {};
  const section = (key, title, body) => { const o = !!opened()[key];
    return `<div class="kkp-sec"><h4 data-fold="${key}">${o ? "▾" : "▸"} ${title}</h4>${o ? body : ""}</div>`; };
  function sections() {
    const lk = getLook(), m = st.meta, out = [];
    let h = pills("colour", "colour", COLOURS, lk.colour);
    if (lk.colour === "tint") h += `<div class="kkp-row"><span class="k">tint</span><input type="color" data-in="tint.0" value="${esc(lk.tint[0])}"> dark → bright <input type="color" data-in="tint.1" value="${esc(lk.tint[1])}"></div>`;
    h += pills("blend", "blend", BLENDS, lk.blend);
    if (m?.depth_from === "node") h += pills("near", "near is", ["bright", "dark"], lk.near);
    out.push(["look", "look", h]);
    out.push(["points", "points", range("density", "points", 256, 3072, 64, lk.density, "Points across the long side (1920 = 2 million, 3072 = 5 million)")
      + range("size", "size", 0.2, 6, 0.05, lk.size, "In grid cells: 1 = they just touch from the picture's view")
      + range("opacity", "opacity", 0.02, 4, 0.01, lk.opacity, "Above 1 even a point smaller than a pixel shines") + range("jitter", "jitter", 0, 1, 0.05, lk.jitter, "0 = an exact grid")
      + range("depth", "depth", 0, 4, 0.05, lk.depth, "How deep the picture goes") + range("far_cut", "far cut", 0, 1, 0.01, lk.far_cut, "Leaves out what is farther (the sky, the background)")]);
    let mo = range("speed", "speed", 0, 4, 0.05, lk.speed) + range("drift", "drift", 0, 2, 0.01, lk.drift, "Every point wanders a little on its own (a shimmer)")
      + range("breathe", "breathe", 0, 2, 0.01, lk.breathe, "The cloud swells along the view, in waves from near to far") + range("wind", "wind", 0, 2, 0.01, lk.wind, "Sideways, the far points more")
      + range("curl", "curl", 0, 2, 0.01, lk.curl, "The cloud sways on big curly loops")
      + range("scan", "scan", 0, 2, 0.01, lk.scan, "A bright layer that goes through the depth, near to far");
    if (m?.field) mo += range("push", "push", 0, 3, 0.01, lk.push, "How far the field pushes the points out");
    if (m?.K > 1) mo += range("swarm", "swarm", 0, 2, 0.01, lk.swarm, "How far the points fly out on their way to the next picture");
    out.push(["fine", "fine motion", range("shiver", "shiver", 0, 3, 0.01, lk.shiver, "Every point trembles along its own line of sight, at its own rhythm (a scanner's look; 1 = about two point spacings)")
      + range("dropout", "dropout", 0, 1, 0.01, lk.dropout, "Which share of the points blinks out now and then, each on its own clock")
      + range("rows", "scan lines", 0, 1, 0.01, lk.rows, "The points gather into horizontal scan lines")]);
    out.push(["flow", "flow", range("flow", "flow", 0, 3, 0.01, lk.flow, "Flowing points stream along smooth swirls: born at their place, they flow, fade out and are born again (0 = none)")
      + range("flowing", "of points", 0, 1, 0.01, lk.flowing, "Which share of the points flows; the others hold the form")
      + range("swirl", "swirl size", 0.05, 2, 0.01, lk.swirl, "How big the swirls are (of the picture's height)")
      + range("life", "life", 0.3, 12, 0.1, lk.life, "Seconds a flowing point lives before it is born again at its place")
      + pills("where", "where", WHERE, lk.where)
      + `<div class="kkp-row kkp-hint">${{ everywhere: "the flow and the beat act everywhere", field: m?.field ? "the flow and the beat act where the field is white" : "connect a field (a mask): the flow and the beat act where it is white",
        tracked: st.tracks ? "the flow and the beat act near the tracked things (as far as 'reach')" : "connect tracks: the flow and the beat act near the tracked things",
        forces: st.ff?.ff ? "the flow and the beat act near your curves and regions (as far as 'reach')" : "draw curves or connect regions (forces): the flow and the beat act near them" }[lk.where] || ""}</div>`]);
    out.push(["motion", "motion", mo]);
    out.push(["trails", "trails", range("trails", "length", 0, 3, 0.05, lk.trails, "Seconds of each point's way drawn behind it as a fine line (0 = none); with the flow they are its flow lines")
      + range("trail_share", "of points", 0.01, 1, 0.01, lk.trail_share, "Which share of the points draws a trail (fewer = finer, faster)")
      + range("trail_opacity", "opacity", 0, 1, 0.01, lk.trail_opacity)]);
    const nf = lk.curves.length, R = m?.regions, kinds = R ? regionKinds(lk, st.reg) : {};
    let fo = `<div class="kkp-row"><span class="k">curves</span><button data-draw aria-pressed="${st.drawing}" title="Drag on the picture with the mouse: a curve the flowing points near it follow (what it does: the pills below)">${st.drawing ? "done" : "draw curves"}</button>`
      + (nf ? `<button data-undo-force title="Remove the last curve">undo</button><button data-clear-forces title="Remove every curve">clear</button>` : "") + `</div>`
      + `<div class="kkp-row"><span class="k">a new curve</span>${CURVE_KINDS.map(k => `<button data-kind="${k}" aria-pressed="${st.kind === k}" title="${esc(KIND_TIP[k])}">${KIND_LABEL[k]}</button>`).join("")}</div>`;
    if (R) fo += R.names.map((g, n) => `<div class="kkp-row"><span class="k" title="${esc(R.counts?.[n] ?? 0)} region(s)">${esc(g)}</span>${REGION_KINDS.map(k =>
      `<button data-region="${esc(g)}" data-val="${k}" aria-pressed="${(kinds[g] || "off") === k}" title="${esc(REGION_TIP[k])}">${KIND_LABEL[k]}</button>`).join("")}</div>`).join("");
    else fo += `<div class="kkp-row kkp-hint">connect regions (a kubakub regions node, or a mask): each group can attract, repel or curl</div>`;
    fo += range("force", "strength", 0, 3, 0.01, lk.force, "How strong the curves and regions act") + range("reach", "reach", 0.02, 1, 0.01, lk.reach, "How far from a curve, a region (or a tracked thing) it still acts (the light band around it)");
    out.push(["forces", `forces${nf ? ` (${nf} curve${nf > 1 ? "s" : ""})` : ""}`, fo]);
    if (m?.sound) {
      const so = lk.sound;
      out.push(["sound", "sound", `<div class="kkp-row"><span class="k">hear it</span><button data-hear aria-pressed="${st.hear}" title="Play the sound with the cloud on the node">${st.hear ? "on" : "off"}</button></div>`
        + range("sound.spectrum", "spectrum → depth", 0, 2, 0.01, so.spectrum, "The depth hears the song: far = the bass ... near = the highs; each slice comes forward and lights up with its band")
        + range("sound.sweep", "beat → sweep", 0, 2, 0.01, so.sweep, "On every beat a thin bright plane rushes through the depth, near to far")
        + range("sound.shiver", "highs → shiver", 0, 3, 0.01, so.shiver, "The highs make the points tremble more ('shiver' under fine motion)")
        + range("sound.fill", "loud → fill", 0, 1, 0.01, so.fill, "When it is loud the blinked out points come back ('dropout' under fine motion)")
        + range("sound.burst", "beat → burst", 0, 2, 0.01, so.burst, "On every beat the points jump out along the swirls, only where the flow acts ('where' under flow)")
        + range("sound.swell", "bass → swell", 0, 2, 0.01, so.swell, "The cloud swells with the low notes")
        + range("sound.motion", "loud → motion", 0, 2, 0.01, so.motion, "Drift, breathe, wind and curl are bigger when it is loud")
        + range("sound.size", "loud → size", 0, 2, 0.01, so.size, "The points grow when it is loud")
        + range("sound.sparkle", "highs → sparkle", 0, 1, 0.01, so.sparkle, "The high notes light up a few points")]);
    }
    if (st.tracks) {
      const tl = lk.tracks;
      out.push(["tracks", "tracked things", `<div class="kkp-row"><span class="k">rings</span><button data-tog="tracks.marks" aria-pressed="${!!tl.marks}">${tl.marks ? "on" : "off"}</button></div>`
        + pills("tracks.lines", "lines", LINES, tl.lines)
        + (tl.lines === "within" ? range("tracks.distance", "closer than", 0.02, 1, 0.01, tl.distance) : "")
        + `<div class="kkp-row"><span class="k">colour</span>${PALETTE.map(c => `<button class="sw" data-set="tracks.colour" data-val="${c}" style="background:${c}" aria-pressed="${tl.colour === c}"></button>`).join("")}<input type="color" data-in="tracks.colour" value="${esc(tl.colour)}"></div>`
        + range("tracks.opacity", "opacity", 0, 1, 0.01, tl.opacity) + range("tracks.size", "ring size", 0.2, 5, 0.05, tl.size)]);
    }
    return out;
  }
  function buildPanel() {
    const list = sections(), open = opened();
    panel.innerHTML = list.map(([k, title, body]) => section(k, title, body)).join("");
    allBtn.textContent = list.every(([k]) => open[k]) ? "fold ▴" : "settings ▾";
  }
  allBtn.addEventListener("click", e => { e.stopPropagation(); const list = sections(), open = opened(), all = list.every(([k]) => open[k]);
    for (const [k] of list) open[k] = !all; buildPanel(); });
  const valOf = (path, raw) => { const num = parseFloat(raw); return path === "density" ? Math.round(num) : Number.isFinite(num) && !String(raw).startsWith("#") ? num : raw; };
  panel.addEventListener("click", e => {
    const h = e.target.closest("[data-fold]"); if (h) { e.stopPropagation(); const o = opened(); o[h.dataset.fold] = !o[h.dataset.fold]; buildPanel(); return; }
    const b = e.target.closest("button"); if (!b) return; e.stopPropagation();
    if (b.dataset.set) setPath(b.dataset.set, b.dataset.val);
    else if (b.dataset.tog) setLook(lk => setIn(lk, b.dataset.tog, v => !v));
    else if (b.dataset.draw !== undefined) { st.drawing = !st.drawing; if (st.drawing) { st.rec = null; play(false); } buildPanel(); buildCam(); paint(); }
    else if (b.dataset.clearForces !== undefined) setLook(lk => { lk.curves = []; });
    else if (b.dataset.undoForce !== undefined) setLook(lk => { lk.curves = lk.curves.slice(0, -1); });
    else if (b.dataset.kind) { st.kind = b.dataset.kind; (node.properties ||= {}).kkp_kind = st.kind; if (!st.drawing) { st.drawing = true; st.rec = null; play(false); } buildPanel(); buildCam(); paint(); }
    else if (b.dataset.region) { const now = regionKinds(getLook(), st.reg);
      setLook(lk => { lk.regions = Object.fromEntries((st.meta?.regions?.names || []).map(g => [g, now[g] || "off"])); lk.regions[b.dataset.region] = b.dataset.val; }); }
    else if (b.dataset.hear !== undefined) { st.hear = !st.hear; if (!st.hear) st.audio?.pause(); else if (st.playing && soundOn()) { st.audio.currentTime = st.f / fps(); st.audio.play().catch(() => {}); } buildPanel(); } });
  panel.addEventListener("input", e => { const i = e.target; if (!i.dataset.in) return; const path = i.dataset.in;
    if (path.startsWith("tint.")) { setLook(lk => { lk.tint[+path.slice(5)] = i.value; }); return; }
    const v = valOf(path, i.value); const span = i.parentElement.querySelector(".v"); if (span) span.textContent = v;
    const lk = clone(getLook()); setIn(lk, path, () => v);
    const w = W_("look"); if (w) w.value = JSON.stringify(lk); if (!st.playing) paint(); });
  panel.addEventListener("change", e => { if (e.target.dataset.in) { const w = W_("look"); w?.callback?.(w.value); node.setDirtyCanvas?.(true, true); } });

  el.querySelector("[data-render]").addEventListener("click", e => { e.stopPropagation();   // this node + the output nodes after it
    const after = renderWithSavers(node); hint.textContent = `rendering${after ? ` and ${after} node(s) after it` : ""}…`; });

  el.kkpLoad = async () => {
    st.def = await defaults();
    const m = node.properties?.kubakub_pointcloud || null;
    const fresh = JSON.stringify(m) !== JSON.stringify(st.meta);
    st.meta = m;
    st.kind = node.properties?.kkp_kind || st.kind;
    if (fresh) {
      st.perms.clear(); st.lums.clear(); st.tracks = null; st.ff = null;
      if (m?.regions) st.reg = await regionBasis(m.regions); else st.reg = null;
      if (m?.tracks) try { st.tracks = await (await fetch(viewURL(m.tracks))).json(); } catch { st.tracks = null; }
      st.audio?.pause(); st.audio = m?.audio ? new Audio(viewURL(m.audio)) : null;
      scrub.max = Math.max(0, (m?.n_out || 1) - 1); st.f = Math.min(st.f, +scrub.max); scrub.value = st.f;
    }
    buildCam(); buildPanel(); paint();
  };
  new ResizeObserver(() => paint()).observe(stage);
  oldNote(stage, node, () => isOld(node, node.properties?.kubakub_pointcloud, INPUTS), () => node);
  el.kkpLoad();
  return el;
}

const INPUTS = ["image", "depth", "field", "regions", "tracks", "audio", "sound"];   // what the live view is made from
app.registerExtension({
  name: "kubakub.pointcloud",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "KUBA_PointCloud") return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      hideWidget(this.widgets?.find(w => w.name === "look"));
      const el = cloudUI(this);
      const w = this.addDOMWidget("cloud_view", "kubakub_pointcloud", el, { serialize: false, hideOnZoom: false, getMinHeight: () => 620 });
      nodeWide(w); w.serialize = false; this.kkpView = el;
      if ((this.size?.[1] || 0) < 900) this.setSize?.([Math.max(this.size?.[0] || 0, 520), 900]);
      return r;
    };
    const configured = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = configured?.apply(this, arguments);
      hideWidget(this.widgets?.find(w => w.name === "look"));
      requestAnimationFrame(() => this.kkpView?.kkpLoad?.());
      return r;
    };
    const executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (msg) {
      const r = executed?.apply(this, arguments);
      const m = msg?.kubakub_pointcloud?.[0]; if (m) { (this.properties ||= {}).kubakub_pointcloud = { ...m, source: inputSource(this, INPUTS) }; this.kkpView?.kkpLoad?.(); }
      return r;
    };
  },
});
