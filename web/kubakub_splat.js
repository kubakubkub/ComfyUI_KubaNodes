// kubakub splat flight: the splat live on the node (WebGL2). Drag = look around, Shift-drag = move, wheel or W A S D
// Q E = fly; 'add view' saves where the camera is (with a pause and a speed), 'record' keeps a flight as you fly it, 'go inside'
// and 'level' help with scans of rooms. The picture has the shape and the field of view of the render. Splats: projected as in kubakub/splat.py, sorted far to near, blended
// with their base colour (the render also uses the colours by direction).

import { app } from "../../scripts/app.js";
import { LAV, ORANGE, hideWidget, renderWithSavers, stop, viewURL } from "./kubakub_track.js";
import { inputSource, isOld, nodeWide, oldNote } from "./kubakub_panel.js";
import { findFloor, findInside } from "./kubakub_splat_find.js";
import { MAX_HOLD, MAX_KEYS, MAX_VIEWS, axes, flight, ownViews, pose, readPlan, recorded, relevel, upright, whole } from "./kubakub_splat_path.js";

const TEX_W = 2048, FLOATS = 12;                       // 3 texels of 4 floats a splat (splat.preview_bytes)
const WAVES = 12, FLOW = 8, STEPS = 5;                 // the waves of 'dream' (kubakub/splat_dream.py)

const VERT = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D D; uniform vec3 eye; uniform mat3 R; uniform vec2 size; uniform float f, near, grow;
uniform vec4 wk[${WAVES}], wc[${WAVES}]; uniform vec4 dream;        // dream: amount now, time, a swirl's size, how far
in uint id;
uniform float stray; float seen = 1.;
vec4 drift(vec3 p, bool fly) {                        // = splat_dream.apply (there y is down and z ahead); w = its size, fly = a stray's copy
  if (dream.x <= 0.) return vec4(p, 1.);
  vec3 x = vec3(p.x, -p.y, -p.z) / dream.z; float s = 0.;
  for (int j = ${FLOW}; j < ${WAVES}; j++) s += sin(dot(x, wk[j].xyz) + wk[j].w * dream.y + wc[j].w);
  float far = dream.w * dream.x * smoothstep(0., 1., (s / float(${WAVES - FLOW}) * .9 + 1.5 * dream.x - .55) / .6);
  float o = !fly ? 0. : sin(91. * x.x + 37. * x.y - 53. * x.z + 3. * sin(17. * x.y + 11. * x.z)) + sin(-43. * x.x + 79. * x.y + 61. * x.z + 3. * sin(13. * x.x - 19. * x.z))
    + sin(67. * x.x - 59. * x.y + 31. * x.z + 3. * sin(23. * x.x + 7. * x.y));
  if (fly) { far *= stray; seen = clamp((o - 1.2) / .5, 0., 1.) * min(1., far / .15); }
  for (int i = 0; i < ${STEPS}; i++) { vec3 v = vec3(0.);
    for (int j = 0; j < ${FLOW}; j++) v += wc[j].xyz * cos(dot(x, wk[j].xyz) + wk[j].w * dream.y + wc[j].w);
    x += v * far / float(${STEPS}); }
  x *= dream.z; return vec4(x.x, -x.y, -x.z, fly ? 1. - .45 * far / (far + .2) : 1.);
}
out vec2 q; flat out vec4 col;
vec4 at(int k) { return texelFetch(D, ivec2(k % ${TEX_W}, k / ${TEX_W}), 0); }
void main() {
  gl_Position = vec4(0., 0., 2., 1.); q = vec2(0.); col = vec4(0.);
  int k = int(id & 0x7fffffffu) * 3; vec4 a = at(k), b = at(k + 1), c = at(k + 2);
  vec4 at_ = drift(a.xyz, id > 0x7fffffffu); vec3 p = R * (at_.xyz - eye);                           // x right, y down, z ahead
  if (p.z <= near) return;
  mat3 S = mat3(b.x, b.y, b.z, b.y, b.w, c.x, b.z, c.x, c.y) * grow * grow * at_.w * at_.w;
  S = R * S * transpose(R);
  vec2 lim = 1.3 * size / 2. / f, t = clamp(p.xy / p.z, -lim, lim);
  vec3 jx = vec3(f / p.z, 0., -f * t.x / p.z), jy = vec3(0., f / p.z, -f * t.y / p.z);
  float A = dot(jx, S * jx) + .3, B = dot(jx, S * jy), C = dot(jy, S * jy) + .3;
  float mid = (A + C) / 2., r = sqrt((A - C) * (A - C) / 4. + B * B), l1 = mid + r, l2 = max(mid - r, 1e-4);
  vec2 e1 = A >= C ? vec2(l1 - C, B) : vec2(B, l1 - A);   // of the two forms the one without a difference of near equals
  e1 = dot(e1, e1) > 1e-12 ? normalize(e1) : vec2(1., 0.);
  vec2 corner = vec2((gl_VertexID & 1) * 2 - 1, (gl_VertexID >> 1) * 2 - 1) * 3.;
  vec2 px = f * p.xy / p.z + e1 * corner.x * sqrt(l1) + vec2(-e1.y, e1.x) * corner.y * sqrt(l2);
  q = corner;
  col = vec4(mod(c.z, 256.), floor(c.z / 256.), c.w, 255.) / 255.;
  col.a = a.w * seen * clamp((p.z - near) / near, 0., 1.);
  gl_Position = vec4(px.x / size.x * 2., -px.y / size.y * 2., 0., 1.);
}`;
const FRAG = `#version 300 es
precision highp float;
in vec2 q; flat in vec4 col; out vec4 o;
void main() { float d = dot(q, q); if (d > 9.) discard; float a = col.a * exp(-.5 * d); o = vec4(col.rgb * a, a); }`;

class SplatView {
  constructor(cv) {
    const gl = this.gl = cv.getContext("webgl2", { antialias: false, alpha: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error("this browser has no WebGL2");
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const p = this.p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VERT)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FRAG));
    gl.bindAttribLocation(p, 0, "id"); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p));
    this.u = Object.fromEntries(["D", "eye", "R", "size", "f", "near", "grow", "wk", "wc", "dream", "stray"].map(n => [n, gl.getUniformLocation(p, n)]));
    this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    this.buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.enableVertexAttribArray(0); gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(0, 1);
    this.n = 0;
  }
  load(data) {                                          // Float32Array, FLOATS a splat
    const gl = this.gl, n = this.n = Math.floor(data.length / FLOATS), rows = Math.max(1, Math.ceil(n * 3 / TEX_W));
    const full = new Float32Array(TEX_W * rows * 4); full.set(data.subarray(0, n * FLOATS));
    if (this.tex) gl.deleteTexture(this.tex);
    this.tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, TEX_W, rows, 0, gl.RGBA, gl.FLOAT, full);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    this.data = data; this.sorted = this.flock = null; this.room(n);
  }
  room(m) { this.order = new Uint32Array(m); this.keys = new Uint16Array(m); this.depth = new Float32Array(m); }
  strays(size) {                                        // the splats whose copies fly (splat_dream.strays), once per splat
    if (this.flock?.size === size) return this.flock.ids;
    const { data, n } = this, ids = [], { sin } = Math;
    for (let i = 0, j = 0; i < n; i++, j += FLOATS) { const a = data[j] / size, b = -data[j + 1] / size, c = -data[j + 2] / size;
      if (sin(91 * a + 37 * b - 53 * c + 3 * sin(17 * b + 11 * c)) + sin(-43 * a + 79 * b + 61 * c + 3 * sin(13 * a - 19 * c)) + sin(67 * a - 59 * b + 31 * c + 3 * sin(23 * a + 7 * b)) > 1.2) ids.push(i); }
    this.flock = { size, ids: Uint32Array.from(ids) }; this.room(n + ids.length);
    return this.flock.ids;
  }
  drifted(j, fwd, d, fly) {                             // how much further ahead splat data[j] is in the dream; a copy exactly, the surface in one step
    const { data } = this, { sin, cos } = Math, W = d.waves; let x = data[j] / d.size, y = -data[j + 1] / d.size, z = -data[j + 2] / d.size, s = 0;
    for (let k = FLOW; k < WAVES; k++) { const w = W[k]; s += sin(x * w[0] + y * w[1] + z * w[2] + w[3] * d.t + w[7]); }
    let u = Math.max(0, Math.min(1, (s / (WAVES - FLOW) * .9 + 1.5 * d.now - .55) / .6)); if (!u) return 0;
    const far = d.far * d.now * u * u * (3 - 2 * u) * (fly ? d.stray : 1), steps = fly ? STEPS : 1, x0 = x, y0 = y, z0 = z;
    for (let i = 0; i < steps; i++) { let a = 0, b = 0, c = 0;
      for (let k = 0; k < FLOW; k++) { const w = W[k], q = cos(x * w[0] + y * w[1] + z * w[2] + w[3] * d.t + w[7]); a += w[4] * q; b += w[5] * q; c += w[6] * q; }
      x += a * far / steps; y += b * far / steps; z += c * far / steps; }
    return d.size * ((x - x0) * fwd[0] - (y - y0) * fwd[1] - (z - z0) * fwd[2]);
  }
  sort(eye, fwd, near, dream) {                              // far to near, 65536 steps of the same ratio (fine at every distance)
    const s = this.sorted;
    const now = dream ? `${dream.t} ${dream.now} ${dream.size}` : "";
    if (s && s.near === near && s.now === now && s.eye.every((v, i) => v === eye[i]) && s.fwd.every((v, i) => v === fwd[i])) return;
    const ids = dream ? this.strays(dream.size) : [], { n, data, depth, keys, order } = this, m = n + ids.length, count = new Uint32Array(65537);
    const shift = eye[0] * fwd[0] + eye[1] * fwd[1] + eye[2] * fwd[2];
    let used = 0, far = near;
    for (let i = 0, j = 0; i < n; i++, j += FLOATS) {
      const z = depth[i] = data[j] * fwd[0] + data[j + 1] * fwd[1] + data[j + 2] * fwd[2] - shift + (dream ? this.drifted(j, fwd, dream, false) : 0);
      if (z > far) far = z;
    }
    for (let i = n; i < m; i++) { const j = ids[i - n] * FLOATS;
      const z = depth[i] = data[j] * fwd[0] + data[j + 1] * fwd[1] + data[j + 2] * fwd[2] - shift + this.drifted(j, fwd, dream, true);
      if (z > far) far = z; }
    const top = Math.log(far), per = 65535 / Math.max(1e-6, top - Math.log(near));
    for (let i = 0; i < m; i++) if (depth[i] > near) {
      const k = Math.max(0, Math.min(65535, Math.floor((top - Math.log(depth[i])) * per)));       // a whole number: it is an index
      keys[i] = k; count[k + 1]++; used++;
    }
    for (let k = 0; k < 65536; k++) count[k + 1] += count[k];
    for (let i = m - 1; i >= 0; i--) if (depth[i] > near) order[count[keys[i]]++] = i < n ? i : (ids[i - n] | 0x80000000) >>> 0;      // the same distance: the first in the file on top, as in the render
    this.used = used; this.sorted = { eye: [...eye], fwd: [...fwd], near, now };
    const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.bufferData(gl.ARRAY_BUFFER, order.subarray(0, used), gl.DYNAMIC_DRAW);
  }
  draw(cam, level, fov, near, grow, bg, dream) {               // dream: null or { now, t, waves, size, far }
    const gl = this.gl, W = gl.drawingBufferWidth, H = gl.drawingBufferHeight, [eye, r, u, f] = pose(cam, level);
    gl.viewport(0, 0, W, H); gl.clearColor(...bg, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    if (!this.n) return;
    if (dream && !(dream.now > 0)) dream = null;
    this.sort(eye, f, near, dream);
    gl.useProgram(this.p); gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex); gl.uniform1i(this.u.D, 0);
    gl.uniform3fv(this.u.eye, eye);
    gl.uniformMatrix3fv(this.u.R, false, [r[0], -u[0], f[0], r[1], -u[1], f[1], r[2], -u[2], f[2]]);   // rows = right, down, ahead
    gl.uniform2f(this.u.size, W, H);
    gl.uniform1f(this.u.f, Math.min(W, H) / 2 / Math.tan(fov * Math.PI / 360));
    gl.uniform1f(this.u.near, near); gl.uniform1f(this.u.grow, grow);
    if (dream) {
      gl.uniform4fv(this.u.wk, dream.waves.flatMap(w => w.slice(0, 4))); gl.uniform4fv(this.u.wc, dream.waves.flatMap(w => w.slice(4, 8)));
      gl.uniform4f(this.u.dream, dream.now, dream.t, dream.size, dream.far); gl.uniform1f(this.u.stray, dream.stray);
    } else gl.uniform4f(this.u.dream, 0, 0, 1, 0);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.used);
  }
}

let styled = false;
function style() {
  if (styled) return; styled = true;
  const s = document.createElement("style");
  s.textContent = `
.kks3{display:flex;flex-direction:column;gap:5px;width:100%;height:100%;font-family:"Hanken Grotesk KKD",system-ui,sans-serif;font-size:11px;color:rgba(255,255,255,.85);text-transform:lowercase;box-sizing:border-box}
.kks3-stage{flex:1;min-height:200px;position:relative;background:#0b0b0c;border-radius:6px;overflow:hidden;display:flex;align-items:center;justify-content:center}
.kks3-stage canvas{display:block;touch-action:none;outline:none;cursor:grab}
.kks3-stage .msg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;text-align:center;padding:16px;color:rgba(255,255,255,.55);pointer-events:none}
.kks3-ctl{display:flex;flex-direction:column;gap:5px;flex:none}
.kks3-row:empty{display:none}
.kks3-row label{display:flex;align-items:center;gap:4px;flex:1;min-width:150px;color:rgba(255,255,255,.6)}
.kks3-row label b{font-weight:400;min-width:38px;color:rgba(255,255,255,.85);font-variant-numeric:tabular-nums}
.kks3-row{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
.kks3-row input[type=range]{flex:1;min-width:60px;accent-color:${ORANGE}}
.kks3-row input[type=number]{width:58px;background:#1d1b20;color:inherit;border:1px solid rgba(255,255,255,.14);border-radius:6px;font:inherit;padding:1px 4px}
.kks3-row label.num{flex:none;min-width:0}
.kks3-row .time{min-width:70px;color:rgba(255,255,255,.6);font-variant-numeric:tabular-nums;text-align:right}
.kks3 button{font:inherit;text-transform:lowercase;border:1px solid rgba(255,255,255,.14);background:#1d1b20;color:rgba(255,255,255,.8);border-radius:999px;padding:1px 8px;cursor:pointer;line-height:16px}
.kks3 button:hover{border-color:${ORANGE};color:#fff}
.kks3 button:disabled{opacity:.4;cursor:default}
.kks3 button[aria-pressed=true]{background:${LAV};border-color:${LAV};color:#141414}
.kks3 button.act{border-color:${ORANGE};color:${ORANGE}}
.kks3-hint{color:rgba(255,255,255,.5);min-height:28px}`;
  document.head.appendChild(s);
}

const MAX_SECONDS = 120;

function flightUI(node) {
  style();
  const el = document.createElement("div"); el.className = "kks3";
  el.innerHTML = `<div class="kks3-stage"><canvas tabindex="0"></canvas><div class="msg">run the node once: then look around in the splat here</div></div>
<div class="kks3-ctl"><div class="kks3-row"><button data-play>play</button><input type="range" data-scrub min="0" max="1" step="0.001" value="0"><span class="time"></span></div>
<div class="kks3-row" data-views></div>
<div class="kks3-row" data-timing></div>
<div class="kks3-row" data-rec></div>
<div class="kks3-row" data-level></div>
<div class="kks3-hint"></div>
<div class="kks3-row"><span style="flex:1"></span><button data-render class="act" title="Render the flight at full size, and whatever saves it after this node (Create Video, Save ...); nothing else">render</button></div></div>`;
  stop(el);
  const $ = s => el.querySelector(s), stage = $(".kks3-stage"), cv = $("canvas"), msg = $(".msg"), hint = $(".kks3-hint"), list = $("[data-views]"), timing = $("[data-timing]"), recRow = $(".kks3-row[data-rec]"), levelRow = $(".kks3-row[data-level]"), ctl = $(".kks3-ctl"), scrub = $("[data-scrub]"), play = $("[data-play]"), time = $(".time");
  const W_ = n => node.widgets?.find(w => w.name === n), val = (n, d) => W_(n)?.value ?? d;
  const st = { meta: null, file: "", cam: null, sel: -1, playing: false, a: 0, keys: new Set(), last: 0, rec: null };
  let view = null;
  const start = () => { try { view = new SplatView(cv); st.file = ""; } catch (e) { console.error("[kubakub splat flight]", e); view = null; msg.textContent = "the live view could not start: " + e.message; msg.style.display = "flex"; } };
  start();
  cv.addEventListener("webglcontextlost", e => { e.preventDefault(); view = null; msg.style.display = "flex"; msg.textContent = "the graphics card is busy: the view comes back by itself"; });
  cv.addEventListener("webglcontextrestored", () => { start(); el.kksLoad(); });

  const plan = () => readPlan(val("views", ""));
  let pathKey = "", pathFn = null;
  const path = () => {                                  // a (0..1) => the camera, as the render flies it
    const m = st.meta, args = [val("views", ""), val("ease", "smooth"), m?.size || 1, +val("seconds", 5)], key = JSON.stringify([...args, m?.views]);
    if (key !== pathKey) { const p = plan(); pathKey = key;
      pathFn = p.use === "recorded" ? recorded(p.path, args[1]) : flight(p.views.length ? p.views : m ? ownViews(m, p.level) : [], ...args.slice(1)); }
    return pathFn;
  };
  function setLevel(now) {                              // views, recording and camera stay where they are in the splat
    const p = plan(), old = p.level; now = now.map(x => +Math.max(-180, Math.min(180, x)).toFixed(1)); free();
    const go = c => relevel(c, old, now), views = p.views.map(v => tidy(go(v)));
    const path = p.path && { ...p.path, keys: p.path.keys.map(k => flat(tidy(go({ p: k.slice(0, 3), yaw: k[3], pitch: k[4] })))) };
    if (st.cam) st.cam = go(st.cam);
    setPlan({ ...p, views, path, level: now });
  }
  function setPlan(p, rebuild = true) {
    const w = W_("views"); if (!w) return;
    const tilted = p.level.some(x => x);
    w.value = p.views.length || p.path || tilted ? JSON.stringify({ views: p.views, ...(p.path ? { path: p.path, use: p.use } : {}), ...(tilted ? { level: p.level } : {}) }) : "";
    w.callback?.(w.value); node.graph?.setDirtyCanvas(true, true); if (rebuild) buildAll(); paint();
  }
  const speed = () => { const k = +node.properties?.kks_speed; return k > 0 ? k : 1; };
  const tidy = c => ({ ...c, p: c.p.map(x => +x.toFixed(5)), yaw: +c.yaw.toFixed(2), pitch: +c.pitch.toFixed(2) }), here = () => tidy(st.cam);

  function fit() {                                      // the picture's shape = the render's
    const w = Math.max(1, +val("width", 1280)), h = Math.max(1, +val("height", 720)), d = Math.min(devicePixelRatio || 1, 2);
    const k = Math.min(stage.clientWidth / w, stage.clientHeight / h); if (!(k > 0)) return;
    const cw = Math.max(1, Math.round(w * k)), ch = Math.max(1, Math.round(h * k));
    cv.style.width = cw + "px"; cv.style.height = ch + "px";
    const pw = Math.round(cw * d), ph = Math.round(ch * d);
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
  }
  let asked = false;
  const paint = () => { if (asked) return; asked = true; requestAnimationFrame(now => { asked = false; frame(now); }); };
  function frame(now) {
    if (!el.isConnected) { st.playing = false; st.keys.clear(); st.last = 0; if (st.rec) { st.rec = null; buildAll(); } return; }
    const before = st.last, dt = before ? Math.max(0, (now - before) / 1000) : 0; st.last = now;      // play follows the clock, also when drawing is slow
    if (st.playing && st.meta) {
      st.a += dt / Math.max(0.1, +val("seconds", 5)); if (st.a >= 1) { st.a = 1; setPlay(false); }
      st.cam = path()(st.a); scrub.value = st.a;
    } else if (st.keys.size && st.cam) {
      const k = c => (st.keys.has(c) ? 1 : 0);
      move(k("KeyD") - k("KeyA"), k("KeyE") - k("KeyQ"), k("KeyW") - k("KeyS"), Math.min(0.25, dt) * st.meta.size * 0.2);
    }
    if (st.rec) recordFrame(before || now - 16, now);
    fit();
    time.textContent = st.rec ? `${st.rec.t.toFixed(1)} s` : `${(st.a * +val("seconds", 5)).toFixed(2)} s`;
    if (view && st.cam && st.meta) {
      const bg = /^#[0-9a-f]{6}/i.test(val("background", "")) ? [1, 3, 5].map(i => parseInt(val("background").slice(i, i + 2), 16) / 255) : [0, 0, 0];
      view.draw(st.cam, plan().level, +val("fov", 60), st.meta.near, +val("splat_size", 1), bg, dreaming());
    }
    if (st.playing || st.keys.size || st.rec) paint(); else st.last = 0;
  }
  function landing() {                                  // the landing the render really does; a choice changed since the run counts as asked
    if (plan().use === "recorded") return "off";
    const w = String(val("land_on_photo", "off")), l = st.meta?.land;
    return l && l.asked === w ? l.used : w;
  }
  function dreaming() {                                 // 'dream' at this moment of the flight (splat_dream.envelope); the swirls need the time
    const d = st.meta?.dream, amount = +val("dream", 0); if (!d || !(amount > 0)) return null;
    const secs = Math.max(0.1, +val("seconds", 5)), t = st.a * secs, land = landing(), ramp = Math.min(d.settle, 0.35 * secs);
    let now = Math.min(1, amount);
    for (const [on, x] of [[land.startsWith("start"), t], [land.endsWith("end"), secs - t]]) if (on) { const u = Math.min(1, Math.max(0, (x - 0.2 * ramp) / Math.max(1e-6, ramp))); now *= u * u * (3 - 2 * u); }
    return { ...d, now, t };
  }
  function move(x, y, z, k) {                           // right, up, ahead
    const [r, u, f] = axes(st.cam); k *= speed();
    st.cam = { ...st.cam, p: st.cam.p.map((c, i) => c + k * (x * r[i] + y * u[i] + z * f[i])) };
    free();
  }
  function free() { if (st.playing) setPlay(false); }
  function setPlay(on) { st.playing = on; play.textContent = on ? "pause" : "play"; st.last = 0; if (on) paint(); }
  // ---- recording: the clock starts with the first move, stop (or 120 s) ends it; its length becomes 'seconds'
  const flat = c => [...c.p, c.yaw, c.pitch];
  function startRec() {
    if (!st.cam) return; free(); st.keys.clear();
    st.rec = { was: flat(st.cam), keys: [], start: 0, t: 0, moved: 0 };
    cv.focus({ preventScroll: true }); buildAll(); st.last = 0; paint();
  }
  function recordFrame(before, now) {
    const r = st.rec, c = flat(st.cam), changed = c.some((v, i) => v !== r.was[i]);
    if (!r.start) { if (!changed) return; r.start = before; r.keys.push([0, ...r.was]); }
    r.t = Math.max(0.001, (now - r.start) / 1000);
    r.keys.push([r.t, ...c]); if (changed) r.moved = r.t; r.was = c;
    if (r.t >= MAX_SECONDS) finishRec();
  }
  function finishRec() {
    const r = st.rec; st.rec = null; st.keys.clear(); if (!r) return;
    const T = Math.min(r.t, r.moved + 0.5, MAX_SECONDS);              // the way to the stop button is not part of it
    if (r.keys.length < 2 || T < 0.2) { buildAll(); hint.textContent = "nothing was recorded: press record, then fly"; return; }
    const n = Math.min(MAX_KEYS, Math.max(8, Math.ceil(T * 30) + 1)), keys = [];
    for (let k = 0, j = 0; k < n; k++) {
      const t = T * k / (n - 1); while (j < r.keys.length - 2 && r.keys[j + 1][0] < t) j++;
      const p = r.keys[j], q = r.keys[j + 1], s = Math.min(1, Math.max(0, (t - p[0]) / Math.max(1e-6, q[0] - p[0])));
      keys.push([1, 2, 3, 4, 5].map(i => +(p[i] + (q[i] - p[i]) * s).toFixed(i < 4 ? 5 : 2)));
    }
    const p = plan(), secs = Math.max(0.1, +T.toFixed(1)), w = W_("seconds");
    if (w) { w.value = secs; w.callback?.(secs); }
    st.a = 0; scrub.value = 0; st.sel = -1;
    setPlan({ ...p, path: { keys, seconds: secs, steady: p.path?.steady ?? 0.3 }, use: "recorded" });
    st.cam = path()(0); paint();
  }
  // ---- the rows
  function buildAll() {
    const p = plan(), v = p.views, rec = p.use === "recorded", off = !st.cam || !!st.rec, at = !rec && v.length ? path().times : null;
    if (st.sel >= v.length) st.sel = -1;
    list.innerHTML = `<button data-add class="act" title="Save where the camera is now as the next view (after the chosen one)">add view</button>`
      + v.map((_, i) => `<button data-go="${i}" aria-pressed="${i === st.sel}" title="Go to this view${at ? ` (the flight is there at ${(at[i] * +val("seconds", 5)).toFixed(1)} s)` : ""}">${i + 1}</button>`).join("")
      + (st.sel >= 0 ? `<button data-set title="Put the chosen view where the camera is now">set to here</button><button data-del title="Remove the chosen view">remove</button>` : "")
      + `<span style="flex:1"></span><button data-inside title="Look for a place inside: open, with something around it on nearly every side">go inside</button><button data-home title="Show the whole splat">whole splat</button>`;
    const one = v[st.sel];
    timing.innerHTML = !one ? "" : `<label title="How long the camera stays at this view">pause <input type="range" data-hold min="0" max="10" step="0.1" value="${one.hold || 0}"><b>${(one.hold || 0).toFixed(1)} s</b></label>`
      + (st.sel ? `<label title="How fast the camera comes from the view before to this one, compared to the other stretches">speed to here <input type="range" data-pace min="-2" max="2" step="0.1" value="${Math.log2(one.pace || 1)}"><b>${(one.pace || 1).toFixed(2)}×</b></label>` : "");
    recRow.innerHTML = `<button data-do="rec" class="${st.rec ? "act" : ""}" aria-pressed="${!!st.rec}" title="Records how you fly; the clock starts when you first move">${st.rec ? "■ stop" : "● record"}</button>`
      + (p.path && !st.rec ? `<button data-do="views" aria-pressed="${!rec}" title="${v.length ? "Fly through your saved views" : "No view saved yet: the node's own flight"}">my views</button><button data-do="recorded" aria-pressed="${rec}" title="Fly as you recorded it">my recording</button>`
        + `<button data-do="forget" title="Forget the recorded flight (back to the views)">forget the recording</button>`
        + (rec ? `<label title="Takes the shake of the hand out of the recording">steady <input type="range" data-steady min="0" max="2" step="0.05" value="${p.path.steady}"><b>${p.path.steady.toFixed(2)} s</b></label>` : "") : "")
      + `<label title="How fast the wheel, the keys and Shift-drag move you (also while you record)">fly speed <input type="range" data-speed min="-4" max="2" step="0.25" value="${Math.log2(speed())}"><b>${speed().toFixed(2)}×</b></label>`;
    levelRow.innerHTML = `<button data-floor title="Looks for the floor and sets it level. Upside down or on its side: set the tilt roughly first">level the floor</button>`
      + ["forwards", "sideways"].map((t, i) => `<label class="num" title="Degrees the splat is turned ${t}; its colours stay as they are">tilt ${t} <input type="number" data-tilt="${i}" min="-180" max="180" step="0.5" value="${p.level[i]}"></label>`).join("")
      + (p.level.some(x => x) ? `<button data-flat title="As the splat came in">reset</button>` : "");
    for (const b of ctl.querySelectorAll("button:not([data-do=rec]), input:not([data-speed]):not([data-steady])")) b.disabled = off;
    recRow.querySelector("[data-do=rec]").disabled = !st.cam;
    say();
  }
  function say() {
    const p = plan(), v = p.views, wait = v.reduce((s, x) => s + (x.hold || 0), 0);
    hint.textContent = !st.cam ? "" : st.rec ? "recording: the clock starts when you move. drag, the wheel and w a s d q e steer the camera · ■ stop ends it"
      : `${st.meta.total.toLocaleString("en")} splats · ` + (p.use === "recorded" ? "your recorded flight" + (v.length ? " ('my views' flies through the saved views)" : "")
        : !v.length ? "no view saved: this is the node's own flight. fly to your first view and press 'add view', or record"
        : v.length === 1 ? "one view: add a second one to fly" : wait > MAX_HOLD * +val("seconds", 5) ? `the pauses (${wait.toFixed(1)} s) are too long for ${+val("seconds", 5)} s and get shorter: raise seconds` : `${v.length} views`)
        + (landing() !== "off" ? ` · the render uses the photo's lens${v.length ? " and lands on it, here your views play as saved" : ""}` : "")
        + " · drag = look · shift-drag = move · wheel or w a s d q e = fly";
  }
  list.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b || !st.cam || st.rec) return; e.stopPropagation(); free();
    const p = plan(), v = p.views, change = () => setPlan({ ...p, use: "views" });       // who changes the views wants to see them
    if ("add" in b.dataset) { const at = st.sel >= 0 ? st.sel + 1 : v.length; if (v.length >= MAX_VIEWS) return; v.splice(at, 0, here()); st.sel = at; change(); }
    else if ("go" in b.dataset) {
      st.sel = st.sel === +b.dataset.go ? -1 : +b.dataset.go;
      if (st.sel >= 0) { st.cam = { p: [...v[st.sel].p], yaw: v[st.sel].yaw, pitch: v[st.sel].pitch }; if (p.use === "views") { st.a = path().times[st.sel]; scrub.value = st.a; } }
      buildAll(); paint();
    } else if ("set" in b.dataset) { const { hold, pace } = v[st.sel]; v[st.sel] = { ...here(), ...(hold ? { hold } : {}), ...(pace ? { pace } : {}) }; change(); }
    else if ("del" in b.dataset) { v.splice(st.sel, 1); st.sel = -1; change(); }
    else if ("home" in b.dataset) { st.cam = whole(st.meta, p.level); paint(); }
    else if ("inside" in b.dataset) {
      const c = view && findInside(view.data, upright(p.level));
      if (c) { st.cam = c; say(); paint(); } else hint.textContent = "no inside found: nothing open with something around it on nearly every side. fly in yourself";
    }
  });
  levelRow.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b || !st.cam || st.rec) return; e.stopPropagation();
    if ("flat" in b.dataset) return setLevel([0, 0]);
    const l = view && findFloor(view.data, upright(plan().level));
    if (l) { setLevel(l); hint.textContent = `the floor is level now (${l[0]}° and ${l[1]}°). not right? change the tilt, or reset`; }
    else hint.textContent = "no floor found: set the tilt with the two numbers";
  });
  levelRow.addEventListener("change", e => {
    const t = e.target, l = [...plan().level]; if (!("tilt" in t.dataset) || !st.cam || st.rec) return;
    if (!Number.isFinite(t.valueAsNumber)) return buildAll();
    l[+t.dataset.tilt] = t.valueAsNumber; setLevel(l); levelRow.querySelector(`[data-tilt="${t.dataset.tilt}"]`)?.focus();
  });
  timing.addEventListener("input", e => {
    const p = plan(), v = p.views[st.sel], t = e.target; if (!v) return;
    if ("hold" in t.dataset) { v.hold = +t.value; if (!v.hold) delete v.hold; t.nextElementSibling.textContent = `${(+t.value).toFixed(1)} s`; }
    else { const k = +(2 ** +t.value).toFixed(3); v.pace = k; if (k === 1) delete v.pace; t.nextElementSibling.textContent = `${k.toFixed(2)}×`; }
    setPlan({ ...p, use: "views" }, false); say();                                        // the slider in the hand stays
  });
  timing.addEventListener("change", () => buildAll());
  recRow.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return; e.stopPropagation();
    const p = plan(), what = b.dataset.do;
    if (what === "rec") return st.rec ? finishRec() : startRec();
    free(); if (what === "forget") setPlan({ ...p, path: null, use: "views" }); else setPlan({ ...p, use: what });
    st.a = 0; scrub.value = 0; st.cam = path()(0); paint();
  });
  recRow.addEventListener("input", e => {
    const t = e.target, b = t.nextElementSibling;
    if ("steady" in t.dataset) { const p = plan(); if (!p.path) return; p.path.steady = +t.value; b.textContent = `${(+t.value).toFixed(2)} s`; setPlan(p, false); }
    else if ("speed" in t.dataset) { const k = 2 ** +t.value; (node.properties ||= {}).kks_speed = k; b.textContent = `${k.toFixed(2)}×`; }
  });
  play.addEventListener("click", e => { e.stopPropagation(); if (!st.meta || st.rec) return; if (!st.playing && st.a >= 1) st.a = 0; setPlay(!st.playing); });
  scrub.addEventListener("input", () => { if (!st.meta || st.rec) return; setPlay(false); st.a = +scrub.value; st.cam = path()(st.a); paint(); });
  $("[data-render]").addEventListener("click", e => { e.stopPropagation(); const n = renderWithSavers(node); hint.textContent = `rendering${n ? ` and ${n} node(s) after it` : ""}…`; });

  let drag = null;
  cv.addEventListener("pointerdown", e => { if (!st.cam || e.button > 1) return; e.preventDefault(); e.stopPropagation(); cv.focus({ preventScroll: true }); cv.setPointerCapture(e.pointerId); free(); drag = [e.clientX, e.clientY]; });
  cv.addEventListener("pointermove", e => {
    if (!drag) return; e.stopPropagation();
    const r = cv.getBoundingClientRect(), dx = (e.clientX - drag[0]) / Math.min(r.width, r.height), dy = (e.clientY - drag[1]) / Math.min(r.width, r.height); drag = [e.clientX, e.clientY];
    if (e.shiftKey || e.buttons === 4) move(-dx, dy, 0, st.meta.size * 0.5);
    else { const k = +val("fov", 60); st.cam = { ...st.cam, yaw: st.cam.yaw - dx * k, pitch: Math.max(-89, Math.min(89, st.cam.pitch + dy * k)) }; }
    paint();
  });
  for (const t of ["pointerup", "pointercancel"]) cv.addEventListener(t, e => { if (drag) e.stopPropagation(); drag = null; });
  cv.addEventListener("wheel", e => { if (!st.cam) return; e.preventDefault(); e.stopPropagation(); move(0, 0, -Math.sign(e.deltaY), st.meta.size * 0.02); paint(); }, { passive: false });
  cv.addEventListener("keydown", e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;                                  // ComfyUI's shortcuts still work
    if (e.key !== "Escape" && e.key !== "Tab") e.stopPropagation();                   // Delete here does not delete the node
    if (!/^Key[WASDQE]$/.test(e.code) || !st.cam) return; e.preventDefault(); e.stopPropagation(); free(); if (!st.keys.size) st.last = performance.now() - 16; st.keys.add(e.code); paint(); });
  cv.addEventListener("keyup", e => { if (st.keys.delete(e.code)) e.stopPropagation(); });
  cv.addEventListener("blur", () => st.keys.clear());

  el.kksLoad = async () => {
    const m = node.properties?.kubakub_splat; if (!m?.splats) { buildAll(); return; }
    const key = m.splats.filename;
    if (view && key !== st.file) {
      const mine = st.file = key;
      try {
        const r = await fetch(viewURL(m.splats)); if (!r.ok) throw new Error(String(r.status));
        const data = new Float32Array(await r.arrayBuffer()); if (st.file !== mine || !view) return;
        view.load(data); st.meta = m; msg.style.display = "none";
        if (!st.cam || st.shown !== key) { st.rec = null; st.cam = path()(0); st.a = 0; scrub.value = 0; }
        st.shown = key;
      } catch (e) {                                     // temp is emptied when ComfyUI starts again
        if (st.file !== mine) return;
        st.file = ""; st.meta = st.cam = null; msg.style.display = "flex"; msg.textContent = "run the node once: then look around in the splat here";
      }
    } else if (st.meta) st.meta = m;
    buildAll(); paint();
  };
  for (const n of ["width", "height", "fov", "ease", "seconds", "splat_size", "background", "dream", "land_on_photo"]) {       // the live view follows the settings
    const w = W_(n); if (!w) continue; const cb = w.callback; w.callback = function () { const r = cb?.apply(this, arguments); if (n === "seconds" && !st.rec) buildAll(); paint(); return r; };
  }
  new ResizeObserver(() => { const need = ctl.offsetHeight + 230; if (ctl.offsetHeight && need !== el.kksNeed) { el.kksNeed = need; node.graph?.setDirtyCanvas(true, true); } }).observe(ctl);
  new ResizeObserver(paint).observe(stage);
  oldNote(stage, node, () => isOld(node, node.properties?.kubakub_splat, ["splat"]), () => node);
  buildAll();
  el.kksState = st;                                     // for the UI tests
  return el;
}

app.registerExtension({
  name: "kubakub.splat",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "KUBA_SplatFlight") return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      hideWidget(this.widgets?.find(w => w.name === "views"));
      const el = this.kksView = flightUI(this);
      const w = this.addDOMWidget("splat_view", "kubakub_splat", el, { serialize: false, hideOnZoom: false, getMinHeight: () => Math.max(380, el.kksNeed || 0) });
      nodeWide(w); w.serialize = false;
      this.setSize?.([Math.max(this.size?.[0] || 0, 520), Math.max(this.size?.[1] || 0, 720)]);
      return r;
    };
    const configured = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = configured?.apply(this, arguments);
      hideWidget(this.widgets?.find(w => w.name === "views"));
      requestAnimationFrame(() => this.kksView?.kksLoad());
      return r;
    };
    const executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (msg) {
      const r = executed?.apply(this, arguments);
      const m = msg?.kubakub_splat?.[0];
      if (m) { (this.properties ||= {}).kubakub_splat = { ...m, source: inputSource(this, ["splat"]) }; this.kksView?.kksLoad(); }
      return r;
    };
  },
});
