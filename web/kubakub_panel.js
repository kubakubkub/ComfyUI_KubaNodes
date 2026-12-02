// What every kubakub panel on a node (a DOM widget) needs.

import { app } from "../../scripts/app.js";

// The panel is always as wide as its node. ComfyUI's right side panel draws a selected node's custom widgets a second
// time and writes its own width into the same widget (WidgetLegacy: widget.width = the side panel's); the node would
// keep that width. Without a width of its own the widget gets the node's.
export function nodeWide(w) {
  Object.defineProperty(w, "width", { configurable: true, get: () => undefined, set() {} });
  return w;
}

// ---- a panel that shows the files of the last run: is its input still the same?
// What feeds these inputs, as text: the nodes before them, how they are connected and what they are set to. Kept with
// the run's files (meta.source) and compared later. A file replaced under its old name looks the same.
export function inputSource(node, names) {
  const seen = new Set(), out = [];
  const walk = (n, i, name) => {
    // a node without a graph (some switch and subgraph nodes after a run) makes ComfyUI's getInputLink throw: the
    // walk then stops there instead of breaking the panel
    if (!n?.graph || n.inputs?.[i]?.link == null) return;
    let l = null, from = null;
    try { l = n.getInputLink?.(i); from = l ? n.getInputNode?.(i) : null; } catch { return; }
    if (!l) return;
    out.push(`${name}<${l.origin_id}.${l.origin_slot}`);
    if (!from || seen.has(from.id)) return; seen.add(from.id);
    out.push(`${from.id} ${from.type} ${from.mode || 0} ` + JSON.stringify((from.widgets || []).filter(w => w.serialize !== false && w.options?.serialize !== false
      && ["string", "number", "boolean"].includes(typeof w.value)).map(w => [w.name, w.value])));
    (from.inputs || []).forEach((_, k) => walk(from, k, `${from.id}.${k}`));
  };
  for (const name of names) walk(node, node.inputs?.findIndex(x => x.name === name) ?? -1, name);
  return out.join(" | ");
}
// meta = what the last run left on the node (one from before 'source' was kept: not known, so not old)
export const isOld = (node, meta, names) => !!node.graph && !!meta && meta.source !== undefined && meta.source !== inputSource(node, names);

// ComfyUI's partial run takes output nodes; in a subgraph the node's own id is not enough
export const runsAlone = n => !!n?.graph && n.graph.isRootGraph !== false && !!n.constructor?.nodeData?.output_node;
export const runAlone = n => app.queuePrompt(0, 1, [String(n.id)]);

// The same note on every such panel, in the lower right of its picture (labels use the other corners). old() -> true = show it; runs() -> the node whose
// run brings the new input (the note is a button when that node can run alone), else it only says to press Run.
export function oldNote(stage, node, old, runs) {
  const b = document.createElement("button");
  b.style.cssText = "display:none;position:absolute;right:8px;bottom:8px;z-index:3;max-width:calc(100% - 16px);"
    + "font:600 11px 'Hanken Grotesk KKD',system-ui,sans-serif;text-transform:lowercase;border:1px solid #f18a58;"
    + "background:#1d1b20;color:#f18a58;border-radius:999px;padding:2px 10px;line-height:16px";
  b.dataset.old = "";
  stage.appendChild(b);
  for (const t of ["pointerdown", "pointerup", "dblclick"]) b.addEventListener(t, e => e.stopPropagation());
  b.addEventListener("click", e => { e.stopPropagation(); const n = runs?.(); if (runsAlone(n)) runAlone(n); });
  const check = () => {
    const on = !!old(); b.style.display = on ? "block" : "none"; if (!on) return;
    const n = runs?.(), can = runsAlone(n);
    b.textContent = can ? "input changed · load the new one" : "input changed · this is the last run · press run";
    b.title = can ? `runs only ${n === node ? "this node" : "the tracker"} and what feeds it` : "";
    b.style.pointerEvents = can ? "auto" : "none"; b.style.cursor = can ? "pointer" : "default";
  };
  let added = false;                                // polled: nothing tells a node that a node before it changed
  const watch = setInterval(() => { if (node.graph) added = true; else if (added) return clearInterval(watch);
    if (stage.isConnected) check(); }, 500);
}
