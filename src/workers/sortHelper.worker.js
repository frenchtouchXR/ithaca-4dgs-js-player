// SPDX-License-Identifier: MIT
// Copyright (c) 2026 French Touch Factory / ITHACA
// Helper thread of the sort (0.5.0, sort on several cores, see sort.worker.js; ported from the ITHACA site viewer).
// It keeps NOTHING between two sorts: it receives chunks of a set lent by the sort worker (transferred, without copy,
// with their work arrays), computes their centres and depths (visibleDepths of sortCore.js, same equations) and gives
// them back at once with their parts (views on those same arrays).
//   from the player: { type: "client", port } (a port of the sort worker; earlier ports stay open until the sort worker
//   closes them, so that a sort lent on one of them is always given back)
//   from the sort worker: { type: "compute", gen, chunks: [{ j, base, s }], time, ahead, view, near, cone }
//     → { type: "done", gen, chunks, parts: [{ j, k, idx, depth, dMin, dMax, base }], ms, error? }
import { visibleDepths, SET_ARRAYS, WORK_ARRAYS } from "./sortCore.js";

function compute(port, q) {
  const t0 = performance.now(), parts = [], send = [];
  let error = null;
  try {
    for (const x of q.chunks) {
      const r = visibleDepths(x.s, q.time, q.ahead || 0, q.view, q.near, q.cone || null);
      parts.push({ j: x.j, k: r.k, idx: r.idx.subarray(0, r.k), depth: r.depth.subarray(0, r.k), dMin: r.dMin, dMax: r.dMax, base: x.base });
    }
  } catch (e) { error = String((e && e.message) || e); }
  for (const x of q.chunks) {                                  // always given back, even after an error
    for (const k of SET_ARRAYS) if (x.s[k]) send.push(x.s[k].buffer);
    if (x.s._w) for (const k of WORK_ARRAYS) send.push(x.s._w[k].buffer);
  }
  port.postMessage({ type: "done", gen: q.gen, chunks: q.chunks, parts: error ? [] : parts, ms: performance.now() - t0, error }, send);
}

self.onmessage = ({ data: m }) => {
  if (m.type !== "client") return;
  const port = m.port;
  port.onmessage = ({ data: q }) => { if (q.type === "compute") compute(port, q); };
};
