// SPDX-License-Identifier: MIT
// Copyright (c) 2026 French Touch Factory / ITHACA
// Sort worker: back-to-front order of the gaussians visible at time t or a little later (sortCore.js). Never blocks
// rendering: the renderer keeps drawing with the last order received while the next one is computed.
//   { type: "add", id, count, pos, vel, opa, mot, trigs, drop?, chunk? }   { type: "remove", id }   { type: "drop" }
//   { type: "sort", id, req, time, ahead, view (16 floats, model → view), near?, cone?, helpers? }
//     → { type: "sorted", id, req, order (Float32Array), visible, ms, helpers, msOwn?, msHelpers?, msOrder? }
//     or { type: "error", id, req, message, lost? }
//   { type: "helpers", ports }: ports to the helper threads (MessageChannel), replaced between two sorts.
// 0.4.0: "drop" (or "add" with drop: [...]) hands over arrays already copied to the GPU only to be released here, off the
// display thread.
// 0.5.0 (sort on several cores, as the ITHACA site viewer 20261127h): a set of 200 000 gaussians or more added with
// `chunk` is cut once, here, into 24 chunks (copied array by array: memory peak of one array). At each sort the chunks are
// LENT to the h helpers asked for (transferred without copy with their work arrays) and come back with their parts: the
// helpers keep nothing between two sorts, h may change from one sort to the next, the memory stays that of one thread,
// and the order is the same as on one thread (parts put end to end in chunk order, common bounds, one counting sort). A
// helper that does not answer within 5 s: its chunks are lost, the set is reported lost (the player reloads it).
// No SharedArrayBuffer (pages are often not cross-origin isolated).
import { visibleDepths, order, SET_ARRAYS, WORK_ARRAYS, SET_STRIDES } from "./sortCore.js";

const CHUNK_MIN = 200000, CHUNKS = 24, MUTE_MS = 5000;
const sets = new Map();
let ports = [], nextPorts = null, pending = null, gen = 0, setGen = 0;

/** Chunks [{ base, s }] copied array by array (memory peak: one array). */
function cut(s) {
  const n = s.n, bounds = Array.from({ length: CHUNKS + 1 }, (_, j) => Math.round((n * j) / CHUNKS));
  const chunks = Array.from({ length: CHUNKS }, (_, j) => ({ base: bounds[j], s: { n: bounds[j + 1] - bounds[j], trigs: s.trigs, _w: null } }));
  for (const name of SET_ARRAYS) {
    const v = s[name], st = SET_STRIDES[name];
    for (let j = 0; j < CHUNKS; j++) chunks[j].s[name] = v ? v.slice(bounds[j] * st, bounds[j + 1] * st) : null;
    s[name] = null;                                           // whole array released before the next one
  }
  s.chunks = chunks;
}

const buffersOf = (c) => {
  const l = [];
  for (const name of SET_ARRAYS) if (c.s[name]) l.push(c.s[name].buffer);
  if (c.s._w) for (const k of WORK_ARRAYS) l.push(c.s._w[k].buffer);
  return l;
};

function setPorts(p) {
  if (pending) { nextPorts = p; return; }                     // a sort in progress: after it
  for (const old of ports) if (!p.includes(old)) try { old.close(); } catch (e) { /* closed */ }
  ports = p;
  ports.forEach((port) => { port.onmessage = ({ data: r }) => fromHelper(r); });
}

function finish() {
  const a = pending;
  pending = null;
  clearTimeout(a.timer);
  if (nextPorts) { const p = nextPorts; nextPorts = null; setPorts(p); }
  return a;
}

function fromHelper(r) {
  const a = pending;
  if (!a || r.gen !== a.gen) return;                          // answer of an earlier sort
  const s = sets.get(a.id);
  if (s && s.gen === a.setGen) for (const x of r.chunks) s.chunks[x.j] = { base: x.base, s: x.s };   // chunks given back
  if (r.error) a.error = r.error;
  for (const p of r.parts || []) a.parts[p.j] = p;
  a.msHelpers = Math.max(a.msHelpers, r.ms || 0);
  if (--a.left > 0) return;
  finish();
  if (a.error) { self.postMessage({ type: "error", id: a.id, req: a.req, message: "helper: " + a.error }); return; }
  if (!s || s.gen !== a.setGen) {                            // removed meanwhile: the player must not wait for it
    self.postMessage({ type: "error", id: a.id, req: a.req, message: "set removed" });
    return;
  }
  const t = performance.now(), out = order(a.parts);
  self.postMessage({ type: "sorted", id: a.id, req: a.req, order: out, visible: out.length, ms: performance.now() - a.t0,
                     msOrder: performance.now() - t, msHelpers: a.msHelpers, msOwn: a.msOwn, helpers: a.h }, [out.buffer]);
}

function sortChunks(s, m) {
  const h = Math.max(0, Math.min(m.helpers || 0, ports.length)), T = h + 1, t0 = performance.now();
  const q = { time: m.time, ahead: m.ahead || 0, view: m.view, near: m.near ?? 1e-3, cone: m.cone || null };
  pending = { id: m.id, req: m.req, gen: ++gen, setGen: s.gen, h, parts: new Array(CHUNKS), left: h, t0, msHelpers: 0, msOwn: 0, error: null };
  for (let t = 1; t < T; t++) {
    const from = Math.floor((CHUNKS * t) / T), to = Math.floor((CHUNKS * (t + 1)) / T), send = [], list = [];
    for (let j = from; j < to; j++) { const c = s.chunks[j]; list.push({ j, base: c.base, s: c.s }); send.push(...buffersOf(c)); s.chunks[j] = null; }
    ports[t - 1].postMessage({ type: "compute", gen: pending.gen, chunks: list, ...q }, send);
  }
  if (h) {
    const g = pending.gen;
    pending.timer = setTimeout(() => {                        // a mute helper: its chunks are lost, the set is reloaded
      if (pending?.gen !== g) return;
      const a = finish(), st = sets.get(a.id);
      if (st && st.gen === a.setGen) st.lost = true;
      self.postMessage({ type: "error", id: a.id, req: a.req, message: "helper not answering", lost: true });
    }, MUTE_MS);
  }
  for (let j = 0, to = Math.floor(CHUNKS / T); j < to; j++) {
    const c = s.chunks[j], r = visibleDepths(c.s, q.time, q.ahead, q.view, q.near, q.cone);
    pending.parts[j] = { k: r.k, idx: r.idx, depth: r.depth, dMin: r.dMin, dMax: r.dMax, base: c.base };
  }
  pending.msOwn = performance.now() - t0;
  if (!h) {
    const a = finish(), out = order(a.parts);
    self.postMessage({ type: "sorted", id: m.id, req: m.req, order: out, visible: out.length, ms: performance.now() - t0, helpers: 0 }, [out.buffer]);
  }
}

self.onmessage = ({ data: m }) => {
  try {
    if (m.type === "helpers") { setPorts(m.ports || []); return; }
    if (m.type === "add") {
      const s = { n: m.count, pos: m.pos, vel: m.vel, opa: m.opa, mot: m.mot || null, trigs: m.trigs || null, _w: null, chunks: null, gen: ++setGen };
      if (m.chunk && s.n >= CHUNK_MIN) cut(s);
      sets.set(m.id, s);
      return;
    }
    if (m.type === "remove") { sets.delete(m.id); return; }
    if (m.type === "drop") return;                             // transferred buffers released with this message
    if (m.type === "sort") {
      const s = sets.get(m.id);
      if (!s) { self.postMessage({ type: "error", id: m.id, req: m.req, message: "no such set" }); return; }
      if (pending) throw new Error("a sort is already in progress");
      if (s.chunks) {
        if (s.lost || s.chunks.some((x) => !x)) throw Object.assign(new Error("chunks missing"), { lost: true });
        sortChunks(s, m);
        return;
      }
      const t0 = performance.now(), r = visibleDepths(s, m.time, m.ahead || 0, m.view, m.near ?? 1e-3, m.cone || null);
      const out = order([r]);
      self.postMessage({ type: "sorted", id: m.id, req: m.req, order: out, visible: out.length, ms: performance.now() - t0, helpers: 0 }, [out.buffer]);
    }
  } catch (e) {
    self.postMessage({ type: "error", id: m && m.id, req: m && m.req, message: String((e && e.message) || e), lost: !!(e && e.lost) });
  }
};
