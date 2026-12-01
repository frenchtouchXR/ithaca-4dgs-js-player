// SPDX-License-Identifier: MIT
// Copyright (c) 2026 French Touch Factory / ITHACA
// Sort worker: back-to-front order of the gaussians visible at time t or a little later (sortCore.js). Never blocks
// rendering: the renderer keeps drawing with the last order received while the next one is computed.
//   { type: "add", id, count, pos, vel, opa, mot, trigs, drop?, chunk? }   { type: "remove", id }   { type: "drop" }
//   { type: "sort", id, req, time, ahead, view (16 floats, model → view), near?, cone?, helpers? }
//     → { type: "sorted", id, req, order (Float32Array), visible, ms, helpers, msOwn?, msHelpers?, msOrder? }
//     or { type: "error", id, req, message, lost? }
//   { type: "helpers", ports }: ports to the helper threads (MessageChannel), replaced between two sorts.
// 0.6.0 (shared sort of several videos, render/SplatComposite.js):
//   { type: "depths", req, items: [{ id, time, ahead, view, near?, cone? }], helpers? }
//     → { type: "depths", req, parts: [{ id, k, idx (Uint32Array, local indices), depth, dMin, dMax }], ms }
//     or { type: "depths", req, error, id, lost? }: the visible gaussians and their depths, not sorted (copies: the work
//     arrays stay here); several sets of one video (shown, next) in one message;
//   { type: "merge", req, items: [{ key, base, part? }] } → { type: "merged", req, order, visible, ms } or
//     { type: "merged", req, error }: one counting sort over the parts of several videos (worker of the composite);
//     parts are kept by key between two merges (a video whose view and time did not change is not recomputed), those
//     not named are dropped.
//   Sorts arriving while one is in progress wait for it (queue) instead of failing.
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
  if (a.error) { a.done({ message: "helper: " + a.error }); return; }
  if (!s || s.gen !== a.setGen) { a.done({ message: "set removed" }); return; }   // the player must not wait for it
  a.done(null, a.parts, a);
}

/** Visible gaussians of a set cut into chunks, part of them lent to the helpers; done(error, parts, info). */
function chunkParts(s, m, done) {
  const h = Math.max(0, Math.min(m.helpers || 0, ports.length)), T = h + 1, t0 = performance.now();
  const q = { time: m.time, ahead: m.ahead || 0, view: m.view, near: m.near ?? 1e-3, cone: m.cone || null };
  pending = { id: m.id, req: m.req, gen: ++gen, setGen: s.gen, h, parts: new Array(CHUNKS), left: h, t0, msHelpers: 0, msOwn: 0, error: null, done };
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
      a.done({ message: "helper not answering", lost: true });
    }, MUTE_MS);
  }
  for (let j = 0, to = Math.floor(CHUNKS / T); j < to; j++) {
    const c = s.chunks[j], r = visibleDepths(c.s, q.time, q.ahead, q.view, q.near, q.cone);
    pending.parts[j] = { k: r.k, idx: r.idx, depth: r.depth, dMin: r.dMin, dMax: r.dMax, base: c.base };
  }
  pending.msOwn = performance.now() - t0;
  if (!h) { const a = finish(); a.done(null, a.parts, a); }
}

/** Visible gaussians of set id at the time and view of m (one thread, or chunks with helpers); done(error, parts, info). */
function parts(m, done) {
  const s = sets.get(m.id);
  if (!s) { done({ message: "no such set" }); return; }
  if (s.chunks) {
    if (s.lost || s.chunks.some((x) => !x)) { done({ message: "chunks missing", lost: true }); return; }
    chunkParts(s, m, done);
    return;
  }
  const r = visibleDepths(s, m.time, m.ahead || 0, m.view, m.near ?? 1e-3, m.cone || null);
  done(null, [r], null);
}

function sortSet(m, next) {
  const t0 = performance.now();
  parts(m, (err, list, a) => {
    if (err) self.postMessage({ type: "error", id: m.id, req: m.req, message: err.message, lost: !!err.lost });
    else if (!a) {
      const out = order(list);
      self.postMessage({ type: "sorted", id: m.id, req: m.req, order: out, visible: out.length, ms: performance.now() - t0, helpers: 0 }, [out.buffer]);
    } else if (!a.h) {
      const out = order(list);
      self.postMessage({ type: "sorted", id: m.id, req: m.req, order: out, visible: out.length, ms: performance.now() - a.t0, helpers: 0 }, [out.buffer]);
    } else {
      const t = performance.now(), out = order(list);
      self.postMessage({ type: "sorted", id: m.id, req: m.req, order: out, visible: out.length, ms: performance.now() - a.t0,
                         msOrder: performance.now() - t, msHelpers: a.msHelpers, msOwn: a.msOwn, helpers: a.h }, [out.buffer]);
    }
    next();
  });
}

/** Parts of a set put end to end in copies (local indices: chunk bases added), for the composite's merge. */
function packParts(list) {
  let k = 0, dMin = Infinity, dMax = -Infinity;
  for (const p of list) { k += p.k; if (p.k) { if (p.dMin < dMin) dMin = p.dMin; if (p.dMax > dMax) dMax = p.dMax; } }
  const idx = new Uint32Array(k), depth = new Float32Array(k);
  let o = 0;
  for (const p of list) {
    const b = p.base || 0, I = p.idx, n = p.k;
    if (b) for (let j = 0; j < n; j++) idx[o + j] = I[j] + b;
    else idx.set(I.subarray(0, n), o);
    depth.set(p.depth.subarray(0, n), o);
    o += n;
  }
  return { k, idx, depth, dMin, dMax };
}

function depthsOf(m, next) {
  const t0 = performance.now(), out = [];
  let h = 0;
  const step = (j) => {
    if (j >= m.items.length) {
      self.postMessage({ type: "depths", req: m.req, parts: out, ms: performance.now() - t0, helpers: h },
                       out.flatMap((p) => [p.idx.buffer, p.depth.buffer]));
      next();
      return;
    }
    const it = m.items[j];
    parts({ ...it, req: m.req, helpers: m.helpers }, (err, list, a) => {
      if (err) {
        self.postMessage({ type: "depths", req: m.req, error: err.message, id: it.id, lost: !!err.lost });
        next();
        return;
      }
      if (a && a.h) h = Math.max(h, a.h);
      out.push({ id: it.id, ...packParts(list) });
      step(j + 1);
    });
  };
  step(0);
}

const cache = new Map();                                      // merge: key → part kept between two merges
function merge(m) {
  const t0 = performance.now(), list = [];
  for (const it of m.items) if (it.part) cache.set(it.key, it.part);
  const named = new Set(m.items.map((it) => it.key));
  for (const k of [...cache.keys()]) if (!named.has(k)) cache.delete(k);
  for (const it of m.items) {
    const p = cache.get(it.key);
    if (!p) { self.postMessage({ type: "merged", req: m.req, error: "part missing: " + it.key }); return; }
    list.push({ k: p.k, idx: p.idx, depth: p.depth, dMin: p.dMin, dMax: p.dMax, base: it.base });
  }
  const out = order(list);
  self.postMessage({ type: "merged", req: m.req, order: out, visible: out.length, ms: performance.now() - t0 }, [out.buffer]);
}

// sorts one at a time; the next waits in the queue (0.6.0)
let busy = false;
const queue = [];
function run(m) {
  busy = true;
  const next = () => { busy = false; if (queue.length) run(queue.shift()); };
  try {
    if (m.type === "sort") sortSet(m, next);
    else depthsOf(m, next);
  } catch (e) {
    pending = null;
    if (m.type === "sort") self.postMessage({ type: "error", id: m.id, req: m.req, message: String((e && e.message) || e), lost: !!(e && e.lost) });
    else self.postMessage({ type: "depths", req: m.req, error: String((e && e.message) || e) });
    next();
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
    if (m.type === "merge") { merge(m); return; }
    if (m.type === "sort" || m.type === "depths") { if (busy) queue.push(m); else run(m); }
  } catch (e) {
    self.postMessage({ type: "error", id: m && m.id, req: m && m.req, message: String((e && e.message) || e), lost: !!(e && e.lost) });
  }
};
