// SPDX-License-Identifier: MIT
// Copyright (c) 2026 French Touch Factory / ITHACA
//
// SplatComposite (0.6.0): several Ithaca4DGS videos (4D videos or still 3DGS scenes) sorted TOGETHER and drawn in one
// draw call, so that the back-to-front order is right between objects that interpenetrate (a performer inside a scene,
// two performers crossing), from any viewpoint. Without it each video sorts its own gaussians and three.js orders the
// videos by their centres: wrong as soon as they overlap.
//
//   const group = new SplatComposite();  scene.add(group);
//   group.addMember(videoA); group.addMember(videoB);     // up to 16 videos, anywhere in the scene graph
//   group.removeMember(videoA);                           // drawn by itself again
//
// Each video keeps everything of its own: streaming, decoding, window of sequences, memory budget, time, sound,
// transform, framing box, colour grading (one Object3D per video, moved as usual). What changes in a composite:
//   - drawing: the composite owns textures of the same layout (A, B, C, D; E for HD 4DGS; F for SH degrees 1–3) of
//     fixed width, with a range of rows per SLOT (one sequence of one video). The sequence a video shows (and the one
//     it will show next, pre-sorted) is COPIED there on the GPU when it changes (render/gpuCopy.js, WebGL2 core, no new
//     upload from the CPU). One vertex shader (render/shaders.js, compositeVertexShader: the single-object shader with
//     its uniforms read per slot from a small texture) draws every slot with the values of its video: model-view matrix,
//     camera position, time, format, framing box, colour grading, chroma key, crossfade weights; the formulas are the
//     single object's, untouched. A slot is drawn only while its sequence is the one its video shows (the next one is
//     sorted ahead but stays hidden until its turn: no wait at the switch);
//   - sort: each video's sort worker computes the visible gaussians of its sequences and their depths in the camera
//     frame with ITS matrix and ITS time (several videos in parallel, helpers included); the composite's worker puts
//     them end to end (offset by the slot's first index) and runs ONE counting sort over all of them. A video whose
//     view and time did not change keeps its depths from the last sort (a still scene while a performer plays: only
//     the performer is recomputed). Same rules as a single video: sort skipped while the views barely move, gaussians
//     visible until the next order arrives in playback (ahead), next sequence pre-sorted;
//   - memory: the shown (and next) sequences exist twice on the GPU, in the video's textures and in the composite's
//     (stats.textureMB). The textures of a video of ONE sequence (a still 3DGS scene) only serve the composite once
//     copied: they are released (releaseSingle, default true); if the video leaves the composite, that sequence is
//     loaded again.
// A video that is not in a composite is drawn exactly as before (no code of this file runs for it).
import * as THREE from "three";
import { compositeVertexShader, fragmentShader, COMPOSITE_SLOTS, SLOT_TEXELS } from "./shaders.js";
import { quadGeometry } from "./SplatMesh.js";
import { placeholder } from "./gpuTextures.js";
import * as gpu from "./gpuCopy.js";

const W = 2048;                       // texture width of the packed layout (format/pack.js)
const MAX_MEMBERS = 16;
const MAX_INDEX_ROWS = 8192;          // indices are floats in the instance attribute: exact below 2^24 = 8192 rows × 2048
const AD = ["A", "B", "C", "D"];
const KINDS = ["AD", "E", "F"];
const MB = 1e6;

const sameOrigin = (url) => typeof location === "undefined" || url.origin === location.origin || /^(blob|data):$/.test(url.protocol);
function stubWorker(url) {
  const stub = URL.createObjectURL(new Blob([`import ${JSON.stringify(url.href)};`], { type: "text/javascript" }));
  return new Worker(stub, { type: "module" });
}

function neutralUint() {
  const t = new THREE.DataTexture(new Uint32Array(4), 1, 1, THREE.RGBAIntegerFormat, THREE.UnsignedIntType);
  t.internalFormat = "RGBA32UI";
  t.minFilter = t.magFilter = THREE.NearestFilter;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  return t;
}

/** Rows of each texture kind for the sequence of handle h. */
function rowsOf(h) {
  const J = h.jobs;
  return { AD: J.A.h, E: J.E ? J.E.h : 0, F: J.F ? J.F.h : 0 };
}

export class SplatComposite extends THREE.Mesh {
  constructor({ releaseSingle = true } = {}) {
    const ph = {};
    for (const k of [...AD, "E", "F"]) ph[k] = placeholder(W, 1);
    const neutral = { E: neutralUint(), F: neutralUint() };
    const slotData = new Float32Array(SLOT_TEXELS * COMPOSITE_SLOTS * 4);
    const slotTex = new THREE.DataTexture(slotData, SLOT_TEXELS, COMPOSITE_SLOTS, THREE.RGBAFormat, THREE.FloatType);
    slotTex.internalFormat = "RGBA32F";
    slotTex.minFilter = slotTex.magFilter = THREE.NearestFilter;
    slotTex.generateMipmaps = false;
    slotTex.needsUpdate = true;
    const material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, vertexShader: compositeVertexShader(), fragmentShader, transparent: true, depthWrite: false,
      depthTest: true, side: THREE.DoubleSide,
      blending: THREE.CustomBlending, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
      uniforms: {
        uA: { value: ph.A }, uB: { value: ph.B }, uC: { value: ph.C }, uD: { value: ph.D }, uE: { value: neutral.E }, uF: { value: neutral.F },
        uViewport: { value: new THREE.Vector2(1, 1) }, uMaxAxis: { value: 1e6 },   // as SplatMesh
        uSlots: { value: slotTex }, uBase: { value: new Int32Array(COMPOSITE_SLOTS) }, uSlotCount: { value: 0 },
      },
    });
    material.index0AttributeName = "position";            // ANGLE / Direct3D 11 (see SplatMesh)
    super(quadGeometry(0), material);
    this.type = "SplatComposite";
    this.frustumCulled = false;
    this.releaseSingle = releaseSingle;
    this.members = [];
    this._ph = ph; this._neutral = neutral; this._slotData = slotData; this._slotTex = slotTex;
    this._tex = { AD: null, E: null, F: null };           // { list: [gpu textures], h } per kind
    this._slots = [];                                      // slots of the order drawn, by first index
    this._capacity = 0;
    this._uid = 0;
    this._req = 0;
    this._sorting = null;
    this._result = null;
    this._sortDur = 0.15;
    this._cached = new Set();                              // parts kept by the merge worker
    this._partInfo = new Map();                            // key → { view, t, ahead, cone } of the part kept
    this._drawnKeys = "";
    this._vp = new THREE.Vector4();
    this._m4 = new THREE.Matrix4(); this._inv = new THREE.Matrix4(); this._v3 = new THREE.Vector3();
    this._warned = false;
    this._layout = { AD: null, E: null, F: null };          // layout of the textures drawn (_plan)
    this._maxRows = new Map();                             // video → largest rows seen per texture kind
    this.stats = { members: 0, slots: 0, visible: 0, sortMs: 0, mergeMs: 0, depthsMs: 0, sortsPerSecond: 0, sortsSkipped: 0,
                   textureMB: 0, copies: 0, copyMB: 0, copyMs: 0, reallocations: 0, released: 0, mainMs: 0, dropped: 0 };
    this._sortCount = 0; this._sortWindow = performance.now();
    const u = new URL("../workers/sort.worker.js", import.meta.url);
    this._merger = sameOrigin(u) ? new Worker(new URL("../workers/sort.worker.js", import.meta.url), { type: "module" }) : stubWorker(u);
    this._merger.onmessage = ({ data }) => this._onMerged(data);
  }

  // ── members ───────────────────────────────────────────────────────────────────────────────────────────────────
  /** Adds an Ithaca4DGS video: from now on it is sorted with the others and drawn by this composite. */
  addMember(v) {
    if (!v || typeof v._groupWish !== "function") throw new Error("SplatComposite: an Ithaca4DGS object is expected");
    if (this.members.includes(v)) return this;
    if (this.members.length >= MAX_MEMBERS) throw new Error(`SplatComposite: ${MAX_MEMBERS} videos at most`);
    if (v._group) v._group.removeMember(v);
    v._group = this;
    v._groupUid = ++this._uid;
    v._wish = null;
    v._sorting = null;                                     // an order of its own still on its way is ignored
    v.mesh.visible = false;
    for (const x of v._entries.values()) { x.order = false; x.sortView = null; }
    this.members.push(v);
    this.stats.members = this.members.length;
    return this;
  }

  /** Removes a video: drawn by itself again (sorted again on its own). */
  removeMember(v) {
    const i = this.members.indexOf(v);
    if (i < 0) return this;
    this.members.splice(i, 1);
    this._maxRows.delete(v);
    if (this._sorting && this._sorting.waiting.has(v)) this._cancel();
    v._sorting = null;
    v._groupLeave();
    this.stats.members = this.members.length;
    return this;
  }

  _cancel() {
    if (this._sorting) for (const m of this._sorting.waiting) if (m._sorting && m._sorting.group) m._sorting = null;
    this._sorting = null;
  }

  /** Visible: the video and all its parents, up to the root of this composite's scene. */
  _shown(m) {
    let root = this;
    while (root.parent) root = root.parent;
    for (let o = m; o; o = o.parent) { if (!o.visible) return false; if (!o.parent) return o === root; }
    return false;
  }

  // ── per frame ─────────────────────────────────────────────────────────────────────────────────────────────────
  // As for a single video, the update runs in updateMatrixWorld, BEFORE three.js uploads the buffers of the frame (the
  // new order and the textures of its sequences change together); onBeforeRender only remembers the renderer and the
  // camera, and writes the per-slot values of the camera being drawn (each eye in XR).
  updateMatrixWorld(force) {
    super.updateMatrixWorld(force);
    if (this._renderer) this._update(this._renderer, this._camera);
  }

  _update(renderer, camera) {
    const t0 = performance.now();
    this._ticked = true;
    if (this._result) this._apply(renderer);
    for (const m of this.members) {
      m.updateWorldMatrix(true, true);
      m._sortDur = this._sortDur;                          // its pre-sort rule follows the shared sort's duration
      m._update(renderer, camera);
    }
    if (this._sorting && t0 - this._sorting.t0 > 10000) this._cancel();   // lost answer: sort again
    if (!this._sorting) this._request(camera);
    this.stats.mainMs = performance.now() - t0;
  }

  onBeforeRender(renderer, scene, camera) {
    const first = !this._renderer;
    this._renderer = renderer;
    this._camera = camera;
    const frame = renderer.info.render.frame;
    if (frame !== this._lastFrame) {                      // once per frame (XR draws the object once per eye)
      this._lastFrame = frame;
      if (!this._ticked || first) this._update(renderer, camera);   // host scene without matrix auto-update
      this._ticked = false;
    }
    renderer.getCurrentViewport(this._vp);
    this.material.uniforms.uViewport.value.set(this._vp.z, this._vp.w);
    this._writeSlots(camera);
  }

  /** Per-slot values for the camera being drawn: those of the video's own splat mesh (the same uniforms it would
      draw with), its model-view matrix and the camera position in its model space. */
  _writeSlots(camera) {
    const D = this._slotData, m4 = this._m4, inv = this._inv, cp = this._v3, vis = new Map();
    D.fill(0);
    this._slots.forEach((sl, s) => {
      const m = sl.m;
      if (!vis.has(m)) vis.set(m, this.members.includes(m) && this._shown(m));
      if (!vis.get(m) || m.mesh.current !== sl.h) return;
      const U = m.mesh.material.uniforms, o = s * SLOT_TEXELS * 4;
      const put = (k, a, b, c, d) => { const p = o + k * 4; D[p] = a; D[p + 1] = b; D[p + 2] = c; D[p + 3] = d; };
      m4.multiplyMatrices(camera.matrixWorldInverse, m.mesh.matrixWorld);
      D.set(m4.elements, o);
      inv.copy(m.mesh.matrixWorld).invert();
      cp.setFromMatrixPosition(camera.matrixWorld).applyMatrix4(inv);
      put(4, cp.x, cp.y, cp.z, U.uTime.value);
      put(5, 1, U.uTrigs.value, U.uTScale.value, U.uTCut.value);
      put(6, U.uShScale.value, U.uShDeg.value, U.uBoxMode.value, U.uCCOn.value);
      put(7, U.uSideW.value.x, U.uSideW.value.y, U.uOpacity.value, U.uCKOn.value);
      put(8, U.uCKBox.value, sl.pos.E * W, sl.pos.F * W, 0);
      if (U.uBoxMode.value !== 0 || U.uCKBox.value !== 0) {
        D.set(U.uToScene.value.elements, o + 9 * 4);
        const c = U.uBoxCenter.value, h = U.uBoxHalf.value;
        put(13, c.x, c.y, c.z, 0); put(14, h.x, h.y, h.z, 0);
      }
      if (U.uCCOn.value === 1) {
        const g = U.uCCGain.value, q = U.uCCParam.value;
        put(15, g.x, g.y, g.z, 0); put(16, q.x, q.y, q.z, q.w);
      }
      if (U.uCKOn.value === 1) {
        put(17, U.uCKH.value.x, U.uCKH.value.y, U.uCKS.value.x, U.uCKS.value.y);
        put(18, U.uCKV.value.x, U.uCKV.value.y, 0, 0);
        const c = U.uCKC.value, d = U.uCKD.value;
        put(19, c.x, c.y, c.z, 0); put(20, d.x, d.y, d.z, 0);
      }
    });
    this._slotTex.needsUpdate = true;
  }

  // ── shared sort ───────────────────────────────────────────────────────────────────────────────────────────────
  /** Plans the next order: the sequences each visible video wants, their slots (kept where they are, else placed in
      free rows, else every slot laid out again in larger textures), and the videos whose depths must be recomputed. */
  _request(camera) {
    const items = [], keys = [];
    let fresh = 0;
    for (const m of this.members) {
      if (!m._wish || !m._wish.list.length || !this._shown(m)) continue;
      const mv = m._mvFor(camera).elements, cone = m._wish.cone, N1 = Math.max(1, m.totalFrames - 1);
      const ahead = m.playing ? Math.min(1, ((2.5 * this._sortDur + 0.05) * m.fps) / N1) : 0;
      const need = m.playing ? ((1.5 * this._sortDur + 0.05) * m.fps) / N1 : 0;
      for (const w of m._wish.list) {
        // a single sequence whose only GPU copy was the composite's, dropped meanwhile: loaded again
        if (w.e.handle.groupOnly && !this._slots.some((sl) => sl.h === w.e.handle)) {
          for (const [k, x] of [...m._entries]) if (x === w.e) { m._release(x); m._entries.delete(k); }
          continue;
        }
        const key = m._groupUid + ":" + w.e.id, info = this._partInfo.get(key);
        // same skip rule as a single video's sort (Ithaca4DGS._sort)
        const keep = this._cached.has(key) && info && !cone === !info.cone && w.t >= info.t - 1e-9 && m._sameView(info.view, mv)
                     && w.t + need <= info.t + info.ahead + 1e-9;
        items.push({ m, e: w.e, h: w.e.handle, key, t: w.t, ahead, view: Float32Array.from(mv), cone, fresh: !keep, up: !!w.up });
        keys.push(key);
        if (!keep) fresh++;
      }
    }
    const sig = keys.join(",");
    if (!fresh && sig === this._drawnKeys) { this.stats.sortsSkipped++; return; }
    const plan = this._plan(items);
    if (!plan) return;
    const req = ++this._req, now = performance.now();
    const s = this._sorting = { req, t0: now, plan, sig, waiting: new Set(), parts: new Map(), info: new Map() };
    const byMember = new Map();
    for (const it of plan.items) if (it.fresh) (byMember.get(it.m) || byMember.set(it.m, []).get(it.m)).push(it);
    for (const [m, list] of byMember) {
      const big = list.some((it) => it.e.count >= 200000);
      const h = m._helpersMax && big ? m._ensureHelpers(m._choice.helpersForSort()) : 0;
      s.waiting.add(m);
      m._sorting = { group: true, t0: now, req: -1 };     // its helpers stay open meanwhile (_reduceHelpers)
      for (const it of list) s.info.set(it.key, { view: it.view, t: it.t, ahead: it.ahead, cone: !!it.cone });
      m._sorter.postMessage({ type: "depths", req, helpers: h,
                              items: list.map((it) => ({ id: it.e.id, time: it.t, ahead: it.ahead, view: it.view, near: 1e-3, cone: it.cone })) });
    }
    if (!s.waiting.size) this._postMerge(s);
  }

  /** Slots of the next order (items: sequences wanted, hidden videos keep theirs). Fixed layout, no fragmentation: in
      each texture kind, every video has its own regions, one after the other in the order of the members — 2 (sequence
      shown, next one; they swap) or 1 for a video of one sequence — each of the size of its largest sequence seen so far
      (never smaller while it is a member). A sequence keeps its region while it is wanted; a new one takes the free
      region of its video (copy from the video's textures). Everything is laid out again (copies from the old textures)
      only when a video comes or goes or when a larger sequence arrives. */
  _plan(items) {
    const gl = this._renderer.getContext(), maxRows = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    const old = new Map(this._slots.map((sl) => [sl.h, sl]));
    // hidden videos keep their slots (no new copy when they come back; a single sequence whose own textures were released
    // has its only GPU copy there)
    const hidden = this._slots.filter((sl) => this.members.includes(sl.m) && !this._shown(sl.m) && !items.some((it) => it.h === sl.h)
                                             && (sl.e.state === "ready" || sl.h.groupOnly));
    let list = items.concat(hidden.map((sl) => ({ m: sl.m, e: sl.e, h: sl.h, key: sl.key, hidden: true })));
    const regions = (l) => {
      const per = new Map();
      for (const it of l) {
        let r = per.get(it.m);
        if (!r) per.set(it.m, (r = { m: it.m, n: 0, R: { ...(this._maxRows.get(it.m) || { AD: 0, E: 0, F: 0 }) } }));
        r.n++;
        const rw = rowsOf(it.h);
        for (const k of KINDS) r.R[k] = Math.max(r.R[k], rw[k]);
      }
      for (const r of per.values()) r.n = Math.max(r.n, r.m.sequences.length === 1 && !r.m._zones.length ? 1 : 2);
      return [...per.values()].sort((a, b) => this.members.indexOf(a.m) - this.members.indexOf(b.m));
    };
    const total = (l, k) => regions(l).reduce((a, r) => a + r.n * r.R[k], 0);
    const fits = (l) => total(l, "AD") <= Math.min(maxRows, MAX_INDEX_ROWS) && total(l, "E") <= maxRows && total(l, "F") <= maxRows
                        && l.length <= COMPOSITE_SLOTS;
    // too large for the textures: next sequences left out first, then hidden videos, then the last videos
    for (const drop of [(it) => it.up, (it) => it.hidden]) if (!fits(list)) list = list.filter((it) => !drop(it));
    while (list.length && !fits(list)) list = list.filter((it) => it.m !== list[list.length - 1].m);
    if (list.length < items.length + hidden.length) {
      this.stats.dropped = items.length + hidden.length - list.length;
      if (!this._warned) { this._warned = true; console.warn("SplatComposite: too many gaussians for one composite, some sequences are not drawn"); }
    }
    const regs = regions(list);
    for (const r of regs) this._maxRows.set(r.m, { ...r.R });
    const slots = list.map((it) => ({ m: it.m, e: it.e, h: it.h, key: it.key, part: !it.hidden, rows: rowsOf(it.h),
                                      pos: { AD: 0, E: 0, F: 0 }, src: { AD: null, E: null, F: null }, from: { AD: 0, E: 0, F: 0 } }));
    const H = {}, realloc = {}, layout = {};
    for (const k of KINDS) {
      const cur = this._tex[k], need = regs.filter((r) => r.R[k] > 0);
      const sig = need.map((r) => `${r.m._groupUid}x${r.n}:${r.R[k]}`).join(",");
      if (!need.length) { H[k] = 0; realloc[k] = !!cur; layout[k] = null; continue; }
      const same = !!(cur && this._layout[k] && this._layout[k] === sig);
      const starts = new Map();
      let at = 0;
      for (const r of need) { starts.set(r.m, Array.from({ length: r.n }, (_, j) => at + j * r.R[k])); at += r.n * r.R[k]; }
      H[k] = same ? cur.h : at;
      realloc[k] = !same;
      layout[k] = sig;
      if (!same) this.stats.layout = `${k}: ${cur ? cur.h : 0} → ${at} rows (${need.length} videos)`;
      for (const r of need) {
        const st = starts.get(r.m), used = new Set(), rest = [];
        for (const sl of slots) {
          if (sl.m !== r.m || !(sl.rows[k] > 0)) continue;
          const o = old.get(sl.h);
          if (same && o && st.includes(o.pos[k]) && !used.has(o.pos[k])) { sl.pos[k] = o.pos[k]; sl.src[k] = "same"; used.add(o.pos[k]); }
          else rest.push(sl);
        }
        for (const sl of rest) {
          const o = old.get(sl.h), p = st.find((x) => !used.has(x));
          used.add(p);
          sl.pos[k] = p;
          if (o && cur && !same && o.rows[k] === sl.rows[k]) { sl.src[k] = "old"; sl.from[k] = o.pos[k]; }
          else sl.src[k] = "member";
        }
      }
    }
    slots.sort((a, b) => a.pos.AD - b.pos.AD);
    const kept = new Set(slots.map((sl) => sl.key));
    return { slots, H, realloc, layout, items: items.filter((it) => kept.has(it.key)) };
  }

  /** Depths of a video's sequences (its sort worker): in once every video asked has answered, then the merge. */
  _onDepths(m, data) {
    const s = this._sorting;
    if (!s || data.req !== s.req || !s.waiting.has(m)) return;
    if (m._sorting && m._sorting.group) m._sorting = null;
    if (data.error) {
      // helpers failing: one thread from now on; chunks lost: that sequence is released and loaded again
      if (data.lost || /^helper/.test(data.error)) m._choice.fallback();
      if (data.lost) for (const [k, e] of m._entries) if (e.id === data.id) { m._release(e); m._entries.delete(k); }
      this._cancel();
      return;
    }
    for (const p of data.parts) s.parts.set(m._groupUid + ":" + p.id, p);
    m.stats.sortMs = data.ms;
    m.stats.sortHelpers = data.helpers || 0;
    if (m.playing && m._started) m._choice.note(data.helpers || 0, data.ms);
    this.stats.depthsMs = Math.max(s.depthsMs || 0, data.ms);
    s.depthsMs = this.stats.depthsMs;
    s.waiting.delete(m);
    if (!s.waiting.size) this._postMerge(s);
  }

  _postMerge(s) {
    const items = [], send = [];
    for (const sl of s.plan.slots) {
      if (!sl.part) continue;
      const p = s.parts.get(sl.key);
      items.push({ key: sl.key, base: sl.pos.AD * W, part: p || null });
      if (p) send.push(p.idx.buffer, p.depth.buffer);
    }
    // what the merge worker keeps from now on
    this._cached = new Set(items.map((x) => x.key));
    for (const k of [...this._partInfo.keys()]) if (!this._cached.has(k)) this._partInfo.delete(k);
    for (const [k, v] of s.info) this._partInfo.set(k, v);
    s.tm = performance.now();
    this._merger.postMessage({ type: "merge", req: s.req, items }, send);
  }

  _onMerged(data) {
    const s = this._sorting;
    if (!s || data.req !== s.req) return;
    this._sorting = null;
    if (data.error) { this._cached.clear(); this._partInfo.clear(); return; }
    const now = performance.now(), ms = now - s.t0;
    this._sortDur = 0.8 * this._sortDur + 0.2 * Math.min(1, ms / 1000);
    this.stats.sortMs = ms;
    this.stats.mergeMs = data.ms;
    this._sortCount++;
    if (now - this._sortWindow > 1000) {
      this.stats.sortsPerSecond = (this._sortCount * 1000) / (now - this._sortWindow);
      this._sortCount = 0; this._sortWindow = now;
    }
    this._result = { order: data.order, plan: s.plan, sig: s.sig };
  }

  /** The order received, with its slots: textures laid out again if planned, sequences copied, order set. Discarded if a
      sequence to copy is gone meanwhile (a new sort follows). */
  _apply(renderer) {
    const { order, plan, sig } = this._result;
    this._result = null;
    const live = (sl) => this.members.includes(sl.m);
    const source = (sl) => sl.e.state === "ready" && !sl.h.groupOnly && sl.h.remaining <= 0 && sl.h.jobs.A.gl;
    for (const sl of plan.slots) if (live(sl) && KINDS.some((k) => sl.src[k] === "member") && !source(sl)) return;
    const work = KINDS.some((k) => plan.realloc[k]) || plan.slots.some((sl) => live(sl) && KINDS.some((k) => sl.src[k] === "member"));
    if (work) {
      const t0 = performance.now(), s = gpu.begin(renderer), gl = s.gl, fresh = {};
      for (const k of KINDS) {
        if (!plan.realloc[k] || !plan.H[k]) continue;
        fresh[k] = { h: plan.H[k], list: (k === "AD" ? AD : [k]).map(() => gpu.allocate(s, W, plan.H[k])) };
        this.stats.reallocations++;
      }
      for (const sl of plan.slots) {
        if (!live(sl)) continue;
        for (const k of KINDS) {
          const n = sl.rows[k], how = sl.src[k];
          if (!n || how === "same") continue;
          const dst = (fresh[k] || this._tex[k]).list;
          if (how === "old") this._tex[k].list.forEach((x, j) => gpu.copyRows(s, x.t, false, sl.from[k], dst[j], sl.pos[k], n, W));
          else (k === "AD" ? AD : [k]).forEach((name, j) => {
            const job = sl.h.jobs[name];
            gpu.copyRows(s, job.gl.t, job.float, 0, dst[j], sl.pos[k], n, W);
          });
          this.stats.copies++;
        }
      }
      for (const k of KINDS) {
        if (!plan.realloc[k]) continue;
        if (this._tex[k]) for (const x of this._tex[k].list) gl.deleteTexture(x.t);
        this._tex[k] = fresh[k] || null;
      }
      // a video of one sequence (still 3DGS scene): its own textures only served this copy
      if (this.releaseSingle) for (const sl of plan.slots) {
        const m = sl.m;
        if (!live(sl) || sl.h.groupOnly || m.sequences.length !== 1 || m._zones.length || sl.e.kind !== "seq") continue;
        for (const j of Object.values(sl.h.jobs)) if (j.gl) { gl.deleteTexture(j.gl.t); j.gl = null; }
        sl.h.groupOnly = true;
        this.stats.released++;
      }
      gpu.end(s);
      this.stats.copyMB += s.bytes / MB;
      this.stats.copyMs = performance.now() - t0;
      const P = renderer.properties;
      for (const k of KINDS) {
        const names = k === "AD" ? AD : [k], T = this._tex[k];
        names.forEach((name, j) => { if (T) P.get(this._ph[name]).__webglTexture = T.list[j].t; });
        if (k !== "AD") this.material.uniforms["u" + k].value = T ? this._ph[k] : this._neutral[k];
      }
      this.stats.textureMB = Math.round(KINDS.reduce((a, k) => a + (this._tex[k] ? this._tex[k].h * W * 16 * this._tex[k].list.length : 0), 0) / MB);
    }
    // slots and order
    this._layout = plan.layout;
    this._slots = plan.slots;
    const B = this.material.uniforms.uBase.value;
    B.fill(0x7fffffff);
    plan.slots.forEach((sl, j) => { B[j] = sl.pos.AD * W; });
    this.material.uniforms.uSlotCount.value = plan.slots.length;
    this._setOrder(order);
    this._drawnKeys = sig;
    this.stats.slots = plan.slots.length;
    this.stats.visible = order.length;
    // the sequences of this order are sorted for their videos (their own rules: shown, held, waiting)
    const inOrder = new Set(plan.slots.filter((sl) => sl.part).map((sl) => sl.e));
    for (const m of this.members) {
      if (!plan.slots.some((sl) => sl.part && sl.m === m)) continue;
      for (const x of m._entries.values()) x.order = inOrder.has(x);
      m.stats.visible = order.length;
      m.stats.gaussians = m.mesh.current ? m.mesh.current.count : 0;
    }
  }

  _setOrder(order) {
    let g = this.geometry;
    const n = order.length;
    if (n > this._capacity) {
      // a new geometry, never the instanced attribute replaced in place (ANGLE / Direct3D 11, see SplatMesh)
      this._capacity = Math.ceil(n * 1.25);
      const ng = quadGeometry(this._capacity);
      this.geometry = ng;
      g.dispose();
      g = ng;
    }
    if (!n) { g.instanceCount = 0; return; }
    const attr = g.attributes.splatIndex;
    attr.array.set(order);
    if (attr.clearUpdateRanges) { attr.clearUpdateRanges(); attr.addUpdateRange(0, n); }
    attr.needsUpdate = true;
    g.instanceCount = n;
  }

  raycast() {}

  /** GPU memory of the composite's own textures (bytes). */
  textureBytes() { return KINDS.reduce((a, k) => a + (this._tex[k] ? this._tex[k].h * W * 16 * this._tex[k].list.length : 0), 0); }

  dispose() {
    for (const m of [...this.members]) this.removeMember(m);
    this._merger.terminate();
    if (this._renderer) {
      const gl = this._renderer.getContext();
      for (const k of KINDS) if (this._tex[k]) for (const x of this._tex[k].list) gl.deleteTexture(x.t);
    }
    this._tex = { AD: null, E: null, F: null };
    for (const t of Object.values(this._neutral)) t.dispose();
    this._slotTex.dispose();
    this.geometry.dispose();
    this.material.dispose();
    this.removeFromParent();
  }
}
