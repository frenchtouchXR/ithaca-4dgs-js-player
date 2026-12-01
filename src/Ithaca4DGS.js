// SPDX-License-Identifier: MIT
// Copyright (c) 2026 French Touch Factory / ITHACA
//
// Ithaca4DGS: an ITHACA 4D Gaussian Splatting video as a three.js object. Add it to any scene (VR, AR or flat), move,
// rotate and scale it like any Object3D; it plays by itself while it is rendered.
//
//   const v = new Ithaca4DGS({ src: "video.4dgs", loop: true, autoplay: true, listener });   // listener: THREE.AudioListener
//   scene.add(v);
//   v.play(); v.pause(); v.currentTime = 1.5; v.duration; v.addEventListener("ready", …);
//
// Events: "load" (index read), "ready" (first sequence on screen), "waiting" / "playing" (buffering), "ended",
// "error" ({ error }), "progress" ({ loaded, total } sequences).
// Speed first: decoding and sorting run in workers, the render loop never waits for them; the sequences ahead are
// fetched, decoded (several in parallel), uploaded to the GPU and pre-sorted before they are needed.
// 0.4.0 (smooth playback, no frame over 25 ms at sequence changes on a desktop GPU):
//   - a window of sequences ahead kept loaded (memory budget of the device), decoded by `decoders` workers in parallel;
//   - GPU uploads by bands of rows within a byte budget per frame (≈ 4 ms, measured), earliest needed first; textures of
//     released sequences reused on desktop (render/gpuTextures.js); finishing work spread one step per frame;
//   - arrays already on the GPU released in the sort worker, not on the display thread;
//   - crossfade of videos rendered with a transition: junction models (both sequences sorted as one, format/junction.js)
//     prepared off the main thread (decode and junction workers, transfers without copies), weights continuous over the
//     whole overlap at constant density, junction kept to the end of its overlap;
//   - sound clock: time never goes back, output timestamp of the audio context when there is one, soft catch-up (±25 %)
//     up to 1 s of drift; hard jump only at start, loop, pause / seek or beyond 1 s;
//   - light mode (phones and headsets by default): colours up to SH degree 1, streams above neither decompressed nor decoded.
// 0.5.0 (ported from the ITHACA site viewer 20261127h, same engine, MIT):
//   - the performer is never erased: when the next sequence is missing, the last frame of the one shown is held (time and
//     sound paused, playing speed unchanged), also at the loop;
//   - no time jump when an immersive session opens (or the tab comes back): beyond 0.75 s without a frame the sound is cut
//     and resumes from the frame shown;
//   - global memory budget at all times: capacity recomputed on the real weight of each sequence (GPU textures + copy kept
//     by the sort + sequences in flight), a decode starts only when its room fits in the budget, decodes bounded for heavy
//     sequences on phones; a budget of its own in immersive sessions on phones (xrMemoryBudgetMB);
//   - end of loop: the first sequences stay in memory (no reload at the loop);
//   - start according to the real preparation rate (startWhen);
//   - faster sort (one 16-bit counting pass, centres inline and kept at the same instant, sort skipped while the camera
//     barely moves, camera cone in immersive sessions) on several cores (helpers lent chunks of the sequences, number of
//     helpers tuned continuously on the measured sort time, decodes first: sortChoice.js).
import * as THREE from "three";
import { colorimetryUniforms } from "./format/colorimetry.js";
import { SplatMesh } from "./render/SplatMesh.js";
import { open4dgs, fetchRange, is4dgs } from "./format/container4dgs.js";
import { packedBuffers, packedBytes } from "./format/junction.js";
import { retainPool, releasePool, emptyReserve } from "./render/gpuTextures.js";
import { isMobile, isHeadset, decoderCount, memoryBudgetMB, sortHelperCount, xrMemoryBudgetMB } from "./device.js";
import { createSortChoice } from "./sortChoice.js";
import { WORK_BYTES } from "./workers/sortCore.js";
import { ITHACA_SERVER, shareToken, resolveShare } from "./ithaca.js";

const SOUND_ORDER = ["audio/mp4", "audio/mpeg", "audio/ogg", "audio/wav", "audio/aac"];
const AHEAD_S = 1.5;            // the next sequence (or junction) is pre-sorted this long before its first frame (or 4 sorts)
const MB = 1e6;
const PENDING_MAX = 1500 * MB;  // desktop: decoded data waiting for the GPU (beyond 2 decodes in parallel)
const HELPER_MB = 12;           // memory of one sort helper thread (JavaScript engine included; chunks lent are no copies)
const HEAVY = 150 * MB;         // phones: sequences heavier than this decoded 2 at a time, 1 waiting for the GPU at most
const WIDEN = (10 * Math.PI) / 180;   // camera cone widened by 10° each side (one order serves ≈ 2.5 sort durations)
const auto = (v) => v === undefined || v === null || v === "auto";

/** Browsers refuse a worker script from another origin (player loaded from a CDN): a same-origin stub (blob) then
    imports it, cross-origin module imports being allowed (with CORS, as CDNs serve them). */
const sameOrigin = (url) => typeof location === "undefined" || url.origin === location.origin || /^(blob|data):$/.test(url.protocol);
function stubWorker(url) {
  const stub = URL.createObjectURL(new Blob([`import ${JSON.stringify(url.href)};`], { type: "text/javascript" }));
  return new Worker(stub, { type: "module" });
}

/** Rotation R = Rz · Ry · Rx (degrees), as the ITHACA platform framing. */
function framingRotation([ax, ay, az]) {
  const e = new THREE.Euler(THREE.MathUtils.degToRad(ax), THREE.MathUtils.degToRad(ay), THREE.MathUtils.degToRad(az), "ZYX");
  return new THREE.Matrix4().makeRotationFromEuler(e);   // three "ZYX" = Rz · Ry · Rx applied to column vectors
}

export class Ithaca4DGS extends THREE.Object3D {
  constructor({ src, autoplay = true, loop = true, listener = null, fps = 30, applyFraming = true, fetchFn,
                server = ITHACA_SERVER, frames = null, format = null, crossfade = "auto", light = "auto", decoders = "auto",
                memoryBudgetMB: budget = "auto", xrMemoryBudgetMB: xrBudget = "auto", sortHelpers = "auto",
                startWhen = "auto", cullOutsideView = "auto", keepFirstSequences = "auto" } = {}) {
    super();
    this._mobile = isMobile();
    this._headset = isHeadset();
    // light mode (phones, headsets): colours up to SH degree 1, no gaussian removed
    this.light = auto(light) ? this._mobile : !!light;
    this._budgetOption = auto(budget) ? null : Math.max(100, Number(budget) || 0);
    this._decoderCount = auto(decoders) ? decoderCount(this._mobile) : Math.max(1, Math.floor(Number(decoders)) || 1);
    // 0.5.0
    this._xrBudgetOption = auto(xrBudget) ? null : Math.max(100, Number(xrBudget) || 0);
    this._helpersMax = auto(sortHelpers) ? sortHelperCount() : sortHelpers === true ? sortHelperCount()
                     : Math.max(0, Math.min(16, Math.floor(Number(sortHelpers)) || 0));
    this.startWhen = ["first", "full"].includes(startWhen) ? startWhen : "auto";
    this.cullOutsideView = auto(cullOutsideView) ? "auto" : !!cullOutsideView;
    this._keepFirstOption = auto(keepFirstSequences) ? null : Math.max(0, Math.floor(Number(keepFirstSequences)) || 0);
    this.server = server;               // ITHACA site that resolves share links
    this.share = null;                  // description of the ITHACA share being played (share links only)
    this.type = "Ithaca4DGS";
    this.src = src;
    this.loop = loop;
    this.autoplay = autoplay;
    this.listener = listener;
    this.applyFraming = applyFraming;
    // transitions between sequences (videos rendered with them): crossfade, else cut; "auto": not in light mode
    this.crossfade = auto(crossfade) ? !this.light : !!crossfade;
    this._zones = [];
    this.fps = fps;
    this.index = null;
    this.sequences = [];
    this.totalFrames = 0;               // frames of the whole video (time normalization)
    this._range = [0, 0];               // frames played [first, end) : the whole video, or one sequence's window
    this.playing = false;
    this.ready = false;
    this.waiting = false;
    this._time = 0;
    this._rate = 1;                     // playback speed (playbackRate, 0.6.0)
    this._fetch = fetchFn || ((...a) => fetch(...a));
    this._entries = new Map();          // sequence k, or junction "j" + a → entry (state, handle, sort data…)
    this._active = -1;
    this._lastFrameId = -1;
    this._lastNow = 0;
    this._abort = new AbortController();
    this._req = 0;
    this._sorting = null;               // sort in progress: { entry, t0, view, t, ahead, cone, counted }
    // timings (ms): last sort and decode in the workers, main-thread time of the last frame
    this.stats = { sortMs: 0, sortsPerSecond: 0, decodeMs: 0, packMs: 0, fetchMs: 0, mainMs: 0, visible: 0, gaussians: 0,
                   uploadMB: 0, uploadMs: 0, forcedUploads: 0, hardSyncs: 0, softSyncFrames: 0, junctions: 0,
                   decoders: this._decoderCount, capacity: 0, sequenceMB: 0, light: this.light,
                   // 0.5.0
                   sortsSkipped: 0, heldFrames: 0, sortHelpers: 0, sortHelpersMax: this._helpersMax, memoryMB: 0,
                   budgetMB: 0, keptFirst: 0, startReason: null, soundCuts: 0 };
    this._sortDur = 0.15;               // sort round trip (s, moving average)
    this._started = false;              // playback started once (start rule, helper ceiling)
    this._startPending = false;         // autoplay waiting for its start rule (startWhen)
    this._xr = false;                   // inside an immersive session (renderer.xr.isPresenting)
    this._xrTight = false;              // … with a budget of its own (phones and tablets, or xrMemoryBudgetMB given)
    this._texBytes = 0;                 // weights of the heaviest sequence of this video: GPU textures,
    this._sortBytes = 0;                //   copy kept by the sort worker (sort arrays + work arrays),
    this._rawBytes = 0;                 //   compressed file
    this._gpuCap = Infinity;            // capacity bound after a GPU out-of-memory
    this._load0 = 0;                    // start of the first fetch, and the loads measured since (start rule)
    this._loadMeasure = null;
    this._readyBytes = 0;
    this._readyCount = 0;
    this._heldAt = -Infinity;           // last held frame (helper ceiling)
    this._ceiling = { h: this._helpersMax, reason: "time" };
    this._fullSince = 0;
    this._ceilingRaised = 0;
    this._sortCount = 0;
    this._sortWindow = performance.now();
    this._capacity = 0;                 // sequences kept loaded (memory budget), known once one is decoded
    this._setIds = 1;                   // ids of the sort worker's sets
    this._gen = 0;                      // generation of each decoded sequence (junction worker)
    this._msPerMB = this._mobile ? 0.4 : 0.1;       // measured cost of the GPU upload (moving average)
    this._frameDur = 1 / 60;
    this._gapDur = 1 / 60;              // real duration between two frames (uncapped, sound cut threshold)
    this._group = null;                 // SplatComposite drawing this video with others (shared sort, 0.6.0)
    this._wish = null;                  // … and the sequences it wants sorted there: { list: [{ e, t }], cone }

    // ITHACA renders are in the OpenCV frame (x right, y down, z forward); the framed scene has its floor at y = 0.
    // three.js is y up: a 180° rotation about Z (a true rotation, no mirror) stands the video up, its front towards +z
    // (glTF / three.js convention: a viewer on the +z side sees the performer's face).
    this.stage = new THREE.Object3D();
    this.stage.rotation.z = Math.PI;
    this.add(this.stage);
    this.framing = new THREE.Object3D();
    this.framing.matrixAutoUpdate = false;
    this.stage.add(this.framing);
    this.mesh = new SplatMesh();
    this.mesh.onRender = (renderer, camera) => this._onRender(renderer, camera);
    this.framing.add(this.mesh);
    // 0.3: second sequence drawn during a transition; 0.4.0: crossfades are junction models drawn by `mesh` (kept empty
    // and hidden for code that referenced it)
    this.fadeMesh = new SplatMesh();
    this.fadeMesh.visible = false;
    this.framing.add(this.fadeMesh);

    // literal new Worker(new URL(…, import.meta.url)) forms: bundlers (Vite, webpack 5) bundle the workers from them
    const srt = new URL("./workers/sort.worker.js", import.meta.url);
    this._sorter = sameOrigin(srt) ? new Worker(new URL("./workers/sort.worker.js", import.meta.url), { type: "module" }) : stubWorker(srt);
    this._decoders = [];                // pool of decode workers, opened on demand (up to _decoderCount)
    this._junctions = null;             // junction worker (crossfade), opened on demand
    this._pending = new Map();
    this._nextId = 1;
    this._sorter.onmessage = ({ data }) => this._onSorted(data);
    // sort helpers (0.5.0): opened on demand, number tuned on the measured sort time
    this._helpers = [];
    this._wantedHelpers = this._helpersMax;
    this._choice = createSortChoice({ hMax: this._helpersMax, release: (h) => { this._wantedHelpers = h; },
                                      ceiling: () => this._ceiling, waits: () => this.stats.heldFrames });

    // a load cancelled by dispose() (AbortError) is not an error of the video
    if (src) this.load(src, { frames, format }).catch((error) => { if (error?.name !== "AbortError") this._fail(error); });
  }

  /** Playback speed (0.6.0): 1 = real time; 0.5 = slowed down by half, 2 = twice as fast. The sound follows. */
  get playbackRate() { return this._rate; }
  set playbackRate(r) {
    this._rate = Math.max(0.0625, Math.min(16, Number(r) || 1));
    if (this._sound) { this._sound.el.playbackRate = this._rate; this._syncSound(true); }
  }

  /** Colour grading and chroma key set on the ITHACA platform (0.6.0): { exposition, luminosite, contraste, saturation,
      temperature, teinte, gamma, chromakey }, as saved by the platform viewer; null = neutral. */
  get colorimetry() { return this._colorimetry || null; }
  set colorimetry(c) {
    this._colorimetry = c || null;
    const u = c ? colorimetryUniforms(c) : null;
    this.mesh.setColorimetry(u);
    if (this.fadeMesh) this.fadeMesh.setColorimetry(u);
  }

  get duration() { return (this._range[1] - this._range[0]) / this.fps; }
  get currentTime() { return this._time - this._range[0] / this.fps; }
  set currentTime(s) {
    this._time = this._range[0] / this.fps + Math.max(0, Math.min(s, Math.max(this.duration - 1e-6, 0)));
    this._syncSound(true);
  }

  play() {
    this._startPending = false;
    this._started = true;
    this.playing = true;
    this._lastNow = 0;
    this._syncSound(true);
  }

  pause() {
    this._startPending = false;
    this.playing = false;
    if (this._sound) this._sound.el.pause();
  }

  /** Loads a 4D video. src: a .4dgs file; a single sequence (.ftgsz or .ply, HD or Low Quality); an ITHACA
      manifest.json (sequences next to it); an ITHACA share link or token; or a local File / Blob of these formats.
      options.frames: frame count of a lone Low Quality sequence (its file does not say); options.format: "4dgs", "ftgsz",
      "ply" or "manifest" when the name does not tell. */
  async load(src, { frames = null, format = null } = {}) {
    const signal = this._abort.signal;
    const name = String((src && src.name) || (typeof src === "string" ? src : "")).toLowerCase().replace(/[?#].*$/, "");
    const token = typeof src === "string" ? shareToken(src) : null;
    if (token) return this._loadShare(token);
    // description (0.6.0): sequences already resolved by the host page (one signed link per sequence, as an ITHACA
    // platform page gets them): { fps, frames, sequences: [{ first, frames, url, format?, trainFirst?, trainFrames? }], sounds? }
    if (src && typeof src === "object" && Array.isArray(src.sequences) && !(src instanceof Blob)) return this._loadDescription(src);
    if (format === "4dgs" || (!format && is4dgs(src))) {
      await this._load4dgs(src);
    } else if (format === "manifest" || (!format && /\.json$/.test(name))) {
      const base = new URL(String(src), globalThis.location?.href);
      const r = await this._fetch(String(src), { signal });
      if (!r.ok) throw new Error(`HTTP ${r.status} for ${src}`);
      const m = JSON.parse((await r.text()).replace(/^\uFEFF/, ""));
      if (!Array.isArray(m.segments)) throw new Error("Not an ITHACA manifest (segments missing)");
      this.fps = Number(m.fps) || this.fps;
      const first = Number(m.first_frame) || 0;
      this.totalFrames = Number(m.n_frames) || m.segments.reduce((a, x) => Math.max(a, x.first_frame + x.n_frames), 0);
      this._range = [first, first + this.totalFrames];
      this.index = { manifest: m };
      this.sequences = m.segments.map((x) => ({ first: x.first_frame, frames: x.n_frames, url: new URL(x.file, base).href, range: null,
                                                trainFirst: x.train_first_frame ?? x.first_frame, trainFrames: x.train_n_frames || 0 }));
    } else {
      // single sequence; a lone Low Quality sequence needs its frame count (HD sequences carry it in their header)
      this.sequences = [{ first: frames ? 0 : null, frames: frames || null, url: src, range: null }];
      if (frames) { this.totalFrames = frames; this._range = [0, frames]; }
    }
    this._setupZones();
    this.dispatchEvent({ type: "load", index: this.index });
    await this._ensure(0);
  }

  async _load4dgs(src, framing) {
    const index = await open4dgs(src, { signal: this._abort.signal, fetchFn: this._fetch });
    this.index = framing === undefined ? index : { ...index, cadrage: framing };
    this.fps = index.fps || this.fps;
    this.totalFrames = index.images;
    this._range = [0, index.images];
    this.sequences = index.sequences.map((s) => ({ first: s.premiere, frames: s.images, url: src, range: [s.offset, s.octets],
                                                   trainFirst: s.entrainement_premiere ?? s.premiere, trainFrames: s.entrainement_images || 0 }));
    this._setupSound(src, index.sons || []);
  }

  /** ITHACA share link: its .4dgs file when there is one, else its sequences and sound (signed links). The framing
      set by the owner on the platform is the share's. */
  async _loadShare(token) {
    const d = await resolveShare(token, { server: this.server, signal: this._abort.signal, fetchFn: this._fetch });
    this.share = d;
    if (d.file) {
      await this._load4dgs(d.file, d.framing);
      this.index.decalage_son = this.index.decalage_son ?? d.soundOffset;
    } else {
      if (!d.sequences.length) throw new Error("This 4D video has no sequence to play.");
      this.fps = d.fps || this.fps;
      this.totalFrames = d.frames || d.sequences.reduce((a, x) => Math.max(a, x.first + x.frames), 0);
      this._range = [0, this.totalFrames];
      this.index = { cadrage: d.framing, decalage_son: d.soundOffset, titre: d.title };
      this.sequences = d.sequences.map((x) => ({ first: x.first, frames: x.frames, url: x.url, range: null,
                                                 trainFirst: x.trainFirst, trainFrames: x.trainFrames }));
      this._setupSoundUrls(d.sounds);
    }
    this._setupZones();
    this.dispatchEvent({ type: "load", index: this.index, share: d });
    await this._ensure(0);
  }

  /** Sequences described by the host page (0.6.0): same path as a share whose sequences are resolved. */
  async _loadDescription(d) {
    if (!d.sequences.length) throw new Error("This 4D video has no sequence to play.");
    this.fps = Number(d.fps) || this.fps;
    this.totalFrames = Number(d.frames) || d.sequences.reduce((a, x) => Math.max(a, (x.first || 0) + (x.frames || 0)), 0) || null;
    this._range = this.totalFrames ? [0, this.totalFrames] : [0, 0];
    this.index = { cadrage: d.framing || null, decalage_son: d.soundOffset || 0, titre: d.title || "" };
    if (d.colorimetry) this.colorimetry = d.colorimetry;
    this.sequences = d.sequences.map((x) => ({ first: x.first ?? (d.sequences.length === 1 && !x.frames ? null : 0), frames: x.frames || null,
                                               url: x.url, range: null, trainFirst: x.trainFirst ?? x.first, trainFrames: x.trainFrames || 0 }));
    if (d.sounds && d.sounds.length) this._setupSoundUrls(d.sounds);
    this._setupZones();
    this.dispatchEvent({ type: "load", index: this.index });
    await this._ensure(0);
  }

  /** Signed share links expire: asks the ITHACA site for fresh ones (at most once a minute). */
  async _refreshShare() {
    if (!this.share || Date.now() - (this._refreshed || 0) < 60000) return false;
    this._refreshed = Date.now();
    const d = await resolveShare(this.share.token, { server: this.server, signal: this._abort.signal, fetchFn: this._fetch });
    this.share = d;
    if (d.file) for (const s of this.sequences) s.url = d.file;
    else d.sequences.forEach((x, k) => { if (this.sequences[k]) this.sequences[k].url = x.url; });
    return true;
  }

  // ── sequences ───────────────────────────────────────────────────────────────────────────────────────────────
  /** A decode worker of the pool: an idle one, else a new one up to `decoders`, else the least busy. */
  _decoderWorker() {
    let d = this._decoders.find((x) => !x.busy);
    if (!d && this._decoders.length < this._decoderCount) {
      const dec = new URL("./workers/decode.worker.js", import.meta.url);
      const w = sameOrigin(dec) ? new Worker(new URL("./workers/decode.worker.js", import.meta.url), { type: "module" }) : stubWorker(dec);
      d = { w, busy: 0 };
      w.onmessage = ({ data }) => {
        d.busy--;
        const p = this._pending.get(data.id);
        if (!p) return this._drop([data.packed, data.left, data.right]);
        this._pending.delete(data.id);
        data.error ? p.reject(new Error(data.error)) : p.resolve(data);
      };
      this._decoders.push(d);
    }
    if (!d) d = this._decoders.reduce((a, b) => (b.busy < a.busy ? b : a));
    return d;
  }

  _decode(buffer, options) {
    const id = this._nextId++, d = this._decoderWorker();
    d.busy++;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      d.w.postMessage({ id, buffer, ...options }, [buffer]);
    });
  }

  /** Buffers released in the sort worker (transferred), off the display thread: packed models, sides, arrays. */
  _drop(items) {
    const bufs = new Set();
    const add = (v) => { if (ArrayBuffer.isView(v)) v = v.buffer; if (v instanceof ArrayBuffer && v.byteLength > 0) bufs.add(v); };
    for (const x of items) {
      if (!x) continue;
      if (x instanceof ArrayBuffer || ArrayBuffer.isView(x)) add(x);
      else for (const b of packedBuffers(x)) add(b);
    }
    if (bufs.size) try { this._sorter.postMessage({ type: "drop" }, [...bufs]); } catch (e) { /* freed here then */ }
  }

  async _fetchSequence(s) {
    const signal = this._abort.signal;
    if (s.range) {
      const [o, n] = s.range;
      const get = () => fetchRange(s.url, o, o + n - 1, { signal, fetchFn: this._fetch });
      const { bytes } = await get().catch(async (e) => {
        if (/HTTP 40[03]/.test(e.message) && await this._refreshShare()) return get();   // expired signed link
        throw e;
      });
      return bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength ? bytes.buffer : bytes.slice().buffer;
    }
    if (typeof Blob !== "undefined" && s.url instanceof Blob) return s.url.arrayBuffer();   // local file
    let r = await this._fetch(s.url, { signal });
    if ((r.status === 403 || r.status === 400) && await this._refreshShare()) r = await this._fetch(s.url, { signal });
    if (!r.ok) throw new Error(`HTTP ${r.status} for ${s.url}`);
    return r.arrayBuffer();
  }

  _ensure(k) {
    if (k < 0 || k >= this.sequences.length) return Promise.resolve(null);
    let e = this._entries.get(k);
    if (e) return e.promise;
    e = { key: k, kind: "seq", state: "loading", downloading: true, handle: null, id: this._setIds++ };
    if (!this._load0) this._load0 = performance.now();
    e.promise = (async () => {
      const tf = performance.now();
      const bytes = await this._fetchSequence(this.sequences[k]);
      e.downloading = false;
      e.raw = bytes.byteLength;                       // compressed size (memory while decoding, start rule)
      this._rawBytes = Math.max(this._rawBytes, e.raw);
      this.stats.fetchMs = performance.now() - tf;
      if (this._entries.get(k) !== e) return null;    // evicted meanwhile
      const sq = this.sequences[k];
      // Low Quality needs the place of the sequence in the video (its time is local): known from the .4dgs index
      // HD 4DGS : temps du modèle compté depuis la première image d'ENTRAÎNEMENT (transition, 21/11/2026)
      const tr = sq.trainFrames > 0 && sq.trainFirst != null;
      const zone = (a) => { const z = this._zones.find((x) => x.a === a); return z ? { a: z.a, start: z.start, end: z.end } : null; };
      const left = zone(k - 1), right = zone(k);
      // transitions: the window of every gaussian (its sequence's core) widened to the training frames (decode worker),
      // and the sides of the junction models with the neighbours extracted there
      const r = await this._decode(bytes, { seq: { first: tr ? sq.trainFirst : sq.first, frames: tr ? sq.trainFrames : sq.frames,
                                                    total: this.totalFrames },
                                            light: this.light, win: this._trainWindow(sq),
                                            junctions: left || right ? { N: this.totalFrames, left, right } : null });
      const packed = r.packed;
      if (this._entries.get(k) !== e) { this._drop([packed, r.left, r.right]); return null; }
      this.stats.decodeMs = packed.ms.decode;
      this.stats.packMs = packed.ms.pack;
      const s = this.sequences[k];
      if (s.frames == null) {                         // single sequence: its window of the video (header + bounds)
        this.totalFrames = packed.frames || 1;
        const w = packed.window || { first: 0, count: this.totalFrames };
        s.first = w.first;
        s.frames = w.count;
        this._range = [w.first, w.first + w.count];
        this._time = w.first / this.fps;
      }
      if (k === 0 || !this._framed) this._frame(packed.bounds);
      // real weights (0.5.0): GPU textures, copy kept by the sort worker (sort arrays + its work arrays); the capacity is
      // recomputed on the heaviest sequence seen, in flight included
      this._weigh(e, packed);
      e.gen = ++this._gen;
      if (r.left || r.right) this._sendSides(k, e.gen, r.left, r.right);
      e.sort = packed.sort;
      e.count = packed.count;
      e.handle = this.mesh.setData(packed);
      e.state = "upload";                             // on the GPU by bands over the next frames (_pump)
      return e;
    })().catch((error) => {
      if (this._entries.get(k) === e) this._entries.delete(k);
      if (error.name !== "AbortError" && !this._disposed) this._fail(error);
      return null;
    });
    this._entries.set(k, e);
    return e.promise;
  }

  // ── junction models (crossfade) ─────────────────────────────────────────────────────────────────────────────
  _junctionWorker() {
    if (this._junctions || !this._zones.length) return this._junctions;
    try {
      const jw = new URL("./workers/junction.worker.js", import.meta.url);
      const w = sameOrigin(jw) ? new Worker(new URL("./workers/junction.worker.js", import.meta.url), { type: "module" }) : stubWorker(jw);
      w.onmessage = ({ data }) => this._onJunction(data);
      w.onerror = () => { w.terminate(); if (this._junctions === w) this._junctions = null; };   // hard cuts, nothing else
      w.postMessage({ type: "config", N: this.totalFrames, zones: this._zones.map(({ a, start, end }) => ({ a, start, end })),
                      seqs: this.sequences.map((s) => ({ trainFirst: s.trainFirst, trainFrames: s.trainFrames })) });
      this._junctions = w;
    } catch (e) { this._junctions = null; }
    return this._junctions;
  }

  _sendSides(k, gen, left, right) {
    const w = this._junctionWorker();
    if (!w) return this._drop([left, right]);
    const bufs = new Set([...(left ? packedBuffers(left) : []), ...(right ? packedBuffers(right) : [])]);
    w.postMessage({ type: "sides", k, gen, left, right }, [...bufs]);
  }

  _onJunction(r) {
    if (r.type !== "junction") return;               // "none": hard cut at this junction
    const key = "j" + r.a, A = this._entries.get(r.a), B = this._entries.get(r.a + 1);
    if (this._disposed || this._entries.has(key) || !A || !B || A.gen !== r.genA || B.gen !== r.genB) return this._drop([r.packed]);
    const p = r.packed;
    const J = { key, kind: "junction", a: r.a, state: "upload", id: this._setIds++, sort: p.sort, count: p.count,
                handle: this.mesh.setData(p) };
    J.bytes = packedBytes(p) + WORK_BYTES * p.count;
    J.tex = J.handle.bytes;
    this._entries.set(key, J);
    this.stats.junctions++;
  }

  /** Transitions (videos rendered with overlapping sequences, ITHACA « transition » setting): zone of each pair of
      neighbour sequences a, a + 1, frames start…end where both are drawn; J = last frame of the core of a. */
  _setupZones() {
    const s = this.sequences;
    this._zones = [];
    if (!this.crossfade || s.length < 2 || !s.every((x) => x.trainFrames > 0)) return;
    for (let a = 0; a + 1 < s.length; a++) {
      const z = { a, start: s[a + 1].trainFirst, end: s[a].trainFirst + s[a].trainFrames - 1, J: s[a].first + s[a].frames - 1 };
      if (z.end >= z.start) this._zones.push(z);
    }
  }

  _zoneAt(f) { return this._zones.find((z) => f >= z.start && f <= z.end) || null; }

  /** Time window of a sequence during transitions: its training frames (same margins as format/pack.js). */
  _trainWindow(s) {
    if (!this._zones.length || !(s.trainFrames > 0) || this.totalFrames < 2) return null;
    const dt = 1 / (this.totalFrames - 1);
    return [s.trainFirst * dt - 0.02 * dt, (s.trainFirst + s.trainFrames - 1) * dt + 0.995 * dt];
  }

  _evict(keep) {
    for (const [k, e] of this._entries) {
      if (keep.has(k)) continue;
      this._release(e);
      this._entries.delete(k);
    }
  }

  _release(e) {
    if (e.handle) {
      this._drop(this.mesh.releaseData(e.handle));
      this._drop(Object.values(e.handle.jobs || {}).map((j) => j.data));     // upload not finished: freed off this thread
      this.mesh.disposeData(e.handle);
    }
    if (e.sort) { this._drop(Object.values(e.sort)); e.sort = null; }
    if (e.state === "ready") this._sorter.postMessage({ type: "remove", id: e.id });
    if (e.kind === "seq" && e.gen) this._junctions?.postMessage({ type: "forget", k: e.key, gen: e.gen });
    e.state = "released";
  }

  // ── memory budget (0.5.0) ──────────────────────────────────────────────────────────────────────────────────────
  // Real weights of the heaviest sequence of this video: GPU textures (_texBytes), copy kept by the sort worker
  // (_sortBytes), compressed file (_rawBytes). Estimate by state: ready: textures + sort copy; on its way to the GPU:
  // reserved textures + decoded arrays still on this thread (≈ 2 × textures + sort copy); loading: file + decoded arrays;
  // junction models: their own weight; + the helper threads. A decode starts only when its room fits in the budget; the
  // capacity (sequences kept) leaves the room of one sequence in flight.

  /** Weights of a decoded sequence; capacity recomputed on the heaviest one. */
  _weigh(e, packed) {
    const tex = Object.values(packed.textures || {}).reduce((a, v) => a + (ArrayBuffer.isView(v) ? v.byteLength : 0), 0);
    e.tex = tex;
    e.bytes = packedBytes(packed) + WORK_BYTES * packed.count;
    this._texBytes = Math.max(this._texBytes, tex);
    this._sortBytes = Math.max(this._sortBytes, e.bytes - tex);
    this.stats.sequenceMB = Math.round(this._perSeq() / MB);
    this._recomputeCapacity();
  }

  /** Bytes of one sequence kept loaded: textures + sort copy, twice with transitions (junction models). */
  _perSeq() { return (this._texBytes + this._sortBytes) * (this._zones.length ? 2 : 1); }

  _budgetNow() { return this._xrTight ? this._xrBudgetMB : this._budgetMB; }

  _helperBytes() { return HELPER_MB * this._helpersMax * MB; }

  _recomputeCapacity() {
    if (!this._budgetMB || !this._texBytes) return;
    const per = this._perSeq(), n = this.sequences.length;
    // extra room of a sequence in flight over its place once ready (loading or on its way to the GPU, the heavier)
    const extra = Math.max(0, Math.max(this._rawBytes + this._texBytes + this._sortBytes, 2 * this._texBytes + this._sortBytes) - per);
    const fit = Math.floor((this._budgetNow() * MB - this._helperBytes() - extra) / Math.max(1, per));
    this._capacity = Math.max(2, Math.min(n, this._gpuCap, fit));
    this.stats.capacity = this._capacity;
    this.stats.budgetMB = this._budgetNow();
  }

  /** Memory held now by the video (bytes, estimate). */
  _memoryNow() {
    let b = this._helperBytes();
    for (const e of this._entries.values()) {
      if (e.state === "ready") b += e.bytes || 0;
      else if (e.state === "upload" || e.state === "finish") b += (e.bytes || 0) + (e.tex || 0);
      else if (e.state === "loading") b += (e.raw || this._rawBytes) + this._texBytes + this._sortBytes;
    }
    return b;
  }

  /** One more decode: its room in the budget; phones, heavy sequences: 2 decodes and 1 waiting for the GPU at most. */
  _roomForDecode(loading, uploads) {
    if (!this._texBytes) return loading < 2;          // weight not known yet: 2 decodes at most (budget never overrun)
    if (this._mobile && this._texBytes + this._sortBytes > HEAVY && (loading >= 2 || uploads > 1)) return false;
    // with transitions, the junction model it will make with its neighbour (built later, off this check) is reserved too
    const jn = this._zones.length ? this._texBytes + this._sortBytes : 0;
    return this._memoryNow() + this._rawBytes + this._texBytes + this._sortBytes + jn <= this._budgetNow() * MB;
  }

  /** First sequences kept in memory during the whole playback (end of loop without reload): 2 from 6 places, 1 from 4,
      none below nor when the whole video fits in memory (option keepFirstSequences). */
  _keptFirst() {
    const n = this.sequences.length, cap = Math.max(1, this._capacity || 2);
    if (!this.loop || n <= cap) return 0;
    if (this._keepFirstOption !== null) return Math.min(this._keepFirstOption, Math.max(0, cap - 2));
    return cap >= 6 ? 2 : cap >= 4 ? 1 : 0;
  }

  /** Window of sequences kept loaded from k on, in playing order (looping), the first ones kept included. */
  _window(k) {
    const n = this.sequences.length, cap = Math.min(Math.max(1, this._capacity || 2), n), p = this._keptFirst(), r = [];
    // paused (0.6.0, host timelines scrubbed back and forth): sequences on both sides of the one shown, nearest first
    // (k, k + 1, k − 1, k + 2…), so that going back does not reload what was just left
    const order = this.playing ? null : [...Array(n).keys()].map((i) => (i % 2 ? k + (i + 1) / 2 : k - i / 2)).filter((j) => j >= 0 && j < n);
    for (let i = 0; i < n && r.length < cap; i++) {
      let j = order ? order[i] : k + i;
      if (j === undefined) break;
      if (j >= n) { if (!this.loop) break; j %= n; }
      if (r.includes(j)) continue;
      let rest = 0;                                    // first ones kept not met yet
      for (let g = 0; g < p; g++) if (g !== j && !r.includes(g)) rest++;
      if (j < p || r.length + 1 + rest <= cap) r.push(j);
    }
    for (let g = 0; g < p && r.length < cap; g++) if (!r.includes(g)) r.push(g);
    return r;
  }

  /** Window brought to m sequences: the farthest leave first, never the first one nor the first ones kept. */
  _shorten(win, m) {
    const r = win.slice(), p = this._keptFirst();
    for (let j = r.length - 1; r.length > m && j > 0; j--) if (r[j] >= p) r.splice(j, 1);
    return r.length > m ? r.slice(0, m) : r;
  }

  /** Sequence held on screen (0.5.0): the one shown, ready and sorted, while the one wanted is not drawable; -1: none. */
  _held(win) {
    const a = this._active, e = a >= 0 ? this._entries.get(a) : null;
    return e && e.kind === "seq" && e.state === "ready" && e.order && !win.includes(a) ? a : -1;
  }

  /** Window of sequences kept loaded from k on, the junctions between them, the one held on screen and the junction being
      played (kept to the end of its overlap even when its first sequence is gone); loads started in playing order. */
  _feed(k, frame) {
    const win = this._window(k), held = this._held(win), cap = Math.max(1, this._capacity || 2);
    // phones: while a sequence is held, no new load beyond capacity − 1; in immersive sessions the farthest one is even
    // released (strict budget), else kept (no decode lost). Computers: the held one is added for the time of the wait.
    const wanted = held >= 0 && (this._mobile || this._xrTight) ? this._shorten(win, Math.max(1, cap - 1)) : win;
    const keep = new Set(held >= 0 ? [held, ...(this._xrTight ? wanted : win)] : win);
    for (const z of this._zones) {
      if (keep.has(z.a) && keep.has(z.a + 1)) keep.add("j" + z.a);
      else if (keep.has(z.a + 1) && frame >= z.start && frame < z.end + 1) keep.add("j" + z.a);   // crossfade in progress
    }
    this._evict(keep);
    this.stats.keptFirst = this._keptFirst();
    // one download at a time (bandwidth to the earliest needed), up to `decoders` sequences being decoded (2 in immersive
    // sessions on phones), each only when its room fits in the budget; desktop beyond 2: only while what waits for the
    // GPU stays under PENDING_MAX; phones: only while at most one sequence waits for the GPU
    let loading = 0, downloading = false, pending = 0, uploads = 0;
    for (const e of this._entries.values()) {
      if (e.state === "loading") { loading++; downloading ||= e.downloading; }
      if (e.handle) pending += e.handle.remaining;
      if (e.kind === "seq" && (e.state === "upload" || e.state === "finish")) uploads++;
    }
    const decodesMax = this._xrTight ? Math.min(2, this._decoderCount) : this._decoderCount;
    if (downloading || loading >= decodesMax || !this._roomForDecode(loading, uploads)) return;
    if (this._mobile ? pending > 1.05 * this._texBytes
                     : loading >= 2 && pending + (loading + 1) * (this._texBytes + this._sortBytes) > PENDING_MAX) return;
    const next = wanted.find((j) => !this._entries.has(j));
    if (next !== undefined) this._ensure(next);
  }

  /** Seconds of playback before entry e is needed (playing direction, looping); -1: now. */
  _neededIn(e, k) {
    if (e.key === k) return -1;
    const z = e.kind === "junction" ? this._zones.find((x) => x.a === e.a) : null;
    const start = (z ? z.start : this.sequences[e.key].first) / this.fps, d = Math.max(this.duration, 1e-3);
    return ((((start - this._time) % d) + d) % d);
  }

  /** GPU uploads of the frame: bands of rows of the entries waiting for the GPU, earliest needed first, within a budget
      set on the measured cost (4 ms, or 15 % of the frame duration when frames are long: 10 ms at most; desktop 8 to
      96 MB, phones 4 to 32 MB), raised up to 3 times when the entries waiting might not be ready 0.6 s before their turn
      (0.5.0: paced on ALL of them, cumulated in the order playback wants them, not on the first one alone; 4 times before
      the start); then one finishing step per frame. */
  _pump(renderer, k) {
    const list = [];
    for (const e of this._entries.values()) if (e.state === "upload" || e.state === "finish") list.push(e);
    if (!list.length) return;
    const when = new Map(list.map((e) => [e, this._neededIn(e, k)]));
    list.sort((a, b) => when.get(a) - when.get(b));
    const fin = list.find((e) => e.state === "finish");
    if (fin) this._finishStep(fin, renderer);
    const ups = list.filter((e) => e.state === "upload");
    if (!ups.length) return;
    const lo = (this._mobile ? 4 : 8) * MB, hi = (this._mobile ? 32 : 96) * MB;
    const targetMs = Math.max(4, Math.min(10, 150 * this._frameDur));
    const normal = Math.min(hi, Math.max(lo, (targetMs / Math.max(1e-3, this._msPerMB)) * MB));
    let budget = this.ready ? normal : 4 * normal;
    if (this.ready && this.playing) {
      let sum = 0, wanted = 0;
      for (const e of ups) {
        sum += e.handle.remaining;
        wanted = Math.max(wanted, sum / Math.max(1, (when.get(e) - 0.6) / Math.max(1 / 120, this._frameDur)));
      }
      budget = Math.min(3 * normal, Math.max(budget, wanted));
    }
    const t0 = performance.now();
    let done = 0;
    for (const e of ups) {
      if (done >= budget) break;
      const before = e.handle.remaining;
      if (this.mesh.upload(e.handle, renderer, budget - done)) { e.state = "finish"; e.steps = 0; }
      done += before - e.handle.remaining;
    }
    const ms = performance.now() - t0;
    this.stats.uploadMB += done / MB;
    this.stats.uploadMs = ms;
    if (done >= MB) this._msPerMB = 0.8 * this._msPerMB + 0.2 * Math.min(20, ms / (done / MB));
  }

  /** Finishing steps of an entry fully on the GPU, one per frame: memory check, then the sort worker (with the texture
      arrays, released there). */
  _finishStep(e, renderer) {
    if (e.steps === 0) {
      e.steps = 1;
      const gl = renderer.getContext();
      if (gl.getError() === gl.OUT_OF_MEMORY) {        // GPU full: this one dropped, window reduced to what is loaded
        this._release(e);
        this._entries.delete(e.key);
        emptyReserve(renderer);
        this._gpuCap = Math.max(2, [...this._entries.values()].filter((x) => x.kind === "seq" && x.state === "ready").length);
        this._capacity = Math.min(this._capacity || 2, this._gpuCap);
        this.stats.capacity = this._capacity;
      }
      return;
    }
    const { pos, vel, opa, mot, trigs } = e.sort, drop = this.mesh.releaseData(e.handle);
    // chunk: cut into chunks lent to the sort helpers (0.5.0)
    this._sorter.postMessage({ type: "add", id: e.id, count: e.count, pos, vel, opa, mot, trigs, drop, chunk: this._helpersMax > 0 },
                             [pos.buffer, vel.buffer, opa.buffer, ...(mot ? [mot.buffer] : []), ...drop]);
    e.sort = null;
    e.state = "ready";
    if (e.kind === "seq") {                           // loads measured from the first fetch (start rule)
      this._readyBytes += e.raw || 0;
      this._readyCount++;
      this._loadMeasure = { ms: performance.now() - this._load0, bytes: this._readyBytes };
    }
    if (e.kind === "seq")
      this.dispatchEvent({ type: "progress", loaded: [...this._entries.values()].filter((x) => x.kind === "seq" && x.state === "ready").length,
                           total: this.sequences.length });
  }

  /** Last resort: entry e needed now and not on the GPU yet: uploaded and finished at once (counted). */
  _finishNow(e, renderer) {
    if (e.state === "upload") { this.mesh.upload(e.handle, renderer, Infinity); e.state = "finish"; e.steps = 0; }
    this.stats.forcedUploads++;
    while (e.state === "finish") this._finishStep(e, renderer);
  }

  /** Device settings once the renderer is known: memory budget, sequences kept, texture reserve (desktop). */
  _setupDevice(renderer) {
    this._renderer0 = renderer;
    this._budgetMB = this._budgetOption || memoryBudgetMB(renderer.getContext(), this._mobile);
    this._xrBudgetMB = this._xrBudgetOption || xrMemoryBudgetMB(this._budgetMB, this._mobile, this._headset);
    this.stats.budgetMB = this._budgetMB;
    this._recomputeCapacity();
    // reserve of released textures: desktop only, at most 15 % of the budget (1 200 MB)
    retainPool(renderer, this._mobile ? 0 : Math.min(1200, 0.15 * this._budgetMB) * MB);
  }

  /** Sequence shown at video position `frame` (continuous, in frames). The switch happens exactly where the windows
      meet: a sequence fades out 1 % of a frame before its next one starts (pack.js), so the active sequence must
      change there too, not at the integer frame (else one blank frame at each junction). */
  _sequenceAt(frame) {
    const s = this.sequences;
    for (let k = 0; k < s.length; k++) if (frame < s[k].first + (s[k].frames ?? Infinity) - 0.01) return k;
    return s.length - 1;
  }

  // ── framing (platform « cadrage ») ───────────────────────────────────────────────────────────────────────────
  _frame(bounds) {
    this._framed = true;
    const pivot = new THREE.Vector3().fromArray(bounds.min).add(new THREE.Vector3().fromArray(bounds.max)).multiplyScalar(0.5);
    const lo = new THREE.Vector3().fromArray(bounds.min), hi = new THREE.Vector3().fromArray(bounds.max);
    this._sphere = { pivot, radius: Math.max(0.5 * lo.distanceTo(hi), 0.01), box: null };
    const c = this.applyFraming && this.index && this.index.cadrage;
    const m = new THREE.Matrix4();
    if (c) {
      // x → e·R·(x − pivot) + pivot + position ; the framed scene has its floor at y = 0
      const e = c.echelle > 0 ? c.echelle : 1;
      const R = framingRotation(c.rotation || [0, 0, 0]);
      m.makeTranslation(pivot.x + (c.position?.[0] || 0), pivot.y + (c.position?.[1] || 0), pivot.z + (c.position?.[2] || 0))
        .multiply(R).multiply(new THREE.Matrix4().makeScale(e, e, e))
        .multiply(new THREE.Matrix4().makeTranslation(-pivot.x, -pivot.y, -pivot.z));
      const b = c.boite;
      const mode = b && b.mode === "interieur" ? 1 : b && b.mode === "exterieur" ? 2 : 0;
      this.mesh.setBox(mode, b && b.centre, b && (b.demi || []).map(Math.abs), m);
      this.fadeMesh.setBox(mode, b && b.centre, b && (b.demi || []).map(Math.abs), m);
      if (mode === 1 && Array.isArray(b.centre) && Array.isArray(b.demi))
        this._sphere.box = { center: new THREE.Vector3().fromArray(b.centre),
                             radius: Math.max(Math.hypot(...b.demi), 1e-3) };
    this._placeSound();
    } else {
      m.makeTranslation(-pivot.x, -pivot.y, -pivot.z);  // no framing: model centred on the object
    }
    this.framing.matrix.copy(m);
    this.framing.matrixWorldNeedsUpdate = true;
    this._placeSound();
  }

  /** Spatial sound: the source sits at the centre of the performer (robust centre, framing included). */
  _placeSound() {
    const node = this._sound && this._sound.node, s = this._sphere;
    if (!node || !s) return;
    this.stage.updateMatrix();                   // (framing.matrix is set directly: never recomputed from TRS)
    const local = s.box ? s.box.center.clone().applyMatrix4(this.stage.matrix)
                        : s.pivot.clone().applyMatrix4(this.framing.matrix).applyMatrix4(this.stage.matrix);
    node.position.copy(local);
  }

  /** Bounding sphere of the video in world space (robust: 1st–99th percentiles), framing and box included, for camera
      framing: { center: Vector3, radius }. Null before the first sequence is loaded. */
  boundingSphere() {
    const s = this._sphere;
    if (!s) return null;
    this.updateWorldMatrix(true, true);
    if (s.box) {                                  // the clip box keeps its inside: frame the box (scene space = stage)
      const center = this.stage.localToWorld(s.box.center.clone());
      return { center, radius: s.box.radius * this.stage.matrixWorld.getMaxScaleOnAxis() };
    }
    const center = this.mesh.localToWorld(s.pivot.clone());
    return { center, radius: s.radius * this.mesh.matrixWorld.getMaxScaleOnAxis() };
  }

  // ── per frame ────────────────────────────────────────────────────────────────────────────────────────────────
  // The per-frame update (time, sequence switch, order of the splats) must run BEFORE three.js uploads the buffers of
  // the frame: renderer.render() calls scene.updateMatrixWorld() first, then uploads the geometries, then calls
  // onBeforeRender just before drawing. Done in onBeforeRender, a new order reached the GPU one frame late: at a
  // sequence switch the new textures were drawn with the previous sequence's indices (one broken frame).
  updateMatrixWorld(force) {
    super.updateMatrixWorld(force);
    if (this._renderer && !this._group) this._update(this._renderer, this._camera);   // in a composite: ticked by it
  }

  _update(renderer, camera) {
    const t0 = performance.now();
    this._tick(renderer, camera);
    this._ticked = true;
    this.stats.mainMs = performance.now() - t0;
  }

  // onBeforeRender of the splat mesh: remembers the renderer and the camera (used by the next update: sort, uploads).
  // Fallback when the host scene does not auto-update matrices: update here (one frame of latency on switches).
  _onRender(renderer, camera) {
    const first = !this._renderer;
    this._renderer = renderer;
    this._camera = camera;
    const frameId = renderer.info.render.frame;
    if (frameId === this._lastFrameId) return;      // once per frame (XR draws the object once per eye)
    this._lastFrameId = frameId;
    if (!this._ticked || first) this._update(renderer, camera);
    this._ticked = false;
  }

  _normalized(timeS) {
    return this.totalFrames > 1 ? Math.min((timeS * this.fps) / (this.totalFrames - 1), 1) : 0;
  }

  _tick(renderer, camera) {
    const now = performance.now();
    const gap = this._lastNow ? (now - this._lastNow) / 1000 : 0;
    const dt = Math.min(gap, 0.1);
    this._lastNow = now;
    if (this._sorting && now - this._sorting.t0 > 10000) this._sorting = null;   // lost answer: sort again
    // 0.5.0: more than 0.75 s (and 4 frame durations) without a frame — an immersive session opening or closing, a tab
    // coming back — the sound is cut and resumes from the frame shown: the time never jumps on the sound
    // (real frame duration, uncapped: on a very slow device the threshold rises)
    if (gap > Math.max(0.75, 4 * this._gapDur)) this._cutSound();
    if (gap > 0 && gap < 3) this._gapDur = 0.8 * this._gapDur + 0.2 * gap;
    if (dt > 0) this._frameDur = 0.9 * this._frameDur + 0.1 * dt;
    if (!this.sequences.length || !this.totalFrames) return;
    if (!this._renderer0) this._setupDevice(renderer);
    const xr = !!(renderer.xr && renderer.xr.isPresenting);
    if (xr !== this._xr) this._xrChange(xr);
    this._reduceHelpers();

    const n = this.sequences.length;
    let frame = this._time * this.fps;
    let k = this._sequenceAt(frame);
    const drawable = (f, kk) => {                      // something to draw at frame f: the junction or sequence kk
      const z = this._zones.length ? this._zoneAt(Math.floor(f)) : null, J = z ? this._entries.get("j" + z.a) : null;
      if (J && J.state === "ready" && J.order) return true;
      const c = this._entries.get(kk);
      return !!(c && c.state === "ready" && (c.order || !this.ready));
    };
    const cur = this._entries.get(k);
    if (this.ready && cur && (cur.state === "upload" || cur.state === "finish") && !drawable(frame, k)) this._finishNow(cur, renderer);
    if (!drawable(frame, k)) {
      if (!this.waiting && this.ready) { this.waiting = true; this.dispatchEvent({ type: "waiting" }); }
    } else {
      if (this.waiting) { this.waiting = false; this.dispatchEvent({ type: "playing" }); }
      if (this.playing && (this.ready || this._active === k)) {
        this._advance(dt * this._rate, now);
        const t0 = this._range[0] / this.fps, t1 = this._range[1] / this.fps;
        if (this._time >= t1) {
          if (this.loop) { this._time = t0 + ((this._time - t0) % (t1 - t0)); this._syncSound(true); }
          else { this._time = t1 - 1e-6; this.pause(); this.dispatchEvent({ type: "ended" }); }
        }
        frame = this._time * this.fps;
        k = this._sequenceAt(frame);
        const nk = this._entries.get(k);
        if (nk && (nk.state === "upload" || nk.state === "finish") && !drawable(frame, k)) this._finishNow(nk, renderer);
      }
    }

    // window of sequences ahead (fetch, decode, junctions), GPU uploads by bands, ceiling of the sort helpers
    this._feed(k, frame);
    this._pump(renderer, k);
    this._updateCeiling(now, k);

    // what is drawn: inside a crossfade overlap its junction model (both sequences, continuous weights), else sequence k;
    // 0.5.0: when neither is drawable, the sequence shown before is held at its last frame (never an empty screen),
    // also at the loop (end → start); time and sound wait (playing speed unchanged)
    const zone = this._zones.length ? this._zoneAt(Math.floor(frame)) : null;
    const J = zone ? this._entries.get("j" + zone.a) : null;
    const useJ = !!(J && J.state === "ready" && J.order);
    const e = this._entries.get(k);
    let shown = useJ ? J : e && e.state === "ready" && (e.order || !this.ready) ? e : null, held = null;
    if (!shown && this.ready) {
      const h = this._active >= 0 ? this._entries.get(this._active) : null;
      if (h && h.kind === "seq" && h.state === "ready" && h.order) held = h;
    }
    if (shown && this.mesh.current !== shown.handle) {
      this.mesh.useData(shown.handle);
      this._active = k;
    } else if (held && this.mesh.current !== held.handle) this.mesh.useData(held.handle);
    if (useJ) {
      const s = Math.min(1, Math.max(0, (frame - zone.start) / Math.max(1, zone.end + 1 - zone.start)));
      this.mesh.setSideWeights(1 - s, s);
    } else this.mesh.setSideWeights(1, 1);
    if (!this.ready && shown && shown.order) {
      this.ready = true;
      this.dispatchEvent({ type: "ready" });
      if (this.autoplay && !this.playing) this._startPending = true;
    }
    if (this._startPending) {                          // autoplay: start rule (startWhen)
      const why = this._startReason(k);
      if (why) { this.stats.startReason = why; this.play(); }
    }
    const heldT = held ? this._normalized((this.sequences[held.key].first + this.sequences[held.key].frames - 1) / this.fps) : 0;
    const t = held ? heldT : this._normalized(this._time);
    this.mesh.setTime(t);
    this.mesh.setFade(1);
    if (held && this.playing) { this.stats.heldFrames++; this._heldAt = now; }
    this._syncSound(false);
    if (this._group) { this._groupWish(renderer, camera, shown, held, e, useJ, zone, k, frame, t); return; }
    if (this._sorting) return;

    const cone = this._cone(renderer, camera);
    // held: sorted again at its last instant when the camera moves (immersive sessions: the device moves)
    // 0.6.0: the sequence wanted is loaded but not sorted yet (a seek, or playback reaching a sequence not pre-sorted):
    // sort IT first, at the time wanted — sorting only the held one kept the video on its held frame for ever
    // (« Mes Montages » : moving the cursor did not move the performer, a video stayed « loading » with all its sequences)
    if (held && e && e.kind === "seq" && e.state === "ready" && !e.order && !useJ) { this._sort(e, this._normalized(this._time), camera, cone); return; }
    if (held) { this._sort(held, heldT, camera, cone); return; }
    // sort what is drawn; within max(AHEAD_S, 4 sorts) of what comes next (junction, or the next sequence), alternate with
    // a pre-sort of it at its first frame (startUp: when it comes, in this loop; tUp: its own time then)
    let up = null, startUp = 0, tUp = 0;
    const next = k + 1 < n ? k + 1 : this.loop && n > 1 ? 0 : -1;
    if (useJ) { up = this._entries.get(zone.a + 1); startUp = tUp = (zone.end + 1) / this.fps; }
    else {
      const zn = this._zones.find((z) => z.a === k && Math.floor(frame) < z.start), Jn = zn ? this._entries.get("j" + k) : null;
      if (Jn && Jn.state === "ready") { up = Jn; startUp = tUp = zn.start / this.fps; }
      else if (next > k) { up = this._entries.get(next); startUp = tUp = this.sequences[next].first / this.fps; }
      else if (next === 0) { up = this._entries.get(0); startUp = this._range[1] / this.fps; tUp = this._range[0] / this.fps; }
    }
    const untilUp = up ? startUp - this._time : Infinity;
    const pre = up && up !== shown && up.state === "ready" && untilUp < Math.max(AHEAD_S, 4 * this._sortDur);
    if (pre && ((this._req & 1) || !shown) && this._sort(up, this._normalized(tUp), camera, cone)) return;
    if (shown && this._sort(shown, t, camera, cone)) return;
    if (pre && this._sort(up, this._normalized(tUp), camera, cone)) return;
    this._req++;
  }

  /** In a composite (render/SplatComposite.js, 0.6.0): the sequences this video wants in the shared sort, with the same
      rules as its own sorts — what is drawn now (kept until what replaces it is sorted), the sequence wanted (a seek, or
      playback reaching a sequence not sorted yet), and within max(AHEAD_S, 4 sorts) of the next one, that one at its
      first frame (drawn only from its turn on: no wait at the switch). The composite sorts them with the others. */
  _groupWish(renderer, camera, shown, held, e, useJ, zone, k, frame, t) {
    const list = [], n = this.sequences.length;
    const add = (x, tx, up = false) => { if (x && x.state === "ready" && x.handle && !list.some((w) => w.e === x)) list.push({ e: x, t: tx, up }); };
    const cur = this.mesh.current;
    if (cur) for (const x of this._entries.values()) if (x.handle === cur) add(x, t);
    if (held && e && e.kind === "seq" && e.state === "ready" && !e.order && !useJ) add(e, this._normalized(this._time));
    else add(held || shown, t);
    let up = null, startUp = 0, tUp = 0;
    const next = k + 1 < n ? k + 1 : this.loop && n > 1 ? 0 : -1;
    if (useJ) { up = this._entries.get(zone.a + 1); startUp = tUp = (zone.end + 1) / this.fps; }
    else {
      const zn = this._zones.find((z) => z.a === k && Math.floor(frame) < z.start), Jn = zn ? this._entries.get("j" + k) : null;
      if (Jn && Jn.state === "ready") { up = Jn; startUp = tUp = zn.start / this.fps; }
      else if (next > k) { up = this._entries.get(next); startUp = tUp = this.sequences[next].first / this.fps; }
      else if (next === 0) { up = this._entries.get(0); startUp = this._range[1] / this.fps; tUp = this._range[0] / this.fps; }
    }
    // once in the shared order it stays there (no in-and-out on the threshold, which follows the sort duration)
    // 0.5 s ahead (not AHEAD_S): every shared sort refreshes it, and until its turn its gaussians are in the order but not
    // drawn (vertex work for nothing)
    if (!held && up && up !== shown && up.state === "ready" && (up.order || startUp - this._time < Math.max(0.5, 4 * this._sortDur)))
      add(up, this._normalized(tUp), true);
    this._wish = { list, cone: this._cone(renderer, camera) };
  }

  /** Leaving a composite: drawn by its own mesh again, every sequence sorted again by itself; sequences whose textures
      the composite had released (single sequence, see SplatComposite) are loaded again. */
  _groupLeave() {
    this._group = null;
    this._wish = null;
    this.mesh.visible = true;
    for (const [k, x] of [...this._entries]) {
      x.order = false; x.sortView = null;
      if (x.handle && x.handle.groupOnly) { this._release(x); this._entries.delete(k); if (this.mesh.current === x.handle) this.mesh.useData(null); }
    }
    this._active = -1;
  }

  /** Autoplay start rule (0.5.0, startWhen): "first": as soon as the first sequence is on screen; "full": once the window
      of sequences ahead is loaded; "auto": window loaded, or the preparation (sequences ready per second since the first
      fetch) at least 1.25 times faster than playback AND every sequence of the first loop projected in time (measured
      download + decode rate, a place freed only when playback leaves the sequence it replaces). Speed never changed. */
  _startReason(k) {
    const n = this.sequences.length;
    if (this.startWhen === "first") return "first";
    if (n <= 1) return "single";
    const win = this._window(k), ready = (j) => this._entries.get(j)?.state === "ready";
    if (win.every(ready)) return "window_full";
    if (this.startWhen === "full" || !this._loadMeasure || !ready(k)) return null;
    const s = (performance.now() - this._load0) / 1000, prep = s > 0 ? this._readyCount / s : 0;
    const framesPerSeq = this.sequences.reduce((a, x) => a + (x.frames || 0), 0) / n;
    if (prep < (1.25 * this.fps) / Math.max(1, framesPerSeq)) return null;
    const msPerByte = this._loadMeasure.ms / Math.max(1, this._loadMeasure.bytes), cap = Math.max(1, this._capacity || 2);
    const order = [], playAt = [0];
    for (let i = 0; i < n; i++) { const j = k + i; if (j >= n && !this.loop) break; order.push(j % n); }
    for (let i = 1; i <= order.length; i++) playAt[i] = playAt[i - 1] + (1000 * (this.sequences[order[i - 1]].frames || 0)) / this.fps;
    let t = 0;                                        // ms from now: end of the loads
    for (let i = 1; i < order.length; i++) {
      const j = order[i], e = this._entries.get(j);
      if (ready(j)) continue;
      const progress = !e ? 0 : e.state === "loading" ? (e.downloading ? 0 : 0.75) : 0.9;
      const place = i >= cap ? playAt[Math.min(order.length, i - cap + this._keptFirst() + 1)] : 0;
      t = Math.max(t, place) + (e?.raw || this._rawBytes) * msPerByte * (1 - progress);
      if (1.15 * t + 500 > playAt[i]) return null;
    }
    return "no_pause";
  }

  /** Ceiling of the sort helpers (0.5.0, decodes first): reserve = sequences ready in a row ahead of the one played. A
      frame held less than 8 s ago AND a reserve < 2 → no helper; a held frame or a reserve < min(3, capacity − 1) → 1 at
      most; window entirely ready for 10 s → one more every 10 s up to the maximum. No ceiling when the whole video fits
      in memory or before the start. */
  _updateCeiling(now, k) {
    const c = this._ceiling, cap = Math.max(1, this._capacity || 2);
    if (!this._started || this.sequences.length <= cap) { c.h = this._helpersMax; c.reason = "time"; return; }
    const win = this._window(k), ready = (j) => this._entries.get(j)?.state === "ready";
    let reserve = 0;
    for (let i = 1; i < win.length && ready(win[i]); i++) reserve++;
    const heldRecently = now - this._heldAt < 8000, target = Math.min(3, cap - 1);
    if (heldRecently && reserve < 2) { c.h = 0; c.reason = "waiting"; this._fullSince = 0; }
    else if (heldRecently || reserve < target) { c.h = Math.min(c.h, 1); c.reason = heldRecently ? "waiting" : "reserve"; this._fullSince = 0; }
    else if (win.every(ready)) {
      if (!this._fullSince) this._fullSince = now;
      if (now - this._fullSince > 10000 && now - this._ceilingRaised > 10000 && c.h < this._helpersMax) { c.h++; this._ceilingRaised = now; }
    } else this._fullSince = 0;
  }

  /** Entering / leaving an immersive session: sound cut (it resumes from the first frame shown in the session), budget of
      the session on phones (1 100 MB by default: extra sequences released at once, idle decoders closed), sort tuning
      window reset. */
  _xrChange(xr) {
    this._xr = xr;
    this._xrTight = xr && (this._xrBudgetOption !== null || (this._mobile && !this._headset));
    this._cutSound();
    this._choice.reevaluate(xr ? "xr" : "3d");
    this._recomputeCapacity();
    if (this._xrTight) {
      const idle = this._decoders.filter((d) => !d.busy);
      for (const d of idle) d.w.terminate();
      this._decoders = this._decoders.filter((d) => d.busy);
      if (this._renderer0) emptyReserve(this._renderer0);
    }
  }

  /** Camera cone for the sort (0.5.0): gaussians whose centre is outside the screen cone of the camera (union of the
      views in immersive sessions), widened by 10° each side and by 10 % of the model radius, are left out of the sort
      and of the drawing. cullOutsideView: "auto" (immersive sessions only), true (always), false (never). */
  _cone(renderer, camera) {
    if (!(this.cullOutsideView === true || (this.cullOutsideView === "auto" && this._xr)) || !this._sphere) return null;
    let cams = [camera];
    if (this._xr && renderer.xr.getCamera) { const ac = renderer.xr.getCamera(); if (ac && ac.cameras && ac.cameras.length) cams = ac.cameras; }
    let tx = 0, ty = 0;
    for (const c of cams) {
      const P = c.projectionMatrix && c.projectionMatrix.elements;
      if (!P || !(P[0] > 0) || !(P[5] > 0) || P[15] !== 0) return null;   // orthographic or unknown projection: no cone
      tx = Math.max(tx, Math.abs((1 - P[8]) / P[0]), Math.abs((-1 - P[8]) / P[0]));
      ty = Math.max(ty, Math.abs((1 - P[9]) / P[5]), Math.abs((-1 - P[9]) / P[5]));
    }
    const widen = (v) => Math.tan(Math.min(1.45, Math.atan(v) + WIDEN));
    const mv = this._mvFor(camera).elements;
    return { tx: widen(tx), ty: widen(ty), margin: 0.1 * Math.hypot(mv[2], mv[6], mv[10]) * this._sphere.radius };
  }

  _mvFor(camera) {
    const mv = this._mv || (this._mv = new THREE.Matrix4());
    return mv.multiplyMatrices(camera.matrixWorldInverse, this.mesh.matrixWorld);
  }

  /** Camera moved by less than 1 % of the model radius seen, for every point of the model sphere (depth and position on
      screen): only gaussians less than ≈ 1 cm apart could swap places, invisible in the blending. */
  _sameView(A, B) {
    const s = this._sphere;
    if (!s) return false;
    const r = Math.max(1e-6, s.radius), px = s.pivot.x, py = s.pivot.y, pz = s.pivot.z, scale = Math.hypot(B[2], B[6], B[10]) * r;
    for (let l = 0; l < 3; l++) {
      const da = B[l] - A[l], db = B[4 + l] - A[4 + l], dc = B[8 + l] - A[8 + l], dd = B[12 + l] - A[12 + l];
      if (Math.abs(da * px + db * py + dc * pz + dd) + Math.hypot(da, db, dc) * r > 0.01 * scale) return false;
    }
    return true;
  }

  /** Sorts entry at video time t (normalized) for camera; false when skipped (0.5.0: the last order is kept while the
      camera barely moved AND it still covers the time played until a new sort would be back). In playback an order keeps
      the gaussians visible until the next one arrives (ahead ≈ 2.5 sort durations). */
  _sort(entry, t, camera, cone = null) {
    const m = this._mvFor(camera).elements, N1 = Math.max(1, this.totalFrames - 1);
    const ahead = this.playing ? Math.min(1, ((2.5 * this._sortDur + 0.05) * this.fps) / N1) : 0;
    if (entry.order && entry.sortView && !cone === !entry.sortCone && t >= entry.sortT - 1e-9 && this._sameView(entry.sortView, m)) {
      const need = this.playing ? ((1.5 * this._sortDur + 0.05) * this.fps) / N1 : 0;   // one more sort before the end of the margin
      if (t + need <= entry.sortT + entry.sortAhead + 1e-9) { this.stats.sortsSkipped++; return false; }
    }
    // helpers only for sets cut into chunks (200 000 gaussians or more, sort.worker.js)
    const h = this._helpersMax && entry.count >= 200000 ? this._ensureHelpers(this._choice.helpersForSort()) : 0;
    const view = Float32Array.from(m);
    this._req++;
    // counted for the helper tuning: sorts in playback whose instant changed (centres recomputed)
    const counted = this.playing && this._started && entry.sortT !== undefined && Math.abs(t - entry.sortT) > 1e-9;
    this._sorting = { entry, t0: performance.now(), view, t, ahead, cone: !!cone, counted, req: this._req };
    this._sorter.postMessage({ type: "sort", id: entry.id, req: this._req, time: t, ahead, view, near: 1e-3, cone, helpers: h });
    return true;
  }

  _onSorted(data) {
    if (data.type === "depths") { if (this._group) this._group._onDepths(this, data); return; }   // shared sort (0.6.0)
    const s = this._sorting;
    if (!s || data.req !== s.req) return;             // answer of a sort cancelled meanwhile
    this._sorting = null;
    if (data.type === "error") {
      // helpers failing: one thread from now on; chunks of the set lost (mute helper): the entry is released and reloaded
      if (data.lost || /^helper/.test(data.message || "")) this._choice.fallback();
      if (data.lost) for (const [k, e] of this._entries) if (e.id === data.id) { this._release(e); this._entries.delete(k); }
      return;
    }
    const now = performance.now(), ms = now - s.t0;
    this._sortDur = 0.8 * this._sortDur + 0.2 * Math.min(1, ms / 1000);
    if (s.counted) this._choice.note(data.helpers || 0, ms);
    this.stats.sortMs = data.ms;
    this.stats.sortHelpers = data.helpers || 0;
    this._sortCount++;
    if (now - this._sortWindow > 1000) {
      this.stats.sortsPerSecond = (this._sortCount * 1000) / (now - this._sortWindow);
      this._sortCount = 0; this._sortWindow = now;
      this.stats.memoryMB = Math.round(this._memoryNow() / MB);
    }
    for (const e of this._entries.values()) if (e.id === data.id && e.handle && e.state === "ready") {
      this.mesh.setOrder(e.handle, data.order, data.visible);
      Object.assign(e, { order: true, sortView: s.view, sortT: s.t, sortAhead: s.ahead, sortCone: s.cone });
      if (e.handle === this.mesh.current) { this.stats.visible = data.visible; this.stats.gaussians = e.handle.count; }
    }
  }

  // ── sort helpers (0.5.0) ───────────────────────────────────────────────────────────────────────────────────────
  /** At least h helper threads open, each linked to the sort worker by a MessageChannel; returns the number available. */
  _ensureHelpers(h) {
    if (h <= 0) return 0;
    if (this._helpers.length < h) {
      try {
        while (this._helpers.length < h) {
          const hu = new URL("./workers/sortHelper.worker.js", import.meta.url);
          const w = sameOrigin(hu) ? new Worker(new URL("./workers/sortHelper.worker.js", import.meta.url), { type: "module" }) : stubWorker(hu);
          w.onerror = () => this._choice.fallback();
          this._helpers.push(w);
        }
      } catch (e) { /* no more threads */ }
      this._wireHelpers();
    }
    return Math.min(h, this._helpers.length);
  }

  _wireHelpers() {
    try {
      const ports = this._helpers.map((w) => {
        const c = new MessageChannel();
        w.postMessage({ type: "client", port: c.port2 }, [c.port2]);
        return c.port1;
      });
      this._sorter.postMessage({ type: "helpers", ports }, ports);
    } catch (e) { this._choice.fallback(); }
  }

  /** Extra helpers closed when no sort is in progress (a sort in progress has chunks lent to them) and no trial runs. */
  _reduceHelpers() {
    if (this._helpers.length <= this._wantedHelpers || this._sorting || this._choice.state().trial) return;
    for (const w of this._helpers.splice(this._wantedHelpers)) w.terminate();
    this._wireHelpers();
  }

  /** Clock of the frame. The sound track, when it is heard, leads: the time follows the screen and catches up with the
      sound softly (speed ±25 % at most, proportional to the drift) up to 1 s of drift; it jumps only at the start (play,
      seek, loop, resume) or beyond 1 s; a frame more than 1 s ahead of the sound waits for it. It never goes back while
      playing. Without a sound heard: the frame time. */
  _advance(dt, now) {
    const s = this._sound, el = s && s.el;
    // only a sound really heard is the clock: spatial sound (THREE.AudioListener) whose AudioContext is still suspended
    // (no user gesture yet) keeps the element "playing" at a frozen time; the frame clock runs meanwhile and the sound is
    // re-synced as soon as the context runs
    const audible = !(s && s.node) || s.node.context.state === "running";
    if (s && audible !== s.audible) { s.audible = audible; if (audible) this._syncSound(true); }
    if (!(el && audible && !el.paused && !el.seeking && el.readyState >= 2 && !s.blocked)) { this._time += dt; return; }
    const target = this._heard(s, now) - s.offset, predicted = this._time + dt, e = target - predicted;
    if (s.sync) {                                     // start, seek, loop, resume: on the sound (no step back when close)
      this._time = Math.abs(target - this._time) > 0.5 ? target : Math.max(this._time, target);
      s.sync = false;
    } else if (e > 1) {                               // more than 1 s late: jump
      this._time = Math.max(this._time, target);
      this.stats.hardSyncs++;
    } else if (e >= -1) {
      const corr = Math.max(-0.25 * dt, Math.min(0.25 * dt, 0.08 * e));
      if (Math.abs(corr) > 0.02 * dt) this.stats.softSyncFrames++;
      this._time = Math.max(this._time, predicted + corr);
    }                                                 // else: more than 1 s ahead, the frame waits for the sound
  }

  /** Position of the sound heard at `now` (s of the track). currentTime advances by packets on some browsers: prolonged
      from its last change; with Web Audio (spatial sound), the output latency is removed, measured by the output
      timestamp of the context (getOutputTimestamp) when it is usable, else outputLatency / baseLatency. */
  _heard(s, now) {
    const el = s.el, ct = el.currentTime;
    if (ct !== s.lastCT) { s.lastCT = ct; s.lastNow = now; }
    let p = ct + Math.min(Math.max(0, now - s.lastNow) / 1000, 0.25) * (el.playbackRate || 1);
    const ctx = s.node && s.node.context;
    if (ctx) {
      let lat = null;
      try {
        const o = ctx.getOutputTimestamp && ctx.getOutputTimestamp();
        if (o && o.performanceTime > 0 && o.contextTime > 0) {
          const d = (now - o.performanceTime) / 1000;
          if (d > -0.1 && d < 0.5) lat = ctx.currentTime - (o.contextTime + d);
        }
      } catch (e) { /* no output timestamp */ }
      if (lat === null) lat = ctx.outputLatency || ctx.baseLatency || 0;
      p -= Math.min(0.5, Math.max(0, lat));
    }
    return p;
  }

  // ── sound ────────────────────────────────────────────────────────────────────────────────────────────────────
  async _setupSound(url, sounds) {
    if (!sounds.length || typeof Audio === "undefined") return;
    const probe = new Audio();
    const byName = new Map();
    for (const s of sounds) (byName.get(s.nom) || byName.set(s.nom, []).get(s.nom)).push(s);
    const track = [...byName.values()][0]
      .filter((s) => probe.canPlayType(s.type))
      .sort((a, b) => SOUND_ORDER.indexOf(a.type) - SOUND_ORDER.indexOf(b.type))[0];
    if (!track) return;
    try {
      const { bytes } = await fetchRange(url, track.offset, track.offset + track.octets - 1, { signal: this._abort.signal, fetchFn: this._fetch });
      this._startSound(new Blob([bytes], { type: track.type }));
    } catch (e) { /* no sound: the video still plays */ }
  }

  /** Sound of a share: separate files (signed links), the first one this browser plays. */
  async _setupSoundUrls(urls) {
    if (!urls.length || typeof Audio === "undefined") return;
    const probe = new Audio();
    const typeOf = (u) => { const e = (/\.([a-z0-9]+)(?:[?#]|$)/i.exec(u) || [])[1]?.toLowerCase();
                            return { m4a: "audio/mp4", mp4: "audio/mp4", aac: "audio/aac", mp3: "audio/mpeg", ogg: "audio/ogg", oga: "audio/ogg", opus: "audio/ogg", wav: "audio/wav" }[e] || ""; };
    for (const u of urls) {
      const type = typeOf(u);
      if (type && !probe.canPlayType(type)) continue;
      try {
        const r = await this._fetch(u, { signal: this._abort.signal });
        if (!r.ok) continue;
        this._startSound(new Blob([await r.arrayBuffer()], { type: type || r.headers.get("Content-Type") || "" }));
        return;
      } catch (e) { if (e.name === "AbortError") return; }
    }
  }

  _startSound(blob) {
    const el = new Audio(URL.createObjectURL(blob));
    el.preload = "auto";
    el.playbackRate = this._rate;                  // speed set before the sound arrived (0.6.0)
    el.loop = false;
    let node = null;
    if (this.listener) {                           // spatial sound attached to the object
      node = new THREE.PositionalAudio(this.listener);
      node.setMediaElementSource(el);
      this.add(node);
    }
    this._sound = { el, node, offset: (this.index && this.index.decalage_son) || 0 };
    this._placeSound();
    this._syncSound(true);
  }

  /** Sound cut (0.5.0): paused now, it resumes from the frame shown (re-seeked on its next start), never the reverse. */
  _cutSound() {
    const s = this._sound;
    if (!s) return;
    if (!s.el.paused) { s.el.pause(); this.stats.soundCuts++; }
    s.cut = true;
  }

  _syncSound(force) {
    const s = this._sound;
    if (!s) return;
    const target = s.offset + this._time;
    if (!this.playing || this.waiting) { if (!s.el.paused) s.el.pause(); return; }
    // re-seek only on demand (play, seek, loop, sound cut) or after a real desync (> 2 s: e.g. the sound ended before the
    // video); otherwise the frame follows the sound (_advance)
    if (force || s.cut || Math.abs(s.el.currentTime - target) > 2) { s.el.currentTime = target; s.sync = true; s.cut = false; }
    // autoplay policies: a blocked play() is retried only on play() / seek, not every frame
    if (s.el.paused && (force || !s.blocked)) {
      s.sync = true;
      s.el.play().then(() => { s.blocked = false; }, () => { s.blocked = true; });
    }
  }

  // ── end ──────────────────────────────────────────────────────────────────────────────────────────────────────
  _fail(error) {
    this.dispatchEvent({ type: "error", error });
    if (typeof console !== "undefined") console.error("Ithaca4DGS:", error);
  }

  dispose() {
    this._disposed = true;
    if (this._group) this._group.removeMember(this);
    this._abort.abort();
    this.pause();
    this._evict(new Set());
    for (const d of this._decoders) d.w.terminate();
    this._decoders = [];
    this._junctions?.terminate();
    this._junctions = null;
    this._sorter.terminate();
    for (const w of this._helpers.splice(0)) w.terminate();
    if (this._renderer0) releasePool(this._renderer0);
    this.mesh.dispose();
    this.fadeMesh.dispose();
    if (this._sound) { this._sound.el.src = ""; if (this._sound.node) this.remove(this._sound.node); }
    this.removeFromParent();
  }
}
