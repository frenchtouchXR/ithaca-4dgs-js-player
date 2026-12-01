# Changelog

## 0.6.0 — in progress

### Shared sort of several videos (`SplatComposite`, 2026-12-02)
- New export `SplatComposite`: videos added with `addMember()` are sorted together (one counting sort over the gaussians
  of all of them, each with its own matrix and time) and drawn in one draw call: right order between objects that
  interpenetrate, from any viewpoint. Each video keeps its streaming, window of sequences, memory budget, time, sound,
  transform, framing box and colour grading.
- The composite keeps its own textures (same layout); the sequence each video shows, and the next one sorted ahead, are
  copied there on the GPU when they change (WebGL2 core: float data copied as raw bits, no extension needed). One vertex
  shader, built from the single-video one (formulas untouched), reads the values of each video per slot.
- Each video's sort worker computes depths of its sequences (in parallel, helpers included); the composite's worker
  merges them. A video whose view and time did not change keeps its depths (a still scene while a performer plays).
- The textures of a video of one sequence (still 3DGS scene) are released once copied (`releaseSingle`, default true).
- Sort worker: new messages `depths` and `merge`; sorts arriving during one wait in a queue instead of failing.
- A video outside a composite: unchanged (same pixels).

## 0.5.0 — 2026-11-28

Ported from the ITHACA site viewer (version 20261127h, same engine at the origin, MIT). **No change needed in existing
code**: every 0.4 option, method and event keeps its meaning; the new options are optional, with automatic defaults.
Playing speed unchanged, no data removed from the sequences.

### Never an empty screen
- When the next sequence is not ready, the sequence shown is no longer released: its last frame stays on screen, time
  and sound wait (`waiting` / `playing` as before), playback resumes as soon as the next one is sorted; also at the loop
  (end → start). While held it is sorted again at its last instant when the camera moves. Phones: the held sequence takes
  a place of the window (no new load beyond capacity − 1); computers: it is added for the time of the wait.
  `stats.heldFrames`.
- End of loop: the first sequences stay in memory during the whole playback, within the window and the budget (2 from 6
  places, 1 from 4, none below or when the whole video fits): no reload at the loop. Option `keepFirstSequences`.

### No time jump when a WebXR session opens
- Beyond 0.75 s (and 4 frame durations) without a frame — session opening or closing, tab coming back — the sound is
  cut and resumes from the frame shown; entering / leaving a session also cuts it until the first frame of the session.
  `stats.soundCuts`.

### Memory budget at all times
- Capacity (sequences kept) recomputed at each decoded sequence on its real weight: GPU textures + copy kept by the sort
  worker (+ junction models with transitions), leaving the room of one sequence in flight and of the sort helpers.
- A decode starts only when its room fits in the budget (ready: textures + sort copy; being sent to the GPU: ≈ 2 ×
  textures + sort copy; loading: file + decoded data); 2 decodes at most until the first weight is known.
- Phones: sequences heavier than 150 MB decoded 2 at a time with 1 waiting for the GPU at most; a new decode only while at
  most one sequence waits for the GPU.
- Immersive sessions on phones and tablets: budget of 1 100 MB (`xrMemoryBudgetMB`), 2 decodes at most, extra sequences
  released at once, idle decoders closed; budget restored when the session ends. Headsets keep their budget.
- GPU uploads paced on all the sequences waiting (cumulated in playing order), target 4 ms per frame or 15 % of long frames
  (10 ms at most).
- `stats.memoryMB`, `budgetMB`.

### Start on the real preparation rate (`startWhen`)
- `"auto"`: autoplay starts once the sequences ahead are loaded, or earlier when the preparation (sequences ready per
  second since the first fetch) is at least 1.25 times faster than playback and every sequence of the first loop is
  projected in time. `"first"`: 0.4 behaviour. `stats.startReason`.

### Faster sort
- One counting-sort pass on 16-bit keys (depth quantized between the nearest and the farthest centre) instead of two
  radix passes; centres computed inline (HD 4DGS screw motion without closures) and kept between sorts at the same
  instant (pause, waiting, pre-sort of the next sequence).
- Sort skipped while the camera barely moves (< 1 % of the model radius) and the last order still covers the time
  played; in playback an order keeps the gaussians visible until the next one arrives. `stats.sortsSkipped`.
- Camera cone in immersive sessions (union of the eyes, widened by 10° and 10 % of the model radius): gaussians outside
  it are left out of the sort and the drawing. Option `cullOutsideView`.
- Several cores: sequences of 200 000 gaussians or more are cut once into 24 chunks in the sort worker; at each sort the
  chunks are lent (transferred without copy) to helper threads and come back with their depths; same order as one thread,
  memory of one thread. The number of helpers (option `sortHelpers`, default cores − 3, 4 at most) is tuned continuously:
  window of 10 sorts, ±1 helper tried at most every 10 s (every minute once stable), kept if the median time drops by
  8 % and no more frames are held; lowered at once while the reserve of ready sequences drops or after a held frame
  (decodes first). Helpers failing: one thread. `stats.sortHelpers`, `sortHelpersMax`.
- New modules: `workers/sortCore.js`, `workers/sortHelper.worker.js`, `sortChoice.js`.

### Not ported
- The GPU depth route of the site viewer (WebGL2 transform feedback): it drives raw GL state inside the host's three.js
  renderer and is desktop only (never on phones); the multi-core sort covers the need.


## 0.4.0 — 2026-11-24

Smooth playback of long and heavy videos, true crossfade, smooth sound clock, light mode on phones and headsets.
Ported from the ITHACA site viewer (same engine at the origin, MIT). **No change needed in existing code**: every 0.3
option and method keeps its meaning; the new options have safe automatic defaults.

### Playback without long frames
- A window of sequences ahead is kept loaded (memory budget of the device, see `memoryBudgetMB`), fetched one at a time
  and decoded by several workers in parallel (`decoders`).
- GPU uploads by bands of rows within a byte budget per frame (≈ 4 ms, set on the measured cost), earliest needed first,
  instead of one whole texture (up to ≈ 100 MB) per frame; a sequence needed at once and not yet on the GPU is finished
  in one go as a last resort (`stats.forcedUploads`, should stay 0).
- Desktop: textures of released sequences are reused by the next ones (reserve of up to 15 % of the budget, 1 200 MB at
  most, shared by the videos of one renderer and given back when the last one is disposed).
- Arrays already copied to the GPU are released in the sort worker, not on the display thread (freeing ≈ 300 MB there
  took 20 to 50 ms).
- Finishing work spread over frames (memory check, then the sort worker), never all in one frame.
- Faster decoding, same bytes: packed words read with integer operations, block bounds read once per block, HD 4DGS
  fields looked up once (HD 4DGS sequence of 1 M gaussians: 2.5 → 1.5 s in one worker; outputs checked identical).
- Colour streams above the SH degree drawn are neither decompressed nor decoded.

### Crossfade (videos rendered with a transition)
- Junction models: during the overlap of two sequences both are drawn as one model, sorted as a whole (right depth order
  between them). HD 4DGS: only the gaussians visible during the overlap (≈ 1.2 M instead of 2 M on a 16-sequence test
  video). Sides extracted in the decode workers, merged in a junction worker, transferred without copies.
- Continuous weights over the whole overlap (1 → 0 and 0 → 1, fractional frame), opacity mixed at constant density
  (α' = 1 − (1 − α)^w): no more "pumping". The junction is kept to the end of its overlap.
- `crossfade` now defaults to `"auto"`: on, except in light mode (`true` forces it). `fadeMesh` (0.3 internal) stays as
  an empty hidden object.

### Sound clock
- Time never goes back while playing; soft catch-up of the sound (speed ±25 %, proportional) up to 1 s of drift; hard
  jump only at start, loop, pause / seek or beyond 1 s; a frame more than 1 s ahead waits for the sound.
- With spatial sound (Web Audio), the output latency is measured with `getOutputTimestamp()`; `currentTime` updated by
  packets is prolonged between its changes. The sound is re-seeked only on demand or beyond 2 s of desync.
- `stats.hardSyncs`, `stats.softSyncFrames`.

### Light mode
- `light: "auto"` (phones, tablets, headsets): colours up to SH degree 1 (HD 4DGS degree-1 colours in the compact 8-bit
  layout of texture D, no texture F), no gaussian removed: HD 4DGS ≈ 25 % less memory per sequence.

### New options and stats
- Options `light`, `decoders`, `memoryBudgetMB` (all `"auto"` by default), `crossfade: "auto"`; A-Frame schema `light`,
  `crossfade`, `decoders`.
- `stats.uploadMB`, `uploadMs`, `forcedUploads`, `hardSyncs`, `softSyncFrames`, `junctions`, `decoders`, `capacity`,
  `sequenceMB`, `light`.
- `SplatMesh`: `upload(handle, renderer, maxBytes)` (without `maxBytes`: one texture per call as before),
  `releaseData(handle)`, `setSideWeights(w1, w2)`.

## 0.3.2 — 2026-11-22
HD 4DGS with transitions: each `.trgz` sequence decoded on its training window, crossfade at the junction.

## 0.3.1 — 2026-11-21
HD (FreeTimeGS) sequences with SH degree 2–3 rendered with full colours.

## 0.3.0 — 2026-11-21
HD 4DGS sequences (`.trgz`): screw motion with a Bézier rate, SH up to degree 3.

## 0.2.0 — 2026-11-12
Crossfade between sequences of videos rendered with a transition.

## 0.1.2 — 2026-11-11
Playback with spatial sound before any user gesture, no error on cancelled loads.

## 0.1.1 — 2026-11-11
`.4dgs` index read when the page may not read `Content-Range`.

## 0.1.0 — 2026-11-11
First version.
