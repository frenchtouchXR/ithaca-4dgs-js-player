// SPDX-License-Identifier: MIT
// Copyright (c) 2026 French Touch Factory / ITHACA
//
// Continuous tuning of the number of sort helpers (0.5.0, ported from the ITHACA site viewer 20261127h, choix_tri.js,
// same engine, MIT; its GPU depth route is not part of this package). Rules:
//   - start with 3 helpers (bounded to 1…hMax); one thread only as a fallback when the helpers fail (fallback());
//   - hill climbing on the number of helpers: over a window of 10 real sorts (those that recompute the centres), at most
//     one trial every 10 s: ±1 helper (up first, then alternating); the change is kept when the median sort time drops by
//     at least 8 %, else back to the previous value. The reference is measured again at each window (a device that heats
//     up is followed by the same mechanism). Entering / leaving XR: value kept, window reset (reevaluate()).
//   - stable setting: after 3 refused trials in a row, one trial a minute only (each trial costs a few frames); every 10 s
//     again after a kept change or on entering / leaving XR;
//   - decodes first: the player gives a ceiling (ceiling() → { h, reason }: "reserve" when its reserve of ready sequences
//     drops, "waiting" after a held frame): helpers are brought under it at once, and taken back ("resume") when the
//     player raises it. A trial that increases the held frames (waits()) is never kept, even if the sort is faster.

const N = 10, TRIAL_MS = 10000, GAIN = 0.92, REFUSED_STABLE = 3, TRIAL_STABLE_MS = 60000;

const median = (a) => { const b = [...a].sort((x, y) => x - y); return b.length ? b[(b.length - 1) >> 1] : 0; };

/** hMax: helpers at most (0: one thread); release(h): helpers wanted from now on (the player closes the extra ones);
    log(object): tuning journal (optional); ceiling(): { h, reason }; waits(): held frames so far. */
export function createSortChoice({ hMax = 0, release = () => {}, log = () => {}, now = () => performance.now(),
                                   ceiling = () => ({ h: Infinity, reason: "time" }), waits = () => 0 }) {
  const h0 = hMax >= 1 ? Math.max(1, Math.min(3, hMax)) : 0;
  let cur = h0, before = null, refScore = null, win = [], lastTrial = now(), dir = 1, ctx = "3d";
  let fallen = false, refused = 0, freeH = null, waitsFrom = waits(), waitsRef = 0;
  const tunable = () => !fallen && hMax >= 2;

  function tryH(h) {
    before = { h: cur, score: refScore, waits: waitsRef };
    cur = h; win = []; lastTrial = now(); waitsFrom = waits();
  }
  function conclude(s) {
    const w = waits() - waitsFrom, moreWaits = w > before.waits;
    const keep = s <= GAIN * before.score && !moreWaits;
    log({ ctx, reason: moreWaits ? "waiting" : "time", from: before.h, to: cur, medianFrom: Math.round(before.score),
          medianTo: Math.round(s), kept: keep });
    refused = keep ? 0 : refused + 1;
    if (keep) refScore = s;
    else { dir = -dir; cur = before.h; refScore = before.score; }
    before = null; win = []; lastTrial = now(); waitsFrom = waits(); waitsRef = 0;
    release(cur);
  }

  return {
    /** Helpers for the next sort. */
    helpersForSort() {
      if (fallen) return 0;
      const c = ceiling(), h = Math.max(0, Math.min(hMax, c.h));
      if (before && cur > h) { cur = before.h; refScore = before.score; before = null; }
      if (cur > h) {
        if (freeH === null) freeH = cur;
        log({ ctx, reason: c.reason, from: cur, to: h });
        cur = h; win = []; refScore = null; lastTrial = now(); waitsFrom = waits();
        release(cur);
      } else if (freeH !== null && h > cur) {
        const v = Math.min(freeH, h);
        log({ ctx, reason: "resume", from: cur, to: v });
        cur = v; if (v >= freeH) freeH = null;
        win = []; refScore = null; lastTrial = now(); waitsFrom = waits();
        release(cur);
      }
      return cur;
    },
    /** A finished sort that counts (its centres were recomputed): helpers used and its time (ms). */
    note(used, ms) {
      if (!Number.isFinite(ms) || used !== cur || !tunable()) return;
      win.push(ms);
      if (win.length < N) return;
      const s = median(win);
      if (before) { conclude(s); return; }
      refScore = s; win = []; waitsRef = waits() - waitsFrom; waitsFrom = waits();
      const t = now();
      if (freeH !== null) return;                              // helpers reduced for the decodes: no trial
      if (t - lastTrial < (refused >= REFUSED_STABLE ? TRIAL_STABLE_MS : TRIAL_MS)) return;
      const hC = Math.max(0, Math.min(hMax, ceiling().h));
      let h = cur + dir;
      if (h < 1 || h > hC) { dir = -dir; h = cur + dir; }
      if (h >= 1 && h <= hC && h !== cur) tryH(h);
      else lastTrial = t;
    },
    /** Entering / leaving XR: value kept, window and trial in progress reset. */
    reevaluate(c) {
      ctx = c;
      if (before) { cur = before.h; before = null; }
      win = []; refScore = null; lastTrial = now(); refused = 0;
    },
    /** The helpers failed: one thread from now on. */
    fallback() { if (!fallen) { fallen = true; before = null; cur = 0; win = []; log({ ctx, fallback: true }); release(0); } },
    state: () => ({ helpers: cur, trial: !!before, fallback: fallen }),
  };
}
