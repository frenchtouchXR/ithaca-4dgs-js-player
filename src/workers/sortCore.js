// SPDX-License-Identifier: MIT
// Copyright (c) 2026 French Touch Factory / ITHACA
//
// Depth order of the gaussians of a set, shared by the sort worker and its helpers (0.5.0, ported from the ITHACA site
// viewer, same engine, MIT). A set (or a chunk of it) holds the sort arrays of a packed sequence or junction model:
//   pos (x, y, z, central time t) · vel (vx, vy, vz, σ) · opa (opacity, window start, window end) · mot (HD 4DGS: 22 per
//   gaussian, anchor xyz, σ in model seconds, Bézier P0, P1, P2) · trigs ({ tScale, cut } for HD 4DGS, else null).
// A gaussian is kept when it is visible at some instant of [time, time + ahead]: inside its window, opacity ≥ 1/255 there
// (bell around its central time; soft temporal cut of HD 4DGS), in front of the camera and, with a cone, inside it. Its
// depth is taken at time + ahead / 2.
// 0.5.0:
//   - one counting-sort pass on 16-bit keys (depth quantized between the nearest and the farthest kept centre: 65 536
//     levels, < 0.1 mm apart for a 5 m deep scene), stable; it replaces two 16-bit radix passes on the float bits (same
//     order apart from centres closer than one level, which keep their index order);
//   - centres computed inline (HD 4DGS screw motion: same equations as screwCentre in format/trgz.js and the vertex shader,
//     no closure nor Math.hypot per gaussian) and kept between two calls at the same instant (camera moving while the time
//     stands still: pause, waiting, next sequence pre-sorted at its first instant): only the depth is redone;
//   - optional camera cone { tx, ty, margin }: tangents of the half-angles, already widened by the caller, and a margin in
//     view units; centres outside |x| ≤ tx·depth + margin, |y| ≤ ty·depth + margin are left out;
//   - the work is split in two steps so that chunks of one set can be computed by several threads:
//     visibleDepths(set, …) → part { k, idx, depth, dMin, dMax } and order([parts]) → Float32Array, farthest first.

const MIN_ALPHA = 1 / 255;
let keys = new Uint16Array(0);
const counts = new Uint32Array(65536);

/** Work arrays of a set (or chunk), built once: visible half-width of each gaussian in video time (−1: never visible). */
function work(s) {
  if (s._w && s._w.n === s.n) return s._w;
  const n = s.n, h = new Float32Array(n), opa = s.opa, tr = s.trigs, mot = s.mot, vel = s.vel;
  for (let i = 0; i < n; i++) {
    const a = opa[i * 3];
    if (!(a >= MIN_ALPHA)) { h[i] = -1; continue; }
    if (tr) {                                                // γ' = (γ − c)/(1 − c) ≥ 1/(255 α), σ in model seconds
      const c = tr.cut > 0 ? tr.cut : 0, th = c + (1 - c) / (255 * a);
      h[i] = th < 1 ? (Math.sqrt(-2 * Math.log(th)) * mot[i * 22 + 3]) / tr.tScale : -1;
    } else h[i] = Math.sqrt(2 * Math.log(255 * a)) * vel[i * 4 + 3];
  }
  s._w = { n, h, idx: new Uint32Array(n), depth: new Float32Array(n), li: new Uint32Array(n),
           cx: new Float32Array(n), cy: new Float32Array(n), cz: new Float32Array(n), kl: 0, key: null };
  return s._w;
}

/** Names of the arrays of a set and of its work arrays (transfers between threads). */
export const SET_ARRAYS = ["pos", "vel", "opa", "mot"];
export const WORK_ARRAYS = ["h", "idx", "depth", "li", "cx", "cy", "cz"];
export const SET_STRIDES = { pos: 4, vel: 4, opa: 3, mot: 22 };

/** Bytes per gaussian held by the sort worker beyond the sort arrays (work arrays). */
export const WORK_BYTES = 28;

/** Gaussians visible in [time, time + ahead], their depth at the view m (column-major 4×4, model → view), in front of
    the camera (depth > near) and inside the cone. Arrays valid until the next call on this set. */
export function visibleDepths(s, time, ahead, m, near = 1e-3, cone = null) {
  const w = work(s), t1 = time + ahead, tm = time + ahead / 2;
  const key = time + "|" + ahead;
  if (w.key !== key) { w.kl = centres(s, w, time, t1, tm); w.key = key; }
  const a = m[2], b = m[6], c = m[10], d = m[14];
  const xa = m[0], xb = m[4], xc = m[8], xd = m[12], ya = m[1], yb = m[5], yc = m[9], yd = m[13];
  const withCone = !!cone, tx = cone ? cone.tx : 0, ty = cone ? cone.ty : 0, mg = cone ? cone.margin || 0 : 0;
  const { idx, depth: D, li, cx: CX, cy: CY, cz: CZ, kl } = w;
  let k = 0, dMin = Infinity, dMax = -Infinity;
  for (let j = 0; j < kl; j++) {
    const X = CX[j], Y = CY[j], Z = CZ[j];
    const dep = -(a * X + b * Y + c * Z + d);                // three.js looks down −z
    if (!(dep > near) || dep === Infinity) continue;
    if (withCone) {
      const vx = xa * X + xb * Y + xc * Z + xd, vy = ya * X + yb * Y + yc * Z + yd;
      if ((vx < 0 ? -vx : vx) > tx * dep + mg || (vy < 0 ? -vy : vy) > ty * dep + mg) continue;
    }
    idx[k] = li[j]; D[k] = dep; k++;
    if (dep < dMin) dMin = dep;
    if (dep > dMax) dMax = dep;
  }
  return { k, idx, depth: D, dMin, dMax };
}

/** One counting-sort pass on 16-bit keys (0 = farthest) over parts put end to end ({ k, idx, depth, dMin, dMax, base }:
    indices idx[j] + base); common bounds: the same order as on the whole set. Stable. */
export function order(parts) {
  let k = 0, dMin = Infinity, dMax = -Infinity;
  for (const p of parts) { k += p.k; if (p.k) { if (p.dMin < dMin) dMin = p.dMin; if (p.dMax > dMax) dMax = p.dMax; } }
  const out = new Float32Array(k);                           // instance attribute of the splat mesh (exact below 2^24)
  if (!k) return out;
  if (keys.length < k) keys = new Uint16Array(Math.ceil(k * 1.1));
  const K = keys, C = counts, scale = dMax > dMin ? 65535 / (dMax - dMin) : 0;
  C.fill(0);
  let o = 0;
  for (const p of parts) {
    const D = p.depth, n = p.k;
    for (let j = 0; j < n; j++) { const q = ((dMax - D[j]) * scale) | 0; K[o + j] = q; C[q]++; }
    o += n;
  }
  let sum = 0;
  for (let q = 0; q < 65536; q++) { const v = C[q]; C[q] = sum; sum += v; }
  o = 0;
  for (const p of parts) {
    const I = p.idx, n = p.k, base = p.base || 0;
    for (let j = 0; j < n; j++) out[C[K[o + j]]++] = I[j] + base;
    o += n;
  }
  return out;
}

/** Visible gaussians at [time, t1] and their centres at tm → w.li, w.cx, w.cy, w.cz; returns their count. */
function centres(s, w, time, t1, tm) {
  const { n, pos: P, vel: V, opa: O, mot: M } = s, trigs = !!s.trigs, tS = trigs ? s.trigs.tScale : 0;
  const { h: H, li, cx: CX, cy: CY, cz: CZ } = w;
  let k = 0;
  for (let i = 0; i < n; i++) {
    const hw = H[i];
    if (hw < 0) continue;
    const p = i * 4, t = P[p + 3], o = i * 3;
    // visible instants: [time, t1] ∩ [t − hw, t + hw] ∩ [w0, w1)
    const lo = Math.max(time, O[o + 1], t - hw), hi = Math.min(t1, t + hw);
    if (lo > hi || lo >= O[o + 2]) continue;
    let X, Y, Z;
    if (trigs) {
      // centre at tm (screwCentre, format/trgz.js): motion row anchor (0..2), σ (3), P0 (4..9), P1 (10..15), P2 (16..21)
      const q = i * 22, sg = M[q + 3], dt = (tm - t) * tS;
      let tau = (dt + 2 * sg) / (4 * sg); tau = tau < 0 ? 0 : tau > 1 ? 1 : tau;
      const b0 = (1 - tau) * (1 - tau), b1 = 2 * (1 - tau) * tau, b2 = tau * tau;
      let nx = b0 * M[q + 4] + b1 * M[q + 10] + b2 * M[q + 16], ny = b0 * M[q + 5] + b1 * M[q + 11] + b2 * M[q + 17];
      let nz = b0 * M[q + 6] + b1 * M[q + 12] + b2 * M[q + 18];
      const wx = b0 * M[q + 7] + b1 * M[q + 13] + b2 * M[q + 19], wy = b0 * M[q + 8] + b1 * M[q + 14] + b2 * M[q + 20];
      const wz = b0 * M[q + 9] + b1 * M[q + 15] + b2 * M[q + 21], w2 = wx * wx + wy * wy + wz * wz;
      let ax = M[q], ay = M[q + 1], az = M[q + 2];
      if (w2 >= 1e-8) {
        const ka = (ax * wx + ay * wy + az * wz) / w2, kn = (nx * wx + ny * wy + nz * wz) / w2;
        ax -= ka * wx; ay -= ka * wy; az -= ka * wz; nx = kn * wx; ny = kn * wy; nz = kn * wz;
      }
      const fx = wx * dt, fy = wy * dt, fz = wz * dt, rx = nx * dt, ry = ny * dt, rz = nz * dt;
      const t2 = fx * fx + fy * fy + fz * fz;
      let qw, qs, B, C;
      if (t2 < 1e-8) { qw = 1 - t2 / 8; qs = 0.5 - t2 / 48; B = 0.5 - t2 / 24; C = 1 / 6 - t2 / 120; }
      else {                                                 // cos θ, sin θ from the half angle: 2 calls instead of 4
        const th = Math.sqrt(t2), sh = Math.sin(0.5 * th), ch = Math.cos(0.5 * th);
        qw = ch; qs = sh / th; B = (2 * sh * sh) / t2; C = (th - 2 * sh * ch) / (t2 * th);
      }
      let qx = fx * qs, qy = fy * qs, qz = fz * qs;
      const ql = Math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) || 1; qw /= ql; qx /= ql; qy /= ql; qz /= ql;
      const cx = fy * rz - fz * ry, cy = fz * rx - fx * rz, cz = fx * ry - fy * rx;
      const ex = fy * cz - fz * cy, ey = fz * cx - fx * cz, ez = fx * cy - fy * cx;
      const vx = P[p] - ax, vy = P[p + 1] - ay, vz = P[p + 2] - az;
      const gx = 2 * (qy * vz - qz * vy), gy = 2 * (qz * vx - qx * vz), gz = 2 * (qx * vy - qy * vx);
      X = vx + qw * gx + (qy * gz - qz * gy) + ax + rx + B * cx + C * ex;
      Y = vy + qw * gy + (qz * gx - qx * gz) + ay + ry + B * cy + C * ey;
      Z = vz + qw * gz + (qx * gy - qy * gx) + az + rz + B * cz + C * ez;
    } else {
      const dt = tm - t;
      X = P[p] + V[p] * dt; Y = P[p + 1] + V[p + 1] * dt; Z = P[p + 2] + V[p + 2] * dt;
    }
    li[k] = i; CX[k] = X; CY[k] = Y; CZ[k] = Z; k++;
  }
  return k;
}
