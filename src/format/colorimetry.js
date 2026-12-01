// SPDX-License-Identifier: MIT
// Copyright (c) 2026 French Touch Factory / ITHACA
//
// Colour grading and chroma key of the ITHACA platform viewer (0.6.0): same settings, same order of operations, same
// formulas as the site viewer (couleurs.js), so a render looks the same here as in "My data".
//   colorimetry = { exposition (EV, −2…2), luminosite (−0.5…0.5), contraste (0…2), saturation (0…2),
//                   temperature (−1 cold … 1 warm), teinte (−1 green … 1 magenta), gamma (0.5…2), chromakey? }
//   1. c *= 2^(exposition / 2.2) × white balance (temperature, tint; balance luminance brought back to 1)
//   2. c = (c − 0.5) × contraste + 0.5 + luminosite   3. c = mix(luma(c), c, saturation)   4. c = max(c, 0)^(1 / gamma)
// Chroma key: { actif, h: [lo, hi], s: [lo, hi], v: [lo, hi] (0…1, hue range through red when lo > hi),
//   boite: { mode: "aucune" | "interieur" | "exterieur", centre, demi } (framed scene space) }: a gaussian whose BASE
//   colour (degree 0), after grading, falls in the three ranges (and inside / outside the box) is removed.

const SETTINGS = [["exposition", -2, 2, 0], ["luminosite", -0.5, 0.5, 0], ["contraste", 0, 2, 1], ["saturation", 0, 2, 1],
                  ["temperature", -1, 1, 0], ["teinte", -1, 1, 0], ["gamma", 0.5, 2, 1]];

function chromaKey(k) {
  const o = { actif: false, h: [0, 1], s: [0, 1], v: [0, 0.1], boite: { mode: "aucune", centre: [0, 0, 0], demi: [1, 1, 1] } };
  if (!k || typeof k !== "object") return o;
  o.actif = !!k.actif;
  for (const c of ["h", "s", "v"]) {
    const p = Array.isArray(k[c]) ? k[c].map(Number) : [];
    if (p.length === 2 && p.every(Number.isFinite)) o[c] = p.map((x) => Math.min(1, Math.max(0, x)));
  }
  const b = k.boite || {}, three = (v, d) => (Array.isArray(v) && v.length === 3 && v.every((x) => Number.isFinite(Number(x))) ? v.map(Number) : d);
  o.boite = { mode: ["interieur", "exterieur"].includes(b.mode) ? b.mode : "aucune", centre: three(b.centre, [0, 0, 0]),
              demi: three(b.demi, [1, 1, 1]).map((x) => Math.max(1e-3, Math.abs(x))) };
  return o;
}

/** Shader parameters: { on, gain: [r, g, b], params: [contrast, brightness, saturation, 1 / gamma], key }. */
export function colorimetryUniforms(c) {
  const x = Object.fromEntries(SETTINGS.map(([k, min, max, n]) => {
    const v = Number(c && c[k]);
    return [k, Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : n];
  }));
  const k = chromaKey(c && c.chromakey);
  const key = k.actif ? { h: k.h, s: k.s, v: k.v, box: { aucune: 0, interieur: 1, exterieur: 2 }[k.boite.mode], centre: k.boite.centre, demi: k.boite.demi } : null;
  if (SETTINGS.every(([kk, , , n]) => Math.abs(x[kk] - n) < 1e-6)) return { on: false, gain: [1, 1, 1], params: [1, 0, 1, 1], key };
  let b = [1 + 0.2 * x.temperature, 1 - 0.2 * x.teinte, 1 - 0.2 * x.temperature];
  const l = 0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2], e = Math.pow(2, x.exposition / 2.2);
  b = b.map((v) => (v / l) * e);
  return { on: true, gain: b, params: [x.contraste, x.luminosite, x.saturation, 1 / x.gamma], key };
}
