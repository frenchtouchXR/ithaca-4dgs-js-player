// SPDX-License-Identifier: MIT
// Copyright (c) 2026 French Touch Factory / ITHACA
//
// GPU → GPU copies of texture rows for the shared sort of several videos (0.6.0, render/SplatComposite.js).
// The composite keeps its own RGBA32UI textures; the sequence shown by each object is copied there on the GPU when it
// changes (no new upload from the CPU). WebGL2 core only: a float texture (A, E: RGBA32F) cannot be a render target
// without EXT_color_buffer_float, nor be blitted to an integer one; a copy pass reads the source with texelFetch and
// writes the raw bits (floatBitsToUint) into an RGBA32UI target, which is always renderable. The composite reads them
// back with uintBitsToFloat: the very same floats. Integer sources (B, C, D, F) are copied as they are.
// All calls are raw WebGL: the caller wraps them in begin() / end(), end() hands the state back to three.js.

const VS = `#version 300 es
void main() { gl_Position = vec4(float((gl_VertexID & 1) * 4 - 1), float((gl_VertexID & 2) * 2 - 1), 0.0, 1.0); }`;
const FS = (float) => `#version 300 es
precision highp float;
precision highp int;
precision highp ${float ? "sampler2D" : "usampler2D"};
uniform highp ${float ? "sampler2D" : "usampler2D"} uSrc;
uniform int uDy;
layout(location = 0) out highp uvec4 outBits;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  outBits = ${float ? "floatBitsToUint(" : "("}texelFetch(uSrc, ivec2(p.x, p.y - uDy), 0));
}`;

const contexts = new WeakMap();                // gl → { programs, fbo, vao, maxRows }

function program(gl, float) {
  const sh = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error("gpuCopy: " + gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, sh(gl.VERTEX_SHADER, VS));
  gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS(float)));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error("gpuCopy: " + gl.getProgramInfoLog(p));
  return { p, src: gl.getUniformLocation(p, "uSrc"), dy: gl.getUniformLocation(p, "uDy") };
}

function context(gl) {
  let c = contexts.get(gl);
  if (!c) {
    const dims = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
    c = { float: program(gl, true), uint: program(gl, false), fbo: gl.createFramebuffer(), vao: gl.createVertexArray(),
          maxRows: Math.max(1, Math.min(dims[1], 8192)) };
    contexts.set(gl, c);
  }
  return c;
}

/** Starts a series of copies (renderer: THREE.WebGLRenderer); returns a session for copyRows / allocate / end. */
export function begin(renderer) {
  const gl = renderer.getContext(), c = context(gl);
  const s = { renderer, gl, c, target: renderer.getRenderTarget(), bytes: 0 };
  gl.bindFramebuffer(gl.FRAMEBUFFER, c.fbo);
  gl.bindVertexArray(c.vao);
  for (const cap of [gl.BLEND, gl.DEPTH_TEST, gl.STENCIL_TEST, gl.SCISSOR_TEST, gl.CULL_FACE, gl.RASTERIZER_DISCARD,
                     gl.POLYGON_OFFSET_FILL, gl.SAMPLE_ALPHA_TO_COVERAGE, gl.SAMPLE_COVERAGE]) gl.disable(cap);
  gl.colorMask(true, true, true, true);
  gl.activeTexture(gl.TEXTURE0);
  return s;
}

/** RGBA32UI texture of width w × h rows (immutable storage, nearest). */
export function allocate(s, w, h) {
  const gl = s.gl, t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32UI, w, h);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return { t, w, h };
}

/** Copies rows [srcRow, srcRow + n) of src (WebGL texture, float or uint, width w) to rows [dstRow, …) of dst
    (RGBA32UI from allocate()). */
export function copyRows(s, src, float, srcRow, dst, dstRow, n, w) {
  const gl = s.gl, c = s.c, P = float ? c.float : c.uint;
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dst.t, 0);
  gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
  gl.useProgram(P.p);
  gl.bindTexture(gl.TEXTURE_2D, src);
  gl.uniform1i(P.src, 0);
  for (let r = 0; r < n; r += c.maxRows) {
    const m = Math.min(c.maxRows, n - r);
    gl.viewport(0, dstRow + r, w, m);
    gl.uniform1i(P.dy, dstRow - srcRow);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  s.bytes += n * w * 16;
}

/** Ends the series: framebuffer detached, three.js state reset and its render target bound again. */
export function end(s) {
  const gl = s.gl;
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindVertexArray(null);
  s.renderer.resetState();
  s.renderer.setRenderTarget(s.target);
}
