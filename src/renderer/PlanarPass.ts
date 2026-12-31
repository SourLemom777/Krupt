/**
 * Quarter-resolution (0.25x) Planar Reflection Pass for Mirror Flats at y = 0.0.
 *
 * Stage 2 Blueprint §2 Trap #2 & §4 Guardrail #1:
 * - Builds exact reflection matrix: mirrorView = mainView * translate(0, 2*waterY, 0) * scale(1, -1, 1).
 *   Because determinant = -1, reflected monoliths project to identical screenUv coordinates
 *   with ZERO Y-flip and ZERO oblique near-plane clipping matrix.
 * - Toggles gl.frontFace(gl.CW) before mirrored geometry draws so backface culling keeps monoliths visible.
 * - Guarantees gl.frontFace(gl.CCW), gl.bindFramebuffer(FRAMEBUFFER, null), viewport, depth, and blend restoration on exit.
 * - Clips underwater pixels via `if (vWorldPos.y < uClipY) discard;` inside SOLID_FRAGMENT_SHADER.
 */

import type { DisposableResource } from '../core/BabylTypes';
import type { GLState } from '../core/GLState';
import { createMat4, multiplyMat4 } from '../core/math';

export const PLANAR_SKIP_HEIGHT_Y = 12.0;

/**
 * Skips the 0.25x planar reflection pass whenever the player is above y = 12m
 * and the camera is pitched upward above the horizon (camPitch < 0 in Engine's orbit convention).
 */
export function shouldSkipPlanarPass(playerY: number, camPitch: number): boolean {
  return playerY > PLANAR_SKIP_HEIGHT_Y && camPitch < 0.0;
}

export class PlanarPass implements DisposableResource {
  private fbo: WebGLFramebuffer | null = null;
  private colorTex: WebGLTexture | null = null;
  private depthRb: WebGLRenderbuffer | null = null;
  private width = 0;
  private height = 0;
  private ready = false;
  private readonly useFloatColor: boolean;

  // Pre-allocated zero-GC scratch matrices
  private readonly reflectMat = createMat4();
  private readonly mirrorView = createMat4();
  readonly mirrorViewProj = createMat4();
  readonly mirrorInvViewProj = createMat4();

  constructor(gl: WebGL2RenderingContext, canvasWidth: number, canvasHeight: number, useFloatColor: boolean) {
    this.useFloatColor = useFloatColor;
    this.resize(gl, canvasWidth, canvasHeight);
  }

  get texture(): WebGLTexture | null {
    return this.colorTex;
  }

  get isReady(): boolean {
    return this.ready && this.colorTex !== null && this.fbo !== null;
  }

  resize(gl: WebGL2RenderingContext, canvasWidth: number, canvasHeight: number): void {
    const targetW = Math.max(64, Math.floor(canvasWidth * 0.25));
    const targetH = Math.max(64, Math.floor(canvasHeight * 0.25));
    if (this.width === targetW && this.height === targetH && this.ready) {
      return;
    }

    this.dispose(gl);
    this.width = targetW;
    this.height = targetH;

    const fbo = gl.createFramebuffer();
    const tex = gl.createTexture();
    const rb = gl.createRenderbuffer();
    if (!fbo || !tex || !rb) {
      if (fbo) gl.deleteFramebuffer(fbo);
      if (tex) gl.deleteTexture(tex);
      if (rb) gl.deleteRenderbuffer(rb);
      this.ready = false;
      return;
    }

    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    if (this.useFloatColor) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, targetW, targetH, 0, gl.RGBA, gl.HALF_FLOAT, null);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, targetW, targetH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }

    gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, targetW, targetH);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rb);

    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.bindRenderbuffer(gl.RENDERBUFFER, null);

    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      console.warn(`[BabylEngine] PlanarPass FBO incomplete (0x${status.toString(16)}), disabling planar reflections.`);
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      gl.deleteRenderbuffer(rb);
      this.ready = false;
      return;
    }

    this.fbo = fbo;
    this.colorTex = tex;
    this.depthRb = rb;
    this.ready = true;
  }

  /**
   * Renders the mirrored scene across horizontal plane y = waterY into the 0.25x FBO.
   * Flips winding to gl.CW for the det=-1 mirrored matrix and restores gl.CCW unconditionally.
   */
  render(
    gl: WebGL2RenderingContext,
    glState: GLState,
    proj: Float32Array,
    mainView: Float32Array,
    camY: number,
    waterY: number,
    restoreFbo: WebGLFramebuffer | null,
    restoreW: number,
    restoreH: number,
    invertMat4Fn: (out: Float32Array, m: Float32Array) => boolean,
    drawCallback: (mirrorViewProj: Float32Array, mirrorInvViewProj: Float32Array, mCamY: number) => void
  ): void {
    if (!this.isReady || !this.fbo) return;

    // Reflection across y = waterY: y' = 2 * waterY - y  (det = -1 -> requires gl.CW)
    this.reflectMat.fill(0);
    this.reflectMat[0] = 1.0;
    this.reflectMat[5] = -1.0;
    this.reflectMat[10] = 1.0;
    this.reflectMat[13] = 2.0 * waterY;
    this.reflectMat[15] = 1.0;

    multiplyMat4(this.mirrorView, mainView, this.reflectMat);
    multiplyMat4(this.mirrorViewProj, proj, this.mirrorView);
    invertMat4Fn(this.mirrorInvViewProj, this.mirrorViewProj);

    const mirroredCamY = 2.0 * waterY - camY;

    // Unbind texture before attaching FBO as draw target (prevents read/write feedback loop!)
    glState.bindTexture2D(0, null);
    glState.bindFramebuffer(this.fbo);
    glState.setViewport(0, 0, this.width, this.height);
    glState.setBlend(false);
    glState.setDepthTest(true);
    glState.setDepthMask(true);
    glState.setDepthFunc(gl.LESS);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    glState.setCullFace(true);
    glState.setCullMode(gl.BACK);
    // Stage 2 Trap #2 fix: det=-1 reflection flips triangle winding order
    glState.setFrontFace(gl.CW);

    try {
      drawCallback(this.mirrorViewProj, this.mirrorInvViewProj, mirroredCamY);
    } finally {
      // Unconditional restoration on exit
      glState.setFrontFace(gl.CCW);
      glState.setDepthMask(true);
      glState.setDepthFunc(gl.LESS);
      glState.setBlend(false);
      glState.setDepthTest(true);
      glState.bindFramebuffer(restoreFbo);
      glState.setViewport(0, 0, restoreW, restoreH);
    }
  }

  resetWithoutDelete(): void {
    this.fbo = null;
    this.colorTex = null;
    this.depthRb = null;
    this.ready = false;
    this.width = 0;
    this.height = 0;
  }

  dispose(gl: WebGL2RenderingContext): void {
    if (this.fbo) gl.deleteFramebuffer(this.fbo);
    if (this.colorTex) gl.deleteTexture(this.colorTex);
    if (this.depthRb) gl.deleteRenderbuffer(this.depthRb);
    this.resetWithoutDelete();
  }
}
