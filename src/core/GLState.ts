/**
 * Redundant WebGL 2 state-change cache (Spec §3 Essential Runtime Safeguards).
 * Skips duplicate JS-to-C++ driver calls during render passes and provides
 * explicit FBO / winding-order / viewport restoration helpers for PlanarPass.
 */

const DEV_MODE = Boolean(import.meta.env?.DEV);

export class GLState {
  private gl: WebGL2RenderingContext | null = null;
  private activeProgram: WebGLProgram | null = null;
  private activeVao: WebGLVertexArrayObject | null = null;
  private activeFbo: WebGLFramebuffer | null | undefined = undefined;
  private depthTestEnabled: boolean | null = null;
  private depthMaskEnabled: boolean | null = null;
  private depthFuncMode: number | null = null;
  private cullFaceEnabled: boolean | null = null;
  private cullMode: number | null = null;
  private frontFaceMode: number | null = null;
  private blendEnabled: boolean | null = null;
  private vpX = -1;
  private vpY = -1;
  private vpW = -1;
  private vpH = -1;

  attach(gl: WebGL2RenderingContext): void {
    this.gl = gl;
    this.reset();
  }

  /** Clears cached state after context loss/restore or external GL calls. */
  reset(): void {
    this.activeProgram = null;
    this.activeVao = null;
    this.activeFbo = undefined;
    this.depthTestEnabled = null;
    this.depthMaskEnabled = null;
    this.depthFuncMode = null;
    this.cullFaceEnabled = null;
    this.cullMode = null;
    this.frontFaceMode = null;
    this.blendEnabled = null;
    this.vpX = -1;
    this.vpY = -1;
    this.vpW = -1;
    this.vpH = -1;
  }

  useProgram(program: WebGLProgram | null): void {
    if (!this.gl || this.activeProgram === program) return;
    this.activeProgram = program;
    this.gl.useProgram(program);
  }

  bindVertexArray(vao: WebGLVertexArrayObject | null): void {
    if (!this.gl || this.activeVao === vao) return;
    this.activeVao = vao;
    this.gl.bindVertexArray(vao);
  }

  bindFramebuffer(fbo: WebGLFramebuffer | null): void {
    if (!this.gl || this.activeFbo === fbo) return;
    this.activeFbo = fbo;
    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, fbo);
  }

  setViewport(x: number, y: number, w: number, h: number): void {
    if (!this.gl) return;
    if (this.vpX === x && this.vpY === y && this.vpW === w && this.vpH === h) return;
    this.vpX = x;
    this.vpY = y;
    this.vpW = w;
    this.vpH = h;
    this.gl.viewport(x, y, w, h);
  }

  setDepthTest(enabled: boolean): void {
    if (!this.gl || this.depthTestEnabled === enabled) return;
    this.depthTestEnabled = enabled;
    if (enabled) {
      this.gl.enable(this.gl.DEPTH_TEST);
    } else {
      this.gl.disable(this.gl.DEPTH_TEST);
    }
  }

  setDepthMask(enabled: boolean): void {
    if (!this.gl || this.depthMaskEnabled === enabled) return;
    this.depthMaskEnabled = enabled;
    this.gl.depthMask(enabled);
  }

  setDepthFunc(mode: number): void {
    if (!this.gl || this.depthFuncMode === mode) return;
    this.depthFuncMode = mode;
    this.gl.depthFunc(mode);
  }

  setCullFace(enabled: boolean): void {
    if (!this.gl || this.cullFaceEnabled === enabled) return;
    this.cullFaceEnabled = enabled;
    if (enabled) {
      this.gl.enable(this.gl.CULL_FACE);
    } else {
      this.gl.disable(this.gl.CULL_FACE);
    }
  }

  setCullMode(mode: number): void {
    if (!this.gl || this.cullMode === mode) return;
    this.cullMode = mode;
    this.gl.cullFace(mode);
  }

  setFrontFace(mode: number): void {
    if (!this.gl || this.frontFaceMode === mode) return;
    this.frontFaceMode = mode;
    this.gl.frontFace(mode);
  }

  setBlend(enabled: boolean): void {
    if (!this.gl || this.blendEnabled === enabled) return;
    this.blendEnabled = enabled;
    if (enabled) {
      this.gl.enable(this.gl.BLEND);
    } else {
      this.gl.disable(this.gl.BLEND);
    }
  }

  bindTexture2D(unit: number, tex: WebGLTexture | null): void {
    if (!this.gl) return;
    this.gl.activeTexture(this.gl.TEXTURE0 + unit);
    this.gl.bindTexture(this.gl.TEXTURE_2D, tex);
  }
}

/**
 * Checks gl.getError() strictly in DEV_MODE so production mobile loops
 * never suffer CPU-to-GPU sync pipeline stalls.
 */
export function checkGlError(gl: WebGL2RenderingContext, label: string): void {
  if (!DEV_MODE) return;
  const err = gl.getError();
  if (err !== gl.NO_ERROR) {
    console.warn(`[BabylEngine] WebGL error 0x${err.toString(16)} at ${label}`);
  }
}
