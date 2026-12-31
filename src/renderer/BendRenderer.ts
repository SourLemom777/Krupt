/**
 * Zero-allocation WebGL 2 renderer for Bend — Top of the Reality Chain (Babyl Engine).
 *
 * Draw call budget:
 *   - Bend body:        1 draw call per visible Bend (<= 2 slots, ~740 tris, zero bone matrices)
 *   - Breach droplets:  1 instanced draw call (<= 48 shards, 8 tris each, zero discard)
 *
 * Uses frozen 144-byte FrameGlobals UBO (binding = 0), zero new FBOs, zero per-frame allocations.
 */

import type { DisposableResource } from '../core/BabylTypes';
import type { GLState } from '../core/GLState';
import {
  BEND_DROPLET_FRAGMENT_SHADER,
  BEND_DROPLET_VERTEX_SHADER,
  BEND_FRAGMENT_SHADER,
  BEND_VERTEX_SHADER,
  createProgram,
} from '../core/shaders';
import {
  BEND_ACTIVE_SLOTS,
  BEND_DROPLET_FLOATS,
  BEND_MAX_DROPLETS,
  type BendDomainManager,
} from '../gameplay/BendDomainManager';
import { buildBendDropletGeometry, buildBendGeometry } from '../scene/BendMesh';
import { FAUNA_VERT_BYTES } from '../scene/FaunaMeshes';

export class BendRenderer implements DisposableResource {
  private bendProgram: WebGLProgram | null = null;
  private bendLoc: {
    uBendSpine: WebGLUniformLocation | null;
    uBendUp: WebGLUniformLocation | null;
    uBendAnim: WebGLUniformLocation | null;
    uSunColor: WebGLUniformLocation | null;
    uAmbientColor: WebGLUniformLocation | null;
    uDepthTint: WebGLUniformLocation | null;
    uUnravelFactor: WebGLUniformLocation | null;
    uClipY: WebGLUniformLocation | null;
    uOutputLinear: WebGLUniformLocation | null;
  } | null = null;
  private bendVao: WebGLVertexArrayObject | null = null;
  private bendVbo: WebGLBuffer | null = null;
  private bendIbo: WebGLBuffer | null = null;
  private bendIndexCount = 0;

  private dropProgram: WebGLProgram | null = null;
  private dropLoc: {
    uClipY: WebGLUniformLocation | null;
    uOutputLinear: WebGLUniformLocation | null;
  } | null = null;
  private dropVao: WebGLVertexArrayObject | null = null;
  private dropVbo: WebGLBuffer | null = null;
  private dropIbo: WebGLBuffer | null = null;
  private dropInstVbo: WebGLBuffer | null = null;
  private dropIndexCount = 0;

  init(gl: WebGL2RenderingContext): void {
    const bindGlobals = (prog: WebGLProgram) => {
      const idx = gl.getUniformBlockIndex(prog, 'FrameGlobals');
      if (idx !== gl.INVALID_INDEX) gl.uniformBlockBinding(prog, idx, 0);
    };

    // 1. Bend brutalist articulated leviathan mesh (zero bones, uBendSpine[8] + uBendUp[8] + uBendAnim)
    this.bendProgram = createProgram(gl, BEND_VERTEX_SHADER, BEND_FRAGMENT_SHADER);
    bindGlobals(this.bendProgram);
    this.bendLoc = {
      uBendSpine: gl.getUniformLocation(this.bendProgram, 'uBendSpine[0]'),
      uBendUp: gl.getUniformLocation(this.bendProgram, 'uBendUp[0]'),
      uBendAnim: gl.getUniformLocation(this.bendProgram, 'uBendAnim'),
      uSunColor: gl.getUniformLocation(this.bendProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.bendProgram, 'uAmbientColor'),
      uDepthTint: gl.getUniformLocation(this.bendProgram, 'uDepthTint'),
      uUnravelFactor: gl.getUniformLocation(this.bendProgram, 'uUnravelFactor'),
      uClipY: gl.getUniformLocation(this.bendProgram, 'uClipY'),
      uOutputLinear: gl.getUniformLocation(this.bendProgram, 'uOutputLinear'),
    };
    const geo = buildBendGeometry();
    this.bendIndexCount = geo.indices.length;
    this.bendVao = gl.createVertexArray();
    this.bendVbo = gl.createBuffer();
    this.bendIbo = gl.createBuffer();
    gl.bindVertexArray(this.bendVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bendVbo);
    gl.bufferData(gl.ARRAY_BUFFER, geo.vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 1, gl.FLOAT, false, FAUNA_VERT_BYTES, 36);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.bendIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geo.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    // 2. 48 instanced parabolic chalk/water breach & gravity droplets
    this.dropProgram = createProgram(gl, BEND_DROPLET_VERTEX_SHADER, BEND_DROPLET_FRAGMENT_SHADER);
    bindGlobals(this.dropProgram);
    this.dropLoc = {
      uClipY: gl.getUniformLocation(this.dropProgram, 'uClipY'),
      uOutputLinear: gl.getUniformLocation(this.dropProgram, 'uOutputLinear'),
    };
    const dGeo = buildBendDropletGeometry();
    this.dropIndexCount = dGeo.indices.length;
    this.dropVao = gl.createVertexArray();
    this.dropVbo = gl.createBuffer();
    this.dropIbo = gl.createBuffer();
    this.dropInstVbo = gl.createBuffer();
    gl.bindVertexArray(this.dropVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dropVbo);
    gl.bufferData(gl.ARRAY_BUFFER, dGeo.vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dropInstVbo);
    gl.bufferData(gl.ARRAY_BUFFER, BEND_MAX_DROPLETS * BEND_DROPLET_FLOATS * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 16, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.dropIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, dGeo.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
  }

  /**
   * Renders a single Bend slot using standalone `uBendSpine[8]` & `uBendAnim` uniforms.
   */
  drawSlot(
    gl: WebGL2RenderingContext,
    glState: GLState,
    mgr: BendDomainManager,
    slotIndex: number,
    sunColor: Float32Array,
    ambientColor: Float32Array,
    outputLinear: number,
    unravelFactor = 0.0,
    clipY = -1e9
  ): void {
    if (!this.bendProgram || !this.bendVao || !this.bendLoc) return;
    const s = mgr.slots[slotIndex];
    if (!s || !s.active) return;

    glState.setCullFace(true);
    glState.setCullMode(gl.BACK);
    glState.useProgram(this.bendProgram);
    if (this.bendLoc.uBendSpine) {
      gl.uniform4fv(this.bendLoc.uBendSpine, s.spineLocal);
    }
    if (this.bendLoc.uBendUp) {
      gl.uniform3fv(this.bendLoc.uBendUp, s.spineUp);
    }
    if (this.bendLoc.uBendAnim) {
      gl.uniform4f(this.bendLoc.uBendAnim, s.tailPhase, s.scale, s.coreGlow, s.wingletFlare);
    }
    gl.uniform3fv(this.bendLoc.uSunColor, sunColor);
    gl.uniform3fv(this.bendLoc.uAmbientColor, ambientColor);
    const isElevated =
      s.phase === 'airborne_arc' ||
      s.phase === 'impact_crash' ||
      s.behavior === 'SKY_ARC_GLIDE' ||
      s.behavior === 'GRAVITY_SPYHOP' ||
      s.behavior === 'ZENITH_LOGGING' ||
      s.behavior === 'FLUKE_INVERSION' ||
      s.behavior === 'ROCHE_CORRAL' ||
      s.behavior === 'TIDAL_LENS_SONG';
    gl.uniform1f(this.bendLoc.uDepthTint, !isElevated ? (s.variant === 'deep_glider' ? 0.85 : 0.2) : 0.0);
    gl.uniform1f(this.bendLoc.uUnravelFactor, unravelFactor);
    if (this.bendLoc.uClipY) {
      gl.uniform1f(this.bendLoc.uClipY, clipY);
    }
    gl.uniform1i(this.bendLoc.uOutputLinear, outputLinear);

    gl.bindVertexArray(this.bendVao);
    gl.drawElements(gl.TRIANGLES, this.bendIndexCount, gl.UNSIGNED_SHORT, 0);
    gl.bindVertexArray(null);
  }

  /** Draws all active Bends that are airborne/elevated (distant spectacles) or not inside primary slot. */
  drawAirborneAndSecondary(
    gl: WebGL2RenderingContext,
    glState: GLState,
    mgr: BendDomainManager,
    skipSlotIndex: number,
    sunColor: Float32Array,
    ambientColor: Float32Array,
    outputLinear: number,
    unravelFactor = 0.0
  ): void {
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      if (i === skipSlotIndex) continue;
      const s = mgr.slots[i];
      if (!s.active) continue;
      const isSpectacle =
        s.phase === 'airborne_arc' ||
        s.phase === 'impact_crash' ||
        s.behavior === 'SKY_ARC_GLIDE' ||
        s.behavior === 'GRAVITY_SPYHOP' ||
        s.behavior === 'ZENITH_LOGGING' ||
        s.behavior === 'FLUKE_INVERSION' ||
        s.behavior === 'ROCHE_CORRAL' ||
        s.behavior === 'TIDAL_LENS_SONG';
      if (isSpectacle || skipSlotIndex < 0) {
        this.drawSlot(gl, glState, mgr, i, sunColor, ambientColor, outputLinear, unravelFactor);
      }
    }
  }

  /** Draws all active Bend slots & droplets into the PlanarPass reflection target (zero allocations). */
  drawReflectionPass(
    gl: WebGL2RenderingContext,
    glState: GLState,
    mgr: BendDomainManager,
    sunColor: Float32Array,
    ambientColor: Float32Array,
    outputLinear: number,
    unravelFactor = 0.0,
    clipY = -0.05
  ): void {
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = mgr.slots[i];
      if (!s.active) continue;
      const isAbovePlane =
        s.worldY > -8.0 ||
        s.phase === 'airborne_arc' ||
        s.phase === 'impact_crash' ||
        s.behavior === 'SKY_ARC_GLIDE' ||
        s.behavior === 'GRAVITY_SPYHOP' ||
        s.behavior === 'ZENITH_LOGGING' ||
        s.behavior === 'FLUKE_INVERSION' ||
        s.behavior === 'ROCHE_CORRAL' ||
        s.behavior === 'TIDAL_LENS_SONG';
      if (isAbovePlane) {
        this.drawSlot(gl, glState, mgr, i, sunColor, ambientColor, outputLinear, unravelFactor, clipY);
      }
    }
    this.drawDroplets(gl, glState, mgr, outputLinear, clipY);
  }

  /** Draws the 48 instanced parabolic chalk/water droplets (1 draw call). */
  drawDroplets(
    gl: WebGL2RenderingContext,
    glState: GLState,
    mgr: BendDomainManager,
    outputLinear: number,
    clipY = -1e9
  ): void {
    if (mgr.activeDropletCount <= 0 || !this.dropProgram || !this.dropVao || !this.dropInstVbo || !this.dropLoc) {
      return;
    }
    glState.setCullFace(true);
    glState.useProgram(this.dropProgram);
    if (this.dropLoc.uClipY) {
      gl.uniform1f(this.dropLoc.uClipY, clipY);
    }
    gl.uniform1i(this.dropLoc.uOutputLinear, outputLinear);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.dropInstVbo);
    gl.bufferSubData(
      gl.ARRAY_BUFFER,
      0,
      mgr.dropletInstanceData,
      0,
      mgr.activeDropletCount * BEND_DROPLET_FLOATS
    );
    gl.bindVertexArray(this.dropVao);
    gl.drawElementsInstanced(gl.TRIANGLES, this.dropIndexCount, gl.UNSIGNED_SHORT, 0, mgr.activeDropletCount);
    gl.bindVertexArray(null);
  }

  resetWithoutDelete(): void {
    this.bendProgram = null;
    this.bendLoc = null;
    this.bendVao = null;
    this.bendVbo = null;
    this.bendIbo = null;
    this.dropProgram = null;
    this.dropLoc = null;
    this.dropVao = null;
    this.dropVbo = null;
    this.dropIbo = null;
    this.dropInstVbo = null;
  }

  dispose(gl: WebGL2RenderingContext): void {
    if (this.bendProgram) gl.deleteProgram(this.bendProgram);
    if (this.bendVao) gl.deleteVertexArray(this.bendVao);
    if (this.bendVbo) gl.deleteBuffer(this.bendVbo);
    if (this.bendIbo) gl.deleteBuffer(this.bendIbo);
    if (this.dropProgram) gl.deleteProgram(this.dropProgram);
    if (this.dropVao) gl.deleteVertexArray(this.dropVao);
    if (this.dropVbo) gl.deleteBuffer(this.dropVbo);
    if (this.dropIbo) gl.deleteBuffer(this.dropIbo);
    if (this.dropInstVbo) gl.deleteBuffer(this.dropInstVbo);
    this.resetWithoutDelete();
  }
}
