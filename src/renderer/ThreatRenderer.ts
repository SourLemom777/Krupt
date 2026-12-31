/**
 * Zero-allocation WebGL 2 renderer for Stage 2 Featured Threats (Babyl Engine).
 *
 * Draw call budget:
 *   - Wire-Hound pack: 1 instanced draw call (<= 3 active, ~256 tris each, zero discard)
 *   - The Aperture:    1 opaque draw call (~248 tris, zero discard, strictly before sky)
 *                      + 1 alpha-blended hairline beam quad ONLY when locking/severing
 *
 * Uses frozen 144-byte FrameGlobals UBO (binding = 0), zero new FBOs, zero per-frame allocations.
 */

import type { DisposableResource } from '../core/BabylTypes';
import type { GLState } from '../core/GLState';
import {
  APERTURE_BEAM_FRAGMENT_SHADER,
  APERTURE_BEAM_VERTEX_SHADER,
  APERTURE_FRAGMENT_SHADER,
  APERTURE_VERTEX_SHADER,
  HOUND_FRAGMENT_SHADER,
  HOUND_VERTEX_SHADER,
  createProgram,
} from '../core/shaders';
import { FAUNA_INSTANCE_BYTES } from '../gameplay/EntityManager';
import { MAX_HOUNDS, type ThreatManager } from '../gameplay/ThreatManager';
import { FAUNA_VERT_BYTES } from '../scene/FaunaMeshes';
import {
  buildApertureBeamQuad,
  buildApertureGeometry,
  buildWireHoundGeometry,
} from '../scene/ThreatMeshes';

const SODIUM_BEAM_COLOR = new Float32Array([0.74, 0.165, 0.025]); // linear #D96B27

export class ThreatRenderer implements DisposableResource {
  private houndProgram: WebGLProgram | null = null;
  private houndLoc: {
    uSunColor: WebGLUniformLocation | null;
    uAmbientColor: WebGLUniformLocation | null;
    uUnravelFactor: WebGLUniformLocation | null;
    uOutputLinear: WebGLUniformLocation | null;
  } | null = null;
  private houndVao: WebGLVertexArrayObject | null = null;
  private houndVbo: WebGLBuffer | null = null;
  private houndIbo: WebGLBuffer | null = null;
  private houndInstVbo: WebGLBuffer | null = null;
  private houndIndexCount = 0;

  private apProgram: WebGLProgram | null = null;
  private apLoc: {
    uLocalPos: WebGLUniformLocation | null;
    uYaw: WebGLUniformLocation | null;
    uPrismAngle: WebGLUniformLocation | null;
    uShutterClose: WebGLUniformLocation | null;
    uLockGlow: WebGLUniformLocation | null;
    uSunColor: WebGLUniformLocation | null;
    uAmbientColor: WebGLUniformLocation | null;
    uUnravelFactor: WebGLUniformLocation | null;
    uOutputLinear: WebGLUniformLocation | null;
  } | null = null;
  private apVao: WebGLVertexArrayObject | null = null;
  private apVbo: WebGLBuffer | null = null;
  private apIbo: WebGLBuffer | null = null;
  private apIndexCount = 0;

  private beamProgram: WebGLProgram | null = null;
  private beamLoc: {
    uBeamStart: WebGLUniformLocation | null;
    uBeamEnd: WebGLUniformLocation | null;
    uBeamWidth: WebGLUniformLocation | null;
    uBeamAlpha: WebGLUniformLocation | null;
    uBeamColor: WebGLUniformLocation | null;
    uOutputLinear: WebGLUniformLocation | null;
  } | null = null;
  private beamVao: WebGLVertexArrayObject | null = null;
  private beamVbo: WebGLBuffer | null = null;
  private beamIbo: WebGLBuffer | null = null;

  init(gl: WebGL2RenderingContext): void {
    const bindGlobals = (prog: WebGLProgram) => {
      const idx = gl.getUniformBlockIndex(prog, 'FrameGlobals');
      if (idx !== gl.INVALID_INDEX) gl.uniformBlockBinding(prog, idx, 0);
    };

    // 1. Wire-Hound (instanced)
    this.houndProgram = createProgram(gl, HOUND_VERTEX_SHADER, HOUND_FRAGMENT_SHADER);
    bindGlobals(this.houndProgram);
    this.houndLoc = {
      uSunColor: gl.getUniformLocation(this.houndProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.houndProgram, 'uAmbientColor'),
      uUnravelFactor: gl.getUniformLocation(this.houndProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.houndProgram, 'uOutputLinear'),
    };
    const hGeo = buildWireHoundGeometry();
    this.houndIndexCount = hGeo.indices.length;
    this.houndVao = gl.createVertexArray();
    this.houndVbo = gl.createBuffer();
    this.houndIbo = gl.createBuffer();
    this.houndInstVbo = gl.createBuffer();
    gl.bindVertexArray(this.houndVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.houndVbo);
    gl.bufferData(gl.ARRAY_BUFFER, hGeo.vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 1, gl.FLOAT, false, FAUNA_VERT_BYTES, 36);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.houndInstVbo);
    gl.bufferData(gl.ARRAY_BUFFER, MAX_HOUNDS * FAUNA_INSTANCE_BYTES, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 4, gl.FLOAT, false, FAUNA_INSTANCE_BYTES, 0);
    gl.vertexAttribDivisor(4, 1);
    gl.enableVertexAttribArray(5);
    gl.vertexAttribPointer(5, 4, gl.FLOAT, false, FAUNA_INSTANCE_BYTES, 16);
    gl.vertexAttribDivisor(5, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.houndIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, hGeo.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    // 2. The Aperture opaque body
    this.apProgram = createProgram(gl, APERTURE_VERTEX_SHADER, APERTURE_FRAGMENT_SHADER);
    bindGlobals(this.apProgram);
    this.apLoc = {
      uLocalPos: gl.getUniformLocation(this.apProgram, 'uLocalPos'),
      uYaw: gl.getUniformLocation(this.apProgram, 'uYaw'),
      uPrismAngle: gl.getUniformLocation(this.apProgram, 'uPrismAngle'),
      uShutterClose: gl.getUniformLocation(this.apProgram, 'uShutterClose'),
      uLockGlow: gl.getUniformLocation(this.apProgram, 'uLockGlow'),
      uSunColor: gl.getUniformLocation(this.apProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.apProgram, 'uAmbientColor'),
      uUnravelFactor: gl.getUniformLocation(this.apProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.apProgram, 'uOutputLinear'),
    };
    const aGeo = buildApertureGeometry();
    this.apIndexCount = aGeo.indices.length;
    this.apVao = gl.createVertexArray();
    this.apVbo = gl.createBuffer();
    this.apIbo = gl.createBuffer();
    gl.bindVertexArray(this.apVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.apVbo);
    gl.bufferData(gl.ARRAY_BUFFER, aGeo.vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 1, gl.FLOAT, false, FAUNA_VERT_BYTES, 36);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.apIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, aGeo.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    // 3. The Aperture alpha-blended hairline beam quad
    this.beamProgram = createProgram(gl, APERTURE_BEAM_VERTEX_SHADER, APERTURE_BEAM_FRAGMENT_SHADER);
    bindGlobals(this.beamProgram);
    this.beamLoc = {
      uBeamStart: gl.getUniformLocation(this.beamProgram, 'uBeamStart'),
      uBeamEnd: gl.getUniformLocation(this.beamProgram, 'uBeamEnd'),
      uBeamWidth: gl.getUniformLocation(this.beamProgram, 'uBeamWidth'),
      uBeamAlpha: gl.getUniformLocation(this.beamProgram, 'uBeamAlpha'),
      uBeamColor: gl.getUniformLocation(this.beamProgram, 'uBeamColor'),
      uOutputLinear: gl.getUniformLocation(this.beamProgram, 'uOutputLinear'),
    };
    const bGeo = buildApertureBeamQuad();
    this.beamVao = gl.createVertexArray();
    this.beamVbo = gl.createBuffer();
    this.beamIbo = gl.createBuffer();
    gl.bindVertexArray(this.beamVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.beamVbo);
    gl.bufferData(gl.ARRAY_BUFFER, bGeo.vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.beamIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, bGeo.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
  }

  /** Draws opaque Wire-Hounds and The Aperture frame strictly BEFORE drawSkyPass(). */
  drawOpaque(
    gl: WebGL2RenderingContext,
    glState: GLState,
    threats: ThreatManager,
    sunColor: Float32Array,
    ambientColor: Float32Array,
    outputLinear: number,
    unravelFactor = 0.0
  ): void {
    // 1. Wire-Hound pack (1 instanced draw)
    if (threats.activeHoundCount > 0 && this.houndProgram && this.houndVao && this.houndInstVbo && this.houndLoc) {
      glState.setCullFace(true);
      glState.setCullMode(gl.BACK);
      glState.useProgram(this.houndProgram);
      gl.uniform3fv(this.houndLoc.uSunColor, sunColor);
      gl.uniform3fv(this.houndLoc.uAmbientColor, ambientColor);
      gl.uniform1f(this.houndLoc.uUnravelFactor, unravelFactor);
      gl.uniform1i(this.houndLoc.uOutputLinear, outputLinear);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.houndInstVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, threats.houndInstanceData, 0, threats.activeHoundCount * 8);
      gl.bindVertexArray(this.houndVao);
      gl.drawElementsInstanced(gl.TRIANGLES, this.houndIndexCount, gl.UNSIGNED_SHORT, 0, threats.activeHoundCount);
      gl.bindVertexArray(null);
    }

    // 2. The Aperture hollow frame + spinning prism + shutters (1 draw)
    const a = threats.aperture;
    if (a.active && this.apProgram && this.apVao && this.apLoc) {
      glState.setCullFace(true);
      glState.setCullMode(gl.BACK);
      glState.useProgram(this.apProgram);
      gl.uniform3f(this.apLoc.uLocalPos, a.localX, a.worldY, a.localZ);
      gl.uniform1f(this.apLoc.uYaw, a.yaw);
      gl.uniform1f(this.apLoc.uPrismAngle, a.prismAngle);
      gl.uniform1f(this.apLoc.uShutterClose, a.shutterClose);
      gl.uniform1f(this.apLoc.uLockGlow, a.state === 'sever' ? 1.5 : a.lockProgress);
      gl.uniform3fv(this.apLoc.uSunColor, sunColor);
      gl.uniform3fv(this.apLoc.uAmbientColor, ambientColor);
      gl.uniform1f(this.apLoc.uUnravelFactor, unravelFactor);
      gl.uniform1i(this.apLoc.uOutputLinear, outputLinear);

      gl.bindVertexArray(this.apVao);
      gl.drawElements(gl.TRIANGLES, this.apIndexCount, gl.UNSIGNED_SHORT, 0);
      gl.bindVertexArray(null);
    }
  }

  /** Draws alpha-blended Aperture hairline beam AFTER drawSkyPass() (depthMask = false). */
  drawBeam(
    gl: WebGL2RenderingContext,
    glState: GLState,
    threats: ThreatManager,
    outputLinear: number
  ): void {
    const a = threats.aperture;
    if (!a.active || !a.beamActive || a.beamAlpha <= 0.01) return;
    if (!this.beamProgram || !this.beamVao || !this.beamLoc) return;

    glState.setCullFace(false);
    glState.setDepthMask(false);
    glState.setBlend(true);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    glState.useProgram(this.beamProgram);
    gl.uniform3f(this.beamLoc.uBeamStart, a.beamStartLocalX, a.beamStartLocalY, a.beamStartLocalZ);
    gl.uniform3f(this.beamLoc.uBeamEnd, a.beamEndLocalX, a.beamEndLocalY, a.beamEndLocalZ);
    gl.uniform1f(this.beamLoc.uBeamWidth, a.beamWidth);
    gl.uniform1f(this.beamLoc.uBeamAlpha, a.beamAlpha);
    gl.uniform3fv(this.beamLoc.uBeamColor, SODIUM_BEAM_COLOR);
    gl.uniform1i(this.beamLoc.uOutputLinear, outputLinear);

    gl.bindVertexArray(this.beamVao);
    gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0);
    gl.bindVertexArray(null);

    glState.setBlend(false);
    glState.setDepthMask(true);
    glState.setCullFace(true);
  }

  resetWithoutDelete(): void {
    this.houndProgram = null;
    this.houndLoc = null;
    this.houndVao = null;
    this.houndVbo = null;
    this.houndIbo = null;
    this.houndInstVbo = null;
    this.apProgram = null;
    this.apLoc = null;
    this.apVao = null;
    this.apVbo = null;
    this.apIbo = null;
    this.beamProgram = null;
    this.beamLoc = null;
    this.beamVao = null;
    this.beamVbo = null;
    this.beamIbo = null;
  }

  dispose(gl: WebGL2RenderingContext): void {
    if (this.houndProgram) gl.deleteProgram(this.houndProgram);
    if (this.houndVao) gl.deleteVertexArray(this.houndVao);
    if (this.houndVbo) gl.deleteBuffer(this.houndVbo);
    if (this.houndIbo) gl.deleteBuffer(this.houndIbo);
    if (this.houndInstVbo) gl.deleteBuffer(this.houndInstVbo);
    if (this.apProgram) gl.deleteProgram(this.apProgram);
    if (this.apVao) gl.deleteVertexArray(this.apVao);
    if (this.apVbo) gl.deleteBuffer(this.apVbo);
    if (this.apIbo) gl.deleteBuffer(this.apIbo);
    if (this.beamProgram) gl.deleteProgram(this.beamProgram);
    if (this.beamVao) gl.deleteVertexArray(this.beamVao);
    if (this.beamVbo) gl.deleteBuffer(this.beamVbo);
    if (this.beamIbo) gl.deleteBuffer(this.beamIbo);
    this.resetWithoutDelete();
  }
}
