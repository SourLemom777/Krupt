/**
 * Phase 4 instanced atmospheric anomaly renderer:
 * - Skyward Monolith Drift: 5 distant brutalist slabs in 1 instanced draw
 * - Ash-Wind Squall: 64 opaque GPU-wrapped ash flecks in 1 instanced draw (zero discard)
 * - Mirage Dissolve Burst: 24 rising salt motes in 1 instanced draw (2.4s one-shot)
 *
 * Zero extra FBOs, zero per-frame allocations, clean ResourceRegistry lifecycle.
 */

import type { DisposableResource } from '../core/BabylTypes';
import type { GLState } from '../core/GLState';
import {
  ASH_FLECK_FRAGMENT_SHADER,
  ASH_FLECK_VERTEX_SHADER,
  MIRAGE_BURST_FRAGMENT_SHADER,
  MIRAGE_BURST_VERTEX_SHADER,
  SKY_SLAB_FRAGMENT_SHADER,
  SKY_SLAB_VERTEX_SHADER,
  createProgram,
} from '../core/shaders';

const SLAB_COUNT = 5;
const ASH_COUNT = 64;
const BURST_COUNT = 24;
const BURST_LIFETIME_SEC = 2.4;

function buildBoxGeometry(): { verts: Float32Array; idx: Uint16Array } {
  // 24 verts (pos + normal) for crisp faceted monolith slabs
  const faces: ReadonlyArray<{ n: [number, number, number]; p: ReadonlyArray<[number, number, number]> }> = [
    { n: [0, 0, 1], p: [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]] },
    { n: [0, 0, -1], p: [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]] },
    { n: [1, 0, 0], p: [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]] },
    { n: [-1, 0, 0], p: [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]] },
    { n: [0, 1, 0], p: [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]] },
    { n: [0, -1, 0], p: [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]] },
  ];
  const verts = new Float32Array(24 * 6);
  const idx = new Uint16Array(36);
  let vi = 0;
  let ii = 0;
  for (let f = 0; f < 6; f++) {
    const face = faces[f];
    const base = f * 4;
    for (let k = 0; k < 4; k++) {
      verts[vi++] = face.p[k][0];
      verts[vi++] = face.p[k][1];
      verts[vi++] = face.p[k][2];
      verts[vi++] = face.n[0];
      verts[vi++] = face.n[1];
      verts[vi++] = face.n[2];
    }
    idx[ii++] = base;
    idx[ii++] = base + 1;
    idx[ii++] = base + 2;
    idx[ii++] = base;
    idx[ii++] = base + 2;
    idx[ii++] = base + 3;
  }
  return { verts, idx };
}

function seededRand(seedState: { s: number }): number {
  seedState.s = (Math.imul(seedState.s, 1664525) + 1013904223) >>> 0;
  return seedState.s / 4294967296.0;
}

export class AnomalyRenderer implements DisposableResource {
  private slabProgram: WebGLProgram | null = null;
  private slabLoc: Record<string, WebGLUniformLocation | null> | null = null;
  private slabVao: WebGLVertexArrayObject | null = null;
  private slabVbo: WebGLBuffer | null = null;
  private slabIbo: WebGLBuffer | null = null;
  private slabOffVbo: WebGLBuffer | null = null;
  private slabScaleVbo: WebGLBuffer | null = null;

  private ashProgram: WebGLProgram | null = null;
  private ashLoc: Record<string, WebGLUniformLocation | null> | null = null;
  private ashVao: WebGLVertexArrayObject | null = null;
  private ashVbo: WebGLBuffer | null = null;
  private ashSeedVbo: WebGLBuffer | null = null;

  private burstProgram: WebGLProgram | null = null;
  private burstLoc: Record<string, WebGLUniformLocation | null> | null = null;
  private burstVao: WebGLVertexArrayObject | null = null;
  private burstVbo: WebGLBuffer | null = null;
  private burstSeedVbo: WebGLBuffer | null = null;

  // Pre-allocated burst state (canonical world coordinates)
  private burstActive = false;
  private burstAge = 0;
  private burstWorldX = 0;
  private burstWorldY = 0;
  private burstWorldZ = 0;

  init(gl: WebGL2RenderingContext): void {
    const bindFrameGlobals = (prog: WebGLProgram) => {
      const idx = gl.getUniformBlockIndex(prog, 'FrameGlobals');
      if (idx !== gl.INVALID_INDEX) {
        gl.uniformBlockBinding(prog, idx, 0);
      }
    };

    // 1. Skyward Monolith Drift (5 distant brutalist slabs)
    this.slabProgram = createProgram(gl, SKY_SLAB_VERTEX_SHADER, SKY_SLAB_FRAGMENT_SHADER);
    bindFrameGlobals(this.slabProgram);
    this.slabLoc = {
      uDriftProgress: gl.getUniformLocation(this.slabProgram, 'uDriftProgress'),
      uSunColor: gl.getUniformLocation(this.slabProgram, 'uSunColor'),
      uEnvelope: gl.getUniformLocation(this.slabProgram, 'uEnvelope'),
      uOutputLinear: gl.getUniformLocation(this.slabProgram, 'uOutputLinear'),
    };

    const box = buildBoxGeometry();
    this.slabVao = gl.createVertexArray();
    this.slabVbo = gl.createBuffer();
    this.slabIbo = gl.createBuffer();
    this.slabOffVbo = gl.createBuffer();
    this.slabScaleVbo = gl.createBuffer();

    const slabOffData = new Float32Array(SLAB_COUNT * 4);
    const slabScaleData = new Float32Array(SLAB_COUNT * 4);
    const rng = { s: 0x51a8beef };
    for (let i = 0; i < SLAB_COUNT; i++) {
      const angle = (i / SLAB_COUNT) * Math.PI * 2.0 + 0.35 + (seededRand(rng) - 0.5) * 0.4;
      const radius = 520.0 + seededRand(rng) * 160.0;
      const height = 160.0 + seededRand(rng) * 80.0;
      slabOffData[i * 4] = Math.cos(angle) * radius;
      slabOffData[i * 4 + 1] = height;
      slabOffData[i * 4 + 2] = Math.sin(angle) * radius;
      slabOffData[i * 4 + 3] = seededRand(rng) * Math.PI * 2.0;

      slabScaleData[i * 4] = 26.0 + seededRand(rng) * 28.0; // width
      slabScaleData[i * 4 + 1] = 115.0 + seededRand(rng) * 75.0; // monumental height
      slabScaleData[i * 4 + 2] = 14.0 + seededRand(rng) * 14.0; // depth
      slabScaleData[i * 4 + 3] = 0.65 + seededRand(rng) * 0.7; // drift speed
    }

    gl.bindVertexArray(this.slabVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.slabVbo);
    gl.bufferData(gl.ARRAY_BUFFER, box.verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.slabIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, box.idx, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.slabOffVbo);
    gl.bufferData(gl.ARRAY_BUFFER, slabOffData, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 16, 0);
    gl.vertexAttribDivisor(2, 1);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.slabScaleVbo);
    gl.bufferData(gl.ARRAY_BUFFER, slabScaleData, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 16, 0);
    gl.vertexAttribDivisor(3, 1);
    gl.bindVertexArray(null);

    // 2. Ash-Wind Squall (64 opaque GPU-wrapped shards, 2 tris each)
    this.ashProgram = createProgram(gl, ASH_FLECK_VERTEX_SHADER, ASH_FLECK_FRAGMENT_SHADER);
    bindFrameGlobals(this.ashProgram);
    this.ashLoc = {
      uWindDirXZ: gl.getUniformLocation(this.ashProgram, 'uWindDirXZ'),
      uEnvelope: gl.getUniformLocation(this.ashProgram, 'uEnvelope'),
      uFogColor: gl.getUniformLocation(this.ashProgram, 'uFogColor'),
      uOutputLinear: gl.getUniformLocation(this.ashProgram, 'uOutputLinear'),
    };

    const shardVerts = new Float32Array([
      -0.65, -0.18, 0.0,
      0.65, -0.12, 0.0,
      0.45, 0.22, 0.0,
      -0.65, -0.18, 0.0,
      0.45, 0.22, 0.0,
      -0.35, 0.16, 0.0,
    ]);
    const ashSeeds = new Float32Array(ASH_COUNT * 4);
    const ashRng = { s: 0xa54f1ec5 };
    for (let i = 0; i < ASH_COUNT; i++) {
      ashSeeds[i * 4] = seededRand(ashRng);
      ashSeeds[i * 4 + 1] = seededRand(ashRng);
      ashSeeds[i * 4 + 2] = seededRand(ashRng);
      ashSeeds[i * 4 + 3] = seededRand(ashRng);
    }

    this.ashVao = gl.createVertexArray();
    this.ashVbo = gl.createBuffer();
    this.ashSeedVbo = gl.createBuffer();
    gl.bindVertexArray(this.ashVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ashVbo);
    gl.bufferData(gl.ARRAY_BUFFER, shardVerts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.ashSeedVbo);
    gl.bufferData(gl.ARRAY_BUFFER, ashSeeds, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 16, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);

    // 3. Mirage Dissolve Salt Burst (24 rising diamond motes, 1 instanced draw)
    this.burstProgram = createProgram(gl, MIRAGE_BURST_VERTEX_SHADER, MIRAGE_BURST_FRAGMENT_SHADER);
    bindFrameGlobals(this.burstProgram);
    this.burstLoc = {
      uBurstLocalOrigin: gl.getUniformLocation(this.burstProgram, 'uBurstLocalOrigin'),
      uBurstAge: gl.getUniformLocation(this.burstProgram, 'uBurstAge'),
      uOutputLinear: gl.getUniformLocation(this.burstProgram, 'uOutputLinear'),
    };

    const moteVerts = new Float32Array([
      0.0, 0.5, 0.0,
      -0.4, 0.0, 0.0,
      0.4, 0.0, 0.0,
      0.0, -0.5, 0.0,
      0.4, 0.0, 0.0,
      -0.4, 0.0, 0.0,
    ]);
    const burstSeeds = new Float32Array(BURST_COUNT * 4);
    const bRng = { s: 0x31a9ec40 };
    for (let i = 0; i < BURST_COUNT; i++) {
      const th = (i / BURST_COUNT) * Math.PI * 2.0 + (seededRand(bRng) - 0.5) * 0.3;
      const rad = 0.4 + seededRand(bRng) * 0.6;
      burstSeeds[i * 4] = Math.cos(th) * rad;
      burstSeeds[i * 4 + 1] = seededRand(bRng);
      burstSeeds[i * 4 + 2] = Math.sin(th) * rad;
      burstSeeds[i * 4 + 3] = seededRand(bRng);
    }

    this.burstVao = gl.createVertexArray();
    this.burstVbo = gl.createBuffer();
    this.burstSeedVbo = gl.createBuffer();
    gl.bindVertexArray(this.burstVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.burstVbo);
    gl.bufferData(gl.ARRAY_BUFFER, moteVerts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.burstSeedVbo);
    gl.bufferData(gl.ARRAY_BUFFER, burstSeeds, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 16, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);
  }

  triggerMirageBurst(worldX: number, worldY: number, worldZ: number): void {
    this.burstActive = true;
    this.burstAge = 0;
    this.burstWorldX = worldX;
    this.burstWorldY = worldY;
    this.burstWorldZ = worldZ;
  }

  update(dt: number): void {
    if (!this.burstActive) return;
    this.burstAge += dt;
    if (this.burstAge >= BURST_LIFETIME_SEC) {
      this.burstActive = false;
      this.burstAge = 0;
    }
  }

  drawSkySlabs(
    gl: WebGL2RenderingContext,
    glState: GLState,
    driftProgress: number,
    envelope: number,
    sunColor: Float32Array,
    outLinear: number
  ): void {
    if (!this.slabProgram || !this.slabLoc || !this.slabVao || envelope <= 0.002) return;
    glState.setBlend(true);
    glState.setDepthMask(false);
    glState.setCullFace(true);
    glState.setCullMode(gl.BACK);
    glState.useProgram(this.slabProgram);
    gl.uniform1f(this.slabLoc.uDriftProgress, driftProgress);
    gl.uniform3fv(this.slabLoc.uSunColor, sunColor);
    gl.uniform1f(this.slabLoc.uEnvelope, envelope);
    gl.uniform1i(this.slabLoc.uOutputLinear, outLinear);
    glState.bindVertexArray(this.slabVao);
    gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, SLAB_COUNT);
    glState.bindVertexArray(null);
    glState.setDepthMask(true);
    glState.setBlend(false);
  }

  drawAshFlecks(
    gl: WebGL2RenderingContext,
    glState: GLState,
    windDirX: number,
    windDirZ: number,
    envelope: number,
    fogColor: Float32Array,
    outLinear: number
  ): void {
    if (!this.ashProgram || !this.ashLoc || !this.ashVao || envelope <= 0.002) return;
    glState.setBlend(false);
    glState.setDepthMask(true);
    glState.setCullFace(false);
    glState.useProgram(this.ashProgram);
    gl.uniform2f(this.ashLoc.uWindDirXZ, windDirX, windDirZ);
    gl.uniform1f(this.ashLoc.uEnvelope, envelope);
    gl.uniform3fv(this.ashLoc.uFogColor, fogColor);
    gl.uniform1i(this.ashLoc.uOutputLinear, outLinear);
    glState.bindVertexArray(this.ashVao);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, ASH_COUNT);
    glState.bindVertexArray(null);
    glState.setCullFace(true);
  }

  drawMirageBurst(
    gl: WebGL2RenderingContext,
    glState: GLState,
    originOffsetX: number,
    originOffsetZ: number,
    outLinear: number
  ): void {
    if (!this.burstActive || !this.burstProgram || !this.burstLoc || !this.burstVao) return;
    glState.setBlend(true);
    glState.setDepthMask(false);
    glState.setCullFace(false);
    glState.useProgram(this.burstProgram);
    gl.uniform3f(
      this.burstLoc.uBurstLocalOrigin,
      this.burstWorldX - originOffsetX,
      this.burstWorldY,
      this.burstWorldZ - originOffsetZ
    );
    gl.uniform1f(this.burstLoc.uBurstAge, this.burstAge);
    gl.uniform1i(this.burstLoc.uOutputLinear, outLinear);
    glState.bindVertexArray(this.burstVao);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, BURST_COUNT);
    glState.bindVertexArray(null);
    glState.setDepthMask(true);
    glState.setBlend(false);
    glState.setCullFace(true);
  }

  resetWithoutDelete(): void {
    this.slabProgram = null;
    this.slabLoc = null;
    this.slabVao = null;
    this.slabVbo = null;
    this.slabIbo = null;
    this.slabOffVbo = null;
    this.slabScaleVbo = null;
    this.ashProgram = null;
    this.ashLoc = null;
    this.ashVao = null;
    this.ashVbo = null;
    this.ashSeedVbo = null;
    this.burstProgram = null;
    this.burstLoc = null;
    this.burstVao = null;
    this.burstVbo = null;
    this.burstSeedVbo = null;
  }

  dispose(gl: WebGL2RenderingContext): void {
    if (this.slabVao) gl.deleteVertexArray(this.slabVao);
    if (this.slabVbo) gl.deleteBuffer(this.slabVbo);
    if (this.slabIbo) gl.deleteBuffer(this.slabIbo);
    if (this.slabOffVbo) gl.deleteBuffer(this.slabOffVbo);
    if (this.slabScaleVbo) gl.deleteBuffer(this.slabScaleVbo);
    if (this.slabProgram) gl.deleteProgram(this.slabProgram);

    if (this.ashVao) gl.deleteVertexArray(this.ashVao);
    if (this.ashVbo) gl.deleteBuffer(this.ashVbo);
    if (this.ashSeedVbo) gl.deleteBuffer(this.ashSeedVbo);
    if (this.ashProgram) gl.deleteProgram(this.ashProgram);

    if (this.burstVao) gl.deleteVertexArray(this.burstVao);
    if (this.burstVbo) gl.deleteBuffer(this.burstVbo);
    if (this.burstSeedVbo) gl.deleteBuffer(this.burstSeedVbo);
    if (this.burstProgram) gl.deleteProgram(this.burstProgram);

    this.resetWithoutDelete();
  }
}
