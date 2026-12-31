/**
 * Meso-Scale Brutalist Structure Prefabs & Instanced Renderer (Phase 2).
 *
 * Four shared low-poly vertex-colored archetypes (< 400 tris each):
 *   0: Sunken Threshold      (< 160 tris) — submerged staircase + lintel frame
 *   1: Cantilever Watch-Pylon(< 180 tris) — ~14m slanted monolith + oxidized-rust ring
 *   2: Broken Viaduct Span   (< 360 tris) — 3 detached arch piers + broken top decks
 *   3: Crater Rim Dais       (< 220 tris) — concentric bench slabs + short monoliths
 *
 * Renders in <= 4 instanced draw calls (main HDR) and <= 2 draw calls (0.25x PlanarPass:
 * Viaduct + Threshold only). Uses Phase 1's 16-byte vec4 instance packing and zero
 * per-frame heap allocations.
 */

import type { DisposableResource, StructureKind, StructureRecord } from '../core/BabylTypes';
import type { GLState } from '../core/GLState';
import { INSTANCE_STRIDE_BYTES, INSTANCE_STRIDE_FLOATS, packInstanceScaleYaw } from '../shared/poissonScatter';
import {
  STRUCTURE_ACTIVE_RADIUS,
  STRUCTURE_CELL_SIZE,
  getNearbyStructures,
} from '../shared/structureGrid';
import { hexToLinearRgb } from './PlayerMesh';

export const STRUCTURE_STRIDE_FLOATS = 10; // [px, py, pz, nx, ny, nz, r, g, b, edgeFlag]
export const STRUCTURE_STRIDE_BYTES = STRUCTURE_STRIDE_FLOATS * 4;
export const STRUCTURE_MAX_TRIANGLES = 400;

export const STRUCTURE_KINDS: readonly StructureKind[] = ['threshold', 'pylon', 'viaduct', 'dais'];
const MAX_INSTANCES_PER_KIND = (STRUCTURE_ACTIVE_RADIUS * 2 + 1) * (STRUCTURE_ACTIVE_RADIUS * 2 + 1); // 25

type Vec3 = readonly [number, number, number];

const PAL = {
  chalk: hexToLinearRgb('#CFC9BE'),
  weathered: hexToLinearRgb('#B8B2A8'),
  ashSlate: hexToLinearRgb('#5A5650'),
  archShadow: hexToLinearRgb('#4B5146'),
  wetBase: hexToLinearRgb('#2E2927'),
  rust: hexToLinearRgb('#8C3B2B'),
} as const;

export interface StructureGeometryData {
  kind: StructureKind;
  vertices: Float32Array;
  indices: Uint16Array;
  vertexCount: number;
  triangleCount: number;
}

class FacetedBuilder {
  private readonly verts: number[] = [];
  private readonly idx: number[] = [];

  private pushTri(a: Vec3, b: Vec3, c: Vec3, color: Vec3, edgeFlag: number): void {
    const ux = b[0] - a[0];
    const uy = b[1] - a[1];
    const uz = b[2] - a[2];
    const vx = c[0] - a[0];
    const vy = c[1] - a[1];
    const vz = c[2] - a[2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1.0;
    const nnx = nx / len;
    const nny = ny / len;
    const nnz = nz / len;

    const base = this.verts.length / STRUCTURE_STRIDE_FLOATS;
    const pts = [a, b, c];
    for (let i = 0; i < 3; i++) {
      const p = pts[i];
      this.verts.push(p[0], p[1], p[2], nnx, nny, nnz, color[0], color[1], color[2], edgeFlag);
    }
    this.idx.push(base, base + 1, base + 2);
  }

  private pushQuad(a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: Vec3, edgeFlag: number): void {
    this.pushTri(a, b, c, color, edgeFlag);
    this.pushTri(a, c, d, color, edgeFlag);
  }

  addBox(
    cx: number,
    cy: number,
    cz: number,
    sx: number,
    sy: number,
    sz: number,
    color: Vec3,
    topColor: Vec3 = color,
    edgeFlag = 1.0,
    topShearX = 0.0,
    topShearZ = 0.0,
    topScaleX = 1.0,
    topScaleZ = 1.0
  ): void {
    const hx = sx * 0.5;
    const hy = sy * 0.5;
    const hz = sz * 0.5;
    const thx = hx * topScaleX;
    const thz = hz * topScaleZ;

    const p000: Vec3 = [cx - hx, cy - hy, cz - hz];
    const p100: Vec3 = [cx + hx, cy - hy, cz - hz];
    const p101: Vec3 = [cx + hx, cy - hy, cz + hz];
    const p001: Vec3 = [cx - hx, cy - hy, cz + hz];
    const p010: Vec3 = [cx + topShearX - thx, cy + hy, cz + topShearZ - thz];
    const p110: Vec3 = [cx + topShearX + thx, cy + hy, cz + topShearZ - thz];
    const p111: Vec3 = [cx + topShearX + thx, cy + hy, cz + topShearZ + thz];
    const p011: Vec3 = [cx + topShearX - thx, cy + hy, cz + topShearZ + thz];

    this.pushQuad(p001, p101, p111, p011, color, edgeFlag); // +Z
    this.pushQuad(p100, p000, p010, p110, color, edgeFlag); // -Z
    this.pushQuad(p101, p100, p110, p111, color, edgeFlag); // +X
    this.pushQuad(p000, p001, p011, p010, color, edgeFlag); // -X
    this.pushQuad(p011, p111, p110, p010, topColor, edgeFlag); // +Y
    this.pushQuad(p000, p100, p101, p001, PAL.archShadow, edgeFlag); // -Y
  }

  addRing(
    cx: number,
    cy: number,
    cz: number,
    innerR: number,
    outerR: number,
    height: number,
    segs: number,
    color: Vec3
  ): void {
    const hy = height * 0.5;
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2.0;
      const a1 = ((i + 1) / segs) * Math.PI * 2.0;
      const c0 = Math.cos(a0);
      const s0 = Math.sin(a0);
      const c1 = Math.cos(a1);
      const s1 = Math.sin(a1);

      const ob0: Vec3 = [cx + s0 * outerR, cy - hy, cz + c0 * outerR];
      const ob1: Vec3 = [cx + s1 * outerR, cy - hy, cz + c1 * outerR];
      const ot1: Vec3 = [cx + s1 * outerR, cy + hy, cz + c1 * outerR];
      const ot0: Vec3 = [cx + s0 * outerR, cy + hy, cz + c0 * outerR];

      const ib0: Vec3 = [cx + s0 * innerR, cy - hy, cz + c0 * innerR];
      const ib1: Vec3 = [cx + s1 * innerR, cy - hy, cz + c1 * innerR];
      const it1: Vec3 = [cx + s1 * innerR, cy + hy, cz + c1 * innerR];
      const it0: Vec3 = [cx + s0 * innerR, cy + hy, cz + c0 * innerR];

      this.pushQuad(ob0, ob1, ot1, ot0, color, 0.8);
      this.pushQuad(it0, it1, ib1, ib0, color, 0.8);
      this.pushQuad(ot0, ot1, it1, it0, color, 0.8);
      this.pushQuad(ib0, ib1, ob1, ob0, color, 0.8);
    }
  }

  build(kind: StructureKind): StructureGeometryData {
    const vertexCount = this.verts.length / STRUCTURE_STRIDE_FLOATS;
    const triangleCount = this.idx.length / 3;
    if (triangleCount >= STRUCTURE_MAX_TRIANGLES) {
      throw new Error(`Structure prefab ${kind} exceeded ${STRUCTURE_MAX_TRIANGLES} tri cap: ${triangleCount}`);
    }
    return {
      kind,
      vertices: new Float32Array(this.verts),
      indices: new Uint16Array(this.idx),
      vertexCount,
      triangleCount,
    };
  }
}

/** Pure builder producing vertex-colored brutalist ruin geometry (< 400 tris each). */
export function buildStructureGeometry(kind: StructureKind): StructureGeometryData {
  const b = new FacetedBuilder();

  if (kind === 'threshold') {
    // 5 half-submerged stair treads (0.38m rise, seated -0.6m deep)
    for (let i = 0; i < 5; i++) {
      const topY = -0.38 + (i + 1) * 0.38;
      const cz = 3.2 - i * 1.45;
      const h = topY + 0.6;
      const col = i === 0 ? PAL.wetBase : PAL.chalk;
      b.addBox(0, topY - h * 0.5, cz, 4.2, h, 1.55, col, PAL.chalk, 1.0);
    }
    // Twin brutalist piers & lintel cap (6.4m total height)
    b.addBox(-2.95, 2.8, 0.0, 1.65, 6.8, 2.6, PAL.chalk, PAL.weathered, 1.0, 0.0, 0.0, 0.92, 0.94);
    b.addBox(2.95, 2.8, 0.0, 1.65, 6.8, 2.6, PAL.chalk, PAL.weathered, 1.0, 0.0, 0.0, 0.92, 0.94);
    b.addBox(0.0, 5.75, 0.0, 7.6, 1.35, 2.9, PAL.weathered, PAL.chalk, 1.0);
    // Low architectural curb edging treads
    b.addBox(-2.25, 0.55, 0.4, 0.35, 2.3, 7.4, PAL.ashSlate, PAL.chalk, 0.7);
    b.addBox(2.25, 0.55, 0.4, 0.35, 2.3, 7.4, PAL.ashSlate, PAL.chalk, 0.7);
    return b.build(kind);
  }

  if (kind === 'pylon') {
    // Broad seated base plinth
    b.addBox(0, 0.05, 0, 3.2, 1.5, 3.2, PAL.wetBase, PAL.weathered, 0.9);
    // Tall slanted brutalist monolith (~14m tall)
    b.addBox(0, 6.8, 0, 2.2, 13.6, 2.2, PAL.weathered, PAL.chalk, 1.0, 0.0, 0.85, 0.72, 0.82);
    // Upper cantilevered observation deck
    b.addBox(0, 13.7, 1.15, 3.1, 1.1, 4.4, PAL.chalk, PAL.chalk, 1.0);
    // Oxidized-rust survey ring crowning the pylon
    b.addRing(0, 15.1, 1.55, 1.05, 1.32, 0.28, 8, PAL.rust);
    // Vertical anchor mast supporting the rust ring
    b.addBox(0, 14.55, 0.65, 0.24, 1.4, 0.24, PAL.ashSlate, PAL.rust, 0.5);
    return b.build(kind);
  }

  if (kind === 'viaduct') {
    // 3 detached arch piers seated -0.6m into Mirror Flat water
    const xs = [-9.2, 0.0, 9.2];
    for (let i = 0; i < xs.length; i++) {
      const px = xs[i];
      b.addBox(px, 0.0, 0, 3.8, 1.2, 4.8, PAL.wetBase, PAL.weathered, 0.9);
      b.addBox(px, 4.75, 0, 2.9, 8.9, 4.1, PAL.weathered, PAL.chalk, 1.0, 0, 0, 0.9, 0.92);
      // Chamfered arch haunch brackets
      if (i < 2) {
        b.addBox(px + 2.1, 7.6, 0, 1.8, 1.8, 3.9, PAL.archShadow, PAL.weathered, 0.8, 0.6, 0, 1.35, 1.0);
      }
      if (i > 0) {
        b.addBox(px - 2.1, 7.6, 0, 1.8, 1.8, 3.9, PAL.archShadow, PAL.weathered, 0.8, -0.6, 0, 1.35, 1.0);
      }
    }
    // 2 broken detached top deck slabs spanning arch gaps
    b.addBox(-4.6, 9.15, 0, 6.4, 1.1, 4.6, PAL.chalk, PAL.chalk, 1.0);
    b.addBox(5.6, 9.15, 0, 5.4, 1.1, 4.6, PAL.chalk, PAL.chalk, 1.0);
    // Low broken parapet rims
    b.addBox(-4.6, 9.95, 2.0, 6.0, 0.55, 0.45, PAL.ashSlate, PAL.chalk, 0.8);
    b.addBox(5.6, 9.95, -2.0, 4.8, 0.55, 0.45, PAL.ashSlate, PAL.chalk, 0.8);
    return b.build(kind);
  }

  // Crater Rim Dais: low concentric bench slabs + 2 tilted monolith blocks
  b.addRing(0, 0.12, 0, 3.4, 5.2, 0.55, 10, PAL.ashSlate);
  b.addBox(0.0, 0.32, 3.8, 5.8, 0.68, 1.35, PAL.ashSlate, PAL.chalk, 1.0);
  b.addBox(0.0, 0.32, -3.8, 5.8, 0.68, 1.35, PAL.ashSlate, PAL.chalk, 1.0);
  // 2 tilted short monolith slabs flanking the vista axis
  b.addBox(-4.1, 1.4, -0.4, 1.25, 3.1, 2.4, PAL.chalk, PAL.chalk, 1.0, -0.22, 0.08, 0.78, 0.88);
  b.addBox(4.0, 1.15, 0.8, 1.15, 2.6, 2.1, PAL.weathered, PAL.chalk, 1.0, 0.18, -0.1, 0.82, 0.9);
  return b.build(kind);
}

interface StructureBatchGpu {
  kind: StructureKind;
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  ibo: WebGLBuffer;
  instanceVbo: WebGLBuffer;
  indexCount: number;
  instanceData: Float32Array;
  instanceCount: number;
  reflectInWater: boolean;
}

export class StructureSystem implements DisposableResource {
  private readonly batches: StructureBatchGpu[] = [];
  readonly nearbyStructures: StructureRecord[] = [];
  private lastCellX = Number.NaN;
  private lastCellZ = Number.NaN;
  private lastOriginX = Number.NaN;
  private lastOriginZ = Number.NaN;
  private gpuDirty = false;
  private initialized = false;

  init(gl: WebGL2RenderingContext): void {
    this.dispose(gl);

    for (let k = 0; k < STRUCTURE_KINDS.length; k++) {
      const kind = STRUCTURE_KINDS[k];
      const geo = buildStructureGeometry(kind);
      const vao = gl.createVertexArray();
      const vbo = gl.createBuffer();
      const ibo = gl.createBuffer();
      const instanceVbo = gl.createBuffer();
      if (!vao || !vbo || !ibo || !instanceVbo) {
        if (vao) gl.deleteVertexArray(vao);
        if (vbo) gl.deleteBuffer(vbo);
        if (ibo) gl.deleteBuffer(ibo);
        if (instanceVbo) gl.deleteBuffer(instanceVbo);
        throw new Error(`Failed to allocate GPU buffers for structure prefab: ${kind}`);
      }

      const instanceData = new Float32Array(MAX_INSTANCES_PER_KIND * INSTANCE_STRIDE_FLOATS);

      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, geo.vertices, gl.STATIC_DRAW);

      // loc 0: aPosition (vec3)
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, STRUCTURE_STRIDE_BYTES, 0);
      gl.vertexAttribDivisor(0, 0);
      // loc 1: aNormal (vec3)
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, STRUCTURE_STRIDE_BYTES, 12);
      gl.vertexAttribDivisor(1, 0);
      // loc 2: aColor (vec3)
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, STRUCTURE_STRIDE_BYTES, 24);
      gl.vertexAttribDivisor(2, 0);
      // loc 3: aEdgeFlag (float)
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 1, gl.FLOAT, false, STRUCTURE_STRIDE_BYTES, 36);
      gl.vertexAttribDivisor(3, 0);

      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geo.indices, gl.STATIC_DRAW);

      // loc 4: aInstance (16-byte compressed vec4: localX, localY, localZ, packedScaleYaw)
      gl.bindBuffer(gl.ARRAY_BUFFER, instanceVbo);
      gl.bufferData(gl.ARRAY_BUFFER, instanceData, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(4);
      gl.vertexAttribPointer(4, 4, gl.FLOAT, false, INSTANCE_STRIDE_BYTES, 0);
      gl.vertexAttribDivisor(4, 1);

      gl.bindVertexArray(null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);

      this.batches.push({
        kind,
        vao,
        vbo,
        ibo,
        instanceVbo,
        indexCount: geo.indices.length,
        instanceData,
        instanceCount: 0,
        reflectInWater: kind === 'viaduct' || kind === 'threshold',
      });
    }

    this.lastCellX = Number.NaN;
    this.lastCellZ = Number.NaN;
    this.lastOriginX = Number.NaN;
    this.lastOriginZ = Number.NaN;
    this.initialized = true;
  }

  /**
   * Refreshes canonical structures on 320m cell-boundary crossings and re-uploads
   * local instance offsets on floating-origin shifts (zero per-frame heap allocations).
   */
  update(
    gl: WebGL2RenderingContext | null,
    worldX: number,
    worldZ: number,
    originOffsetX: number,
    originOffsetZ: number
  ): void {
    const scx = Math.round(worldX / STRUCTURE_CELL_SIZE);
    const scz = Math.round(worldZ / STRUCTURE_CELL_SIZE);
    const cellChanged = scx !== this.lastCellX || scz !== this.lastCellZ;
    const originChanged =
      originOffsetX !== this.lastOriginX || originOffsetZ !== this.lastOriginZ;

    if (!cellChanged && !originChanged && !(gl && this.gpuDirty)) return;

    if (cellChanged) {
      this.lastCellX = scx;
      this.lastCellZ = scz;
      getNearbyStructures(worldX, worldZ, this.nearbyStructures, STRUCTURE_ACTIVE_RADIUS);
    }

    this.lastOriginX = originOffsetX;
    this.lastOriginZ = originOffsetZ;

    if (!gl || !this.initialized) {
      this.gpuDirty = true;
      return;
    }
    this.gpuDirty = false;

    for (let k = 0; k < this.batches.length; k++) {
      this.batches[k].instanceCount = 0;
    }

    for (let i = 0; i < this.nearbyStructures.length; i++) {
      const s = this.nearbyStructures[i];
      const kindIdx = STRUCTURE_KINDS.indexOf(s.kind);
      if (kindIdx < 0) continue;
      const batch = this.batches[kindIdx];
      if (batch.instanceCount >= MAX_INSTANCES_PER_KIND) continue;
      const o = batch.instanceCount * INSTANCE_STRIDE_FLOATS;
      batch.instanceData[o] = s.worldX - originOffsetX;
      batch.instanceData[o + 1] = s.worldY;
      batch.instanceData[o + 2] = s.worldZ - originOffsetZ;
      batch.instanceData[o + 3] = packInstanceScaleYaw(s.scale, s.rotY);
      batch.instanceCount++;
    }

    for (let k = 0; k < this.batches.length; k++) {
      const batch = this.batches[k];
      if (batch.instanceCount <= 0) continue;
      gl.bindBuffer(gl.ARRAY_BUFFER, batch.instanceVbo);
      gl.bufferSubData(
        gl.ARRAY_BUFFER,
        0,
        batch.instanceData.subarray(0, batch.instanceCount * INSTANCE_STRIDE_FLOATS)
      );
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  /** Renders all 4 archetypes (<= 4 draw calls) or basin reflectors only (<= 2 draw calls). */
  draw(gl: WebGL2RenderingContext, glState: GLState, onlyBasinReflectors = false): void {
    if (!this.initialized) return;
    for (let k = 0; k < this.batches.length; k++) {
      const batch = this.batches[k];
      if (batch.instanceCount <= 0) continue;
      if (onlyBasinReflectors && !batch.reflectInWater) continue;
      glState.bindVertexArray(batch.vao);
      gl.drawElementsInstanced(gl.TRIANGLES, batch.indexCount, gl.UNSIGNED_SHORT, 0, batch.instanceCount);
    }
    glState.bindVertexArray(null);
  }

  getActiveCount(): number {
    return this.nearbyStructures.length;
  }

  dispose(gl: WebGL2RenderingContext): void {
    for (let k = 0; k < this.batches.length; k++) {
      const b = this.batches[k];
      gl.deleteVertexArray(b.vao);
      gl.deleteBuffer(b.vbo);
      gl.deleteBuffer(b.ibo);
      gl.deleteBuffer(b.instanceVbo);
    }
    this.batches.length = 0;
    this.initialized = false;
  }

  resetForNewSeed(): void {
    this.nearbyStructures.length = 0;
    this.lastCellX = Number.NaN;
    this.lastCellZ = Number.NaN;
    this.lastOriginX = Number.NaN;
    this.lastOriginZ = Number.NaN;
    for (let k = 0; k < this.batches.length; k++) {
      this.batches[k].instanceCount = 0;
    }
  }

  resetWithoutDelete(): void {
    this.batches.length = 0;
    this.initialized = false;
  }
}
