/**
 * Ultra-light non-colliding environmental storytelling prop prefabs (Phase 3).
 *
 * Every prefab stays strictly < 60 triangles, uses vertex-baked linear RGB colors,
 * zero texture fetches, and renders fully opaque (zero discard for mobile TBDR Early-Z):
 *   - cairn (Salt Cairns):           stacked flat chalk discs + oxidized-rust band
 *   - pole  (Survey Plumb Poles):    slender tilted rod + cross-arm + swaying diamond weight
 *   - poly  (Fractured Polyhedra):   half-buried tilted angular stone fragment
 *   - slab  (Fallen Slabs & Rebar):  broken angular slab + 2 bent dark rebar rods
 *
 * Interleaved layout (stride = 10 floats = 40 bytes):
 *   loc 0: aPosition   (vec3,  offset  0)
 *   loc 1: aNormal     (vec3,  offset 12)
 *   loc 2: aColor      (vec3,  offset 24)
 *   loc 3: aSwayWeight (float, offset 36) — 0 rigid | 1 swaying plumb weight
 */

import type { DisposableResource } from '../core/BabylTypes';
import { hexToLinearRgb } from './PlayerMesh';

export type PropKind = 'cairn' | 'pole' | 'poly' | 'slab';

export const PROP_VERTEX_STRIDE_FLOATS = 10;
export const PROP_VERTEX_STRIDE_BYTES = PROP_VERTEX_STRIDE_FLOATS * 4;
export const PROP_MAX_TRIANGLES = 60;

type Vec3 = readonly [number, number, number];

const PROP_PAL = {
  chalk: hexToLinearRgb('#E2DDD2'),
  rust: hexToLinearRgb('#8C3B2B'),
  iron: hexToLinearRgb('#252930'),
  basalt: hexToLinearRgb('#4B5146'),
  ashSlate: hexToLinearRgb('#5A5650'),
  slabStone: hexToLinearRgb('#9E9682'),
  rebar: hexToLinearRgb('#2E2927'),
} as const;

export interface PropGeometryData {
  kind: PropKind;
  vertices: Float32Array;
  indices: Uint16Array;
  vertexCount: number;
  triangleCount: number;
}

class PropBuilder {
  private readonly verts: number[] = [];
  private readonly idx: number[] = [];

  pushTri(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    color: Vec3,
    wa = 0,
    wb = wa,
    wc = wa
  ): void {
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

    const base = this.verts.length / PROP_VERTEX_STRIDE_FLOATS;
    this.verts.push(a[0], a[1], a[2], nnx, nny, nnz, color[0], color[1], color[2], wa);
    this.verts.push(b[0], b[1], b[2], nnx, nny, nnz, color[0], color[1], color[2], wb);
    this.verts.push(c[0], c[1], c[2], nnx, nny, nnz, color[0], color[1], color[2], wc);
    this.idx.push(base, base + 1, base + 2);
  }

  pushQuad(a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: Vec3, w = 0): void {
    this.pushTri(a, b, c, color, w);
    this.pushTri(a, c, d, color, w);
  }

  addDisc(
    cx: number,
    y0: number,
    y1: number,
    cz: number,
    rx0: number,
    rx1: number,
    segs: number,
    color: Vec3,
    sway = 0
  ): void {
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2.0;
      const a1 = ((i + 1) / segs) * Math.PI * 2.0;
      const p0: Vec3 = [cx + Math.sin(a0) * rx0, y0, cz + Math.cos(a0) * rx0];
      const p1: Vec3 = [cx + Math.sin(a1) * rx0, y0, cz + Math.cos(a1) * rx0];
      const p2: Vec3 = [cx + Math.sin(a1) * rx1, y1, cz + Math.cos(a1) * rx1];
      const p3: Vec3 = [cx + Math.sin(a0) * rx1, y1, cz + Math.cos(a0) * rx1];
      this.pushQuad(p0, p1, p2, p3, color, sway);
      this.pushTri([cx, y1, cz], p3, p2, color, sway);
    }
  }

  addBox(
    cx: number,
    cy: number,
    cz: number,
    sx: number,
    sy: number,
    sz: number,
    color: Vec3,
    sway = 0,
    topShearX = 0,
    topShearZ = 0
  ): void {
    const hx = sx * 0.5;
    const hy = sy * 0.5;
    const hz = sz * 0.5;
    const p000: Vec3 = [cx - hx, cy - hy, cz - hz];
    const p100: Vec3 = [cx + hx, cy - hy, cz - hz];
    const p101: Vec3 = [cx + hx, cy - hy, cz + hz];
    const p001: Vec3 = [cx - hx, cy - hy, cz + hz];
    const p010: Vec3 = [cx + topShearX - hx, cy + hy, cz + topShearZ - hz];
    const p110: Vec3 = [cx + topShearX + hx, cy + hy, cz + topShearZ - hz];
    const p111: Vec3 = [cx + topShearX + hx, cy + hy, cz + topShearZ + hz];
    const p011: Vec3 = [cx + topShearX - hx, cy + hy, cz + topShearZ + hz];

    this.pushQuad(p001, p101, p111, p011, color, sway);
    this.pushQuad(p100, p000, p010, p110, color, sway);
    this.pushQuad(p101, p100, p110, p111, color, sway);
    this.pushQuad(p000, p001, p011, p010, color, sway);
    this.pushQuad(p011, p111, p110, p010, color, sway);
    this.pushQuad(p000, p100, p101, p001, color, sway);
  }

  addDiamond(cx: number, cy: number, cz: number, r: number, h: number, color: Vec3, sway: number): void {
    const top: Vec3 = [cx, cy + h, cz];
    const bot: Vec3 = [cx, cy - h, cz];
    const pts: Vec3[] = [
      [cx + r, cy, cz],
      [cx, cy, cz + r],
      [cx - r, cy, cz],
      [cx, cy, cz - r],
    ];
    for (let i = 0; i < 4; i++) {
      const n = (i + 1) % 4;
      this.pushTri(pts[i], pts[n], top, color, sway, sway, 0.25);
      this.pushTri(pts[n], pts[i], bot, color, sway, sway, 1.0);
    }
  }

  build(kind: PropKind): PropGeometryData {
    const vertexCount = this.verts.length / PROP_VERTEX_STRIDE_FLOATS;
    const triangleCount = this.idx.length / 3;
    if (triangleCount >= PROP_MAX_TRIANGLES) {
      throw new Error(`Prop prefab ${kind} exceeded ${PROP_MAX_TRIANGLES} tri cap: ${triangleCount}`);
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

/** Pure builder producing low-poly vertex-colored prop geometry (< 60 tris each). */
export function buildPropGeometry(kind: PropKind): PropGeometryData {
  const b = new PropBuilder();

  if (kind === 'cairn') {
    // 4 stacked tapered chalk stones + thin oxidized-rust band (48 tris total)
    b.addDisc(0.0, 0.0, 0.19, 0.0, 0.25, 0.22, 4, PROP_PAL.chalk);
    b.addDisc(0.02, 0.19, 0.36, -0.01, 0.20, 0.16, 4, PROP_PAL.chalk);
    b.addDisc(0.01, 0.36, 0.45, 0.01, 0.145, 0.14, 4, PROP_PAL.rust);
    b.addDisc(-0.01, 0.45, 0.68, 0.0, 0.13, 0.06, 4, PROP_PAL.chalk);
    return b.build(kind);
  }

  if (kind === 'pole') {
    // Slender tilted oxidized-rust survey rod (~2.35m) + cross-arm + swaying diamond weight (44 tris)
    b.addBox(0.0, 1.15, 0.0, 0.065, 2.35, 0.065, PROP_PAL.rust, 0.0, 0.18, 0.06);
    b.addBox(0.42, 2.22, 0.06, 0.68, 0.055, 0.055, PROP_PAL.rust, 0.0);
    // Hanging plumb wire + weighted diamond (aSwayWeight = 1.0 at tip)
    b.addBox(0.72, 1.85, 0.06, 0.018, 0.72, 0.018, PROP_PAL.iron, 0.45);
    b.addDiamond(0.72, 1.38, 0.06, 0.075, 0.14, PROP_PAL.iron, 1.0);
    return b.build(kind);
  }

  if (kind === 'poly') {
    // Half-buried tilted angular monolith fragment (~1.05m span, 20 tris)
    b.addDiamond(0.0, 0.32, 0.0, 0.56, 0.64, PROP_PAL.basalt, 0.0);
    b.addBox(0.18, 0.18, -0.14, 0.55, 0.68, 0.48, PROP_PAL.ashSlate, 0.0, 0.14, -0.1);
    return b.build(kind);
  }

  // Fallen Slabs & Rebar: cantilevered concrete slab + 2 bent dark rebar rods (36 tris)
  b.addBox(0.0, 0.14, 0.0, 1.38, 0.24, 0.88, PROP_PAL.slabStone, 0.0, 0.12, 0.04);
  b.addBox(0.68, 0.34, 0.22, 0.045, 0.48, 0.045, PROP_PAL.rebar, 0.0, 0.34, 0.08);
  b.addBox(-0.62, 0.28, -0.2, 0.045, 0.42, 0.045, PROP_PAL.rebar, 0.0, -0.26, -0.12);
  return b.build(kind);
}

export interface SharedPropGpu extends DisposableResource {
  kind: PropKind;
  vbo: WebGLBuffer;
  ibo: WebGLBuffer;
  indexCount: number;
}

export function createPropGpuTemplate(
  gl: WebGL2RenderingContext,
  kind: PropKind
): SharedPropGpu {
  const geo = buildPropGeometry(kind);
  const vbo = gl.createBuffer();
  const ibo = gl.createBuffer();
  if (!vbo || !ibo) {
    if (vbo) gl.deleteBuffer(vbo);
    if (ibo) gl.deleteBuffer(ibo);
    throw new Error(`Failed to allocate GPU template for prop: ${kind}`);
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, geo.vertices, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geo.indices, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);

  return {
    kind,
    vbo,
    ibo,
    indexCount: geo.indices.length,
    dispose(context: WebGL2RenderingContext) {
      context.deleteBuffer(vbo);
      context.deleteBuffer(ibo);
    },
  };
}
