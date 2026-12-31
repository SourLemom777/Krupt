/**
 * Pure procedural geometry builder for Bend — Top of the Reality Chain (Babyl Engine).
 *
 * Single shared ~740–760-tri brutalist articulated leviathan mesh (55m long, 1 draw call,
 * zero bone matrices, skinned along standalone `uBendSpine[8]` uniforms via normalized t in [0..1]):
 *   - Faceted bleached-porcelain wedge prow + floating winglet vanes (#E2DDD2, partId = 1)
 *   - 12 open petrol-slate rib arches (#1A1E24, partId = 0) with dual ventral keel rails
 *     and split-crescent brutalist fluke
 *   - Glowing octagonal inner core (#E2DDD2 resting -> #D96B27 irritation, partId = 2)
 *   - Two pairs of trailing oxidized-rust tension cables (#8C3B2B, partId = 3)
 *
 * Vertex layout matches FaunaMeshes / ThreatMeshes: pos(3) + normal(3) + color(3) + partId(1) = 40 bytes.
 * Zero WebGL dependency so triangle budgets and attributes are unit-testable in Node.
 */

import { FAUNA_VERT_FLOATS, type FaunaMeshData } from './FaunaMeshes';

type Vec3 = readonly [number, number, number];

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function hexLin(hex: string): Vec3 {
  const clean = hex.startsWith('#') ? hex.slice(1) : hex;
  return [
    srgbToLinear(parseInt(clean.slice(0, 2), 16) / 255),
    srgbToLinear(parseInt(clean.slice(2, 4), 16) / 255),
    srgbToLinear(parseInt(clean.slice(4, 6), 16) / 255),
  ];
}

const PETROL_SLATE = hexLin('#1A1E24');
const PETROL_DARK = hexLin('#111419');
const PORCELAIN_PROW = hexLin('#E2DDD2');
const PORCELAIN_SHADE = hexLin('#B9B4A9');
const CORE_PORCELAIN = hexLin('#E2DDD2');
const RUST_CABLE = hexLin('#8C3B2B');

class BendBuilder {
  private readonly verts: number[] = [];
  private readonly idx: number[] = [];

  private pushVert(p: Vec3, n: Vec3, col: Vec3, partId: number): number {
    const id = this.verts.length / FAUNA_VERT_FLOATS;
    const len = Math.hypot(n[0], n[1], n[2]) || 1.0;
    this.verts.push(
      p[0], p[1], p[2],
      n[0] / len, n[1] / len, n[2] / len,
      col[0], col[1], col[2],
      partId
    );
    return id;
  }

  pushTri(a: Vec3, b: Vec3, c: Vec3, col: Vec3, partId: number): void {
    const ux = b[0] - a[0];
    const uy = b[1] - a[1];
    const uz = b[2] - a[2];
    const vx = c[0] - a[0];
    const vy = c[1] - a[1];
    const vz = c[2] - a[2];
    const n: Vec3 = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    const i0 = this.pushVert(a, n, col, partId);
    const i1 = this.pushVert(b, n, col, partId);
    const i2 = this.pushVert(c, n, col, partId);
    this.idx.push(i0, i1, i2);
  }

  /** Solid 6-face tapered box (12 tris). */
  addTaperedBox(
    cz: number,
    lenZ: number,
    wFront: number,
    hFront: number,
    wBack: number,
    hBack: number,
    yOff: number,
    col: Vec3,
    partId: number
  ): void {
    const zf = cz + lenZ * 0.5;
    const zb = cz - lenZ * 0.5;
    const f00: Vec3 = [-wFront, yOff - hFront, zf];
    const f10: Vec3 = [wFront, yOff - hFront, zf];
    const f11: Vec3 = [wFront, yOff + hFront, zf];
    const f01: Vec3 = [-wFront, yOff + hFront, zf];
    const b00: Vec3 = [-wBack, yOff - hBack, zb];
    const b10: Vec3 = [wBack, yOff - hBack, zb];
    const b11: Vec3 = [wBack, yOff + hBack, zb];
    const b01: Vec3 = [-wBack, yOff + hBack, zb];

    this.pushTri(f00, f10, f11, col, partId);
    this.pushTri(f00, f11, f01, col, partId);
    this.pushTri(b10, b00, b01, col, partId);
    this.pushTri(b10, b01, b11, col, partId);
    this.pushTri(f10, b10, b11, col, partId);
    this.pushTri(f10, b11, f11, col, partId);
    this.pushTri(b00, f00, f01, col, partId);
    this.pushTri(b00, f01, b01, col, partId);
    this.pushTri(f01, f11, b11, col, partId);
    this.pushTri(f01, b11, b01, col, partId);
    this.pushTri(b00, b10, f10, col, partId);
    this.pushTri(b00, f10, f00, col, partId);
  }

  /** Offset axis-aligned box (12 tris). */
  addBoxAt(cx: number, cy: number, cz: number, hx: number, hy: number, hz: number, col: Vec3, partId: number): void {
    const p000: Vec3 = [cx - hx, cy - hy, cz - hz];
    const p100: Vec3 = [cx + hx, cy - hy, cz - hz];
    const p110: Vec3 = [cx + hx, cy + hy, cz - hz];
    const p010: Vec3 = [cx - hx, cy + hy, cz - hz];
    const p001: Vec3 = [cx - hx, cy - hy, cz + hz];
    const p101: Vec3 = [cx + hx, cy - hy, cz + hz];
    const p111: Vec3 = [cx + hx, cy + hy, cz + hz];
    const p011: Vec3 = [cx - hx, cy + hy, cz + hz];

    this.pushTri(p001, p101, p111, col, partId);
    this.pushTri(p001, p111, p011, col, partId);
    this.pushTri(p100, p000, p010, col, partId);
    this.pushTri(p100, p010, p110, col, partId);
    this.pushTri(p101, p100, p110, col, partId);
    this.pushTri(p101, p110, p111, col, partId);
    this.pushTri(p000, p001, p011, col, partId);
    this.pushTri(p000, p011, p010, col, partId);
    this.pushTri(p011, p111, p110, col, partId);
    this.pushTri(p011, p110, p010, col, partId);
    this.pushTri(p000, p100, p101, col, partId);
    this.pushTri(p000, p101, p001, col, partId);
  }

  /** Tapered 8-sided prism core segment (16 tris). */
  addOctagonTube(cz: number, lenZ: number, rFront: number, rBack: number, col: Vec3, partId: number): void {
    const zf = cz + lenZ * 0.5;
    const zb = cz - lenZ * 0.5;
    const ringF: Vec3[] = [];
    const ringB: Vec3[] = [];
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2.0 + Math.PI / 8.0;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      ringF.push([ca * rFront, sa * rFront * 0.86, zf]);
      ringB.push([ca * rBack, sa * rBack * 0.86, zb]);
    }
    for (let i = 0; i < 8; i++) {
      const n = (i + 1) % 8;
      this.pushTri(ringF[i], ringF[n], ringB[n], col, partId);
      this.pushTri(ringF[i], ringB[n], ringB[i], col, partId);
    }
  }

  /** Tapered 4-sided strut/cable (8 tris) with optional endpoint partId interpolation. */
  addStrut(a: Vec3, b: Vec3, ra: number, rb: number, col: Vec3, partId: number, partIdEnd = partId): void {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    const len = Math.hypot(dx, dy, dz) || 1.0;
    const tx = dx / len;
    const ty = dy / len;
    const tz = dz / len;
    const refX = Math.abs(ty) < 0.9 ? 0 : 1;
    const refY = Math.abs(ty) < 0.9 ? 1 : 0;
    const refZ = 0;
    let ux = ty * refZ - tz * refY;
    let uy = tz * refX - tx * refZ;
    let uz = tx * refY - ty * refX;
    const ulen = Math.hypot(ux, uy, uz) || 1.0;
    ux /= ulen; uy /= ulen; uz /= ulen;
    const vx = ty * uz - tz * uy;
    const vy = tz * ux - tx * uz;
    const vz = tx * uy - ty * ux;

    const dirs: Array<[number, number]> = [[1, 0], [0, 1], [-1, 0], [0, -1]];
    const ringA: Vec3[] = [];
    const ringB: Vec3[] = [];
    for (const [cu, cv] of dirs) {
      ringA.push([a[0] + (ux * cu + vx * cv) * ra, a[1] + (uy * cu + vy * cv) * ra, a[2] + (uz * cu + vz * cv) * ra]);
      ringB.push([b[0] + (ux * cu + vx * cv) * rb, b[1] + (uy * cu + vy * cv) * rb, b[2] + (uz * cu + vz * cv) * rb]);
    }
    const pushTriVarying = (p0: Vec3, p1: Vec3, p2: Vec3, id0: number, id1: number, id2: number) => {
      const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
      const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
      const n: Vec3 = [e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x];
      const i0 = this.pushVert(p0, n, col, id0);
      const i1 = this.pushVert(p1, n, col, id1);
      const i2 = this.pushVert(p2, n, col, id2);
      this.idx.push(i0, i1, i2);
    };
    for (let i = 0; i < 4; i++) {
      const n = (i + 1) % 4;
      pushTriVarying(ringA[i], ringA[n], ringB[n], partId, partId, partIdEnd);
      pushTriVarying(ringA[i], ringB[n], ringB[i], partId, partIdEnd, partIdEnd);
    }
  }

  finish(): FaunaMeshData {
    return {
      vertices: new Float32Array(this.verts),
      indices: new Uint16Array(this.idx),
      vertexCount: this.verts.length / FAUNA_VERT_FLOATS,
      triangleCount: this.idx.length / 3,
    };
  }
}

/**
 * Builds the articulated 55m brutalist Bend leviathan mesh (~760 tris, 1 draw call).
 * Centered along Z from +27.3m (cranial wedge prow) to -27.3m (split-crescent fluke).
 */
export function buildBendGeometry(): FaunaMeshData {
  const b = new BendBuilder();

  // 1. Faceted bleached-porcelain wedge prow (+17.5m .. +27.3m, partId = 1) — 60 tris
  b.addTaperedBox(24.0, 6.6, 1.35, 1.15, 4.4, 3.25, 0.35, PORCELAIN_PROW, 1);
  b.addTaperedBox(19.3, 4.2, 4.5, 3.35, 5.1, 3.65, 0.2, PORCELAIN_PROW, 1);
  b.addBoxAt(0, -1.75, 22.8, 2.0, 0.72, 3.7, PORCELAIN_SHADE, 1); // recessed lower jaw slab
  b.addBoxAt(-3.65, 1.45, 21.6, 0.85, 1.05, 2.2, PORCELAIN_PROW, 1); // brow ridge L
  b.addBoxAt(3.65, 1.45, 21.6, 0.85, 1.05, 2.2, PORCELAIN_PROW, 1);  // brow ridge R

  // 1b. Floating porcelain winglet vanes flanking mid-thorax (flare on warning/roll, partId = 1) — 24 tris
  b.addBoxAt(-6.4, 2.6, 8.8, 1.9, 0.22, 3.1, PORCELAIN_PROW, 1);
  b.addBoxAt(6.4, 2.6, 8.8, 1.9, 0.22, 3.1, PORCELAIN_PROW, 1);

  // 2. Glowing octagonal inner core (#E2DDD2 resting -> #D96B27 irritation, partId = 2) — 64 tris
  for (let i = 0; i < 4; i++) {
    const z = 12.6 - i * 9.2;
    const t0 = i / 4;
    const t1 = (i + 1) / 4;
    const rF = 1.65 * (1.0 - t0 * 0.56);
    const rB = 1.65 * (1.0 - t1 * 0.56);
    b.addOctagonTube(z, 8.6, rF, rB, CORE_PORCELAIN, 2);
  }

  // 3. 12 open dark petrol-slate rib arches (+16.4m .. -20.2m, partId = 0) — 432 tris
  //    Dorsal crest overlaps side walls squarely so there are no shoulder air gaps from beneath.
  const ribCount = 12;
  for (let i = 0; i < ribCount; i++) {
    const t = i / (ribCount - 1);
    const z = 16.4 - t * 36.6;
    const profile = Math.sin(Math.pow(t, 0.62) * Math.PI * 0.92 + 0.22);
    const halfW = 1.75 + profile * 4.25;
    const halfH = 1.25 + profile * 2.55;
    const thickness = 0.78 - t * 0.22;
    const col = i % 2 === 0 ? PETROL_SLATE : PETROL_DARK;

    b.addBoxAt(0, halfH * 0.88, z, halfW * 0.94, 0.44, thickness, col, 0);
    b.addBoxAt(-halfW * 0.86, 0.02, z, 0.42, halfH * 0.94, thickness * 0.94, col, 0);
    b.addBoxAt(halfW * 0.86, 0.02, z, 0.42, halfH * 0.94, thickness * 0.94, col, 0);
  }

  // 3b. Continuous dorsal spine beam + dual ventral keel rails (3 x 12 = 36 tris)
  b.addTaperedBox(-1.8, 35.6, 0.78, 0.42, 0.42, 0.28, 3.05, PETROL_DARK, 0);
  b.addTaperedBox(-1.8, 34.0, 1.35, 0.38, 0.65, 0.26, -3.15, PETROL_DARK, 0);
  b.addTaperedBox(-1.8, 34.0, 0.45, 0.62, 0.28, 0.34, -3.55, PETROL_SLATE, 0);

  // 4. Swept brutalist pectoral fins (2 x 20 = 40 tris)
  for (const s of [-1, 1]) {
    b.addBoxAt(s * 8.1, -1.2, 10.6, 4.2, 0.30, 2.0, PETROL_SLATE, 0);
    b.addStrut([s * 5.0, -1.0, 12.2], [s * 12.2, -1.8, 7.2], 0.40, 0.14, PETROL_DARK, 0);
  }

  // 5. Rear tail stock & split-crescent fluke (-20.4m .. -27.3m, partId = 0) — 52 tris
  b.addTaperedBox(-22.2, 4.4, 1.45, 1.15, 0.72, 0.58, 0.0, PETROL_SLATE, 0);
  b.addBoxAt(-4.4, 0.0, -25.4, 4.2, 0.26, 1.55, PETROL_DARK, 0);
  b.addBoxAt(4.4, 0.0, -25.4, 4.2, 0.26, 1.55, PETROL_DARK, 0);
  b.addStrut([-7.4, 0.0, -25.8], [-10.8, 0.2, -27.3], 0.42, 0.12, PETROL_SLATE, 0);
  b.addStrut([7.4, 0.0, -25.8], [10.8, 0.2, -27.3], 0.42, 0.12, PETROL_SLATE, 0);

  // 6. Two pairs of hull-hugging oxidized-rust tension cables (#8C3B2B, partId = 3) — 64 tris
  const cableAnchors: Array<[number, number, number]> = [
    [-5.2, -1.65, 8.2],
    [5.2, -1.65, 8.2],
    [-3.8, -0.25, -24.8],
    [3.8, -0.25, -24.8],
  ];
  for (let i = 0; i < cableAnchors.length; i++) {
    const a = cableAnchors[i];
    const spread = i < 2 ? 1.4 : 0.7;
    const mid: Vec3 = [a[0] * 0.84, a[1] - 0.55, a[2] - 5.0 - spread];
    const tip: Vec3 = [a[0] * 0.62, a[1] - 1.15, a[2] - 10.6 - spread];
    // Encode normalized cable parameter t in [0..1] into [3.0..3.45] so Math.round(partId) === 3
    b.addStrut(a, mid, 0.14, 0.095, RUST_CABLE, 3.0, 3.225);
    b.addStrut(mid, tip, 0.095, 0.05, RUST_CABLE, 3.225, 3.45);
  }

  return b.finish();
}

/** Crisp 8-tri octahedron shard used for the 48 instanced chalk/water breach & gravity droplets. */
export function buildBendDropletGeometry(): { vertices: Float32Array; indices: Uint16Array } {
  const top: Vec3 = [0, 0.55, 0];
  const bot: Vec3 = [0, -0.55, 0];
  const ring: Vec3[] = [
    [0, 0, 0.36],
    [0.36, 0, 0],
    [0, 0, -0.36],
    [-0.36, 0, 0],
  ];
  const verts: number[] = [];
  const idx: number[] = [];
  const push = (a: Vec3, b: Vec3, c: Vec3) => {
    const base = verts.length / 3;
    verts.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
    idx.push(base, base + 1, base + 2);
  };
  for (let i = 0; i < 4; i++) {
    const n = (i + 1) % 4;
    push(ring[i], ring[n], top);
    push(ring[n], ring[i], bot);
  }
  return { vertices: new Float32Array(verts), indices: new Uint16Array(idx) };
}
