/**
 * Pure procedural geometry builders for Stage 2 Featured Threats (Babyl Engine).
 *
 * - Wire-Hound (256 tris, 1 instanced draw, max 3 active):
 *   1.1m skeletal iron tripod (#1E2229) with flat porcelain face-plate (#E2DDD2, partId=4)
 *   and oxidized-rust wire tail (#8C3B2B, partId=5). Legs: partId=1..3.
 * - The Aperture (244 tris body + 2-tri beam quad, 2 draws total, max 1 active):
 *   Hollow 6.5m charcoal viewfinder frame (#1E2229, partId=0), spinning sodium-orange
 *   core prism (#D96B27, partId=1), and left/right shutter plates (partId=2, 3).
 *
 * Vertex layout matches FaunaMeshes: pos(3) + normal(3) + color(3) + partId(1) = 40 bytes.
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

const IRON_CHARCOAL = hexLin('#1E2229');
const IRON_DARK = hexLin('#13161B');
const PORCELAIN_FACE = hexLin('#E2DDD2');
const RUST_WIRE = hexLin('#8C3B2B');
const SODIUM_ORANGE = hexLin('#D96B27');
const FRAME_EDGE = hexLin('#303640');

class ThreatBuilder {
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

  /** Axis-aligned solid box (12 tris). */
  addBox(cx: number, cy: number, cz: number, hx: number, hy: number, hz: number, col: Vec3, partId: number): void {
    const p000: Vec3 = [cx - hx, cy - hy, cz - hz];
    const p100: Vec3 = [cx + hx, cy - hy, cz - hz];
    const p110: Vec3 = [cx + hx, cy + hy, cz - hz];
    const p010: Vec3 = [cx - hx, cy + hy, cz - hz];
    const p001: Vec3 = [cx - hx, cy - hy, cz + hz];
    const p101: Vec3 = [cx + hx, cy - hy, cz + hz];
    const p111: Vec3 = [cx + hx, cy + hy, cz + hz];
    const p011: Vec3 = [cx - hx, cy + hy, cz + hz];

    // +Z front
    this.pushTri(p001, p101, p111, col, partId);
    this.pushTri(p001, p111, p011, col, partId);
    // -Z back
    this.pushTri(p100, p000, p010, col, partId);
    this.pushTri(p100, p010, p110, col, partId);
    // +X right
    this.pushTri(p101, p100, p110, col, partId);
    this.pushTri(p101, p110, p111, col, partId);
    // -X left
    this.pushTri(p000, p001, p011, col, partId);
    this.pushTri(p000, p011, p010, col, partId);
    // +Y top
    this.pushTri(p011, p111, p110, col, partId);
    this.pushTri(p011, p110, p010, col, partId);
    // -Y bottom
    this.pushTri(p000, p100, p101, col, partId);
    this.pushTri(p000, p101, p001, col, partId);
  }

  /** Tapered 4-sided strut connecting `a` to `b` (8 tris). */
  addStrut(a: Vec3, b: Vec3, ra: number, rb: number, col: Vec3, partId: number): void {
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

    const ringA: Vec3[] = [];
    const ringB: Vec3[] = [];
    const dirs: Array<[number, number]> = [[1, 0], [0, 1], [-1, 0], [0, -1]];
    for (const [cu, cv] of dirs) {
      ringA.push([a[0] + (ux * cu + vx * cv) * ra, a[1] + (uy * cu + vy * cv) * ra, a[2] + (uz * cu + vz * cv) * ra]);
      ringB.push([b[0] + (ux * cu + vx * cv) * rb, b[1] + (uy * cu + vy * cv) * rb, b[2] + (uz * cu + vz * cv) * rb]);
    }
    for (let i = 0; i < 4; i++) {
      const n = (i + 1) % 4;
      this.pushTri(ringA[i], ringA[n], ringB[n], col, partId);
      this.pushTri(ringA[i], ringB[n], ringB[i], col, partId);
    }
  }

  /** Crisp 4-sided octahedron (8 tris). */
  addOctahedron(cx: number, cy: number, cz: number, rx: number, ry: number, rz: number, col: Vec3, partId: number): void {
    const top: Vec3 = [cx, cy + ry, cz];
    const bot: Vec3 = [cx, cy - ry, cz];
    const ring: Vec3[] = [
      [cx, cy, cz + rz],
      [cx + rx, cy, cz],
      [cx, cy, cz - rz],
      [cx - rx, cy, cz],
    ];
    for (let i = 0; i < 4; i++) {
      const n = (i + 1) % 4;
      this.pushTri(ring[i], ring[n], top, col, partId);
      this.pushTri(ring[n], ring[i], bot, col, partId);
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
 * Wire-Hound (~256 tris, 1.1m tall skeletal iron tripod with porcelain face-plate & rust wire tail):
 *   partId: 0 = spine/chassis, 1 = front-left leg, 2 = front-right leg, 3 = rear leg,
 *           4 = porcelain face-plate (#E2DDD2), 5 = oxidized-rust wire tail (#8C3B2B).
 */
export function buildWireHoundGeometry(): FaunaMeshData {
  const b = new ThreatBuilder();

  // Core skeletal chassis (36 tris)
  b.addBox(0, 0.86, 0.08, 0.14, 0.09, 0.28, IRON_CHARCOAL, 0);
  b.addBox(0, 0.96, 0.18, 0.11, 0.05, 0.14, IRON_DARK, 0);
  b.addBox(0, 0.80, -0.22, 0.09, 0.07, 0.16, IRON_CHARCOAL, 0);

  // Dorsal spine fins (36 tris)
  b.addBox(0, 1.02, 0.04, 0.025, 0.08, 0.07, IRON_DARK, 0);
  b.addBox(0, 0.99, -0.10, 0.022, 0.07, 0.06, IRON_DARK, 0);
  b.addBox(0, 0.95, -0.24, 0.020, 0.06, 0.05, IRON_DARK, 0);

  // Skeletal rib struts (32 tris)
  for (const rz of [-0.04, 0.12]) {
    b.addStrut([-0.14, 0.84, rz], [-0.21, 0.72, rz], 0.022, 0.015, IRON_DARK, 0);
    b.addStrut([0.14, 0.84, rz], [0.21, 0.72, rz], 0.022, 0.015, IRON_DARK, 0);
  }

  // Articulated iron tripod legs (3 x 32 tris = 96 tris total: hip->knee, knee->ankle, ankle->claw, collar)
  const legs: Array<{ hip: Vec3; knee: Vec3; ankle: Vec3; foot: Vec3; partId: number }> = [
    { hip: [-0.15, 0.84, 0.22], knee: [-0.34, 0.56, 0.36], ankle: [-0.26, 0.26, 0.28], foot: [-0.31, 0.0, 0.34], partId: 1 },
    { hip: [0.15, 0.84, 0.22], knee: [0.34, 0.56, 0.36], ankle: [0.26, 0.26, 0.28], foot: [0.31, 0.0, 0.34], partId: 2 },
    { hip: [0.0, 0.80, -0.26], knee: [0.0, 0.50, -0.50], ankle: [0.0, 0.22, -0.34], foot: [0.0, 0.0, -0.44], partId: 3 },
  ];
  for (const l of legs) {
    b.addStrut(l.hip, l.knee, 0.036, 0.028, IRON_CHARCOAL, l.partId);
    b.addStrut(l.knee, l.ankle, 0.028, 0.020, IRON_CHARCOAL, l.partId);
    b.addStrut(l.ankle, l.foot, 0.020, 0.012, IRON_DARK, l.partId);
    b.addOctahedron(l.knee[0], l.knee[1], l.knee[2], 0.045, 0.045, 0.045, IRON_DARK, l.partId);
  }

  // Flat porcelain face-plate (#E2DDD2, partId=4) + neck collar (20 tris)
  b.addStrut([0, 0.88, 0.32], [0, 0.96, 0.48], 0.045, 0.032, IRON_DARK, 0);
  b.addBox(0, 0.98, 0.53, 0.16, 0.18, 0.035, PORCELAIN_FACE, 4);

  // Oxidized-rust wire tail (#8C3B2B, partId=5) — whip segmented arc (32 tris)
  b.addStrut([0, 0.82, -0.36], [0.02, 0.94, -0.58], 0.016, 0.012, RUST_WIRE, 5);
  b.addStrut([0.02, 0.94, -0.58], [-0.03, 1.09, -0.78], 0.012, 0.009, RUST_WIRE, 5);
  b.addStrut([-0.03, 1.09, -0.78], [0.04, 1.24, -0.92], 0.009, 0.007, RUST_WIRE, 5);
  b.addOctahedron(0.04, 1.26, -0.94, 0.032, 0.032, 0.032, RUST_WIRE, 5);

  return b.finish();
}

/**
 * The Aperture (~248 tris, hollow 6.5m brutalist viewfinder frame overlooking basin):
 *   partId: 0 = hollow 6.5m frame + pedestal/buttresses (#1E2229),
 *           1 = spinning sodium-orange prism (#D96B27),
 *           2 = left shutter plate, 3 = right shutter plate.
 */
export function buildApertureGeometry(): FaunaMeshData {
  const b = new ThreatBuilder();

  const hw = 3.25; // 6.5m total width
  const hh = 3.25; // 6.5m total height
  const centerY = 4.6;
  const thick = 0.42;
  const depth = 0.78;

  // Hollow viewfinder perimeter bars (4 x 12 = 48 tris)
  b.addBox(0, centerY + hh, 0, hw + thick, thick, depth, IRON_CHARCOAL, 0);
  b.addBox(0, centerY - hh, 0, hw + thick, thick, depth, IRON_CHARCOAL, 0);
  b.addBox(-hw, centerY, 0, thick, hh - thick, depth, IRON_CHARCOAL, 0);
  b.addBox(hw, centerY, 0, thick, hh - thick, depth, IRON_CHARCOAL, 0);

  // Brutalist outer corner blocks (4 x 12 = 48 tris)
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      b.addBox(sx * (hw + 0.16), centerY + sy * (hh + 0.16), 0.12, 0.68, 0.68, 0.92, IRON_DARK, 0);
    }
  }

  // Stepped inner sightline teeth / viewfinder notches (8 x 12 = 96 tris)
  for (const s of [-1, 1]) {
    b.addBox(s * (hw - 0.56), centerY, 0.18, 0.22, 0.12, 0.35, FRAME_EDGE, 0);
    b.addBox(0, centerY + s * (hh - 0.56), 0.18, 0.12, 0.22, 0.35, FRAME_EDGE, 0);
    // Support legs anchoring frame to ground pedestal
    b.addStrut([s * 2.1, 0.0, 0.0], [s * 2.6, centerY - hh, 0.0], 0.45, 0.32, IRON_CHARCOAL, 0);
    b.addStrut([s * 2.9, 0.0, -1.6], [s * 2.5, centerY - hh + 0.5, -0.3], 0.28, 0.18, IRON_DARK, 0);
  }

  // Spinning sodium-orange core prism (#D96B27, partId = 1, 16 tris double crystal)
  b.addOctahedron(0, centerY, 0.0, 0.72, 1.38, 0.72, SODIUM_ORANGE, 1);
  b.addOctahedron(0, centerY, 0.0, 1.05, 0.42, 1.05, SODIUM_ORANGE, 1);

  // Twin shutter plates (parked cleanly near side frame edges when open; slide inward ±1.55m to seal on SEVER)
  b.addBox(-2.65, centerY, 0.25, 1.15, hh - 0.46, 0.14, IRON_DARK, 2);
  b.addBox(2.65, centerY, 0.25, 1.15, hh - 0.46, 0.14, IRON_DARK, 3);

  // Foundation plinth block (12 tris)
  b.addBox(0, 0.22, -0.25, 3.8, 0.28, 2.2, IRON_DARK, 0);

  return b.finish();
}

/** Simple 2-tri unit quad for The Aperture's alpha-blended hairline beam. */
export function buildApertureBeamQuad(): { vertices: Float32Array; indices: Uint16Array } {
  // pos(x in [-0.5, 0.5], z in [0, 1])
  const vertices = new Float32Array([
    -0.5, 0.0, 0.0,
     0.5, 0.0, 0.0,
     0.5, 0.0, 1.0,
    -0.5, 0.0, 1.0,
  ]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  return { vertices, indices };
}
