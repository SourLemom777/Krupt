/**
 * Pure procedural geometry builders for Stage 1 Common Fauna (Babyl Engine).
 *
 * - Salt-Skitter (~48 tris): charcoal geometric tripod (#1E2229) carrying jagged pale
 *   Mirror Salt chunk (#E2DDD2). Vertex layout: pos(3) + normal(3) + color(3) + partId(1) = 40B.
 *   partId: 0 = body carapace, 1..3 = legs (6 Hz stop-motion), 4 = carried Mirror Salt chunk.
 * - Folded Drifter (4 tris/kite): bleached-bone diamond (#DCD8D0) with subtle crease shading.
 *   partId: 0 = left wing, 1 = right wing (5 Hz quantized hinge flap, snaps flat on alert).
 *
 * Zero WebGL dependency so triangle budgets and attributes are unit-testable directly in Node.
 */

export const FAUNA_VERT_FLOATS = 10;
export const FAUNA_VERT_BYTES = FAUNA_VERT_FLOATS * 4;

export interface FaunaMeshData {
  vertices: Float32Array;
  indices: Uint16Array;
  vertexCount: number;
  triangleCount: number;
}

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

const CHARCOAL = hexLin('#1E2229');
const SALT_PALE = hexLin('#E2DDD2');
const DRIFTER_BONE = hexLin('#DCD8D0');
const DRIFTER_CREASE = hexLin('#A8A296');

class FaunaBuilder {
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

  /** Adds a crisp 4-sided faceted pyramid/crystal prism (8 tris). */
  addOctahedron(cx: number, cy: number, cz: number, rx: number, ry: number, rz: number, col: Vec3, partId: number): void {
    const top: Vec3 = [cx, cy + ry, cz];
    const bot: Vec3 = [cx, cy - ry * 0.72, cz];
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

  /** Adds a tapered 3-sided tripod leg (6 tris). */
  addTripodLeg(hip: Vec3, foot: Vec3, baseRadius: number, col: Vec3, partId: number): void {
    const angle = Math.atan2(hip[0], hip[2]);
    const rx = Math.cos(angle) * baseRadius;
    const rz = -Math.sin(angle) * baseRadius;
    const fx = Math.sin(angle) * baseRadius * 0.85;
    const fz = Math.cos(angle) * baseRadius * 0.85;

    const h0: Vec3 = [hip[0] + rx, hip[1], hip[2] + rz];
    const h1: Vec3 = [hip[0] - rx * 0.5 + fx, hip[1] + baseRadius * 0.4, hip[2] - rz * 0.5 + fz];
    const h2: Vec3 = [hip[0] - rx * 0.5 - fx, hip[1] + baseRadius * 0.4, hip[2] - rz * 0.5 - fz];

    this.pushTri(h0, h1, foot, col, partId);
    this.pushTri(h1, h2, foot, col, partId);
    this.pushTri(h2, h0, foot, col, partId);
    this.pushTri(h0, h2, h1, col, partId);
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
 * Salt-Skitter mesh (~28-48 tris budget — exact 44 tris):
 *   - Sculpted charcoal carapace core (8 tris)
 *   - 3 articulated geometric tripod legs (12 tris, partId 1..3)
 *   - Carried jagged pale Mirror Salt chunk on top (24 tris total with twin shards, partId 4)
 */
export function buildSaltSkitterGeometry(): FaunaMeshData {
  const b = new FaunaBuilder();

  // Body carapace (low faceted polyhedron)
  b.addOctahedron(0, 0.28, 0, 0.28, 0.22, 0.30, CHARCOAL, 0);

  // Three symmetric tripod legs (120° apart)
  for (let i = 0; i < 3; i++) {
    const ang = (i / 3) * Math.PI * 2.0;
    const sx = Math.sin(ang);
    const cz = Math.cos(ang);
    const hip: Vec3 = [sx * 0.16, 0.28, cz * 0.16];
    const foot: Vec3 = [sx * 0.54, 0.0, cz * 0.54];
    b.addTripodLeg(hip, foot, 0.065, CHARCOAL, 1 + i);
  }

  // Jagged pale Mirror Salt crystal load (partId = 4, scales to 0 once shed)
  b.addOctahedron(0.02, 0.50, -0.02, 0.17, 0.21, 0.15, SALT_PALE, 4);
  b.addOctahedron(-0.11, 0.44, 0.09, 0.09, 0.13, 0.10, SALT_PALE, 4);
  b.addOctahedron(0.11, 0.43, 0.06, 0.08, 0.12, 0.09, DRIFTER_BONE, 4);

  return b.finish();
}

/**
 * Folded Drifter mesh (strictly 4 tris per kite):
 *   - Left wing (2 tris, partId = 0)
 *   - Right wing (2 tris, partId = 1)
 * Double-sided rendered with cullFace=false for crisp silhouette at every altitude angle.
 */
export function buildFoldedDrifterGeometry(): FaunaMeshData {
  const b = new FaunaBuilder();

  const nose: Vec3 = [0, 0.0, 0.72];
  const tail: Vec3 = [0, 0.0, -0.88];
  const spine: Vec3 = [0, 0.06, -0.06];
  const tipL: Vec3 = [1.05, 0.0, -0.04];
  const tipR: Vec3 = [-1.05, 0.0, -0.04];

  // Left wing (partId = 0)
  b.pushTri(nose, tipL, spine, DRIFTER_BONE, 0);
  b.pushTri(spine, tipL, tail, DRIFTER_CREASE, 0);

  // Right wing (partId = 1)
  b.pushTri(nose, spine, tipR, DRIFTER_BONE, 1);
  b.pushTri(spine, tail, tipR, DRIFTER_CREASE, 1);

  return b.finish();
}
