/**
 * Procedural opaque foliage base meshes & Mirror Flats plane (Stage 2 Blueprint §1 & §4).
 *
 * ZERO alpha-testing / ZERO discard — all blades are opaque 3–5 triangle tapered ribbons
 * with per-vertex `localY` in [0, 1] for root darkening, wind sway weight, and SSS.
 * Packed vertex format: [px, py, pz, nx, ny, nz, localY] (7 floats = 28 bytes/vert).
 */

import type { DisposableResource } from '../core/BabylTypes';

export const FOLIAGE_VERTEX_STRIDE_FLOATS = 7;
export const FOLIAGE_VERTEX_STRIDE_BYTES = FOLIAGE_VERTEX_STRIDE_FLOATS * 4;

export interface FoliageTemplateData {
  vertices: Float32Array;
  indices: Uint16Array;
  indexCount: number;
}

class FoliageMeshBuilder {
  private readonly verts: number[] = [];
  private readonly indices: number[] = [];

  private pushVert(
    px: number,
    py: number,
    pz: number,
    nx: number,
    ny: number,
    nz: number,
    localY: number
  ): number {
    const idx = this.verts.length / FOLIAGE_VERTEX_STRIDE_FLOATS;
    const len = Math.hypot(nx, ny, nz) || 1.0;
    this.verts.push(px, py, pz, nx / len, ny / len, nz / len, localY);
    return idx;
  }

  /**
   * Adds a single 3-triangle opaque tapered reed ribbon (zero alpha-test).
   * Root sits at y = 0.0 (localY = 0), mid bend at ~0.58 height, sharp tip at localY = 1.0.
   */
  addTaperedBlade(
    baseX: number,
    baseZ: number,
    yaw: number,
    height: number,
    halfWidth: number,
    lean: number
  ): void {
    const cx = Math.cos(yaw);
    const sx = Math.sin(yaw);
    // Lateral direction across blade width
    const rx = cx;
    const rz = -sx;
    // Outward lean/normal direction
    const fx = sx;
    const fz = cx;

    const midY = height * 0.56;
    const midLean = lean * 0.36;
    const midW = halfWidth * 0.62;

    const bL = this.pushVert(
      baseX - rx * halfWidth, 0.0, baseZ - rz * halfWidth,
      fx, 0.22, fz, 0.0
    );
    const bR = this.pushVert(
      baseX + rx * halfWidth, 0.0, baseZ + rz * halfWidth,
      fx, 0.22, fz, 0.0
    );
    const mL = this.pushVert(
      baseX - rx * midW + fx * midLean, midY, baseZ - rz * midW + fz * midLean,
      fx, 0.36, fz, 0.56
    );
    const mR = this.pushVert(
      baseX + rx * midW + fx * midLean, midY, baseZ + rz * midW + fz * midLean,
      fx, 0.36, fz, 0.56
    );
    const tip = this.pushVert(
      baseX + fx * lean, height, baseZ + fz * lean,
      fx, 0.55, fz, 1.0
    );

    // 3 triangles total (bottom quad + upper tapered triangle)
    this.indices.push(bL, bR, mR, bL, mR, mL, mL, mR, tip);
  }

  /**
   * Adds an oriented angular branch prism segment for 45°/90° fractal skeleton trees.
   */
  addBranchSegment(
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
    r0: number,
    r1: number,
    maxHeight: number
  ): void {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const dz = z1 - z0;
    const len = Math.hypot(dx, dy, dz) || 1.0;
    const ux = dx / len;
    const uy = dy / len;
    const uz = dz / len;

    // Pick stable orthogonal basis
    let ax = Math.abs(uy) < 0.9 ? 0 : 1;
    let ay = Math.abs(uy) < 0.9 ? 1 : 0;
    let az = 0;

    // s = normalize(u x a)
    let sx = uy * az - uz * ay;
    let sy = uz * ax - ux * az;
    let sz = ux * ay - uy * ax;
    const sLen = Math.hypot(sx, sy, sz) || 1.0;
    sx /= sLen;
    sy /= sLen;
    sz /= sLen;

    // t = u x s
    const tx = uy * sz - uz * sy;
    const ty = uz * sx - ux * sz;
    const tz = ux * sy - uy * sx;

    const dirs: ReadonlyArray<[number, number]> = [
      [1, 1],
      [-1, 1],
      [-1, -1],
      [1, -1],
    ];

    const ly0 = Math.max(0, Math.min(1, y0 / maxHeight));
    const ly1 = Math.max(0, Math.min(1, y1 / maxHeight));

    // 4-sided faceted angular concrete/bone prism (crisp flat normals)
    for (let i = 0; i < 4; i++) {
      const [da0, db0] = dirs[i];
      const [da1, db1] = dirs[(i + 1) % 4];
      const nA = (da0 + da1) * 0.5;
      const nB = (db0 + db1) * 0.5;
      const nx = sx * nA + tx * nB;
      const ny = sy * nA + ty * nB;
      const nz = sz * nA + tz * nB;

      const p0x = x0 + (sx * da0 + tx * db0) * r0;
      const p0y = y0 + (sy * da0 + ty * db0) * r0;
      const p0z = z0 + (sz * da0 + tz * db0) * r0;

      const p1x = x0 + (sx * da1 + tx * db1) * r0;
      const p1y = y0 + (sy * da1 + ty * db1) * r0;
      const p1z = z0 + (sz * da1 + tz * db1) * r0;

      const p2x = x1 + (sx * da1 + tx * db1) * r1;
      const p2y = y1 + (sy * da1 + ty * db1) * r1;
      const p2z = z1 + (sz * da1 + tz * db1) * r1;

      const p3x = x1 + (sx * da0 + tx * db0) * r1;
      const p3y = y1 + (sy * da0 + ty * db0) * r1;
      const p3z = z1 + (sz * da0 + tz * db0) * r1;

      const i0 = this.pushVert(p0x, p0y, p0z, nx, ny, nz, ly0);
      const i1 = this.pushVert(p1x, p1y, p1z, nx, ny, nz, ly0);
      const i2 = this.pushVert(p2x, p2y, p2z, nx, ny, nz, ly1);
      const i3 = this.pushVert(p3x, p3y, p3z, nx, ny, nz, ly1);
      this.indices.push(i0, i1, i2, i0, i2, i3);
    }
  }

  build(): FoliageTemplateData {
    const vCount = this.verts.length / FOLIAGE_VERTEX_STRIDE_FLOATS;
    if (vCount >= 65535) {
      throw new Error(`Foliage template exceeded Uint16Array cap: ${vCount}`);
    }
    return {
      vertices: new Float32Array(this.verts),
      indices: new Uint16Array(this.indices),
      indexCount: this.indices.length,
    };
  }
}

/** Opaque sweeping reed clump: 7 tapered 3-triangle blades fanning cleanly from Mirror Flats. */
export function createReedClumpTemplate(): FoliageTemplateData {
  const b = new FoliageMeshBuilder();
  const specs: ReadonlyArray<[number, number, number, number, number, number]> = [
    // [bx, bz, yaw, height, halfWidth, lean]
    [0.0, 0.0, 0.25, 1.95, 0.11, 0.42],
    [0.32, 0.18, 1.48, 1.55, 0.095, 0.34],
    [-0.28, 0.24, 2.75, 1.72, 0.105, 0.38],
    [0.14, -0.34, 4.02, 1.42, 0.09, 0.29],
    [-0.36, -0.18, 5.18, 1.88, 0.105, 0.45],
    [0.62, -0.06, 0.85, 1.38, 0.09, 0.33],
    [-0.58, 0.09, 3.45, 1.28, 0.088, 0.28],
  ];
  for (let i = 0; i < specs.length; i++) {
    const s = specs[i];
    b.addTaperedBlade(s[0], s[1], s[2], s[3], s[4], s[5]);
  }
  return b.build();
}

/**
 * 4 distinct angular fractal tree archetypes (cantilever monolith, wind-sheared leaner,
 * twin-spire fork, weathered gnarl) paired with dark bark tones (#2E2927..#564E4A).
 */
export function createSkeletonTreeArchetypes(): [
  FoliageTemplateData,
  FoliageTemplateData,
  FoliageTemplateData,
  FoliageTemplateData,
] {
  // Archetype 0: Stark 45°/90° orthogonal cantilever monolith
  const buildCantilever = (): FoliageTemplateData => {
    const b = new FoliageMeshBuilder();
    const maxH = 12.5;
    const grow = (
      x: number, y: number, z: number,
      dx: number, dy: number, dz: number,
      len: number, radius: number, depth: number, axisFlag: number
    ): void => {
      const x1 = x + dx * len;
      const y1 = y + dy * len;
      const z1 = z + dz * len;
      const r1 = radius * 0.62;
      b.addBranchSegment(x, y, z, x1, y1, z1, radius, r1, maxH);
      if (depth <= 0) return;
      const invSqrt2 = Math.SQRT1_2;
      const nextLen = len * 0.72;
      if (axisFlag === 0) {
        grow(x1, y1, z1, invSqrt2, invSqrt2, 0, nextLen, r1, depth - 1, 1);
        grow(x1, y1, z1, -invSqrt2, invSqrt2, 0, nextLen * 0.82, r1 * 0.85, depth - 1, 1);
        if (depth === 2) {
          grow(x1, y1, z1, 1.0, 0.0, 0.0, nextLen * 0.68, r1 * 0.65, 0, 1);
        }
      } else {
        grow(x1, y1, z1, 0, invSqrt2, invSqrt2, nextLen, r1, depth - 1, 0);
        grow(x1, y1, z1, 0, invSqrt2, -invSqrt2, nextLen * 0.84, r1 * 0.85, depth - 1, 0);
      }
    };
    grow(0, 0, 0, 0, 1, 0, 4.1, 0.34, 3, 0);
    return b.build();
  };

  // Archetype 1: Wind-sheared asymmetric leaner (30°/60° swept boughs)
  const buildLeaner = (): FoliageTemplateData => {
    const b = new FoliageMeshBuilder();
    const maxH = 11.2;
    const normGrow = (
      x: number, y: number, z: number,
      dx: number, dy: number, dz: number,
      len: number, radius: number, depth: number
    ): void => {
      const l = Math.hypot(dx, dy, dz) || 1;
      const nx = dx / l, ny = dy / l, nz = dz / l;
      const x1 = x + nx * len;
      const y1 = y + ny * len;
      const z1 = z + nz * len;
      const r1 = radius * 0.6;
      b.addBranchSegment(x, y, z, x1, y1, z1, radius, r1, maxH);
      if (depth <= 0) return;
      normGrow(x1, y1, z1, nx + 0.58, ny + 0.52, nz + 0.24, len * 0.74, r1, depth - 1);
      normGrow(x1, y1, z1, nx + 0.25, ny + 0.78, nz - 0.52, len * 0.66, r1 * 0.82, depth - 1);
    };
    normGrow(0, 0, 0, 0.28, 0.96, 0.08, 4.4, 0.32, 3);
    return b.build();
  };

  // Archetype 2: Tall narrow twin-spire fork (steep 24° upward blades)
  const buildTwinSpire = (): FoliageTemplateData => {
    const b = new FoliageMeshBuilder();
    const maxH = 15.0;
    const spire = (
      x: number, y: number, z: number,
      dx: number, dy: number, dz: number,
      len: number, radius: number, depth: number
    ): void => {
      const l = Math.hypot(dx, dy, dz) || 1;
      const nx = dx / l, ny = dy / l, nz = dz / l;
      const x1 = x + nx * len;
      const y1 = y + ny * len;
      const z1 = z + nz * len;
      const r1 = radius * 0.64;
      b.addBranchSegment(x, y, z, x1, y1, z1, radius, r1, maxH);
      if (depth <= 0) return;
      spire(x1, y1, z1, nx * 0.65 + 0.36, 0.92, nz * 0.65 + 0.14, len * 0.78, r1, depth - 1);
      spire(x1, y1, z1, nx * 0.65 - 0.36, 0.88, nz * 0.65 - 0.16, len * 0.72, r1 * 0.86, depth - 1);
    };
    b.addBranchSegment(0, 0, 0, 0, 2.2, 0, 0.36, 0.28, maxH);
    spire(0, 2.2, 0, 0.22, 0.97, 0.08, 4.2, 0.22, 3);
    spire(0, 2.2, 0, -0.24, 0.96, -0.1, 3.6, 0.19, 2);
    return b.build();
  };

  // Archetype 3: Low weathered gnarl with wide 55°/78° stepped branches
  const buildGnarl = (): FoliageTemplateData => {
    const b = new FoliageMeshBuilder();
    const maxH = 8.4;
    const branch = (
      x: number, y: number, z: number,
      dx: number, dy: number, dz: number,
      len: number, radius: number, depth: number, yawBias: number
    ): void => {
      const l = Math.hypot(dx, dy, dz) || 1;
      const nx = dx / l, ny = dy / l, nz = dz / l;
      const x1 = x + nx * len;
      const y1 = y + ny * len;
      const z1 = z + nz * len;
      const r1 = radius * 0.58;
      b.addBranchSegment(x, y, z, x1, y1, z1, radius, r1, maxH);
      if (depth <= 0) return;
      const c = Math.cos(yawBias);
      const s = Math.sin(yawBias);
      branch(x1, y1, z1, c * 0.82, 0.56, s * 0.82, len * 0.7, r1, depth - 1, yawBias + 1.05);
      branch(x1, y1, z1, -c * 0.76, 0.42, -s * 0.76, len * 0.64, r1 * 0.8, depth - 1, yawBias - 0.95);
    };
    b.addBranchSegment(0, 0, 0, 0.15, 2.4, -0.1, 0.42, 0.3, maxH);
    branch(0.15, 2.4, -0.1, 0.72, 0.68, 0.14, 2.9, 0.23, 2, 0.4);
    branch(0.15, 2.4, -0.1, -0.68, 0.62, 0.38, 2.6, 0.21, 2, 2.1);
    branch(0.15, 2.4, -0.1, 0.08, 0.88, -0.46, 2.3, 0.18, 2, 3.8);
    return b.build();
  };

  return [buildCantilever(), buildLeaner(), buildTwinSpire(), buildGnarl()];
}

/** Oversized fossilized stalk framing 40-foot brutalist doorways (6.8m segmented pale spire). */
export function createFossilStalkTemplate(): FoliageTemplateData {
  const b = new FoliageMeshBuilder();
  const maxH = 7.2;
  b.addBranchSegment(0, 0, 0, 0.25, 2.2, 0.1, 0.26, 0.2, maxH);
  b.addBranchSegment(0.25, 2.2, 0.1, 0.58, 4.5, 0.26, 0.2, 0.13, maxH);
  b.addBranchSegment(0.58, 4.5, 0.26, 0.92, 6.8, 0.42, 0.13, 0.04, maxH);
  // Two brittle angular offshoot ribs
  b.addBranchSegment(0.25, 2.2, 0.1, -0.82, 3.25, 0.12, 0.11, 0.035, maxH);
  b.addBranchSegment(0.58, 4.5, 0.26, 1.55, 5.45, 0.32, 0.085, 0.025, maxH);
  return b.build();
}

/** Stage 3 Mirror Salt crystal cluster (< 120 tris, pale faceted prisms rising from wet rims). */
export function createMirrorSaltTemplate(): FoliageTemplateData {
  const b = new FoliageMeshBuilder();
  const maxH = 1.05;
  b.addBranchSegment(0, 0, 0, 0.08, 0.92, 0.04, 0.18, 0.03, maxH);
  b.addBranchSegment(-0.18, 0, 0.1, -0.34, 0.62, 0.18, 0.13, 0.025, maxH);
  b.addBranchSegment(0.16, 0, -0.14, 0.36, 0.54, -0.26, 0.12, 0.025, maxH);
  b.addBranchSegment(0.05, 0, 0.18, 0.12, 0.44, 0.34, 0.1, 0.02, maxH);
  b.addBranchSegment(-0.12, 0, -0.16, -0.22, 0.38, -0.28, 0.09, 0.02, maxH);
  return b.build();
}

/** Stage 3 Ash Resin nodule cluster (< 120 tris, muted pale teardrop beads near dead trees). */
export function createAshResinTemplate(): FoliageTemplateData {
  const b = new FoliageMeshBuilder();
  const maxH = 0.85;
  b.addBranchSegment(0, 0, 0, 0.0, 0.36, 0.0, 0.22, 0.3, maxH);
  b.addBranchSegment(0, 0.36, 0, 0.0, 0.68, 0.0, 0.3, 0.07, maxH);
  b.addBranchSegment(0.24, 0, 0.14, 0.32, 0.26, 0.18, 0.14, 0.19, maxH);
  b.addBranchSegment(0.32, 0.26, 0.18, 0.35, 0.46, 0.2, 0.19, 0.05, maxH);
  b.addBranchSegment(-0.22, 0, -0.12, -0.26, 0.22, -0.14, 0.12, 0.16, maxH);
  b.addBranchSegment(-0.26, 0.22, -0.14, -0.28, 0.4, -0.15, 0.16, 0.04, maxH);
  return b.build();
}

/** Stage 3 Basalt Shard vertical spires (< 120 tris, angular obsidian-chalk monolith splinters). */
export function createBasaltShardTemplate(): FoliageTemplateData {
  const b = new FoliageMeshBuilder();
  const maxH = 1.65;
  b.addBranchSegment(0, 0, 0, 0.04, 1.58, 0.02, 0.16, 0.025, maxH);
  b.addBranchSegment(-0.2, 0, 0.06, -0.28, 1.08, 0.1, 0.12, 0.02, maxH);
  b.addBranchSegment(0.2, 0, -0.08, 0.3, 0.88, -0.12, 0.11, 0.02, maxH);
  return b.build();
}

/**
 * Drifting pale mote cluster (3 tiny faceted octahedra per resource node).
 * Shares the resource node's DYNAMIC_DRAW instance VBO — zero extra GPU instance buffers!
 * Encodes mote index (0.0, 0.5, 1.0) in the localY vertex attribute for phase offset.
 */
export function createResourceMoteTemplate(): FoliageTemplateData {
  const verts: number[] = [];
  const indices: number[] = [];

  const pushVert = (px: number, py: number, pz: number, motePhase: number): number => {
    const idx = verts.length / FOLIAGE_VERTEX_STRIDE_FLOATS;
    verts.push(px, py, pz, 0, 1, 0, motePhase);
    return idx;
  };

  // 3 tiny diamond motes centered at origin; shader lifts & orbits each by motePhase
  const motePhases = [0.0, 0.5, 1.0];
  const r = 0.055;
  for (let m = 0; m < motePhases.length; m++) {
    const p = motePhases[m];
    const top = pushVert(0, r * 1.4, 0, p);
    const bot = pushVert(0, -r * 1.4, 0, p);
    const px = pushVert(r, 0, 0, p);
    const nx = pushVert(-r, 0, 0, p);
    const pz = pushVert(0, 0, r, p);
    const nz = pushVert(0, 0, -r, p);
    indices.push(
      top, pz, px,
      top, px, nz,
      top, nz, nx,
      top, nx, pz,
      bot, px, pz,
      bot, nz, px,
      bot, nx, nz,
      bot, pz, nx
    );
  }

  return {
    vertices: new Float32Array(verts),
    indices: new Uint16Array(indices),
    indexCount: indices.length,
  };
}

export interface SharedFoliageGpu extends DisposableResource {
  vbo: WebGLBuffer;
  ibo: WebGLBuffer;
  indexCount: number;
}

export function uploadFoliageTemplate(
  gl: WebGL2RenderingContext,
  data: FoliageTemplateData
): SharedFoliageGpu {
  const vbo = gl.createBuffer();
  const ibo = gl.createBuffer();
  if (!vbo || !ibo) {
    if (vbo) gl.deleteBuffer(vbo);
    if (ibo) gl.deleteBuffer(ibo);
    throw new Error('Failed to create shared foliage template GPU buffers.');
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, data.vertices, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data.indices, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);

  return {
    vbo,
    ibo,
    indexCount: data.indexCount,
    dispose(ctx: WebGL2RenderingContext) {
      ctx.deleteBuffer(vbo);
      ctx.deleteBuffer(ibo);
    },
  };
}

export interface WaterPlaneGpu extends DisposableResource {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  ibo: WebGLBuffer;
  indexCount: number;
}

/** Flat Mirror Flats water plane positioned at y = 0.0 following floating origin chunks. */
export function createWaterPlaneMesh(gl: WebGL2RenderingContext, halfSize = 520, segs = 24): WaterPlaneGpu {
  const verts: number[] = [];
  const indices: number[] = [];
  const step = (halfSize * 2) / segs;

  for (let z = 0; z <= segs; z++) {
    for (let x = 0; x <= segs; x++) {
      verts.push(-halfSize + x * step, 0.008, -halfSize + z * step);
    }
  }
  const stride = segs + 1;
  for (let z = 0; z < segs; z++) {
    for (let x = 0; x < segs; x++) {
      const a = z * stride + x;
      const b = a + 1;
      const c = (z + 1) * stride + x;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  const ibo = gl.createBuffer();
  if (!vao || !vbo || !ibo) {
    if (vao) gl.deleteVertexArray(vao);
    if (vbo) gl.deleteBuffer(vbo);
    if (ibo) gl.deleteBuffer(ibo);
    throw new Error('Failed to create Mirror Flats water plane buffers.');
  }

  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  return {
    vao,
    vbo,
    ibo,
    indexCount: indices.length,
    dispose(ctx: WebGL2RenderingContext) {
      ctx.deleteVertexArray(vao);
      ctx.deleteBuffer(vbo);
      ctx.deleteBuffer(ibo);
    },
  };
}
