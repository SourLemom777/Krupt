/**
 * Solitary landmark-bound NPC procedural silhouette (< 1,800 tris total).
 * Elongated draped cloak + hunched mantle + minimal geometric pale mask facing +Z
 * so planar Y-axis rotation via Math.atan2(dx, dz) gazes straight at the player.
 *
 * Packed vertex format: [px, py, pz, nx, ny, nz, swayWeight] (28 bytes/vert).
 */

import type { DisposableResource } from '../core/BabylTypes';

export interface NpcPartGpu extends DisposableResource {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  ibo: WebGLBuffer;
  indexCount: number;
  albedo: [number, number, number];
  emissive: number;
  swayAmp: number;
}

class NpcMeshBuilder {
  private readonly verts: number[] = [];
  private readonly indices: number[] = [];

  private pushVert(
    px: number,
    py: number,
    pz: number,
    nx: number,
    ny: number,
    nz: number,
    swayWeight: number
  ): number {
    const idx = this.verts.length / 7;
    const len = Math.hypot(nx, ny, nz) || 1.0;
    this.verts.push(px, py, pz, nx / len, ny / len, nz / len, swayWeight);
    return idx;
  }

  /** Builds a multi-ring draped prism/robe with angular folds and swayWeight toward hem. */
  addDrapedLathe(
    rings: ReadonlyArray<{ y: number; r: number; sway: number; foldAmp?: number }>,
    segs = 12
  ): void {
    const base = this.verts.length / 7;
    const stride = segs + 1;

    for (let ri = 0; ri < rings.length; ri++) {
      const ring = rings[ri];
      const foldAmp = ring.foldAmp ?? 0.0;
      for (let si = 0; si <= segs; si++) {
        const theta = (si / segs) * Math.PI * 2.0;
        const fold = 1.0 + foldAmp * Math.cos(theta * 3.0 + ri * 0.4);
        const rad = ring.r * fold;
        const px = Math.sin(theta) * rad;
        const pz = Math.cos(theta) * rad;
        // Slight outward flare normal
        const ny = ri < rings.length - 1 ? 0.14 : 0.45;
        this.pushVert(px, ring.y, pz, Math.sin(theta), ny, Math.cos(theta), ring.sway);
      }
    }

    for (let ri = 0; ri < rings.length - 1; ri++) {
      const r0 = base + ri * stride;
      const r1 = base + (ri + 1) * stride;
      for (let si = 0; si < segs; si++) {
        const a = r0 + si;
        const b = a + 1;
        const c = r1 + si;
        const d = c + 1;
        // Outward CCW winding
        this.indices.push(a, b, d, a, d, c);
      }
    }
  }

  addBox(
    cx: number,
    cy: number,
    cz: number,
    sx: number,
    sy: number,
    sz: number,
    swayWeight: number
  ): void {
    const hx = sx * 0.5;
    const hy = sy * 0.5;
    const hz = sz * 0.5;
    const faces: ReadonlyArray<{ n: [number, number, number]; v: ReadonlyArray<[number, number, number]> }> = [
      { n: [0, 0, 1], v: [[cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz]] },
      { n: [0, 0, -1], v: [[cx + hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz - hz], [cx - hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz - hz]] },
      { n: [1, 0, 0], v: [[cx + hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz + hz]] },
      { n: [-1, 0, 0], v: [[cx - hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz + hz], [cx - hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz - hz]] },
      { n: [0, 1, 0], v: [[cx - hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz]] },
      { n: [0, -1, 0], v: [[cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz + hz], [cx - hx, cy - hy, cz + hz]] },
    ];
    for (let i = 0; i < faces.length; i++) {
      const f = faces[i];
      const b = this.verts.length / 7;
      for (let j = 0; j < 4; j++) {
        this.pushVert(f.v[j][0], f.v[j][1], f.v[j][2], f.n[0], f.n[1], f.n[2], swayWeight);
      }
      this.indices.push(b, b + 1, b + 2, b, b + 2, b + 3);
    }
  }

  build(
    gl: WebGL2RenderingContext,
    albedo: [number, number, number],
    emissive: number,
    swayAmp: number
  ): NpcPartGpu {
    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    const ibo = gl.createBuffer();
    if (!vao || !vbo || !ibo) {
      if (vao) gl.deleteVertexArray(vao);
      if (vbo) gl.deleteBuffer(vbo);
      if (ibo) gl.deleteBuffer(ibo);
      throw new Error('Failed to create NPC GPU buffers.');
    }

    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(this.verts), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 28, 24);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(this.indices), gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    return {
      vao,
      vbo,
      ibo,
      indexCount: this.indices.length,
      albedo,
      emissive,
      swayAmp,
      dispose(ctx: WebGL2RenderingContext) {
        ctx.deleteVertexArray(vao);
        ctx.deleteBuffer(vbo);
        ctx.deleteBuffer(ibo);
      },
    };
  }
}

/** Creates elongated weathered cloak + cowl + minimal geometric pale mask (< 450 tris). */
export function createSolitaryNpcMeshes(gl: WebGL2RenderingContext): NpcPartGpu[] {
  const cloak = new NpcMeshBuilder();
  // Tall eerie silhouette ~2.65m height; lower hem carries strongest cloth sway
  cloak.addDrapedLathe(
    [
      { y: -0.04, r: 0.68, sway: 0.95, foldAmp: 0.14 },
      { y: 0.55, r: 0.52, sway: 0.58, foldAmp: 0.11 },
      { y: 1.25, r: 0.39, sway: 0.25, foldAmp: 0.08 },
      { y: 1.88, r: 0.44, sway: 0.08, foldAmp: 0.06 },
      { y: 2.18, r: 0.26, sway: 0.03, foldAmp: 0.03 },
      { y: 2.52, r: 0.22, sway: 0.01, foldAmp: 0.02 },
      { y: 2.72, r: 0.06, sway: 0.0, foldAmp: 0.0 },
    ],
    12
  );
  // Subtle shoulder mantle slab
  cloak.addBox(0, 1.94, -0.04, 0.92, 0.24, 0.52, 0.08);

  // Minimal geometric pale chalk mask facing strictly +Z
  const mask = new NpcMeshBuilder();
  mask.addBox(0, 2.34, 0.19, 0.22, 0.34, 0.08, 0.0);
  // Oxidized rust brow band
  const band = new NpcMeshBuilder();
  band.addBox(0, 2.40, 0.235, 0.20, 0.038, 0.025, 0.0);
  band.addBox(0, 2.24, 0.235, 0.035, 0.14, 0.025, 0.0);

  return [
    cloak.build(gl, [0.055, 0.058, 0.064], 0.0, 0.095),
    mask.build(gl, [0.80, 0.77, 0.71], 0.08, 0.0),
    band.build(gl, [0.46, 0.11, 0.055], 0.24, 0.0),
  ];
}
