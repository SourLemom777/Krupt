import {
  DOORWAY_HEIGHT_METERS,
  DOORWAY_WIDTH_METERS,
} from '../shared/dreamMath';
import type { GpuMesh } from '../core/BabylTypes';
export type { GpuMesh };

class MeshBuilder {
  private readonly positions: number[] = [];
  private readonly normals: number[] = [];
  private readonly indices: number[] = [];

  addBox(
    cx: number,
    cy: number,
    cz: number,
    sx: number,
    sy: number,
    sz: number
  ): void {
    const hx = sx * 0.5;
    const hy = sy * 0.5;
    const hz = sz * 0.5;

    const faces: Array<{
      n: [number, number, number];
      v: [
        [number, number, number],
        [number, number, number],
        [number, number, number],
        [number, number, number],
      ];
    }> = [
      {
        n: [0, 0, 1],
        v: [
          [cx - hx, cy - hy, cz + hz],
          [cx + hx, cy - hy, cz + hz],
          [cx + hx, cy + hy, cz + hz],
          [cx - hx, cy + hy, cz + hz],
        ],
      },
      {
        n: [0, 0, -1],
        v: [
          [cx + hx, cy - hy, cz - hz],
          [cx - hx, cy - hy, cz - hz],
          [cx - hx, cy + hy, cz - hz],
          [cx + hx, cy + hy, cz - hz],
        ],
      },
      {
        n: [1, 0, 0],
        v: [
          [cx + hx, cy - hy, cz + hz],
          [cx + hx, cy - hy, cz - hz],
          [cx + hx, cy + hy, cz - hz],
          [cx + hx, cy + hy, cz + hz],
        ],
      },
      {
        n: [-1, 0, 0],
        v: [
          [cx - hx, cy - hy, cz - hz],
          [cx - hx, cy - hy, cz + hz],
          [cx - hx, cy + hy, cz + hz],
          [cx - hx, cy + hy, cz - hz],
        ],
      },
      {
        n: [0, 1, 0],
        v: [
          [cx - hx, cy + hy, cz + hz],
          [cx + hx, cy + hy, cz + hz],
          [cx + hx, cy + hy, cz - hz],
          [cx - hx, cy + hy, cz - hz],
        ],
      },
      {
        n: [0, -1, 0],
        v: [
          [cx - hx, cy - hy, cz - hz],
          [cx + hx, cy - hy, cz - hz],
          [cx + hx, cy - hy, cz + hz],
          [cx - hx, cy - hy, cz + hz],
        ],
      },
    ];

    for (let i = 0; i < faces.length; i++) {
      const f = faces[i];
      const base = this.positions.length / 3;
      for (let j = 0; j < 4; j++) {
        this.positions.push(f.v[j][0], f.v[j][1], f.v[j][2]);
        this.normals.push(f.n[0], f.n[1], f.n[2]);
      }
      this.indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
  }

  build(
    gl: WebGL2RenderingContext,
    albedo: [number, number, number],
    edgeHighlight: number,
    emissive = 0.0,
    castReflection = false
  ): GpuMesh {
    const vertCount = this.positions.length / 3;
    if (vertCount >= 65535) {
      throw new Error(`Procedural mesh exceeded Uint16Array limit: ${vertCount}`);
    }
    const interleaved = new Float32Array(vertCount * 6);
    for (let i = 0; i < vertCount; i++) {
      interleaved[i * 6] = this.positions[i * 3];
      interleaved[i * 6 + 1] = this.positions[i * 3 + 1];
      interleaved[i * 6 + 2] = this.positions[i * 3 + 2];
      interleaved[i * 6 + 3] = this.normals[i * 3];
      interleaved[i * 6 + 4] = this.normals[i * 3 + 1];
      interleaved[i * 6 + 5] = this.normals[i * 3 + 2];
    }
    const idxArray = new Uint16Array(this.indices);

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    const ibo = gl.createBuffer();
    if (!vao || !vbo || !ibo) {
      if (vao) gl.deleteVertexArray(vao);
      if (vbo) gl.deleteBuffer(vbo);
      if (ibo) gl.deleteBuffer(ibo);
      throw new Error('Failed to create procedural WebGL2 mesh buffers.');
    }

    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, interleaved, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxArray, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    return {
      vao,
      vbo,
      ibo,
      indexCount: idxArray.length,
      albedo,
      edgeHighlight,
      emissive,
      castReflection,
      dispose(ctx: WebGL2RenderingContext) {
        ctx.deleteVertexArray(vao);
        ctx.deleteBuffer(vbo);
        ctx.deleteBuffer(ibo);
      },
    };
  }
}

/**
 * 40-foot brutalist doorway landmark with petrol-slate concrete massing,
 * bleached chalk inner reveals, and rare oxidized rust (#8C3B2B) structural framing.
 */
export function createDoorwayMeshes(gl: WebGL2RenderingContext): GpuMesh[] {
  const halfDoorW = DOORWAY_WIDTH_METERS * 0.5;
  const doorH = DOORWAY_HEIGHT_METERS;
  const pierW = 9.4;
  const pierH = 22.8;
  const pierD = 6.2;
  const pierCenterX = halfDoorW + pierW * 0.5;
  const lintelBottom = doorH + 0.8;
  const lintelH = 7.4;

  const mainBody = new MeshBuilder();
  mainBody.addBox(0, -1.35, 0, 30.0, 3.1, 13.0);
  mainBody.addBox(0, 0.45, 0, 26.8, 0.7, 10.6);
  mainBody.addBox(-pierCenterX, pierH * 0.5 + 0.2, 0, pierW, pierH, pierD);
  mainBody.addBox(pierCenterX, pierH * 0.5 + 0.2, 0, pierW, pierH, pierD);
  mainBody.addBox(-(halfDoorW + pierW + 1.25), 14.5 * 0.5 + 0.2, -1.2, 2.5, 14.5, 8.6);
  mainBody.addBox(halfDoorW + pierW + 1.25, 14.5 * 0.5 + 0.2, -1.2, 2.5, 14.5, 8.6);
  mainBody.addBox(0, lintelBottom + lintelH * 0.5, 0.35, 29.2, lintelH, 7.2);
  mainBody.addBox(0, lintelBottom + lintelH + 1.4, -0.25, 22.4, 2.8, 5.2);

  // Bleached chalk-concrete threshold & jambs
  const innerTrim = new MeshBuilder();
  innerTrim.addBox(0, 0.78, 0, DOORWAY_WIDTH_METERS + 1.2, 0.22, 6.8);
  innerTrim.addBox(-halfDoorW - 0.18, 0.8 + doorH * 0.5, 0, 0.36, doorH, 5.6);
  innerTrim.addBox(halfDoorW + 0.18, 0.8 + doorH * 0.5, 0, 0.36, doorH, 5.6);
  innerTrim.addBox(0, lintelBottom + 0.12, 0, DOORWAY_WIDTH_METERS + 0.8, 0.24, 5.8);

  // Oxidized Rust Accent (#8C3B2B linear ≈ [0.26, 0.045, 0.024]) decaying steel frame bands
  const rustTrim = new MeshBuilder();
  rustTrim.addBox(-halfDoorW - 0.42, 0.8 + doorH * 0.5, 2.82, 0.32, doorH + 0.5, 0.32);
  rustTrim.addBox(halfDoorW + 0.42, 0.8 + doorH * 0.5, 2.82, 0.32, doorH + 0.5, 0.32);
  rustTrim.addBox(0, lintelBottom + 0.42, 3.85, DOORWAY_WIDTH_METERS + 2.4, 0.55, 0.35);
  rustTrim.addBox(-halfDoorW - 0.42, 0.8 + doorH * 0.5, -2.82, 0.32, doorH + 0.5, 0.32);
  rustTrim.addBox(halfDoorW + 0.42, 0.8 + doorH * 0.5, -2.82, 0.32, doorH + 0.5, 0.32);

  // Flanking low concrete stelae for sweeping horizontal silhouette
  const sideStelae = new MeshBuilder();
  sideStelae.addBox(-24.0, 2.8, -1.4, 1.8, 7.6, 3.2);
  sideStelae.addBox(24.0, 4.1, -1.4, 1.8, 10.2, 3.2);

  return [
    mainBody.build(gl, [0.055, 0.062, 0.075], 0.42, 0.0, true),
    innerTrim.build(gl, [0.68, 0.65, 0.60], 0.48, 0.04, true),
    rustTrim.build(gl, [0.34, 0.072, 0.038], 0.45, 0.14, true),
    sideStelae.build(gl, [0.085, 0.095, 0.11], 0.35, 0.0, true),
  ];
}

/**
 * Resonance Monolith landmark: twin split brutalist obelisk blades framing
 * a suspended oxidized-rust energy core that rotates the coupled 3-stop sun cycle.
 */
export function createResonanceMonolithMeshes(gl: WebGL2RenderingContext): GpuMesh[] {
  const blades = new MeshBuilder();
  // Anchored stepped plinth
  blades.addBox(0, -1.0, 0, 15.6, 2.4, 15.6);
  blades.addBox(0, 0.5, 0, 14.0, 1.0, 14.0);
  // Twin soaring split obelisk slabs
  blades.addBox(-2.55, 11.4, 0, 2.6, 22.8, 3.6);
  blades.addBox(2.55, 11.4, 0, 2.6, 22.8, 3.6);
  // Crown cantilever tie-bars
  blades.addBox(-2.55, 23.2, -0.45, 2.1, 2.6, 5.2);
  blades.addBox(2.55, 23.2, -0.45, 2.1, 2.6, 5.2);

  const chalkInlay = new MeshBuilder();
  chalkInlay.addBox(0, 1.04, 0, 8.2, 0.14, 8.2);
  chalkInlay.addBox(-1.18, 10.5, 0, 0.16, 17.5, 2.0);
  chalkInlay.addBox(1.18, 10.5, 0, 0.16, 17.5, 2.0);

  // Glowing oxidized rust resonance core (#8C3B2B boosted with restrained emissive)
  const rustCore = new MeshBuilder();
  rustCore.addBox(0, 8.8, 0, 0.95, 10.8, 0.95);
  rustCore.addBox(0, 16.2, 0, 1.55, 1.55, 1.55);
  rustCore.addBox(0, 1.95, 0, 2.4, 0.45, 2.4);

  return [
    blades.build(gl, [0.052, 0.06, 0.074], 0.44, 0.0, true),
    chalkInlay.build(gl, [0.68, 0.65, 0.6], 0.5, 0.04, true),
    rustCore.build(gl, [0.58, 0.135, 0.072], 0.25, 0.85, true),
  ];
}
