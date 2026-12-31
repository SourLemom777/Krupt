/**
 * Stage 3B RelicRenderer:
 * - Floating rotating geometric Relic carried behind the player's shoulder during Delivery / Retrieval
 * - Lost Relic hovering over Voronoi amphitheater crater sites before pickup
 * - Single-draw-call instanced causeway beacons unlocked by quest rewards
 *
 * Guardrail #3: Exposes `shiftOrigin(shiftX, shiftZ)` so 1000m floating-origin recenters
 * update the carried Relic's smoothed interpolation state directly (zero snap/drift).
 */

import type { DisposableResource, GpuMesh } from '../core/BabylTypes';
import { createMat4, damp, setTranslationScaleRotY } from '../core/math';
import { getDreamHeight, isStoneCauseway } from '../shared/dreamMath';

class RelicMeshBuilder {
  private readonly pos: number[] = [];
  private readonly nrm: number[] = [];
  private readonly idx: number[] = [];

  addBox(cx: number, cy: number, cz: number, sx: number, sy: number, sz: number): void {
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
      const base = this.pos.length / 3;
      for (let j = 0; j < 4; j++) {
        this.pos.push(f.v[j][0], f.v[j][1], f.v[j][2]);
        this.nrm.push(f.n[0], f.n[1], f.n[2]);
      }
      this.idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
  }

  addOctahedron(r: number, heightScale = 1.35): void {
    const verts: ReadonlyArray<[number, number, number]> = [
      [0, r * heightScale, 0],
      [0, -r * heightScale, 0],
      [r, 0, 0],
      [-r, 0, 0],
      [0, 0, r],
      [0, 0, -r],
    ];
    const tris: ReadonlyArray<[number, number, number]> = [
      [0, 4, 2], [0, 2, 5], [0, 5, 3], [0, 3, 4],
      [1, 2, 4], [1, 5, 2], [1, 3, 5], [1, 4, 3],
    ];
    for (let i = 0; i < tris.length; i++) {
      const [a, b, c] = tris[i];
      const pa = verts[a], pb = verts[b], pc = verts[c];
      const ux = pb[0] - pa[0], uy = pb[1] - pa[1], uz = pb[2] - pa[2];
      const vx = pc[0] - pa[0], vy = pc[1] - pa[1], vz = pc[2] - pa[2];
      let nx = uy * vz - uz * vy;
      let ny = uz * vx - ux * vz;
      let nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz) || 1.0;
      nx /= len; ny /= len; nz /= len;
      const base = this.pos.length / 3;
      this.pos.push(pa[0], pa[1], pa[2], pb[0], pb[1], pb[2], pc[0], pc[1], pc[2]);
      this.nrm.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
      this.idx.push(base, base + 1, base + 2);
    }
  }

  build(
    gl: WebGL2RenderingContext,
    albedo: [number, number, number],
    edgeHighlight: number,
    emissive: number
  ): GpuMesh {
    const vCount = this.pos.length / 3;
    const data = new Float32Array(vCount * 6);
    for (let i = 0; i < vCount; i++) {
      data[i * 6] = this.pos[i * 3];
      data[i * 6 + 1] = this.pos[i * 3 + 1];
      data[i * 6 + 2] = this.pos[i * 3 + 2];
      data[i * 6 + 3] = this.nrm[i * 3];
      data[i * 6 + 4] = this.nrm[i * 3 + 1];
      data[i * 6 + 5] = this.nrm[i * 3 + 2];
    }
    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    const ibo = gl.createBuffer();
    if (!vao || !vbo || !ibo) {
      if (vao) gl.deleteVertexArray(vao);
      if (vbo) gl.deleteBuffer(vbo);
      if (ibo) gl.deleteBuffer(ibo);
      throw new Error('Failed to create Relic GPU buffers.');
    }
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(this.idx), gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    return {
      vao,
      vbo,
      ibo,
      indexCount: this.idx.length,
      albedo,
      edgeHighlight,
      emissive,
      dispose(ctx: WebGL2RenderingContext) {
        ctx.deleteVertexArray(vao);
        ctx.deleteBuffer(vbo);
        ctx.deleteBuffer(ibo);
      },
    };
  }
}

export interface BeaconPosition {
  worldX: number;
  worldY: number;
  worldZ: number;
}

/** Discovers deterministic beacon posts along exposed stone causeways near (originX, originZ). */
export function buildCausewayBeacons(originX: number, originZ: number): BeaconPosition[] {
  const out: BeaconPosition[] = [];
  const step = 36.0;
  const maxR = 380.0;
  for (let dz = -maxR; dz <= maxR; dz += step) {
    for (let dx = -maxR; dx <= maxR; dx += step) {
      const wx = originX + dx;
      const wz = originZ + dz;
      if (!isStoneCauseway(wx, wz)) continue;
      const wy = getDreamHeight(wx, wz);
      if (wy < 0.35 || wy > 1.2) continue;
      // Keep beacons cleanly spaced (>= 28m)
      let tooClose = false;
      for (let i = 0; i < out.length; i++) {
        if (Math.hypot(out[i].worldX - wx, out[i].worldZ - wz) < 28.0) {
          tooClose = true;
          break;
        }
      }
      if (!tooClose) {
        out.push({ worldX: wx, worldY: wy, worldZ: wz });
        if (out.length >= 24) return out;
      }
    }
  }
  return out;
}

export class RelicRenderer implements DisposableResource {
  private relicMeshes: GpuMesh[] = [];
  private beaconPostMesh: GpuMesh | null = null;
  private beaconCapMesh: GpuMesh | null = null;
  private readonly beacons: BeaconPosition[];
  private beaconCenterX: number;
  private beaconCenterZ: number;

  // Carried Relic smoothed interpolation state in LOCAL floating-origin space
  curX = 0;
  curY = 2.0;
  curZ = 0;
  private initializedCarry = false;
  private readonly modelMat = createMat4();

  constructor(originX: number, originZ: number) {
    this.beaconCenterX = originX;
    this.beaconCenterZ = originZ;
    this.beacons = buildCausewayBeacons(originX, originZ);
  }

  init(gl: WebGL2RenderingContext): void {
    const core = new RelicMeshBuilder();
    core.addOctahedron(0.24, 1.45);

    const frame = new RelicMeshBuilder();
    frame.addBox(0, 0.28, 0, 0.56, 0.04, 0.04);
    frame.addBox(0, -0.28, 0, 0.56, 0.04, 0.04);
    frame.addBox(0.28, 0, 0, 0.04, 0.56, 0.04);
    frame.addBox(-0.28, 0, 0, 0.04, 0.56, 0.04);

    this.relicMeshes = [
      core.build(gl, [0.92, 0.89, 0.82], 0.35, 0.42),
      frame.build(gl, [0.58, 0.145, 0.075], 0.3, 0.65),
    ];

    const post = new RelicMeshBuilder();
    post.addBox(0, 0.85, 0, 0.18, 1.7, 0.18);
    this.beaconPostMesh = post.build(gl, [0.10, 0.11, 0.13], 0.35, 0.0);

    const cap = new RelicMeshBuilder();
    cap.addOctahedron(0.18, 1.25);
    this.beaconCapMesh = cap.build(gl, [0.96, 0.82, 0.62], 0.2, 1.35);
  }

  /**
   * Guardrail #3: Apply floating-origin recenter delta directly to carried Relic
   * interpolation state so 1000m shifts never snap or drag the Relic across the sky.
   */
  shiftOrigin(shiftX: number, shiftZ: number): void {
    this.curX -= shiftX;
    this.curZ -= shiftZ;
  }

  rebuildBeacons(originX: number, originZ: number): void {
    this.beaconCenterX = originX;
    this.beaconCenterZ = originZ;
    const next = buildCausewayBeacons(originX, originZ);
    this.beacons.length = 0;
    for (let i = 0; i < next.length; i++) {
      this.beacons.push(next[i]);
    }
  }

  /** Re-centers causeway beacons around live player coordinates only after 180m travel (zero per-frame GC). */
  updateBeaconsAroundPlayer(worldX: number, worldZ: number): void {
    if (Math.hypot(worldX - this.beaconCenterX, worldZ - this.beaconCenterZ) > 180.0) {
      this.rebuildBeacons(worldX, worldZ);
    }
  }

  resetCarry(): void {
    this.initializedCarry = false;
  }

  updateCarried(
    dt: number,
    playerLocalX: number,
    playerLocalY: number,
    playerLocalZ: number,
    playerFacingYaw: number,
    elapsedTime: number
  ): void {
    // Float softly behind player's left shoulder
    const sinY = Math.sin(playerFacingYaw);
    const cosY = Math.cos(playerFacingYaw);
    const targetX = playerLocalX - sinY * 0.68 - cosY * 0.62;
    const targetZ = playerLocalZ - cosY * 0.68 + sinY * 0.62;
    const targetY = playerLocalY + 2.02 + Math.sin(elapsedTime * 2.4) * 0.09;

    if (!this.initializedCarry) {
      this.curX = targetX;
      this.curY = targetY;
      this.curZ = targetZ;
      this.initializedCarry = true;
      return;
    }

    this.curX = damp(this.curX, targetX, 9.5, dt);
    this.curY = damp(this.curY, targetY, 8.5, dt);
    this.curZ = damp(this.curZ, targetZ, 9.5, dt);
  }

  drawCarried(
    gl: WebGL2RenderingContext,
    bindVao: (vao: WebGLVertexArrayObject | null) => void,
    sLoc: Record<string, WebGLUniformLocation | null>,
    elapsedTime: number
  ): void {
    if (this.relicMeshes.length === 0) return;
    setTranslationScaleRotY(
      this.modelMat,
      this.curX,
      this.curY,
      this.curZ,
      elapsedTime * 1.15,
      1.0,
      1.0,
      1.0,
      Math.sin(elapsedTime * 0.9) * 0.16
    );
    gl.uniformMatrix4fv(sLoc.uModel, false, this.modelMat);
    for (let i = 0; i < this.relicMeshes.length; i++) {
      const m = this.relicMeshes[i];
      gl.uniform3f(sLoc.uAlbedo, m.albedo[0], m.albedo[1], m.albedo[2]);
      gl.uniform1f(sLoc.uEdgeHighlight, m.edgeHighlight);
      gl.uniform1f(sLoc.uEmissive, m.emissive * (0.85 + 0.25 * Math.sin(elapsedTime * 3.0)));
      bindVao(m.vao);
      gl.drawElements(gl.TRIANGLES, m.indexCount, gl.UNSIGNED_SHORT, 0);
    }
  }

  drawLostRelic(
    gl: WebGL2RenderingContext,
    bindVao: (vao: WebGLVertexArrayObject | null) => void,
    sLoc: Record<string, WebGLUniformLocation | null>,
    localX: number,
    worldY: number,
    localZ: number,
    elapsedTime: number
  ): void {
    if (this.relicMeshes.length === 0) return;
    setTranslationScaleRotY(
      this.modelMat,
      localX,
      worldY + 1.35 + Math.sin(elapsedTime * 2.1) * 0.18,
      localZ,
      elapsedTime * 0.85,
      1.6,
      1.6,
      1.6,
      Math.sin(elapsedTime * 1.1) * 0.18
    );
    gl.uniformMatrix4fv(sLoc.uModel, false, this.modelMat);
    for (let i = 0; i < this.relicMeshes.length; i++) {
      const m = this.relicMeshes[i];
      gl.uniform3f(sLoc.uAlbedo, m.albedo[0], m.albedo[1], m.albedo[2]);
      gl.uniform1f(sLoc.uEdgeHighlight, m.edgeHighlight);
      gl.uniform1f(sLoc.uEmissive, m.emissive * (1.1 + 0.4 * Math.sin(elapsedTime * 3.6)));
      bindVao(m.vao);
      gl.drawElements(gl.TRIANGLES, m.indexCount, gl.UNSIGNED_SHORT, 0);
    }
  }

  drawBeacons(
    gl: WebGL2RenderingContext,
    bindVao: (vao: WebGLVertexArrayObject | null) => void,
    sLoc: Record<string, WebGLUniformLocation | null>,
    originOffsetX: number,
    originOffsetZ: number,
    camX: number,
    camZ: number,
    elapsedTime: number
  ): void {
    if (!this.beaconPostMesh || !this.beaconCapMesh || this.beacons.length === 0) return;
    const pulse = 0.85 + 0.25 * Math.sin(elapsedTime * 2.0);
    for (let i = 0; i < this.beacons.length; i++) {
      const b = this.beacons[i];
      const lx = b.worldX - originOffsetX;
      const lz = b.worldZ - originOffsetZ;
      if (Math.hypot(lx - camX, lz - camZ) > 480.0) continue;

      setTranslationScaleRotY(this.modelMat, lx, b.worldY, lz, 0, 1, 1, 1, 0);
      gl.uniformMatrix4fv(sLoc.uModel, false, this.modelMat);
      gl.uniform3f(sLoc.uAlbedo, this.beaconPostMesh.albedo[0], this.beaconPostMesh.albedo[1], this.beaconPostMesh.albedo[2]);
      gl.uniform1f(sLoc.uEdgeHighlight, this.beaconPostMesh.edgeHighlight);
      gl.uniform1f(sLoc.uEmissive, 0.0);
      bindVao(this.beaconPostMesh.vao);
      gl.drawElements(gl.TRIANGLES, this.beaconPostMesh.indexCount, gl.UNSIGNED_SHORT, 0);

      setTranslationScaleRotY(this.modelMat, lx, b.worldY + 1.98 + Math.sin(elapsedTime * 1.8 + i) * 0.06, lz, elapsedTime * 0.6 + i, 1, 1, 1, 0);
      gl.uniformMatrix4fv(sLoc.uModel, false, this.modelMat);
      gl.uniform3f(sLoc.uAlbedo, this.beaconCapMesh.albedo[0], this.beaconCapMesh.albedo[1], this.beaconCapMesh.albedo[2]);
      gl.uniform1f(sLoc.uEdgeHighlight, this.beaconCapMesh.edgeHighlight);
      gl.uniform1f(sLoc.uEmissive, this.beaconCapMesh.emissive * pulse);
      bindVao(this.beaconCapMesh.vao);
      gl.drawElements(gl.TRIANGLES, this.beaconCapMesh.indexCount, gl.UNSIGNED_SHORT, 0);
    }
  }

  resetWithoutDelete(): void {
    this.relicMeshes = [];
    this.beaconPostMesh = null;
    this.beaconCapMesh = null;
  }

  dispose(gl: WebGL2RenderingContext): void {
    for (let i = 0; i < this.relicMeshes.length; i++) {
      this.relicMeshes[i].dispose(gl);
    }
    this.beaconPostMesh?.dispose(gl);
    this.beaconCapMesh?.dispose(gl);
    this.resetWithoutDelete();
  }
}
