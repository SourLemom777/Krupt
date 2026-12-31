/**
 * Zero-allocation instanced WebGL 2 renderer for Stage 1 Common Fauna (Babyl Engine).
 *
 * Draw call budget:
 *   - Salt-Skitter cluster:  1 instanced draw call (<= 12 active, ~44 tris each)
 *   - Folded Drifter flock:  1 instanced draw call (<= 24 active, 4 tris each)
 *   - Shed Mirror Salt pool: 1 instanced draw call ONLY when activeShedSaltCount > 0 (<= 8 nodes)
 *
 * Uses frozen 144-byte FrameGlobals UBO (binding = 0), zero new FBOs, zero per-frame allocations.
 */

import type { DisposableResource } from '../core/BabylTypes';
import type { GLState } from '../core/GLState';
import {
  DRIFTER_FRAGMENT_SHADER,
  DRIFTER_VERTEX_SHADER,
  SKITTER_FRAGMENT_SHADER,
  SKITTER_VERTEX_SHADER,
  createProgram,
} from '../core/shaders';
import {
  FAUNA_INSTANCE_BYTES,
  MAX_DRIFTERS,
  MAX_SHED_SALT,
  MAX_SKITTERS,
  type EntityManager,
} from '../gameplay/EntityManager';
import {
  FAUNA_VERT_BYTES,
  buildFoldedDrifterGeometry,
  buildSaltSkitterGeometry,
} from '../scene/FaunaMeshes';

interface FaunaLayerLoc {
  uSunColor: WebGLUniformLocation | null;
  uAmbientColor: WebGLUniformLocation | null;
  uUnravelFactor: WebGLUniformLocation | null;
  uOutputLinear: WebGLUniformLocation | null;
}

export class FaunaRenderer implements DisposableResource {
  private skitterProgram: WebGLProgram | null = null;
  private skitterLoc: FaunaLayerLoc | null = null;
  private skitterVao: WebGLVertexArrayObject | null = null;
  private skitterVbo: WebGLBuffer | null = null;
  private skitterIbo: WebGLBuffer | null = null;
  private skitterInstVbo: WebGLBuffer | null = null;
  private skitterIndexCount = 0;

  private drifterProgram: WebGLProgram | null = null;
  private drifterLoc: FaunaLayerLoc | null = null;
  private drifterVao: WebGLVertexArrayObject | null = null;
  private drifterVbo: WebGLBuffer | null = null;
  private drifterIbo: WebGLBuffer | null = null;
  private drifterInstVbo: WebGLBuffer | null = null;
  private drifterIndexCount = 0;

  private saltVao: WebGLVertexArrayObject | null = null;
  private saltVbo: WebGLBuffer | null = null;
  private saltIbo: WebGLBuffer | null = null;
  private saltInstVbo: WebGLBuffer | null = null;
  private saltIndexCount = 0;

  init(gl: WebGL2RenderingContext): void {
    const bindGlobals = (prog: WebGLProgram) => {
      const idx = gl.getUniformBlockIndex(prog, 'FrameGlobals');
      if (idx !== gl.INVALID_INDEX) {
        gl.uniformBlockBinding(prog, idx, 0);
      }
    };

    // 1. Salt-Skitter (1 instanced draw)
    this.skitterProgram = createProgram(gl, SKITTER_VERTEX_SHADER, SKITTER_FRAGMENT_SHADER);
    bindGlobals(this.skitterProgram);
    this.skitterLoc = {
      uSunColor: gl.getUniformLocation(this.skitterProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.skitterProgram, 'uAmbientColor'),
      uUnravelFactor: gl.getUniformLocation(this.skitterProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.skitterProgram, 'uOutputLinear'),
    };
    const skGeo = buildSaltSkitterGeometry();
    this.skitterIndexCount = skGeo.indices.length;
    this.skitterVao = gl.createVertexArray();
    this.skitterVbo = gl.createBuffer();
    this.skitterIbo = gl.createBuffer();
    this.skitterInstVbo = gl.createBuffer();
    this.setupInstancedVao(gl, this.skitterVao!, this.skitterVbo!, this.skitterIbo!, this.skitterInstVbo!, skGeo.vertices, skGeo.indices, MAX_SKITTERS);

    // 2. Folded Drifter (1 instanced draw)
    this.drifterProgram = createProgram(gl, DRIFTER_VERTEX_SHADER, DRIFTER_FRAGMENT_SHADER);
    bindGlobals(this.drifterProgram);
    this.drifterLoc = {
      uSunColor: gl.getUniformLocation(this.drifterProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.drifterProgram, 'uAmbientColor'),
      uUnravelFactor: gl.getUniformLocation(this.drifterProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.drifterProgram, 'uOutputLinear'),
    };
    const drGeo = buildFoldedDrifterGeometry();
    this.drifterIndexCount = drGeo.indices.length;
    this.drifterVao = gl.createVertexArray();
    this.drifterVbo = gl.createBuffer();
    this.drifterIbo = gl.createBuffer();
    this.drifterInstVbo = gl.createBuffer();
    this.setupInstancedVao(gl, this.drifterVao!, this.drifterVbo!, this.drifterIbo!, this.drifterInstVbo!, drGeo.vertices, drGeo.indices, MAX_DRIFTERS);

    // 3. Shed Mirror Salt crystal (reuses Salt-Skitter shader with aPartId = 4 crisp crystal tint)
    const saltGeo = this.buildShedSaltGeometry();
    this.saltIndexCount = saltGeo.indices.length;
    this.saltVao = gl.createVertexArray();
    this.saltVbo = gl.createBuffer();
    this.saltIbo = gl.createBuffer();
    this.saltInstVbo = gl.createBuffer();
    this.setupInstancedVao(gl, this.saltVao!, this.saltVbo!, this.saltIbo!, this.saltInstVbo!, saltGeo.vertices, saltGeo.indices, MAX_SHED_SALT);
  }

  private buildShedSaltGeometry(): { vertices: Float32Array; indices: Uint16Array } {
    // Crisp 8-tri pale Mirror Salt octahedron (#E2DDD2), aPartId = 4
    const top: [number, number, number] = [0, 0.42, 0];
    const bot: [number, number, number] = [0, 0.0, 0];
    const ring: Array<[number, number, number]> = [
      [0, 0.16, 0.22],
      [0.24, 0.16, 0],
      [0, 0.16, -0.22],
      [-0.24, 0.16, 0],
    ];
    const verts: number[] = [];
    const idx: number[] = [];
    const pushTri = (a: [number, number, number], b: [number, number, number], c: [number, number, number]) => {
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
      const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz) || 1.0;
      const base = verts.length / 10;
      for (const p of [a, b, c]) {
        verts.push(p[0], p[1], p[2], nx / len, ny / len, nz / len, 0.76, 0.73, 0.66, 4.0);
      }
      idx.push(base, base + 1, base + 2);
    };
    for (let i = 0; i < 4; i++) {
      const n = (i + 1) % 4;
      pushTri(ring[i], ring[n], top);
      pushTri(ring[n], ring[i], bot);
    }
    return { vertices: new Float32Array(verts), indices: new Uint16Array(idx) };
  }

  private setupInstancedVao(
    gl: WebGL2RenderingContext,
    vao: WebGLVertexArrayObject,
    vbo: WebGLBuffer,
    ibo: WebGLBuffer,
    instVbo: WebGLBuffer,
    vertices: Float32Array,
    indices: Uint16Array,
    maxInstances: number
  ): void {
    gl.bindVertexArray(vao);

    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, FAUNA_VERT_BYTES, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 1, gl.FLOAT, false, FAUNA_VERT_BYTES, 36);

    gl.bindBuffer(gl.ARRAY_BUFFER, instVbo);
    gl.bufferData(gl.ARRAY_BUFFER, maxInstances * FAUNA_INSTANCE_BYTES, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 4, gl.FLOAT, false, FAUNA_INSTANCE_BYTES, 0);
    gl.vertexAttribDivisor(4, 1);
    gl.enableVertexAttribArray(5);
    gl.vertexAttribPointer(5, 4, gl.FLOAT, false, FAUNA_INSTANCE_BYTES, 16);
    gl.vertexAttribDivisor(5, 1);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

    gl.bindVertexArray(null);
  }

  private readonly saltUploadScratch = new Float32Array(MAX_SHED_SALT * 8);

  draw(
    gl: WebGL2RenderingContext,
    glState: GLState,
    entities: EntityManager,
    sunColor: Float32Array,
    ambientColor: Float32Array,
    outputLinear: number,
    unravelFactor = 0.0
  ): void {
    // 1. Salt-Skitters (wet-rim shorelines)
    if (entities.activeSkitterCount > 0 && this.skitterProgram && this.skitterVao && this.skitterInstVbo && this.skitterLoc) {
      glState.setCullFace(true);
      glState.setCullMode(gl.BACK);
      glState.useProgram(this.skitterProgram);
      gl.uniform3fv(this.skitterLoc.uSunColor, sunColor);
      gl.uniform3fv(this.skitterLoc.uAmbientColor, ambientColor);
      gl.uniform1f(this.skitterLoc.uUnravelFactor, unravelFactor);
      gl.uniform1i(this.skitterLoc.uOutputLinear, outputLinear);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.skitterInstVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, entities.skitterInstanceData, 0, entities.activeSkitterCount * 8);
      gl.bindVertexArray(this.skitterVao);
      gl.drawElementsInstanced(gl.TRIANGLES, this.skitterIndexCount, gl.UNSIGNED_SHORT, 0, entities.activeSkitterCount);
      gl.bindVertexArray(null);
    }

    // 2. Shed Mirror Salt nodes (harvestable drop from startled/cornered Skitters)
    if (entities.activeShedSaltCount > 0 && this.skitterProgram && this.saltVao && this.saltInstVbo && this.skitterLoc) {
      const count = entities.activeShedSaltCount;
      for (let i = 0; i < count; i++) {
        const si = i * 4;
        const di = i * 8;
        this.saltUploadScratch[di + 0] = entities.shedSaltInstanceData[si + 0];
        this.saltUploadScratch[di + 1] = entities.shedSaltInstanceData[si + 1];
        this.saltUploadScratch[di + 2] = entities.shedSaltInstanceData[si + 2];
        this.saltUploadScratch[di + 3] = i * 1.1;
        this.saltUploadScratch[di + 4] = entities.shedSaltInstanceData[si + 3];
        this.saltUploadScratch[di + 5] = 0.0;
        this.saltUploadScratch[di + 6] = 0.0;
        this.saltUploadScratch[di + 7] = 1.0;
      }
      glState.setCullFace(true);
      glState.useProgram(this.skitterProgram);
      gl.uniform3fv(this.skitterLoc.uSunColor, sunColor);
      gl.uniform3fv(this.skitterLoc.uAmbientColor, ambientColor);
      gl.uniform1f(this.skitterLoc.uUnravelFactor, unravelFactor);
      gl.uniform1i(this.skitterLoc.uOutputLinear, outputLinear);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.saltInstVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.saltUploadScratch, 0, count * 8);
      gl.bindVertexArray(this.saltVao);
      gl.drawElementsInstanced(gl.TRIANGLES, this.saltIndexCount, gl.UNSIGNED_SHORT, 0, count);
      gl.bindVertexArray(null);
    }

    // 3. Folded Drifters (4-tri double-sided kites overhead)
    if (entities.activeDrifterCount > 0 && this.drifterProgram && this.drifterVao && this.drifterInstVbo && this.drifterLoc) {
      glState.setCullFace(false);
      glState.useProgram(this.drifterProgram);
      gl.uniform3fv(this.drifterLoc.uSunColor, sunColor);
      gl.uniform3fv(this.drifterLoc.uAmbientColor, ambientColor);
      gl.uniform1f(this.drifterLoc.uUnravelFactor, unravelFactor);
      gl.uniform1i(this.drifterLoc.uOutputLinear, outputLinear);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.drifterInstVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, entities.drifterInstanceData, 0, entities.activeDrifterCount * 8);
      gl.bindVertexArray(this.drifterVao);
      gl.drawElementsInstanced(gl.TRIANGLES, this.drifterIndexCount, gl.UNSIGNED_SHORT, 0, entities.activeDrifterCount);
      gl.bindVertexArray(null);
      glState.setCullFace(true);
    }
  }

  resetWithoutDelete(): void {
    this.skitterProgram = null;
    this.skitterLoc = null;
    this.skitterVao = null;
    this.skitterVbo = null;
    this.skitterIbo = null;
    this.skitterInstVbo = null;
    this.drifterProgram = null;
    this.drifterLoc = null;
    this.drifterVao = null;
    this.drifterVbo = null;
    this.drifterIbo = null;
    this.drifterInstVbo = null;
    this.saltVao = null;
    this.saltVbo = null;
    this.saltIbo = null;
    this.saltInstVbo = null;
  }

  dispose(gl: WebGL2RenderingContext): void {
    if (this.skitterProgram) gl.deleteProgram(this.skitterProgram);
    if (this.skitterVao) gl.deleteVertexArray(this.skitterVao);
    if (this.skitterVbo) gl.deleteBuffer(this.skitterVbo);
    if (this.skitterIbo) gl.deleteBuffer(this.skitterIbo);
    if (this.skitterInstVbo) gl.deleteBuffer(this.skitterInstVbo);
    if (this.drifterProgram) gl.deleteProgram(this.drifterProgram);
    if (this.drifterVao) gl.deleteVertexArray(this.drifterVao);
    if (this.drifterVbo) gl.deleteBuffer(this.drifterVbo);
    if (this.drifterIbo) gl.deleteBuffer(this.drifterIbo);
    if (this.drifterInstVbo) gl.deleteBuffer(this.drifterInstVbo);
    if (this.saltVao) gl.deleteVertexArray(this.saltVao);
    if (this.saltVbo) gl.deleteBuffer(this.saltVbo);
    if (this.saltIbo) gl.deleteBuffer(this.saltIbo);
    if (this.saltInstVbo) gl.deleteBuffer(this.saltInstVbo);
    this.resetWithoutDelete();
  }
}
