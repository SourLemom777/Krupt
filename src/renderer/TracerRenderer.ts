/**
 * Zero-allocation 1-draw-call instanced renderer for decelerating chalk-amber tracers.
 * Renders up to 48 velocity-stretched quads via TRACER_VERTEX_SHADER / TRACER_FRAGMENT_SHADER.
 */

import type { DisposableResource } from '../core/BabylTypes';
import type { GLState } from '../core/GLState';
import {
  TRACER_FRAGMENT_SHADER,
  TRACER_VERTEX_SHADER,
  createProgram,
} from '../core/shaders';
import {
  PROJECTILE_POOL_SIZE,
  TRACER_INSTANCE_BYTES,
  TRACER_INSTANCE_FLOATS,
  type ProjectileSystem,
} from '../gameplay/ProjectileSystem';

export class TracerRenderer implements DisposableResource {
  private program: WebGLProgram | null = null;
  private uOutputLinearLoc: WebGLUniformLocation | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private vbo: WebGLBuffer | null = null;
  private ibo: WebGLBuffer | null = null;
  private instVbo: WebGLBuffer | null = null;

  init(gl: WebGL2RenderingContext): void {
    this.program = createProgram(gl, TRACER_VERTEX_SHADER, TRACER_FRAGMENT_SHADER);
    const idx = gl.getUniformBlockIndex(this.program, 'FrameGlobals');
    if (idx !== gl.INVALID_INDEX) {
      gl.uniformBlockBinding(this.program, idx, 0);
    }
    this.uOutputLinearLoc = gl.getUniformLocation(this.program, 'uOutputLinear');

    const quadVerts = new Float32Array([
      -0.5, 0.0,
       0.5, 0.0,
       0.5, 1.0,
      -0.5, 1.0,
    ]);
    const quadIndices = new Uint16Array([0, 1, 2, 0, 2, 3]);

    this.vao = gl.createVertexArray();
    this.vbo = gl.createBuffer();
    this.ibo = gl.createBuffer();
    this.instVbo = gl.createBuffer();

    gl.bindVertexArray(this.vao);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.instVbo);
    gl.bufferData(gl.ARRAY_BUFFER, PROJECTILE_POOL_SIZE * TRACER_INSTANCE_BYTES, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, TRACER_INSTANCE_BYTES, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, TRACER_INSTANCE_BYTES, 16);
    gl.vertexAttribDivisor(2, 1);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, quadIndices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
  }

  draw(
    gl: WebGL2RenderingContext,
    glState: GLState,
    projectiles: ProjectileSystem,
    outputLinear: number
  ): void {
    const count = projectiles.activeCount;
    if (count <= 0 || !this.program || !this.vao || !this.instVbo) return;

    glState.setCullFace(false);
    glState.setDepthMask(false);
    glState.setBlend(true);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    glState.useProgram(this.program);
    gl.uniform1i(this.uOutputLinearLoc, outputLinear);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.instVbo);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, projectiles.instanceData, 0, count * TRACER_INSTANCE_FLOATS);

    glState.bindVertexArray(this.vao);
    gl.drawElementsInstanced(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0, count);
    glState.bindVertexArray(null);

    glState.setBlend(false);
    glState.setDepthMask(true);
    glState.setCullFace(true);
  }

  resetWithoutDelete(): void {
    this.vao = null;
    this.vbo = null;
    this.ibo = null;
    this.instVbo = null;
    this.program = null;
    this.uOutputLinearLoc = null;
  }

  dispose(gl: WebGL2RenderingContext): void {
    if (this.vao) gl.deleteVertexArray(this.vao);
    if (this.vbo) gl.deleteBuffer(this.vbo);
    if (this.ibo) gl.deleteBuffer(this.ibo);
    if (this.instVbo) gl.deleteBuffer(this.instVbo);
    if (this.program) gl.deleteProgram(this.program);
    this.resetWithoutDelete();
  }
}
