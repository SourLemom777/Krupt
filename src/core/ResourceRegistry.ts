import type { DisposableResource } from './BabylTypes';

/**
 * Centralized GPU resource registry (Spec §3 & §5.6).
 * Tracks programs, VAOs, meshes, and disposable GPU objects for deterministic
 * cleanup on webglcontextlost and engine unmount.
 */
export class ResourceRegistry {
  private readonly disposables = new Set<DisposableResource>();
  private readonly programs = new Set<WebGLProgram>();
  private readonly vaos = new Set<WebGLVertexArrayObject>();
  private readonly buffers = new Set<WebGLBuffer>();

  track<T extends DisposableResource>(resource: T): T {
    this.disposables.add(resource);
    return resource;
  }

  untrack(resource: DisposableResource): void {
    this.disposables.delete(resource);
  }

  trackProgram(program: WebGLProgram): WebGLProgram {
    this.programs.add(program);
    return program;
  }

  trackVao(vao: WebGLVertexArrayObject): WebGLVertexArrayObject {
    this.vaos.add(vao);
    return vao;
  }

  trackBuffer(buffer: WebGLBuffer): WebGLBuffer {
    this.buffers.add(buffer);
    return buffer;
  }

  disposeAll(gl: WebGL2RenderingContext): void {
    for (const res of this.disposables) {
      res.dispose(gl);
    }
    this.disposables.clear();

    for (const vao of this.vaos) {
      gl.deleteVertexArray(vao);
    }
    this.vaos.clear();

    for (const buf of this.buffers) {
      gl.deleteBuffer(buf);
    }
    this.buffers.clear();

    for (const program of this.programs) {
      gl.deleteProgram(program);
    }
    this.programs.clear();
  }

  /** Clears references without issuing GL calls (used if context is already permanently gone). */
  clear(): void {
    this.disposables.clear();
    this.vaos.clear();
    this.buffers.clear();
    this.programs.clear();
  }

  getTrackedCount(): number {
    return this.disposables.size + this.programs.size + this.vaos.size + this.buffers.size;
  }
}
