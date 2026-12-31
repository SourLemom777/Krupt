/**
 * Bounded WebGLBuffer free-list pool (generic for deterministic unit testing).
 * Reduces mobile WebGL driver memory fragmentation during chunk roaming while
 * capping idle buffer retention strictly under the VRAM budget.
 */
export class BoundedBufferPool<T> {
  private readonly items: T[] = [];
  readonly maxSize: number;

  constructor(maxSize: number) {
    this.maxSize = Math.max(0, maxSize);
  }

  get size(): number {
    return this.items.length;
  }

  /** Acquires a recycled buffer handle or returns null when pool is empty. */
  acquire(): T | null {
    return this.items.length > 0 ? this.items.pop()! : null;
  }

  /** Returns a handle to the pool, invoking `onOverflowDelete` if at cap. */
  release(handle: T, onOverflowDelete: (h: T) => void): boolean {
    if (this.items.length < this.maxSize) {
      this.items.push(handle);
      return true;
    }
    onOverflowDelete(handle);
    return false;
  }

  /** Deletes all pooled handles (call strictly while GL context is valid). */
  disposeAll(onDelete: (h: T) => void): void {
    while (this.items.length > 0) {
      onDelete(this.items.pop()!);
    }
  }

  /** Clears retained references without invoking delete (for webglcontextlost). */
  resetWithoutDelete(): void {
    this.items.length = 0;
  }
}
