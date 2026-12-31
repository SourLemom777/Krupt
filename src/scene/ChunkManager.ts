/**
 * Atomic Terrain + Instanced Foliage ChunkManager (Mobile TBDR Phase 1).
 *
 * - Dispatches ONE atomic job per chunk to chunk.worker.ts stamped with `generationId`.
 * - Rejects stale worker responses after fast gliding/teleporting/context loss.
 * - Uses 16-byte compressed vec4 instances [localX, localY, localZ, floor(scale*256)+normYaw].
 * - Recycles evicted chunk WebGLBuffers through bounded free-list pools (VBO:24, IBO:24, Inst:160).
 * - Pre-culls visible chunks once per frame for archetype-first outer draw loops (zero extra frustum checks).
 * - Single `.dispose(gl, pools)` releases terrain AND all foliage/resource buffers atomically.
 */

import {
  CHUNK_GRID_RADIUS,
  CHUNK_SEGMENTS,
  CHUNK_SIZE,
  getWorldSeed,
  setWorldSeed,
} from '../shared/dreamMath';
import { buildChunkGeometry } from '../shared/chunkGeometry';
import { buildChunkFoliage, INSTANCE_STRIDE_FLOATS } from '../shared/poissonScatter';
import { BoundedBufferPool } from '../core/bufferPool';
import type {
  AtomicChunkRequest,
  AtomicChunkResponse,
  ResourceType,
} from '../core/BabylTypes';
import type { ResourceSystem } from '../world/ResourceSystem';
import type { GLState } from '../core/GLState';
import type { FrustumCamera } from './Camera';
import {
  FOLIAGE_VERTEX_STRIDE_BYTES,
  type SharedFoliageGpu,
} from './FoliageMeshes';
import {
  PROP_VERTEX_STRIDE_BYTES,
  type PropKind,
  type SharedPropGpu,
} from './PropMeshes';

const HALF_CHUNK_SIZE = CHUNK_SIZE * 0.5;
const INSTANCE_STRIDE_BYTES = INSTANCE_STRIDE_FLOATS * 4;

export const TERRAIN_VBO_POOL_CAP = 24;
export const TERRAIN_IBO_POOL_CAP = 24;
export const INSTANCE_VBO_POOL_CAP = 160;

// Mobile per-layer chunk AABB distance cull thresholds (matched to shader fade ends)
const REED_CULL_DIST_SQ = 65.0 * 65.0;
const PROP_CULL_DIST_SQ = 80.0 * 80.0;
const RESOURCE_CULL_DIST_SQ = 90.0 * 90.0;

/** Zero-allocation numeric chunk key for hot update/render loops (safe for ±32768 chunks ≈ ±5.2M m). */
export function makeChunkKey(cx: number, cz: number): number {
  return (cx + 32768) * 65536 + (cz + 32768);
}

/** Squared XZ distance from point (px, pz) to axis-aligned chunk square centered at (lx, lz). */
function chunkAabbDistSqXZ(lx: number, lz: number, px: number, pz: number): number {
  const dx = Math.abs(px - lx) - HALF_CHUNK_SIZE;
  const dz = Math.abs(pz - lz) - HALF_CHUNK_SIZE;
  const cx = dx > 0 ? dx : 0;
  const cz = dz > 0 ? dz : 0;
  return cx * cx + cz * cz;
}

interface ChunkBufferPools {
  terrainVbo: BoundedBufferPool<WebGLBuffer>;
  terrainIbo: BoundedBufferPool<WebGLBuffer>;
  instanceVbo: BoundedBufferPool<WebGLBuffer>;
}

export interface FoliageLayerSet {
  reeds: SharedFoliageGpu;
  trees: [SharedFoliageGpu, SharedFoliageGpu, SharedFoliageGpu, SharedFoliageGpu];
  stalks: SharedFoliageGpu;
  salt: SharedFoliageGpu;
  resin: SharedFoliageGpu;
  shard: SharedFoliageGpu;
  mote: SharedFoliageGpu;
  cairns: SharedPropGpu;
  poles: SharedPropGpu;
  polys: SharedPropGpu;
  slabs: SharedPropGpu;
}

interface InstancedLayerGpu {
  vao: WebGLVertexArrayObject;
  instanceVbo: WebGLBuffer;
  count: number;
}

/**
 * Dynamic resource layer bound with gl.DYNAMIC_DRAW so harvesting writes
 * only the node's 16-byte slice in-place via gl.bufferSubData() — zero chunk rebuilds!
 * Shares the single `instanceVbo` with `moteVao` so one write hides both mesh & motes.
 */
interface DynamicResourceLayerGpu {
  vao: WebGLVertexArrayObject;
  moteVao: WebGLVertexArrayObject;
  instanceVbo: WebGLBuffer;
  data: Float32Array;
  count: number;
}

export interface NearestResourceHit {
  found: boolean;
  chunkKey: number;
  cx: number;
  cz: number;
  type: ResourceType;
  idx: number;
  dist: number;
  worldX: number;
  worldY: number;
  worldZ: number;
}

// 16-byte zeroed vec4 slice written on harvest (collapses both mesh and paired drifting motes)
const ZERO_INSTANCE_SLICE = new Float32Array(INSTANCE_STRIDE_FLOATS);

function acquireOrCreateBuffer(
  gl: WebGL2RenderingContext,
  pool: BoundedBufferPool<WebGLBuffer>
): WebGLBuffer | null {
  return pool.acquire() ?? gl.createBuffer();
}

function recycleOrDeleteBuffer(
  gl: WebGL2RenderingContext,
  pool: BoundedBufferPool<WebGLBuffer>,
  buf: WebGLBuffer
): void {
  pool.release(buf, (h) => gl.deleteBuffer(h));
}

function bindTemplateAttributes(
  gl: WebGL2RenderingContext,
  template: SharedFoliageGpu
): void {
  gl.bindBuffer(gl.ARRAY_BUFFER, template.vbo);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, FOLIAGE_VERTEX_STRIDE_BYTES, 0);
  gl.vertexAttribDivisor(0, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, FOLIAGE_VERTEX_STRIDE_BYTES, 12);
  gl.vertexAttribDivisor(1, 0);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(2, 1, gl.FLOAT, false, FOLIAGE_VERTEX_STRIDE_BYTES, 24);
  gl.vertexAttribDivisor(2, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, template.ibo);
}

function bindInstanceAttribute(
  gl: WebGL2RenderingContext,
  instanceVbo: WebGLBuffer
): void {
  // Single 16-byte compressed vec4 at location 3: [localX, localY, localZ, packedScaleYaw]
  gl.bindBuffer(gl.ARRAY_BUFFER, instanceVbo);
  gl.enableVertexAttribArray(3);
  gl.vertexAttribPointer(3, 4, gl.FLOAT, false, INSTANCE_STRIDE_BYTES, 0);
  gl.vertexAttribDivisor(3, 1);
}

function createInstancedVao(
  gl: WebGL2RenderingContext,
  pools: ChunkBufferPools,
  template: SharedFoliageGpu,
  instanceData: Float32Array,
  count: number
): InstancedLayerGpu | null {
  if (count <= 0) return null;
  const vao = gl.createVertexArray();
  const instanceVbo = acquireOrCreateBuffer(gl, pools.instanceVbo);
  if (!vao || !instanceVbo) {
    if (vao) gl.deleteVertexArray(vao);
    if (instanceVbo) recycleOrDeleteBuffer(gl, pools.instanceVbo, instanceVbo);
    return null;
  }

  gl.bindVertexArray(vao);
  bindTemplateAttributes(gl, template);
  gl.bindBuffer(gl.ARRAY_BUFFER, instanceVbo);
  gl.bufferData(gl.ARRAY_BUFFER, instanceData, gl.STATIC_DRAW);
  bindInstanceAttribute(gl, instanceVbo);

  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);

  return { vao, instanceVbo, count };
}

function createPropInstancedVao(
  gl: WebGL2RenderingContext,
  pools: ChunkBufferPools,
  template: SharedPropGpu,
  instanceData: Float32Array,
  count: number
): InstancedLayerGpu | null {
  if (count <= 0) return null;
  const vao = gl.createVertexArray();
  const instanceVbo = acquireOrCreateBuffer(gl, pools.instanceVbo);
  if (!vao || !instanceVbo) {
    if (vao) gl.deleteVertexArray(vao);
    if (instanceVbo) recycleOrDeleteBuffer(gl, pools.instanceVbo, instanceVbo);
    return null;
  }

  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, template.vbo);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, PROP_VERTEX_STRIDE_BYTES, 0);
  gl.vertexAttribDivisor(0, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, PROP_VERTEX_STRIDE_BYTES, 12);
  gl.vertexAttribDivisor(1, 0);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(2, 3, gl.FLOAT, false, PROP_VERTEX_STRIDE_BYTES, 24);
  gl.vertexAttribDivisor(2, 0);
  gl.enableVertexAttribArray(3);
  gl.vertexAttribPointer(3, 1, gl.FLOAT, false, PROP_VERTEX_STRIDE_BYTES, 36);
  gl.vertexAttribDivisor(3, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, template.ibo);

  gl.bindBuffer(gl.ARRAY_BUFFER, instanceVbo);
  gl.bufferData(gl.ARRAY_BUFFER, instanceData, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(4);
  gl.vertexAttribPointer(4, 4, gl.FLOAT, false, INSTANCE_STRIDE_BYTES, 0);
  gl.vertexAttribDivisor(4, 1);

  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);

  return { vao, instanceVbo, count };
}

/** Allocates a gl.DYNAMIC_DRAW 16B vec4 resource instance buffer + paired shared-VBO mote VAO. */
function createDynamicResourceLayer(
  gl: WebGL2RenderingContext,
  pools: ChunkBufferPools,
  template: SharedFoliageGpu,
  moteTemplate: SharedFoliageGpu,
  instanceData: Float32Array,
  count: number
): DynamicResourceLayerGpu | null {
  if (count <= 0) return null;
  const vao = gl.createVertexArray();
  const moteVao = gl.createVertexArray();
  const instanceVbo = acquireOrCreateBuffer(gl, pools.instanceVbo);
  if (!vao || !moteVao || !instanceVbo) {
    if (vao) gl.deleteVertexArray(vao);
    if (moteVao) gl.deleteVertexArray(moteVao);
    if (instanceVbo) recycleOrDeleteBuffer(gl, pools.instanceVbo, instanceVbo);
    return null;
  }

  gl.bindBuffer(gl.ARRAY_BUFFER, instanceVbo);
  gl.bufferData(gl.ARRAY_BUFFER, instanceData, gl.DYNAMIC_DRAW);

  gl.bindVertexArray(vao);
  bindTemplateAttributes(gl, template);
  bindInstanceAttribute(gl, instanceVbo);

  gl.bindVertexArray(moteVao);
  bindTemplateAttributes(gl, moteTemplate);
  bindInstanceAttribute(gl, instanceVbo);

  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);

  return { vao, moteVao, instanceVbo, data: instanceData, count };
}

export class ChunkResource {
  readonly key: number;
  readonly cx: number;
  readonly cz: number;
  readonly indexCount: number;
  readonly vao: WebGLVertexArrayObject;
  readonly vbo: WebGLBuffer;
  readonly ibo: WebGLBuffer;
  readonly worldCenterX: number;
  readonly worldCenterZ: number;
  readonly minY: number;
  readonly maxY: number;
  readonly reeds: InstancedLayerGpu | null;
  readonly treeVariants: [
    InstancedLayerGpu | null,
    InstancedLayerGpu | null,
    InstancedLayerGpu | null,
    InstancedLayerGpu | null,
  ];
  readonly stalks: InstancedLayerGpu | null;
  readonly salt: DynamicResourceLayerGpu | null;
  readonly resin: DynamicResourceLayerGpu | null;
  readonly shard: DynamicResourceLayerGpu | null;
  readonly cairns: InstancedLayerGpu | null;
  readonly poles: InstancedLayerGpu | null;
  readonly polys: InstancedLayerGpu | null;
  readonly slabs: InstancedLayerGpu | null;
  private disposed = false;

  constructor(
    gl: WebGL2RenderingContext,
    pools: ChunkBufferPools,
    key: number,
    cx: number,
    cz: number,
    vertices: Float32Array,
    indices: Uint16Array,
    minY: number,
    maxY: number,
    templates: FoliageLayerSet,
    reedData: Float32Array,
    reedCount: number,
    treeVariantsData: [Float32Array, Float32Array, Float32Array, Float32Array],
    treeVariantCounts: [number, number, number, number],
    stalkData: Float32Array,
    stalkCount: number,
    saltData: Float32Array,
    saltCount: number,
    resinData: Float32Array,
    resinCount: number,
    shardData: Float32Array,
    shardCount: number,
    cairnData: Float32Array,
    cairnCount: number,
    poleData: Float32Array,
    poleCount: number,
    polyData: Float32Array,
    polyCount: number,
    slabData: Float32Array,
    slabCount: number,
    resourceSystem?: ResourceSystem | null
  ) {
    this.key = key;
    this.cx = cx;
    this.cz = cz;
    this.indexCount = indices.length;
    this.worldCenterX = cx * CHUNK_SIZE;
    this.worldCenterZ = cz * CHUNK_SIZE;
    this.minY = minY;
    this.maxY = maxY;

    const vao = gl.createVertexArray();
    const vbo = acquireOrCreateBuffer(gl, pools.terrainVbo);
    const ibo = acquireOrCreateBuffer(gl, pools.terrainIbo);
    if (!vao || !vbo || !ibo) {
      if (vao) gl.deleteVertexArray(vao);
      if (vbo) recycleOrDeleteBuffer(gl, pools.terrainVbo, vbo);
      if (ibo) recycleOrDeleteBuffer(gl, pools.terrainIbo, ibo);
      throw new Error(`Failed to allocate GPU buffers for chunk ${key}`);
    }

    this.vao = vao;
    this.vbo = vbo;
    this.ibo = ibo;

    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);

    // Interleaved layout: [px, py, pz, nx, ny, nz] (24 bytes/vert for hybrid smooth/faceted normals)
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    this.reeds = createInstancedVao(gl, pools, templates.reeds, reedData, reedCount);
    this.treeVariants = [
      createInstancedVao(gl, pools, templates.trees[0], treeVariantsData[0], treeVariantCounts[0]),
      createInstancedVao(gl, pools, templates.trees[1], treeVariantsData[1], treeVariantCounts[1]),
      createInstancedVao(gl, pools, templates.trees[2], treeVariantsData[2], treeVariantCounts[2]),
      createInstancedVao(gl, pools, templates.trees[3], treeVariantsData[3], treeVariantCounts[3]),
    ];
    this.stalks = createInstancedVao(gl, pools, templates.stalks, stalkData, stalkCount);

    if (resourceSystem) {
      resourceSystem.preZeroCollectedBuffer(cx, cz, 'salt', saltData, saltCount);
      resourceSystem.preZeroCollectedBuffer(cx, cz, 'resin', resinData, resinCount);
      resourceSystem.preZeroCollectedBuffer(cx, cz, 'shard', shardData, shardCount);
    }

    this.salt = createDynamicResourceLayer(gl, pools, templates.salt, templates.mote, saltData, saltCount);
    this.resin = createDynamicResourceLayer(gl, pools, templates.resin, templates.mote, resinData, resinCount);
    this.shard = createDynamicResourceLayer(gl, pools, templates.shard, templates.mote, shardData, shardCount);

    this.cairns = createPropInstancedVao(gl, pools, templates.cairns, cairnData, cairnCount);
    this.poles = createPropInstancedVao(gl, pools, templates.poles, poleData, poleCount);
    this.polys = createPropInstancedVao(gl, pools, templates.polys, polyData, polyCount);
    this.slabs = createPropInstancedVao(gl, pools, templates.slabs, slabData, slabCount);
  }

  getResourceLayer(type: ResourceType): DynamicResourceLayerGpu | null {
    return this[type];
  }

  getPropLayer(kind: PropKind): InstancedLayerGpu | null {
    switch (kind) {
      case 'cairn':
        return this.cairns;
      case 'pole':
        return this.poles;
      case 'poly':
        return this.polys;
      case 'slab':
        return this.slabs;
    }
  }

  /** Atomically deletes VAOs and recycles VBO/IBO/Instance handles into bounded free-list pools. */
  dispose(gl: WebGL2RenderingContext, pools?: ChunkBufferPools | null, skipGlDelete = false): void {
    if (this.disposed) return;
    this.disposed = true;
    if (skipGlDelete) return;
    gl.deleteVertexArray(this.vao);
    if (pools) {
      recycleOrDeleteBuffer(gl, pools.terrainVbo, this.vbo);
      recycleOrDeleteBuffer(gl, pools.terrainIbo, this.ibo);
    } else {
      gl.deleteBuffer(this.vbo);
      gl.deleteBuffer(this.ibo);
    }

    const releaseInst = (buf: WebGLBuffer) => {
      if (pools) recycleOrDeleteBuffer(gl, pools.instanceVbo, buf);
      else gl.deleteBuffer(buf);
    };

    if (this.reeds) {
      gl.deleteVertexArray(this.reeds.vao);
      releaseInst(this.reeds.instanceVbo);
    }
    for (let i = 0; i < 4; i++) {
      const tv = this.treeVariants[i];
      if (tv) {
        gl.deleteVertexArray(tv.vao);
        releaseInst(tv.instanceVbo);
      }
    }
    if (this.stalks) {
      gl.deleteVertexArray(this.stalks.vao);
      releaseInst(this.stalks.instanceVbo);
    }
    const resLayers: ReadonlyArray<DynamicResourceLayerGpu | null> = [
      this.salt,
      this.resin,
      this.shard,
    ];
    for (let i = 0; i < resLayers.length; i++) {
      const rl = resLayers[i];
      if (rl) {
        gl.deleteVertexArray(rl.vao);
        gl.deleteVertexArray(rl.moteVao);
        releaseInst(rl.instanceVbo);
      }
    }
    const propLayers: ReadonlyArray<InstancedLayerGpu | null> = [
      this.cairns,
      this.poles,
      this.polys,
      this.slabs,
    ];
    for (let i = 0; i < propLayers.length; i++) {
      const pl = propLayers[i];
      if (pl) {
        gl.deleteVertexArray(pl.vao);
        releaseInst(pl.instanceVbo);
      }
    }
  }
}

export class ChunkManager {
  private readonly chunks = new Map<number, ChunkResource>();
  private readonly pendingKeys = new Set<number>();
  private readonly desiredKeys = new Set<number>();
  private readonly evictBuffer: number[] = [];
  private readonly visibleChunks: ChunkResource[] = [];
  private readonly pools: ChunkBufferPools = {
    terrainVbo: new BoundedBufferPool<WebGLBuffer>(TERRAIN_VBO_POOL_CAP),
    terrainIbo: new BoundedBufferPool<WebGLBuffer>(TERRAIN_IBO_POOL_CAP),
    instanceVbo: new BoundedBufferPool<WebGLBuffer>(INSTANCE_VBO_POOL_CAP),
  };

  private worker: Worker | null = null;
  private workerAvailable = true;
  private generationId = 0;
  private currentSeed = 0;
  private lastPlayerChunkX = Number.NaN;
  private lastPlayerChunkZ = Number.NaN;
  private lastVisibleCount = 0;
  private gl: WebGL2RenderingContext | null = null;
  private templates: FoliageLayerSet | null = null;
  private resourceSystem: ResourceSystem | null = null;
  private readonly segments: number;
  private readonly onReadyCountChange?: (loaded: number, total: number) => void;

  // Pre-allocated uniform scratch array for zero-alloc rendering
  private readonly chunkLocalOrigin = new Float32Array(3);

  constructor(
    segments = CHUNK_SEGMENTS,
    onReadyCountChange?: (loaded: number, total: number) => void
  ) {
    this.segments = segments;
    this.onReadyCountChange = onReadyCountChange;
  }

  init(
    gl: WebGL2RenderingContext,
    templates: FoliageLayerSet,
    resourceSystem?: ResourceSystem | null
  ): void {
    this.gl = gl;
    this.templates = templates;
    this.resourceSystem = resourceSystem ?? null;
    this.currentSeed = getWorldSeed();
    this.generationId++;
    this.lastPlayerChunkX = Number.NaN;
    this.lastPlayerChunkZ = Number.NaN;

    if (!this.worker && this.workerAvailable) {
      try {
        const w = new Worker(new URL('../workers/chunk.worker.ts', import.meta.url), {
          type: 'module',
        });
        w.onmessage = (e: MessageEvent<AtomicChunkResponse>) => {
          this.handleWorkerResponse(e.data);
        };
        w.onerror = () => {
          this.workerAvailable = false;
          if (this.worker) {
            this.worker.terminate();
            this.worker = null;
          }
          this.flushPendingSync();
        };
        this.worker = w;
      } catch {
        this.workerAvailable = false;
        this.worker = null;
      }
    }

    if (this.worker) {
      const seedReq: AtomicChunkRequest = {
        type: 'SET_SEED',
        seed: this.currentSeed,
      };
      this.worker.postMessage(seedReq);
    }
  }

  /** Syncs the active world seed before initial chunk streaming. */
  setSeed(seed: number): void {
    this.currentSeed = seed >>> 0;
    if (this.worker) {
      const seedReq: AtomicChunkRequest = {
        type: 'SET_SEED',
        seed: this.currentSeed,
      };
      this.worker.postMessage(seedReq);
    }
  }

  /**
   * Cleanly evicts every active chunk for a new world seed: deletes VAOs,
   * recycles VBOs/IBOs/instance VBOs into the bounded free-list pools (zero leaks),
   * and pushes SET_SEED to chunk.worker.ts before streaming new chunks.
   */
  resetForNewSeed(gl: WebGL2RenderingContext, seed: number): void {
    const nextSeed = setWorldSeed(seed);
    this.currentSeed = nextSeed;
    this.generationId++;

    for (const chunk of this.chunks.values()) {
      chunk.dispose(gl, this.pools);
    }
    this.chunks.clear();
    this.visibleChunks.length = 0;
    this.domainOverlapChunks.length = 0;
    this.pendingKeys.clear();
    this.desiredKeys.clear();
    this.lastPlayerChunkX = Number.NaN;
    this.lastPlayerChunkZ = Number.NaN;
    this.lastVisibleCount = 0;

    if (this.worker) {
      const seedReq: AtomicChunkRequest = {
        type: 'SET_SEED',
        seed: nextSeed,
      };
      this.worker.postMessage(seedReq);
    }
    this.notifyCount();
  }

  private getTargetCount(): number {
    const side = CHUNK_GRID_RADIUS * 2 + 1;
    return side * side;
  }

  private notifyCount(): void {
    if (this.onReadyCountChange) {
      this.onReadyCountChange(this.chunks.size, this.getTargetCount());
    }
  }

  update(worldX: number, worldZ: number): void {
    const gl = this.gl;
    if (!gl || !this.templates) return;

    const pcx = Math.round(worldX / CHUNK_SIZE);
    const pcz = Math.round(worldZ / CHUNK_SIZE);
    if (pcx === this.lastPlayerChunkX && pcz === this.lastPlayerChunkZ) {
      return;
    }

    this.lastPlayerChunkX = pcx;
    this.lastPlayerChunkZ = pcz;
    this.desiredKeys.clear();

    const missing: Array<{ cx: number; cz: number; key: number; distSq: number }> = [];

    for (let dz = -CHUNK_GRID_RADIUS; dz <= CHUNK_GRID_RADIUS; dz++) {
      for (let dx = -CHUNK_GRID_RADIUS; dx <= CHUNK_GRID_RADIUS; dx++) {
        const cx = pcx + dx;
        const cz = pcz + dz;
        const key = makeChunkKey(cx, cz);
        this.desiredKeys.add(key);

        if (!this.chunks.has(key) && !this.pendingKeys.has(key)) {
          missing.push({ cx, cz, key, distSq: dx * dx + dz * dz });
        }
      }
    }

    // Evict out-of-range chunks and recycle GPU buffers into bounded free-list pools
    this.evictBuffer.length = 0;
    for (const key of this.chunks.keys()) {
      if (!this.desiredKeys.has(key)) {
        this.evictBuffer.push(key);
      }
    }
    for (let i = 0; i < this.evictBuffer.length; i++) {
      const key = this.evictBuffer[i];
      const chunk = this.chunks.get(key);
      if (chunk) {
        chunk.dispose(gl, this.pools);
        this.chunks.delete(key);
      }
    }

    missing.sort((a, b) => a.distSq - b.distSq);

    for (let i = 0; i < missing.length; i++) {
      const item = missing[i];
      this.pendingKeys.add(item.key);
      if (this.worker) {
        const req: AtomicChunkRequest = {
          type: 'build',
          key: item.key,
          cx: item.cx,
          cz: item.cz,
          size: CHUNK_SIZE,
          segments: this.segments,
          generationId: this.generationId,
          seed: this.currentSeed,
        };
        this.worker.postMessage(req);
      } else {
        this.buildSync(item.key, item.cx, item.cz);
      }
    }

    this.notifyCount();
  }

  private handleWorkerResponse(msg: AtomicChunkResponse): void {
    if (!msg || msg.type !== 'built') return;
    if (msg.generationId !== this.generationId || (msg.seed >>> 0) !== this.currentSeed) return;

    this.pendingKeys.delete(msg.key);
    const gl = this.gl;
    const templates = this.templates;
    if (!gl || !templates || !this.desiredKeys.has(msg.key) || this.chunks.has(msg.key)) {
      return;
    }

    const chunk = new ChunkResource(
      gl,
      this.pools,
      msg.key,
      msg.cx,
      msg.cz,
      msg.vertices,
      msg.indices,
      msg.minY,
      msg.maxY,
      templates,
      msg.reeds,
      msg.reedCount,
      msg.treeVariants,
      msg.treeVariantCounts,
      msg.stalks,
      msg.stalkCount,
      msg.saltNodes,
      msg.saltCount,
      msg.resinNodes,
      msg.resinCount,
      msg.shardNodes,
      msg.shardCount,
      msg.cairnNodes,
      msg.cairnCount,
      msg.poleNodes,
      msg.poleCount,
      msg.polyNodes,
      msg.polyCount,
      msg.slabNodes,
      msg.slabCount,
      this.resourceSystem
    );
    this.chunks.set(msg.key, chunk);
    this.notifyCount();
  }

  private buildSync(key: number, cx: number, cz: number): void {
    const gl = this.gl;
    const templates = this.templates;
    this.pendingKeys.delete(key);
    if (!gl || !templates || !this.desiredKeys.has(key) || this.chunks.has(key)) return;

    const geo = buildChunkGeometry(cx, cz, CHUNK_SIZE, this.segments);
    const fol = buildChunkFoliage(cx, cz, CHUNK_SIZE);
    const chunk = new ChunkResource(
      gl,
      this.pools,
      key,
      cx,
      cz,
      geo.vertices,
      geo.indices,
      geo.minY,
      geo.maxY,
      templates,
      fol.reeds,
      fol.reedCount,
      fol.treeVariants,
      fol.treeVariantCounts,
      fol.stalks,
      fol.stalkCount,
      fol.saltNodes,
      fol.saltCount,
      fol.resinNodes,
      fol.resinCount,
      fol.shardNodes,
      fol.shardCount,
      fol.cairnNodes,
      fol.cairnCount,
      fol.poleNodes,
      fol.poleCount,
      fol.polyNodes,
      fol.polyCount,
      fol.slabNodes,
      fol.slabCount,
      this.resourceSystem
    );
    this.chunks.set(key, chunk);
    this.notifyCount();
  }

  private flushPendingSync(): void {
    const keys = Array.from(this.pendingKeys);
    for (let i = 0; i < keys.length; i++) {
      const key = keys[i];
      if (!this.desiredKeys.has(key)) {
        this.pendingKeys.delete(key);
        continue;
      }
      const cz = (key % 65536) - 32768;
      const cx = Math.floor(key / 65536) - 32768;
      this.buildSync(key, cx, cz);
    }
  }

  /** Pre-build immediate sightline chunks synchronously on cold boot so frame 1 is rich with reeds & terrain. */
  seedInitialImmediate(worldX: number, worldZ: number, aimDirX = 0, aimDirZ = -1): void {
    const gl = this.gl;
    const templates = this.templates;
    if (!gl || !templates) return;
    const pcx = Math.round(worldX / CHUNK_SIZE);
    const pcz = Math.round(worldZ / CHUNK_SIZE);
    const ax = Math.round(aimDirX);
    const az = Math.round(aimDirZ);

    const priority: Array<[number, number]> = [
      [pcx, pcz],
      [pcx + ax, pcz + az],
      [pcx + ax * 2, pcz + az * 2],
      [pcx - 1, pcz],
      [pcx + 1, pcz],
      [pcx, pcz - 1],
      [pcx, pcz + 1],
    ];
    for (let i = 0; i < priority.length; i++) {
      const [cx, cz] = priority[i];
      if (Math.abs(cx - pcx) > CHUNK_GRID_RADIUS || Math.abs(cz - pcz) > CHUNK_GRID_RADIUS) continue;
      const key = makeChunkKey(cx, cz);
      this.desiredKeys.add(key);
      if (!this.chunks.has(key)) {
        const geo = buildChunkGeometry(cx, cz, CHUNK_SIZE, this.segments);
        const fol = buildChunkFoliage(cx, cz, CHUNK_SIZE);
        this.chunks.set(
          key,
          new ChunkResource(
            gl,
            this.pools,
            key,
            cx,
            cz,
            geo.vertices,
            geo.indices,
            geo.minY,
            geo.maxY,
            templates,
            fol.reeds,
            fol.reedCount,
            fol.treeVariants,
            fol.treeVariantCounts,
            fol.stalks,
            fol.stalkCount,
            fol.saltNodes,
            fol.saltCount,
            fol.resinNodes,
            fol.resinCount,
            fol.shardNodes,
            fol.shardCount,
            fol.cairnNodes,
            fol.cairnCount,
            fol.poleNodes,
            fol.poleCount,
            fol.polyNodes,
            fol.polyCount,
            fol.slabNodes,
            fol.slabCount,
            this.resourceSystem
          )
        );
      }
    }
    this.notifyCount();
    this.update(worldX, worldZ);
  }

  /**
   * Culls visible chunks once per frame (zero per-frame allocations) and draws terrain.
   * Archetype-first foliage/resource/mote passes reuse `this.visibleChunks` directly.
   */
  renderTerrain(
    gl: WebGL2RenderingContext,
    glState: GLState,
    frustum: FrustumCamera,
    originOffsetX: number,
    originOffsetZ: number,
    uChunkLocalOriginLoc: WebGLUniformLocation | null
  ): void {
    const originBuf = this.chunkLocalOrigin;
    const vis = this.visibleChunks;
    vis.length = 0;

    for (const chunk of this.chunks.values()) {
      const lx = chunk.worldCenterX - originOffsetX;
      const lz = chunk.worldCenterZ - originOffsetZ;

      // Generous vertical pad (+18m) keeps tall trees/stalks in the shared visible chunk list
      if (
        !frustum.isAABBInFrustum(
          lx - HALF_CHUNK_SIZE - 4.0,
          chunk.minY - 1.5,
          lz - HALF_CHUNK_SIZE - 4.0,
          lx + HALF_CHUNK_SIZE + 4.0,
          chunk.maxY + 18.0,
          lz + HALF_CHUNK_SIZE + 4.0
        )
      ) {
        continue;
      }

      vis.push(chunk);
      originBuf[0] = lx;
      originBuf[1] = 0;
      originBuf[2] = lz;
      gl.uniform3fv(uChunkLocalOriginLoc, originBuf);
      glState.bindVertexArray(chunk.vao);
      gl.drawElements(gl.TRIANGLES, chunk.indexCount, gl.UNSIGNED_SHORT, 0);
    }
    this.lastVisibleCount = vis.length;
    glState.bindVertexArray(null);
  }

  private readonly domainOverlapChunks: ChunkResource[] = [];

  /**
   * Zero-alloc terrain cull + draw split for Bend's walkable glass domain.
   * Non-overlapping ~21-24 chunks render immediately with default untouched terrainProgram (ZERO discard).
   * Only the 1-4 overlapping chunks are returned inside `getDomainOverlapChunks()` for the 3-step glass swap.
   */
  renderTerrainWithDomainSplit(
    gl: WebGL2RenderingContext,
    glState: GLState,
    frustum: FrustumCamera,
    originOffsetX: number,
    originOffsetZ: number,
    uChunkLocalOriginLoc: WebGLUniformLocation | null,
    domainActive: boolean,
    domainLocalX: number,
    domainLocalZ: number,
    domainRadius: number
  ): ChunkResource[] {
    const originBuf = this.chunkLocalOrigin;
    const vis = this.visibleChunks;
    const overlap = this.domainOverlapChunks;
    vis.length = 0;
    overlap.length = 0;

    const rSq = domainRadius * domainRadius;

    for (const chunk of this.chunks.values()) {
      const lx = chunk.worldCenterX - originOffsetX;
      const lz = chunk.worldCenterZ - originOffsetZ;

      if (
        !frustum.isAABBInFrustum(
          lx - HALF_CHUNK_SIZE - 4.0,
          chunk.minY - 1.5,
          lz - HALF_CHUNK_SIZE - 4.0,
          lx + HALF_CHUNK_SIZE + 4.0,
          chunk.maxY + 18.0,
          lz + HALF_CHUNK_SIZE + 4.0
        )
      ) {
        continue;
      }

      vis.push(chunk);

      if (domainActive) {
        const cx = Math.max(lx - HALF_CHUNK_SIZE, Math.min(domainLocalX, lx + HALF_CHUNK_SIZE));
        const cz = Math.max(lz - HALF_CHUNK_SIZE, Math.min(domainLocalZ, lz + HALF_CHUNK_SIZE));
        const dx = domainLocalX - cx;
        const dz = domainLocalZ - cz;
        if (dx * dx + dz * dz <= rSq) {
          overlap.push(chunk);
          continue;
        }
      }

      originBuf[0] = lx;
      originBuf[1] = 0;
      originBuf[2] = lz;
      gl.uniform3fv(uChunkLocalOriginLoc, originBuf);
      glState.bindVertexArray(chunk.vao);
      gl.drawElements(gl.TRIANGLES, chunk.indexCount, gl.UNSIGNED_SHORT, 0);
    }

    this.lastVisibleCount = vis.length;
    glState.bindVertexArray(null);
    return overlap;
  }

  /** Draws a previously split subset of chunks (e.g. 1-4 Bend domain chunks). */
  drawChunkSubset(
    gl: WebGL2RenderingContext,
    glState: GLState,
    subset: readonly ChunkResource[],
    originOffsetX: number,
    originOffsetZ: number,
    uChunkLocalOriginLoc: WebGLUniformLocation | null
  ): void {
    const originBuf = this.chunkLocalOrigin;
    for (let i = 0; i < subset.length; i++) {
      const chunk = subset[i];
      originBuf[0] = chunk.worldCenterX - originOffsetX;
      originBuf[1] = 0;
      originBuf[2] = chunk.worldCenterZ - originOffsetZ;
      gl.uniform3fv(uChunkLocalOriginLoc, originBuf);
      glState.bindVertexArray(chunk.vao);
      gl.drawElements(gl.TRIANGLES, chunk.indexCount, gl.UNSIGNED_SHORT, 0);
    }
    glState.bindVertexArray(null);
  }

  /** Archetype-first instanced opaque foliage pass ('reeds' | 'stalks') reusing visibleChunks. */
  renderFoliageLayer(
    gl: WebGL2RenderingContext,
    glState: GLState,
    layer: 'reeds' | 'stalks',
    indexCount: number,
    originOffsetX: number,
    originOffsetZ: number,
    camPosX: number,
    camPosZ: number,
    uChunkLocalOriginLoc: WebGLUniformLocation | null
  ): void {
    const originBuf = this.chunkLocalOrigin;
    const vis = this.visibleChunks;
    const isReeds = layer === 'reeds';
    for (let i = 0; i < vis.length; i++) {
      const chunk = vis[i];
      const gpuLayer = chunk[layer];
      if (!gpuLayer || gpuLayer.count <= 0) continue;

      const lx = chunk.worldCenterX - originOffsetX;
      const lz = chunk.worldCenterZ - originOffsetZ;
      if (isReeds && chunkAabbDistSqXZ(lx, lz, camPosX, camPosZ) > REED_CULL_DIST_SQ) continue;

      originBuf[0] = lx;
      originBuf[1] = 0;
      originBuf[2] = lz;
      gl.uniform3fv(uChunkLocalOriginLoc, originBuf);
      glState.bindVertexArray(gpuLayer.vao);
      gl.drawElementsInstanced(gl.TRIANGLES, indexCount, gl.UNSIGNED_SHORT, 0, gpuLayer.count);
    }
    glState.bindVertexArray(null);
  }

  /** Archetype-first fractal tree variant pass (0..3) reusing visibleChunks. */
  renderTreeVariantLayer(
    gl: WebGL2RenderingContext,
    glState: GLState,
    variantIdx: 0 | 1 | 2 | 3,
    indexCount: number,
    originOffsetX: number,
    originOffsetZ: number,
    uChunkLocalOriginLoc: WebGLUniformLocation | null
  ): void {
    const originBuf = this.chunkLocalOrigin;
    const vis = this.visibleChunks;
    for (let i = 0; i < vis.length; i++) {
      const chunk = vis[i];
      const gpuLayer = chunk.treeVariants[variantIdx];
      if (!gpuLayer || gpuLayer.count <= 0) continue;

      originBuf[0] = chunk.worldCenterX - originOffsetX;
      originBuf[1] = 0;
      originBuf[2] = chunk.worldCenterZ - originOffsetZ;
      gl.uniform3fv(uChunkLocalOriginLoc, originBuf);
      glState.bindVertexArray(gpuLayer.vao);
      gl.drawElementsInstanced(gl.TRIANGLES, indexCount, gl.UNSIGNED_SHORT, 0, gpuLayer.count);
    }
    glState.bindVertexArray(null);
  }

  /** Archetype-first biome-locked resource pass (salt | resin | shard) reusing visibleChunks. */
  renderResourceLayer(
    gl: WebGL2RenderingContext,
    glState: GLState,
    type: ResourceType,
    indexCount: number,
    originOffsetX: number,
    originOffsetZ: number,
    camPosX: number,
    camPosZ: number,
    uChunkLocalOriginLoc: WebGLUniformLocation | null
  ): void {
    const originBuf = this.chunkLocalOrigin;
    const vis = this.visibleChunks;
    for (let i = 0; i < vis.length; i++) {
      const chunk = vis[i];
      const rl = chunk.getResourceLayer(type);
      if (!rl || rl.count <= 0) continue;

      const lx = chunk.worldCenterX - originOffsetX;
      const lz = chunk.worldCenterZ - originOffsetZ;
      if (chunkAabbDistSqXZ(lx, lz, camPosX, camPosZ) > RESOURCE_CULL_DIST_SQ) continue;

      originBuf[0] = lx;
      originBuf[1] = 0;
      originBuf[2] = lz;
      gl.uniform3fv(uChunkLocalOriginLoc, originBuf);
      glState.bindVertexArray(rl.vao);
      gl.drawElementsInstanced(gl.TRIANGLES, indexCount, gl.UNSIGNED_SHORT, 0, rl.count);
    }
    glState.bindVertexArray(null);
  }

  /** Archetype-first drifting motes pass sharing each resource's DYNAMIC_DRAW 16B VBO. */
  renderResourceMotesLayer(
    gl: WebGL2RenderingContext,
    glState: GLState,
    type: ResourceType,
    moteIndexCount: number,
    originOffsetX: number,
    originOffsetZ: number,
    camPosX: number,
    camPosZ: number,
    uChunkLocalOriginLoc: WebGLUniformLocation | null
  ): void {
    const originBuf = this.chunkLocalOrigin;
    const vis = this.visibleChunks;
    for (let i = 0; i < vis.length; i++) {
      const chunk = vis[i];
      const rl = chunk.getResourceLayer(type);
      if (!rl || rl.count <= 0) continue;

      const lx = chunk.worldCenterX - originOffsetX;
      const lz = chunk.worldCenterZ - originOffsetZ;
      if (chunkAabbDistSqXZ(lx, lz, camPosX, camPosZ) > RESOURCE_CULL_DIST_SQ) continue;

      originBuf[0] = lx;
      originBuf[1] = 0;
      originBuf[2] = lz;
      gl.uniform3fv(uChunkLocalOriginLoc, originBuf);
      glState.bindVertexArray(rl.moteVao);
      gl.drawElementsInstanced(gl.TRIANGLES, moteIndexCount, gl.UNSIGNED_SHORT, 0, rl.count);
    }
    glState.bindVertexArray(null);
  }

  /** Archetype-first Phase 3 sparse storytelling prop pass reusing visibleChunks. */
  renderPropLayer(
    gl: WebGL2RenderingContext,
    glState: GLState,
    kind: PropKind,
    indexCount: number,
    originOffsetX: number,
    originOffsetZ: number,
    camPosX: number,
    camPosZ: number,
    uChunkLocalOriginLoc: WebGLUniformLocation | null
  ): void {
    const originBuf = this.chunkLocalOrigin;
    const vis = this.visibleChunks;
    for (let i = 0; i < vis.length; i++) {
      const chunk = vis[i];
      const pl = chunk.getPropLayer(kind);
      if (!pl || pl.count <= 0) continue;

      const lx = chunk.worldCenterX - originOffsetX;
      const lz = chunk.worldCenterZ - originOffsetZ;
      if (chunkAabbDistSqXZ(lx, lz, camPosX, camPosZ) > PROP_CULL_DIST_SQ) continue;

      originBuf[0] = lx;
      originBuf[1] = 0;
      originBuf[2] = lz;
      gl.uniform3fv(uChunkLocalOriginLoc, originBuf);
      glState.bindVertexArray(pl.vao);
      gl.drawElementsInstanced(gl.TRIANGLES, indexCount, gl.UNSIGNED_SHORT, 0, pl.count);
    }
    glState.bindVertexArray(null);
  }

  /**
   * Zero-rebuild in-place 16-byte harvest update via gl.bufferSubData().
   * Overwrites the node's vec4 slice (setting w = 0.0) to collapse BOTH mesh and drifting motes.
   */
  zeroResourceNodeInstance(chunkKey: number, type: ResourceType, idx: number): boolean {
    const gl = this.gl;
    if (!gl) return false;
    const chunk = this.chunks.get(chunkKey);
    if (!chunk) return false;
    const rl = chunk.getResourceLayer(type);
    if (!rl || idx < 0 || idx >= rl.count) return false;

    const baseFloat = idx * INSTANCE_STRIDE_FLOATS;
    rl.data[baseFloat + 3] = 0.0;
    gl.bindBuffer(gl.ARRAY_BUFFER, rl.instanceVbo);
    gl.bufferSubData(gl.ARRAY_BUFFER, baseFloat * 4, ZERO_INSTANCE_SLICE);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    return true;
  }

  /** Zero-allocation proximity scan for nearest uncollected resource node within `maxDist`. */
  findNearestUncollectedResource(
    worldX: number,
    worldY: number,
    worldZ: number,
    maxDist: number,
    out: NearestResourceHit
  ): boolean {
    out.found = false;
    out.dist = maxDist;
    const pcx = Math.round(worldX / CHUNK_SIZE);
    const pcz = Math.round(worldZ / CHUNK_SIZE);
    const types: ReadonlyArray<ResourceType> = ['salt', 'resin', 'shard'];

    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        const key = makeChunkKey(pcx + dx, pcz + dz);
        const chunk = this.chunks.get(key);
        if (!chunk) continue;

        for (let t = 0; t < types.length; t++) {
          const type = types[t];
          const rl = chunk.getResourceLayer(type);
          if (!rl || rl.count <= 0) continue;
          const data = rl.data;

          for (let i = 0; i < rl.count; i++) {
            const base = i * INSTANCE_STRIDE_FLOATS;
            if (data[base + 3] <= 0.001) continue;
            const wx = chunk.worldCenterX + data[base];
            const wy = data[base + 1];
            const wz = chunk.worldCenterZ + data[base + 2];
            const d = Math.hypot(wx - worldX, wz - worldZ);
            if (d <= out.dist && Math.abs(wy - worldY) <= 2.8) {
              out.found = true;
              out.chunkKey = key;
              out.cx = chunk.cx;
              out.cz = chunk.cz;
              out.type = type;
              out.idx = i;
              out.dist = d;
              out.worldX = wx;
              out.worldY = wy;
              out.worldZ = wz;
            }
          }
        }
      }
    }
    return out.found;
  }

  getVisibleCount(): number {
    return this.lastVisibleCount;
  }

  getLoadedCount(): number {
    return this.chunks.size;
  }

  getTargetGridCount(): number {
    return this.getTargetCount();
  }

  disposeGL(gl: WebGL2RenderingContext, contextLost = false): void {
    for (const chunk of this.chunks.values()) {
      chunk.dispose(gl, null, contextLost);
    }
    this.chunks.clear();
    this.visibleChunks.length = 0;
    this.pendingKeys.clear();
    if (contextLost) {
      this.pools.terrainVbo.resetWithoutDelete();
      this.pools.terrainIbo.resetWithoutDelete();
      this.pools.instanceVbo.resetWithoutDelete();
    } else {
      const del = (b: WebGLBuffer) => gl.deleteBuffer(b);
      this.pools.terrainVbo.disposeAll(del);
      this.pools.terrainIbo.disposeAll(del);
      this.pools.instanceVbo.disposeAll(del);
    }
    this.lastPlayerChunkX = Number.NaN;
    this.lastPlayerChunkZ = Number.NaN;
  }

  destroy(): void {
    if (this.gl) {
      this.disposeGL(this.gl, false);
    }
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.gl = null;
    this.templates = null;
  }
}
