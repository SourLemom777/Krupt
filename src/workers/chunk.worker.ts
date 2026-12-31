/// <reference lib="webworker" />
import { buildChunkGeometry } from '../shared/chunkGeometry';
import { setWorldSeed } from '../shared/dreamMath';
import { buildChunkFoliage } from '../shared/poissonScatter';
import { filterNonEmptyTransferables } from '../shared/transferUtils';
import type { AtomicChunkRequest, AtomicChunkResponse } from '../core/BabylTypes';

export type { AtomicChunkRequest, AtomicChunkResponse };

const workerScope = self as DedicatedWorkerGlobalScope;
let workerSeed = 0;

/**
 * Atomic chunk worker (Stage 2 & Stage 3):
 * Combines terrain VBO/IBO (with perimeter skirts), Bridson Poisson Disk foliage,
 * AND biome-locked resource instance buffers into ONE transferable payload stamped
 * with generationId and world seed. Strictly skips byteLength === 0 buffers when transferring.
 */
workerScope.onmessage = (event: MessageEvent<AtomicChunkRequest>) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === 'SET_SEED') {
    workerSeed = setWorldSeed(msg.seed);
    return;
  }

  if (msg.type !== 'build') return;
  const reqSeed = msg.seed >>> 0;
  if (reqSeed !== workerSeed) {
    workerSeed = setWorldSeed(reqSeed);
  }

  const geo = buildChunkGeometry(msg.cx, msg.cz, msg.size, msg.segments);
  const foliage = buildChunkFoliage(msg.cx, msg.cz, msg.size);

  const response: AtomicChunkResponse = {
    type: 'built',
    key: msg.key,
    cx: geo.cx,
    cz: geo.cz,
    vertices: geo.vertices,
    indices: geo.indices,
    vertexCount: geo.vertexCount,
    indexCount: geo.indexCount,
    minY: geo.minY,
    maxY: geo.maxY,
    reeds: foliage.reeds,
    reedCount: foliage.reedCount,
    treeVariants: foliage.treeVariants,
    treeVariantCounts: foliage.treeVariantCounts,
    stalks: foliage.stalks,
    stalkCount: foliage.stalkCount,
    saltNodes: foliage.saltNodes,
    saltCount: foliage.saltCount,
    resinNodes: foliage.resinNodes,
    resinCount: foliage.resinCount,
    shardNodes: foliage.shardNodes,
    shardCount: foliage.shardCount,
    cairnNodes: foliage.cairnNodes,
    cairnCount: foliage.cairnCount,
    poleNodes: foliage.poleNodes,
    poleCount: foliage.poleCount,
    polyNodes: foliage.polyNodes,
    polyCount: foliage.polyCount,
    slabNodes: foliage.slabNodes,
    slabCount: foliage.slabCount,
    generationId: msg.generationId,
    seed: reqSeed,
  };

  const transferables = filterNonEmptyTransferables([
    geo.vertices.buffer,
    geo.indices.buffer,
    foliage.reeds.buffer,
    foliage.treeVariants[0].buffer,
    foliage.treeVariants[1].buffer,
    foliage.treeVariants[2].buffer,
    foliage.treeVariants[3].buffer,
    foliage.stalks.buffer,
    foliage.saltNodes.buffer,
    foliage.resinNodes.buffer,
    foliage.shardNodes.buffer,
    foliage.cairnNodes.buffer,
    foliage.poleNodes.buffer,
    foliage.polyNodes.buffer,
    foliage.slabNodes.buffer,
  ]);

  workerScope.postMessage(response, transferables);
};
