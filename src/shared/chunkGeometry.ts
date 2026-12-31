import { CHUNK_SEGMENTS, CHUNK_SIZE, SKIRT_DEPTH, getDreamHeight } from './dreamMath';
import type { ChunkGeometryData } from '../core/BabylTypes';
export type { ChunkGeometryData };

export const TERRAIN_VERTEX_STRIDE_FLOATS = 6;
export const TERRAIN_VERTEX_STRIDE_BYTES = TERRAIN_VERTEX_STRIDE_FLOATS * 4;

// Reusable (SEGMENTS + 3)^2 scratch height grid to eliminate redundant getDreamHeight() calls
let scratchHeights = new Float32Array((CHUNK_SEGMENTS + 3) * (CHUNK_SEGMENTS + 3));

function ensureHeightScratch(paddedDim: number): Float32Array {
  const needed = paddedDim * paddedDim;
  if (scratchHeights.length < needed) {
    scratchHeights = new Float32Array(needed);
  }
  return scratchHeights;
}

/**
 * Builds deterministic chunk geometry centered at (cx * CHUNK_SIZE, cz * CHUNK_SIZE).
 * Mobile TBDR Phase 1 optimizations:
 * - Grid-cached heights in a reusable (SEGMENTS + 3)^2 scratch Float32Array so
 *   central-difference normals read adjacent cells instead of re-sampling noise per axis.
 * - Flat-chunk collapse: when interior minY === 0 && maxY === 0, emits strictly
 *   8 vertices & 10 triangles (2 surface tris + 8 perimeter skirt tris).
 * - Interleaved vertices [px, py, pz, nx, ny, nz] (24 bytes/vert) for hybrid smooth/faceted normals.
 * - Strictly < 65,535 vertices for 16-bit Uint16Array indices (gl.UNSIGNED_SHORT).
 */
export function buildChunkGeometry(
  cx: number,
  cz: number,
  size = CHUNK_SIZE,
  segments = CHUNK_SEGMENTS
): ChunkGeometryData {
  const vertsPerSide = segments + 1;
  const paddedDim = segments + 3; // indices 0..segments+2 map to grid -1..segments+1
  const gridVertexCount = vertsPerSide * vertsPerSide;
  const skirtVertexCount = vertsPerSide * 4;
  const fullVertexCount = gridVertexCount + skirtVertexCount;

  if (fullVertexCount >= 65535) {
    throw new Error(`Chunk vertex count ${fullVertexCount} exceeds Uint16Array limit (65,535).`);
  }

  const halfSize = size * 0.5;
  const step = size / segments;
  const worldCenterX = cx * size;
  const worldCenterZ = cz * size;

  // 1. Sample interior + 1-cell border heights once into scratch cache
  const heights = ensureHeightScratch(paddedDim);
  let minY = Infinity;
  let maxY = -Infinity;

  for (let pz = 0; pz < paddedDim; pz++) {
    const localZ = -halfSize + (pz - 1) * step;
    const worldZ = worldCenterZ + localZ;
    const rowOff = pz * paddedDim;
    const isInteriorZ = pz >= 1 && pz <= segments + 1;

    for (let px = 0; px < paddedDim; px++) {
      const localX = -halfSize + (px - 1) * step;
      const worldX = worldCenterX + localX;
      const y = getDreamHeight(worldX, worldZ);
      heights[rowOff + px] = y;

      if (isInteriorZ && px >= 1 && px <= segments + 1) {
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  // 2. Flat-chunk 2-triangle collapse (2 surface tris + 8 perimeter skirt tris = 10 tris, 8 verts)
  if (minY === 0 && maxY === 0) {
    const vertices = new Float32Array(8 * TERRAIN_VERTEX_STRIDE_FLOATS);
    const corners: ReadonlyArray<[number, number]> = [
      [-halfSize, -halfSize], // 0: NW top
      [halfSize, -halfSize],  // 1: NE top
      [-halfSize, halfSize],  // 2: SW top
      [halfSize, halfSize],   // 3: SE top
    ];

    let vOff = 0;
    for (let i = 0; i < 4; i++) {
      vertices[vOff] = corners[i][0];
      vertices[vOff + 1] = 0;
      vertices[vOff + 2] = corners[i][1];
      vertices[vOff + 3] = 0;
      vertices[vOff + 4] = 1;
      vertices[vOff + 5] = 0;
      vOff += TERRAIN_VERTEX_STRIDE_FLOATS;
    }
    for (let i = 0; i < 4; i++) {
      vertices[vOff] = corners[i][0];
      vertices[vOff + 1] = -SKIRT_DEPTH;
      vertices[vOff + 2] = corners[i][1];
      vertices[vOff + 3] = 0;
      vertices[vOff + 4] = 1;
      vertices[vOff + 5] = 0;
      vOff += TERRAIN_VERTEX_STRIDE_FLOATS;
    }

    // 2 CCW (+Y) surface tris + 4 perimeter skirt quads (matching winding of full grid skirts)
    const indices = new Uint16Array([
      // Surface: NW-SW-NE, NE-SW-SE
      0, 2, 1,
      1, 2, 3,
      // North skirt (0 -> 1, facing -Z)
      0, 1, 4,
      1, 5, 4,
      // South skirt (2 -> 3, facing +Z)
      2, 6, 3,
      3, 6, 7,
      // West skirt (0 -> 2, facing -X)
      0, 4, 2,
      2, 4, 6,
      // East skirt (1 -> 3, facing +X)
      1, 3, 5,
      3, 7, 5,
    ]);

    return {
      cx,
      cz,
      vertices,
      indices,
      vertexCount: 8,
      indexCount: indices.length,
      minY: -SKIRT_DEPTH,
      maxY: 0,
    };
  }

  // 3. Full grid emit with central-difference normals directly from cached height cells
  const gridIndexCount = segments * segments * 6;
  const skirtIndexCount = segments * 4 * 6;
  const vertices = new Float32Array(fullVertexCount * TERRAIN_VERTEX_STRIDE_FLOATS);
  const indices = new Uint16Array(gridIndexCount + skirtIndexCount);
  const invTwoStep = 0.5 / step;
  let vOff = 0;

  for (let iz = 0; iz <= segments; iz++) {
    const localZ = -halfSize + iz * step;
    const pz = iz + 1;
    const rowC = pz * paddedDim;
    const rowN = (pz - 1) * paddedDim;
    const rowS = (pz + 1) * paddedDim;

    for (let ix = 0; ix <= segments; ix++) {
      const localX = -halfSize + ix * step;
      const px = ix + 1;
      const y = heights[rowC + px];

      const dhdx = (heights[rowC + px + 1] - heights[rowC + px - 1]) * invTwoStep;
      const dhdz = (heights[rowS + px] - heights[rowN + px]) * invTwoStep;
      const nx = -dhdx;
      const ny = 1.0;
      const nz = -dhdz;
      const invLen = 1.0 / (Math.hypot(nx, ny, nz) || 1.0);

      vertices[vOff] = localX;
      vertices[vOff + 1] = y;
      vertices[vOff + 2] = localZ;
      vertices[vOff + 3] = nx * invLen;
      vertices[vOff + 4] = ny * invLen;
      vertices[vOff + 5] = nz * invLen;
      vOff += TERRAIN_VERTEX_STRIDE_FLOATS;
    }
  }

  let iOff = 0;
  for (let iz = 0; iz < segments; iz++) {
    const row0 = iz * vertsPerSide;
    const row1 = (iz + 1) * vertsPerSide;

    for (let ix = 0; ix < segments; ix++) {
      const a = row0 + ix;
      const b = a + 1;
      const c = row1 + ix;
      const d = c + 1;

      indices[iOff++] = a;
      indices[iOff++] = c;
      indices[iOff++] = b;

      indices[iOff++] = b;
      indices[iOff++] = c;
      indices[iOff++] = d;
    }
  }

  // Extrude downward vertical perimeter skirts on all 4 edges
  let nextVert = gridVertexCount;
  const addSkirtVertex = (topIdx: number): number => {
    const tOff = topIdx * TERRAIN_VERTEX_STRIDE_FLOATS;
    const sy = vertices[tOff + 1] - SKIRT_DEPTH;
    if (sy < minY) minY = sy;
    vertices[vOff] = vertices[tOff];
    vertices[vOff + 1] = sy;
    vertices[vOff + 2] = vertices[tOff + 2];
    vertices[vOff + 3] = vertices[tOff + 3];
    vertices[vOff + 4] = vertices[tOff + 4];
    vertices[vOff + 5] = vertices[tOff + 5];
    vOff += TERRAIN_VERTEX_STRIDE_FLOATS;
    return nextVert++;
  };

  // North edge (iz = 0, facing -Z)
  let prevTop = 0;
  let prevBot = addSkirtVertex(prevTop);
  for (let ix = 1; ix <= segments; ix++) {
    const top = ix;
    const bot = addSkirtVertex(top);
    indices[iOff++] = prevTop;
    indices[iOff++] = top;
    indices[iOff++] = prevBot;
    indices[iOff++] = top;
    indices[iOff++] = bot;
    indices[iOff++] = prevBot;
    prevTop = top;
    prevBot = bot;
  }

  // South edge (iz = segments, facing +Z)
  prevTop = segments * vertsPerSide;
  prevBot = addSkirtVertex(prevTop);
  for (let ix = 1; ix <= segments; ix++) {
    const top = segments * vertsPerSide + ix;
    const bot = addSkirtVertex(top);
    indices[iOff++] = prevTop;
    indices[iOff++] = prevBot;
    indices[iOff++] = top;
    indices[iOff++] = top;
    indices[iOff++] = prevBot;
    indices[iOff++] = bot;
    prevTop = top;
    prevBot = bot;
  }

  // West edge (ix = 0, facing -X)
  prevTop = 0;
  prevBot = addSkirtVertex(prevTop);
  for (let iz = 1; iz <= segments; iz++) {
    const top = iz * vertsPerSide;
    const bot = addSkirtVertex(top);
    indices[iOff++] = prevTop;
    indices[iOff++] = prevBot;
    indices[iOff++] = top;
    indices[iOff++] = top;
    indices[iOff++] = prevBot;
    indices[iOff++] = bot;
    prevTop = top;
    prevBot = bot;
  }

  // East edge (ix = segments, facing +X)
  prevTop = segments;
  prevBot = addSkirtVertex(prevTop);
  for (let iz = 1; iz <= segments; iz++) {
    const top = iz * vertsPerSide + segments;
    const bot = addSkirtVertex(top);
    indices[iOff++] = prevTop;
    indices[iOff++] = top;
    indices[iOff++] = prevBot;
    indices[iOff++] = top;
    indices[iOff++] = bot;
    indices[iOff++] = prevBot;
    prevTop = top;
    prevBot = bot;
  }

  return {
    cx,
    cz,
    vertices,
    indices,
    vertexCount: fullVertexCount,
    indexCount: iOff,
    minY,
    maxY,
  };
}
