/**
 * Deterministic 2D Bridson Poisson Disk sampler for uncanny instanced foliage & resources.
 *
 * Mobile TBDR Phase 1 optimization:
 * Outputs compact 16-byte compressed vec4 Float32Array buffers (4 floats per instance):
 *   [localX, localY, localZ, packedScaleYaw]
 * where:
 *   packedScaleYaw = scale <= 0 ? 0.0 : clamp(floor(scale * 256), 1, 4095) + clamp(normYaw, 0.0, 0.999)
 * Vertex shaders unpack in 3 ALU ops and derive phaseSeed/tint deterministically from world XZ.
 */

import type { FoliageInstanceBuffers } from '../core/BabylTypes';
import {
  CHUNK_SIZE,
  fbm3,
  getDreamHeight,
  getWorldSeed,
  isAmphitheaterZone,
  isMirrorFlatBasin,
  isStoneCauseway,
  mix32,
} from './dreamMath';
import { getLandmarkForCell, LANDMARK_CELL_SIZE } from './landmarkGrid';
import { isInsideStructureFootprint } from './structureGrid';

export const INSTANCE_STRIDE_FLOATS = 4;
export const INSTANCE_STRIDE_BYTES = INSTANCE_STRIDE_FLOATS * 4;
const TAU = Math.PI * 2.0;

/**
 * Packs scale (> 0) and yaw (radians) into a single IEEE-754 float matching GLSL unpack:
 *   scale = floor(w) * (1.0 / 256.0)
 *   rotY  = fract(w) * 6.2831853
 * Strict upper clamp on normYaw (0.999) prevents float carry into the integer scale field.
 */
export function packInstanceScaleYaw(scale: number, rotY: number): number {
  if (scale <= 0.0) return 0.0;
  const wrappedYaw = ((rotY % TAU) + TAU) % TAU;
  const normYaw = Math.min(0.999, Math.max(0.0, wrappedYaw / TAU));
  const quantScale = Math.max(1, Math.min(4095, Math.floor(scale * 256.0)));
  return quantScale + normYaw;
}

/** Unpacks quantized scale from packed vec4.w (mirrors GLSL `floor(w) / 256.0`). */
export function unpackInstanceScale(packedW: number): number {
  if (packedW <= 0.0) return 0.0;
  return Math.floor(packedW) * (1.0 / 256.0);
}

/** Unpacks yaw in radians [0, 2*PI) from packed vec4.w (mirrors GLSL `fract(w) * 6.2831853`). */
export function unpackInstanceYaw(packedW: number): number {
  if (packedW <= 0.0) return 0.0;
  return (packedW - Math.floor(packedW)) * TAU;
}

/** Deterministic Mulberry32 PRNG keyed per chunk coordinate + active world seed. */
function createRng(cx: number, cz: number, salt: number): () => number {
  const ws = getWorldSeed();
  const seedMix = ws === 0 ? 0x6d2b79f5 : ((0x6d2b79f5 ^ mix32(ws)) | 0);
  let a = (cx * 73856093) ^ (cz * 19349663) ^ (salt * 83492791) ^ seedMix;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Pure 2D Bridson Poisson Disk sampling inside a square [-half, +half]^2.
 * Returns flat interleaved (x, z) pairs guaranteed separated by >= minDist.
 */
export function sampleBridsonPoisson2D(
  size: number,
  minDist: number,
  maxPoints: number,
  rng: () => number,
  attemptsPerPoint = 14
): Float32Array {
  const cellSize = minDist / Math.SQRT2;
  const gridDim = Math.max(1, Math.ceil(size / cellSize));
  const grid = new Int32Array(gridDim * gridDim);
  grid.fill(-1);

  const ptsX: number[] = [];
  const ptsZ: number[] = [];
  const active: number[] = [];
  const half = size * 0.5;
  const minDistSq = minDist * minDist;

  const insert = (x: number, z: number) => {
    const idx = ptsX.length;
    ptsX.push(x);
    ptsZ.push(z);
    active.push(idx);
    const gx = Math.min(gridDim - 1, Math.max(0, Math.floor((x + half) / cellSize)));
    const gz = Math.min(gridDim - 1, Math.max(0, Math.floor((z + half) / cellSize)));
    grid[gz * gridDim + gx] = idx;
  };

  insert((rng() - 0.5) * size, (rng() - 0.5) * size);

  while (active.length > 0 && ptsX.length < maxPoints) {
    const pickIdx = Math.floor(rng() * active.length);
    const baseIdx = active[pickIdx];
    const bx = ptsX[baseIdx];
    const bz = ptsZ[baseIdx];
    let found = false;

    for (let a = 0; a < attemptsPerPoint; a++) {
      const ang = rng() * TAU;
      const rad = minDist * (1.0 + rng());
      const nx = bx + Math.cos(ang) * rad;
      const nz = bz + Math.sin(ang) * rad;

      if (nx < -half || nx > half || nz < -half || nz > half) continue;

      const gx = Math.floor((nx + half) / cellSize);
      const gz = Math.floor((nz + half) / cellSize);
      let ok = true;

      for (let dz = -2; dz <= 2 && ok; dz++) {
        const cz = gz + dz;
        if (cz < 0 || cz >= gridDim) continue;
        for (let dx = -2; dx <= 2; dx++) {
          const cx = gx + dx;
          if (cx < 0 || cx >= gridDim) continue;
          const neighbor = grid[cz * gridDim + cx];
          if (neighbor === -1) continue;
          const ox = ptsX[neighbor] - nx;
          const oz = ptsZ[neighbor] - nz;
          if (ox * ox + oz * oz < minDistSq) {
            ok = false;
            break;
          }
        }
      }

      if (ok) {
        insert(nx, nz);
        found = true;
        if (ptsX.length >= maxPoints) break;
      }
    }

    if (!found) {
      active[pickIdx] = active[active.length - 1];
      active.pop();
    }
  }

  const out = new Float32Array(ptsX.length * 2);
  for (let i = 0; i < ptsX.length; i++) {
    out[i * 2] = ptsX[i];
    out[i * 2 + 1] = ptsZ[i];
  }
  return out;
}

/** Ensures foliage never spawns inside a landmark plinth or doorway void. */
function isInsideLandmarkCore(worldX: number, worldZ: number): boolean {
  const pcx = Math.round(worldX / LANDMARK_CELL_SIZE);
  const pcz = Math.round(worldZ / LANDMARK_CELL_SIZE);
  const lm = getLandmarkForCell(pcx, pcz);
  const dist = Math.hypot(worldX - lm.worldX, worldZ - lm.worldZ);
  return dist < (lm.kind === 'doorway' ? 20.0 : 12.0);
}

/** Distance to nearest 40-foot doorway for oversized fossilized stalks. */
function getDoorwayProximity(worldX: number, worldZ: number): number {
  const pcx = Math.round(worldX / LANDMARK_CELL_SIZE);
  const pcz = Math.round(worldZ / LANDMARK_CELL_SIZE);
  const lm = getLandmarkForCell(pcx, pcz);
  if (lm.kind !== 'doorway') return Infinity;
  return Math.hypot(worldX - lm.worldX, worldZ - lm.worldZ);
}

/**
 * Generates atomic chunk foliage & resource buffers evaluated strictly post-flattening
 * against shared/dreamMath.ts in compact 16-byte vec4 format.
 */
export function buildChunkFoliage(
  cx: number,
  cz: number,
  size = CHUNK_SIZE
): FoliageInstanceBuffers {
  const worldCenterX = cx * size;
  const worldCenterZ = cz * size;

  // 1. Wider sweeping reed fields across Mirror Flats (opaque 3-5 tri tapered clumps)
  const reedRng = createRng(cx, cz, 11);
  const reedCandidates = sampleBridsonPoisson2D(size, 4.6, 540, reedRng, 10);
  const reedTmp: number[] = [];

  for (let i = 0; i < reedCandidates.length; i += 2) {
    const lx = reedCandidates[i];
    const lz = reedCandidates[i + 1];
    const wx = worldCenterX + lx;
    const wz = worldCenterZ + lz;

    if (isInsideLandmarkCore(wx, wz)) continue;
    if (!isMirrorFlatBasin(wx, wz)) continue;

    const drift = fbm3(wx * 0.014 - 4.3, wz * 0.014 + 8.7);
    if (drift < 0.34) continue;

    const y = getDreamHeight(wx, wz);
    const scale = 0.85 + reedRng() * 0.95 + (drift - 0.34) * 0.9;
    const rotY = reedRng() * TAU;

    reedTmp.push(lx, y, lz, packInstanceScaleYaw(scale, rotY));
  }

  // 2. 4 distinct angular fractal tree archetypes clamped strictly above water/wet rim (y > 0.35m)
  const treeRng = createRng(cx, cz, 29);
  const treeCandidates = sampleBridsonPoisson2D(size, 22.0, 34, treeRng, 12);
  const variantTmps: [number[], number[], number[], number[]] = [[], [], [], []];

  for (let i = 0; i < treeCandidates.length; i += 2) {
    const lx = treeCandidates[i];
    const lz = treeCandidates[i + 1];
    const wx = worldCenterX + lx;
    const wz = worldCenterZ + lz;

    if (isInsideLandmarkCore(wx, wz)) continue;
    const y = getDreamHeight(wx, wz);
    if (y <= 0.45 || y > 22.5) continue;
    if (y <= 1.05 && isStoneCauseway(wx, wz)) continue;
    const dHx = getDreamHeight(wx + 1.2, wz) - getDreamHeight(wx - 1.2, wz);
    const dHz = getDreamHeight(wx, wz + 1.2) - getDreamHeight(wx, wz - 1.2);
    const normalY = 2.4 / Math.hypot(dHx, 2.4, dHz);
    if (normalY <= 0.82) continue;

    const archetype = Math.floor(treeRng() * 4) % 4;
    const scale = 0.78 + treeRng() * 0.78;
    const rotY = treeRng() * TAU;
    const packedW = packInstanceScaleYaw(scale, rotY);

    variantTmps[archetype].push(lx, y - 0.14, lz, packedW);
  }

  const treeVariants: [Float32Array, Float32Array, Float32Array, Float32Array] = [
    new Float32Array(variantTmps[0]),
    new Float32Array(variantTmps[1]),
    new Float32Array(variantTmps[2]),
    new Float32Array(variantTmps[3]),
  ];
  const treeVariantCounts: [number, number, number, number] = [
    variantTmps[0].length / INSTANCE_STRIDE_FLOATS,
    variantTmps[1].length / INSTANCE_STRIDE_FLOATS,
    variantTmps[2].length / INSTANCE_STRIDE_FLOATS,
    variantTmps[3].length / INSTANCE_STRIDE_FLOATS,
  ];

  // 3. Oversized fossilized stalks clustering subtly around 40-foot brutalist doorways
  const stalkRng = createRng(cx, cz, 47);
  const stalkCandidates = sampleBridsonPoisson2D(size, 11.0, 60, stalkRng, 12);
  const stalkTmp: number[] = [];

  for (let i = 0; i < stalkCandidates.length; i += 2) {
    const lx = stalkCandidates[i];
    const lz = stalkCandidates[i + 1];
    const wx = worldCenterX + lx;
    const wz = worldCenterZ + lz;

    const doorDist = getDoorwayProximity(wx, wz);
    if (doorDist < 19.0 || doorDist > 64.0) continue;

    const y = getDreamHeight(wx, wz);
    const scale = 1.0 + stalkRng() * 1.1;
    const rotY = stalkRng() * TAU;

    stalkTmp.push(lx, y - 0.1, lz, packInstanceScaleYaw(scale, rotY));
  }

  // 4. Stage 3 Biome-Locked Resource Nodes (16B vec4/instance, w=0.0 when harvested)
  const saltRng = createRng(cx, cz, 83);
  const saltCandidates = sampleBridsonPoisson2D(size, 9.5, 240, saltRng, 12);
  const saltTmp: number[] = [];
  for (let i = 0; i < saltCandidates.length; i += 2) {
    if (saltTmp.length >= 32 * INSTANCE_STRIDE_FLOATS) break;
    const lx = saltCandidates[i];
    const lz = saltCandidates[i + 1];
    const wx = worldCenterX + lx;
    const wz = worldCenterZ + lz;
    if (isInsideLandmarkCore(wx, wz)) continue;
    if (isStoneCauseway(wx, wz)) continue;
    const y = getDreamHeight(wx, wz);
    if (y < 0.05 || y > 0.42) continue;
    const scale = 0.85 + saltRng() * 0.45;
    const rotY = saltRng() * TAU;
    saltTmp.push(lx, y - 0.04, lz, packInstanceScaleYaw(scale, rotY));
  }

  const resinRng = createRng(cx, cz, 101);
  const resinTmp: number[] = [];
  for (let v = 0; v < 4; v++) {
    const vBuf = variantTmps[v];
    const vCount = vBuf.length / INSTANCE_STRIDE_FLOATS;
    for (let t = 0; t < vCount; t++) {
      if (resinRng() > 0.58) continue;
      const baseOff = t * INSTANCE_STRIDE_FLOATS;
      const tx = vBuf[baseOff];
      const tz = vBuf[baseOff + 2];
      const ang = resinRng() * TAU;
      const dist = 2.0 + resinRng() * 3.0;
      const lx = tx + Math.cos(ang) * dist;
      const lz = tz + Math.sin(ang) * dist;
      const half = size * 0.5 - 1.0;
      if (lx < -half || lx > half || lz < -half || lz > half) continue;
      const wx = worldCenterX + lx;
      const wz = worldCenterZ + lz;
      if (isInsideLandmarkCore(wx, wz)) continue;
      const y = getDreamHeight(wx, wz);
      if (y <= 0.45 || y > 22.0) continue;
      if (y <= 1.05 && isStoneCauseway(wx, wz)) continue;
      const scale = 0.82 + resinRng() * 0.4;
      const rotY = resinRng() * TAU;
      resinTmp.push(lx, y - 0.03, lz, packInstanceScaleYaw(scale, rotY));
    }
  }
  if (resinTmp.length / INSTANCE_STRIDE_FLOATS < 4) {
    const resinCandidates = sampleBridsonPoisson2D(size, 24.0, 14, resinRng, 10);
    for (let i = 0; i < resinCandidates.length; i += 2) {
      const lx = resinCandidates[i];
      const lz = resinCandidates[i + 1];
      const wx = worldCenterX + lx;
      const wz = worldCenterZ + lz;
      if (isInsideLandmarkCore(wx, wz)) continue;
      const y = getDreamHeight(wx, wz);
      if (y <= 0.45 || y > 18.0) continue;
      if (y <= 1.05 && isStoneCauseway(wx, wz)) continue;
      const slopeEst =
        Math.abs(getDreamHeight(wx + 1.2, wz) - getDreamHeight(wx - 1.2, wz)) +
        Math.abs(getDreamHeight(wx, wz + 1.2) - getDreamHeight(wx, wz - 1.2));
      if (slopeEst > 2.2) continue;
      const scale = 0.8 + resinRng() * 0.35;
      const rotY = resinRng() * TAU;
      resinTmp.push(lx, y - 0.03, lz, packInstanceScaleYaw(scale, rotY));
    }
  }

  const shardRng = createRng(cx, cz, 131);
  const shardCandidates = sampleBridsonPoisson2D(size, 18.0, 26, shardRng, 12);
  const shardTmp: number[] = [];
  for (let i = 0; i < shardCandidates.length; i += 2) {
    const lx = shardCandidates[i];
    const lz = shardCandidates[i + 1];
    const wx = worldCenterX + lx;
    const wz = worldCenterZ + lz;
    if (isInsideLandmarkCore(wx, wz)) continue;
    const y = getDreamHeight(wx, wz);
    const inCrater = isAmphitheaterZone(wx, wz);
    if (y <= 8.0 && !inCrater) continue;
    if (y < -3.4) continue;
    const scale = 0.9 + shardRng() * 0.55;
    const rotY = shardRng() * TAU;
    shardTmp.push(lx, y - 0.08, lz, packInstanceScaleYaw(scale, rotY));
  }

  // 5. Phase 3 Sparse Environmental Storytelling Props (non-colliding, 16B vec4, caps 6/8/10/8)
  const isPropClear = (wx: number, wz: number): boolean => {
    if (isInsideLandmarkCore(wx, wz)) return false;
    if (isInsideStructureFootprint(wx, wz, 3.0)) return false;
    return true;
  };

  // 5a. Salt Cairns — outer margin of exposed stone causeways (~95m breadcrumb spacing), cap 6
  const cairnRng = createRng(cx, cz, 173);
  const cairnCandidates = sampleBridsonPoisson2D(size, 28.0, 48, cairnRng, 12);
  const cairnTmp: number[] = [];
  for (let i = 0; i < cairnCandidates.length; i += 2) {
    if (cairnTmp.length >= 6 * INSTANCE_STRIDE_FLOATS) break;
    const lx = cairnCandidates[i];
    const lz = cairnCandidates[i + 1];
    const wx = worldCenterX + lx;
    const wz = worldCenterZ + lz;
    if (!isPropClear(wx, wz)) continue;
    const y = getDreamHeight(wx, wz);
    if (y > 1.35 || y < -0.1) continue;
    if (isStoneCauseway(wx, wz)) continue;
    const nearEdge =
      isStoneCauseway(wx + 7.5, wz) ||
      isStoneCauseway(wx - 7.5, wz) ||
      isStoneCauseway(wx, wz + 7.5) ||
      isStoneCauseway(wx, wz - 7.5);
    if (!nearEdge) continue;
    const scale = 0.88 + cairnRng() * 0.28;
    const rotY = cairnRng() * TAU;
    cairnTmp.push(lx, y - 0.03, lz, packInstanceScaleYaw(scale, rotY));
  }

  // 5b. Survey Plumb Poles — wet-rim shorelines & crater rims, cap 8
  const poleRng = createRng(cx, cz, 197);
  const poleCandidates = sampleBridsonPoisson2D(size, 22.0, 64, poleRng, 12);
  const poleTmp: number[] = [];
  for (let i = 0; i < poleCandidates.length; i += 2) {
    if (poleTmp.length >= 8 * INSTANCE_STRIDE_FLOATS) break;
    const lx = poleCandidates[i];
    const lz = poleCandidates[i + 1];
    const wx = worldCenterX + lx;
    const wz = worldCenterZ + lz;
    if (!isPropClear(wx, wz)) continue;
    const y = getDreamHeight(wx, wz);
    const wetRim = y >= 0.05 && y <= 0.45 && !isStoneCauseway(wx, wz);
    const craterRim = isAmphitheaterZone(wx, wz) && y >= 0.5;
    if (!wetRim && !craterRim) continue;
    const scale = 0.9 + poleRng() * 0.24;
    const rotY = poleRng() * TAU;
    poleTmp.push(lx, y - 0.05, lz, packInstanceScaleYaw(scale, rotY));
  }

  // 5c. Fractured Polyhedra — sparse inland silt plains, cap 10
  const polyRng = createRng(cx, cz, 223);
  const polyCandidates = sampleBridsonPoisson2D(size, 30.0, 42, polyRng, 10);
  const polyTmp: number[] = [];
  for (let i = 0; i < polyCandidates.length; i += 2) {
    if (polyTmp.length >= 10 * INSTANCE_STRIDE_FLOATS) break;
    const lx = polyCandidates[i];
    const lz = polyCandidates[i + 1];
    const wx = worldCenterX + lx;
    const wz = worldCenterZ + lz;
    if (!isPropClear(wx, wz)) continue;
    const y = getDreamHeight(wx, wz);
    if (y < 0.5 || y > 6.0) continue;
    const slopeEst =
      Math.abs(getDreamHeight(wx + 1.5, wz) - getDreamHeight(wx - 1.5, wz)) +
      Math.abs(getDreamHeight(wx, wz + 1.5) - getDreamHeight(wx, wz - 1.5));
    if (slopeEst > 1.8) continue;
    const scale = 0.78 + polyRng() * 0.55;
    const rotY = polyRng() * TAU;
    polyTmp.push(lx, y - 0.25, lz, packInstanceScaleYaw(scale, rotY));
  }

  // 5d. Fallen Slabs & Rebar — foot of moderate/steep quantized terraces, cap 8
  const slabRng = createRng(cx, cz, 251);
  const slabCandidates = sampleBridsonPoisson2D(size, 20.0, 72, slabRng, 12);
  const slabTmp: number[] = [];
  for (let i = 0; i < slabCandidates.length; i += 2) {
    if (slabTmp.length >= 8 * INSTANCE_STRIDE_FLOATS) break;
    const lx = slabCandidates[i];
    const lz = slabCandidates[i + 1];
    const wx = worldCenterX + lx;
    const wz = worldCenterZ + lz;
    if (!isPropClear(wx, wz)) continue;
    const y = getDreamHeight(wx, wz);
    if (y <= 0.2) continue;
    const hx = (getDreamHeight(wx + 0.8, wz) - getDreamHeight(wx - 0.8, wz)) / 1.6;
    const hz = (getDreamHeight(wx, wz + 0.8) - getDreamHeight(wx, wz - 0.8)) / 1.6;
    const normalY = 1.0 / Math.hypot(hx, 1.0, hz);
    if (normalY <= 0.28 || normalY >= 0.80) continue;
    const scale = 0.85 + slabRng() * 0.32;
    const rotY = slabRng() * TAU;
    slabTmp.push(lx, y - 0.08, lz, packInstanceScaleYaw(scale, rotY));
  }

  return {
    reeds: new Float32Array(reedTmp),
    reedCount: reedTmp.length / INSTANCE_STRIDE_FLOATS,
    treeVariants,
    treeVariantCounts,
    stalks: new Float32Array(stalkTmp),
    stalkCount: stalkTmp.length / INSTANCE_STRIDE_FLOATS,
    saltNodes: new Float32Array(saltTmp),
    saltCount: saltTmp.length / INSTANCE_STRIDE_FLOATS,
    resinNodes: new Float32Array(resinTmp),
    resinCount: resinTmp.length / INSTANCE_STRIDE_FLOATS,
    shardNodes: new Float32Array(shardTmp),
    shardCount: shardTmp.length / INSTANCE_STRIDE_FLOATS,
    cairnNodes: new Float32Array(cairnTmp),
    cairnCount: cairnTmp.length / INSTANCE_STRIDE_FLOATS,
    poleNodes: new Float32Array(poleTmp),
    poleCount: poleTmp.length / INSTANCE_STRIDE_FLOATS,
    polyNodes: new Float32Array(polyTmp),
    polyCount: polyTmp.length / INSTANCE_STRIDE_FLOATS,
    slabNodes: new Float32Array(slabTmp),
    slabCount: slabTmp.length / INSTANCE_STRIDE_FLOATS,
  };
}
