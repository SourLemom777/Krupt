/**
 * Pure deterministic 1500m x 1500m procedural landmark grid (Stage 2 Blueprint §5).
 * Replaces the hardcoded Milestone 1 spawn doorway: every 40-foot brutalist doorway
 * and oxidized-rust Resonance Monolith is placed exclusively by cell hashing,
 * with analytical AABB colliders and flattened terrain footprints.
 */

import type { AABB, LandmarkKind, LandmarkRecord } from '../core/BabylTypes';
import { getWorldSeed, mix32 } from './dreamMath';

export const LANDMARK_CELL_SIZE = 1500;
export const DOORWAY_HEIGHT_METERS = 12.192; // Exact 40 feet
export const DOORWAY_WIDTH_METERS = 6.4;
export const RESONANCE_INTERACT_RADIUS = 11.5;

const GRID_SEED_INT = 0x8317419b;

/**
 * Full-avalanche 32-bit integer hash returning [0, 1).
 * Zero axis mirroring on negative cell coordinates and zero far-distance degradation.
 */
function cellHash(cx: number, cz: number, salt: number): number {
  const ws = getWorldSeed();
  const seedTerm = ws === 0 ? GRID_SEED_INT : ((GRID_SEED_INT ^ mix32(ws)) | 0);
  let h =
    (Math.imul(cx | 0, 0x27d4eb2d) ^
      Math.imul(cz | 0, 0x165667b1) ^
      Math.imul(salt | 0, 0x85ebca6b) ^
      seedTerm) |
    0;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296.0;
}

/** Transforms a local box [hx, hy, hz] centered at (cx, cy, cz) rotated by rotY into a conservative world AABB. */
function buildRotatedAABB(
  worldX: number,
  worldZ: number,
  rotY: number,
  localCx: number,
  localCy: number,
  localCz: number,
  sx: number,
  sy: number,
  sz: number,
  climbable: boolean
): AABB {
  const cosR = Math.cos(rotY);
  const sinR = Math.sin(rotY);
  const rx = localCx * cosR + localCz * sinR;
  const rz = -localCx * sinR + localCz * cosR;
  const hx = (Math.abs(cosR) * sx + Math.abs(sinR) * sz) * 0.5;
  const hz = (Math.abs(sinR) * sx + Math.abs(cosR) * sz) * 0.5;
  const hy = sy * 0.5;
  return {
    minX: worldX + rx - hx,
    minY: localCy - hy,
    minZ: worldZ + rz - hz,
    maxX: worldX + rx + hx,
    maxY: localCy + hy,
    maxZ: worldZ + rz + hz,
    climbable,
  };
}

function buildDoorwayColliders(worldX: number, worldZ: number, rotY: number): AABB[] {
  const halfDoorW = DOORWAY_WIDTH_METERS * 0.5;
  const pierW = 9.4;
  const pierH = 22.8;
  const pierD = 6.2;
  const pierCx = halfDoorW + pierW * 0.5;
  const lintelBottom = DOORWAY_HEIGHT_METERS + 0.8;
  const lintelH = 7.4;

  return [
    // Stepped base plinth (walkable low step)
    buildRotatedAABB(worldX, worldZ, rotY, 0, 0.4, 0, 26.8, 0.8, 10.6, false),
    // Left pylon pier (climbable)
    buildRotatedAABB(worldX, worldZ, rotY, -pierCx, pierH * 0.5 + 0.2, 0, pierW, pierH, pierD, true),
    // Right pylon pier (climbable)
    buildRotatedAABB(worldX, worldZ, rotY, pierCx, pierH * 0.5 + 0.2, 0, pierW, pierH, pierD, true),
    // Overhead lintel spanning above exact 40-foot doorway void (walkable top & climbable front/back)
    buildRotatedAABB(worldX, worldZ, rotY, 0, lintelBottom + lintelH * 0.5, 0.35, 29.2, lintelH, 7.2, true),
    // Crown cap
    buildRotatedAABB(worldX, worldZ, rotY, 0, lintelBottom + lintelH + 1.4, -0.25, 22.4, 2.8, 5.2, true),
  ];
}

function buildResonanceColliders(worldX: number, worldZ: number, rotY: number): AABB[] {
  return [
    // Stepped circular-ish octagonal base plinth
    buildRotatedAABB(worldX, worldZ, rotY, 0, 0.5, 0, 14.0, 1.0, 14.0, false),
    // Twin split obelisk blades flanking the oxidized-rust core
    buildRotatedAABB(worldX, worldZ, rotY, -2.55, 11.2, 0, 2.6, 22.4, 3.6, true),
    buildRotatedAABB(worldX, worldZ, rotY, 2.55, 11.2, 0, 2.6, 22.4, 3.6, true),
  ];
}

/**
 * Pure deterministic lookup for the landmark inside integer cell (cellX, cellZ).
 * Cell center is at (cellX * 1500, cellZ * 1500).
 * Places every cell uniformly from cell hashing with zero spawn-distance guards.
 */
export function getLandmarkForCell(cellX: number, cellZ: number): LandmarkRecord {
  const hX = cellHash(cellX, cellZ, 11);
  const hZ = cellHash(cellX, cellZ, 23);
  const hKind = cellHash(cellX, cellZ, 37);
  const hRot = cellHash(cellX, cellZ, 53);

  // Offset within cell (-450..+450m), guaranteeing safe distance from cell boundaries
  const offsetX = (hX - 0.5) * 900.0;
  const offsetZ = (hZ - 0.5) * 900.0;

  const worldX = cellX * LANDMARK_CELL_SIZE + offsetX;
  const worldZ = cellZ * LANDMARK_CELL_SIZE + offsetZ;
  const kind: LandmarkKind = hKind < 0.5 ? 'doorway' : 'resonance';
  const rotY = Math.floor(hRot * 8.0) * (Math.PI * 0.25);

  const colliders =
    kind === 'doorway'
      ? buildDoorwayColliders(worldX, worldZ, rotY)
      : buildResonanceColliders(worldX, worldZ, rotY);

  return {
    id: `lm:${cellX},${cellZ}`,
    cellX,
    cellZ,
    kind,
    worldX,
    worldZ,
    rotY,
    flattenRadius: kind === 'doorway' ? 56.0 : 48.0,
    interactRadius: kind === 'resonance' ? RESONANCE_INTERACT_RADIUS : 0.0,
    colliders,
  };
}

/** Returns all landmarks in the 3x3 cell neighborhood around (worldX, worldZ). */
export function getNearbyLandmarks(
  worldX: number,
  worldZ: number,
  out: LandmarkRecord[] = []
): LandmarkRecord[] {
  out.length = 0;
  const pcx = Math.round(worldX / LANDMARK_CELL_SIZE);
  const pcz = Math.round(worldZ / LANDMARK_CELL_SIZE);
  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      out.push(getLandmarkForCell(pcx + dx, pcz + dz));
    }
  }
  return out;
}

/** Finds the closest procedural landmark to (worldX, worldZ). */
export function getNearestLandmark(worldX: number, worldZ: number): LandmarkRecord {
  const pcx = Math.round(worldX / LANDMARK_CELL_SIZE);
  const pcz = Math.round(worldZ / LANDMARK_CELL_SIZE);
  let best = getLandmarkForCell(pcx, pcz);
  let bestDistSq =
    (best.worldX - worldX) * (best.worldX - worldX) +
    (best.worldZ - worldZ) * (best.worldZ - worldZ);

  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      if (dx === 0 && dz === 0) continue;
      const lm = getLandmarkForCell(pcx + dx, pcz + dz);
      const dSq =
        (lm.worldX - worldX) * (lm.worldX - worldX) +
        (lm.worldZ - worldZ) * (lm.worldZ - worldZ);
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        best = lm;
      }
    }
  }
  return best;
}

/** Fast zero-allocation flattening mask (0 = completely flat at landmark, 1 = natural terrain). */
export function getLandmarkFlattenFactor(worldX: number, worldZ: number): number {
  const pcx = Math.round(worldX / LANDMARK_CELL_SIZE);
  const pcz = Math.round(worldZ / LANDMARK_CELL_SIZE);
  const lm = getLandmarkForCell(pcx, pcz);
  const dist = Math.hypot(worldX - lm.worldX, worldZ - lm.worldZ);
  const rInner = lm.flattenRadius * 0.55;
  const rOuter = lm.flattenRadius;
  if (dist <= rInner) return 0.0;
  if (dist >= rOuter) return 1.0;
  const t = (dist - rInner) / (rOuter - rInner);
  return t * t * (3.0 - 2.0 * t);
}

/** Returns distance to nearest doorway landmark (for spawning fossilized stalks around 40ft portals). */
export function getNearestDoorwayDistance(worldX: number, worldZ: number): number {
  const pcx = Math.round(worldX / LANDMARK_CELL_SIZE);
  const pcz = Math.round(worldZ / LANDMARK_CELL_SIZE);
  const lm = getLandmarkForCell(pcx, pcz);
  if (lm.kind !== 'doorway') return Infinity;
  return Math.hypot(worldX - lm.worldX, worldZ - lm.worldZ);
}
