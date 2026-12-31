/**
 * Pure deterministic 320m x 320m meso-scale brutalist structure sub-grid (Phase 2 & 3 shared contract).
 *
 * Worker-safe (zero WebGL, zero DOM, zero per-frame allocations in active queries).
 * Shared identically by:
 *   - Main thread: StructureSystem rendering & canonical-space Collision.ts AABBs
 *   - Chunk Worker: Phase 3 prop footprint exclusion via isInsideStructureFootprint()
 */

import type { AABB, StructureKind, StructureRecord } from '../core/BabylTypes';
import {
  getDreamHeight,
  getWorldSeed,
  isAmphitheaterZone,
  isStoneCauseway,
  mix32,
} from './dreamMath';
import { getNearestLandmark } from './landmarkGrid';

export const STRUCTURE_CELL_SIZE = 320;
export const STRUCTURE_LANDMARK_PAD = 25.0;
export const STRUCTURE_ACTIVE_RADIUS = 2; // 5x5 cell neighborhood (±800m)

const STRUCTURE_GRID_SEED = 0x5c3e9a27;
const TAU = Math.PI * 2.0;

/** Full-avalanche 32-bit integer hash returning [0, 1) with zero negative-coordinate mirroring. */
function cellHash(scx: number, scz: number, salt: number): number {
  const ws = getWorldSeed();
  const seedTerm = ws === 0 ? STRUCTURE_GRID_SEED : ((STRUCTURE_GRID_SEED ^ mix32(ws)) | 0);
  let h =
    (Math.imul(scx | 0, 0x27d4eb2d) ^
      Math.imul(scz | 0, 0x165667b1) ^
      Math.imul(salt | 0, 0x85ebca6b) ^
      seedTerm) |
    0;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296.0;
}

/** Conservative rotated world AABB matching landmarkGrid.ts convention (rotY about +Y). */
export function buildStructureRotatedAABB(
  worldX: number,
  worldY: number,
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
    minY: worldY + localCy - hy,
    minZ: worldZ + rz - hz,
    maxX: worldX + rx + hx,
    maxY: worldY + localCy + hy,
    maxZ: worldZ + rz + hz,
    climbable,
  };
}

function buildCollidersForKind(
  kind: StructureKind,
  wx: number,
  wy: number,
  wz: number,
  rotY: number,
  scale: number
): AABB[] {
  const s = scale;
  const box = (
    cx: number,
    cy: number,
    cz: number,
    sx: number,
    sy: number,
    sz: number,
    climbable: boolean
  ) => buildStructureRotatedAABB(wx, wy, wz, rotY, cx * s, cy * s, cz * s, sx * s, sy * s, sz * s, climbable);

  if (kind === 'threshold') {
    // 5 low walkable treads rising 0.38m each (< 0.62m auto-step) descending toward +Z water edge
    const treads: AABB[] = [];
    for (let i = 0; i < 5; i++) {
      const topY = -0.38 + (i + 1) * 0.38;
      const cz = 3.2 - i * 1.45;
      treads.push(box(0, topY * 0.5 - 0.3, cz, 4.2, topY + 0.6, 1.55, false));
    }
    // Twin climbable piers + lintel cap framing the 4.2m stair corridor
    treads.push(box(-2.95, 2.8, 0.0, 1.65, 6.8, 2.6, true));
    treads.push(box(2.95, 2.8, 0.0, 1.65, 6.8, 2.6, true));
    treads.push(box(0.0, 5.75, 0.0, 7.6, 1.35, 2.9, true));
    return treads;
  }

  if (kind === 'pylon') {
    return [
      // Climbable central shaft (~14m tall)
      box(0.0, 6.8, 0.0, 2.35, 14.4, 2.35, true),
      // Cantilevered upper perch deck
      box(0.0, 13.7, 1.15, 3.1, 1.1, 4.4, true),
    ];
  }

  if (kind === 'viaduct') {
    // 3 detached climbable arch piers seated -0.6m into Mirror Flat water + 2 broken top decks
    return [
      box(-9.2, 4.45, 0.0, 3.0, 10.1, 4.2, true),
      box(0.0, 4.45, 0.0, 3.0, 10.1, 4.2, true),
      box(9.2, 4.45, 0.0, 3.0, 10.1, 4.2, true),
      box(-4.6, 9.15, 0.0, 6.4, 1.1, 4.6, true),
      box(5.6, 9.15, 0.0, 5.4, 1.1, 4.6, true),
    ];
  }

  // Crater Rim Dais: 2 low walkable stone benches + 2 tilted monolith slabs
  return [
    box(0.0, 0.32, 3.8, 5.8, 0.68, 1.35, false),
    box(0.0, 0.32, -3.8, 5.8, 0.68, 1.35, false),
    box(-4.1, 1.4, -0.4, 1.25, 3.1, 2.4, true),
    box(4.0, 1.15, 0.8, 1.15, 2.6, 2.1, true),
  ];
}

function getFootprintRadius(kind: StructureKind, scale: number): number {
  switch (kind) {
    case 'threshold':
      return 6.8 * scale;
    case 'pylon':
      return 5.4 * scale;
    case 'viaduct':
      return 12.6 * scale;
    case 'dais':
      return 6.6 * scale;
  }
}

/** Probe nearby causeway centerline returning approximate distance & tangent angle. */
function probeCausewayNearby(wx: number, wz: number): { found: boolean; tangentYaw: number } {
  if (isStoneCauseway(wx, wz)) return { found: false, tangentYaw: 0 };
  const radii = [12, 20, 26];
  for (let ri = 0; ri < radii.length; ri++) {
    const r = radii[ri];
    for (let ai = 0; ai < 8; ai++) {
      const ang = (ai / 8) * TAU;
      const px = wx + Math.cos(ang) * r;
      const pz = wz + Math.sin(ang) * r;
      if (isStoneCauseway(px, pz)) {
        // Rotate pylon perpendicular to vector toward causeway
        return { found: true, tangentYaw: Math.atan2(px - wx, pz - wz) };
      }
    }
  }
  return { found: false, tangentYaw: 0 };
}

/** Pure deterministic lookup returning the structure inside sub-grid cell (scx, scz), or null. */
export function getStructureForCell(scx: number, scz: number): StructureRecord | null {
  const jx = (cellHash(scx, scz, 17) * 2.0 - 1.0) * (STRUCTURE_CELL_SIZE * 0.325); // ±104m (inner 65%)
  const jz = (cellHash(scx, scz, 31) * 2.0 - 1.0) * (STRUCTURE_CELL_SIZE * 0.325);
  const wx = scx * STRUCTURE_CELL_SIZE + jx;
  const wz = scz * STRUCTURE_CELL_SIZE + jz;

  // 1. Macro landmark clearance (flattenRadius + 25m)
  const lm = getNearestLandmark(wx, wz);
  const lmDist = Math.hypot(wx - lm.worldX, wz - lm.worldZ);
  if (lmDist < lm.flattenRadius + STRUCTURE_LANDMARK_PAD) {
    return null;
  }

  const y = getDreamHeight(wx, wz);
  const slopeX = getDreamHeight(wx + 2.0, wz) - getDreamHeight(wx - 2.0, wz);
  const slopeZ = getDreamHeight(wx, wz + 2.0) - getDreamHeight(wx, wz - 2.0);
  const slopeMag = Math.hypot(slopeX, slopeZ) * 0.25;

  const hKind = cellHash(scx, scz, 53);
  const hRot = cellHash(scx, scz, 79);
  const hScale = cellHash(scx, scz, 97);

  let kind: StructureKind | null = null;
  let rotY = Math.floor(hRot * 8) * (TAU / 8);
  let worldY = y;
  let scale = 1.0;

  if (y === 0.0 && lmDist > 120.0) {
    // Open Mirror Flats: ~22% chance of detached Broken Viaduct Span (keeps calm basin vistas balanced)
    if (hKind < 0.22) {
      kind = 'viaduct';
      worldY = 0.0;
      scale = 0.92 + hScale * 0.2;
    } else {
      return null;
    }
  } else if (y >= -0.25 && y <= 0.48 && !isStoneCauseway(wx, wz)) {
    // Mirror Flat shoreline margin: face stairs toward lower elevation (-slope)
    kind = 'threshold';
    worldY = 0.0;
    if (Math.hypot(slopeX, slopeZ) > 0.001) {
      rotY = Math.atan2(-slopeX, -slopeZ);
    }
    scale = 0.95 + hScale * 0.14;
  } else {
    const causeway = probeCausewayNearby(wx, wz);
    if (causeway.found && slopeMag < 1.8 && y <= 10.0) {
      kind = 'pylon';
      rotY = causeway.tangentYaw;
      worldY = y - 0.35;
      scale = 0.92 + hScale * 0.22;
    } else if (isAmphitheaterZone(wx, wz) && slopeMag < 1.8 && y > 0.4) {
      kind = 'dais';
      worldY = y - 0.18;
      scale = 0.95 + hScale * 0.18;
    }
  }

  if (!kind) return null;

  return {
    id: `s_${scx}_${scz}`,
    cellX: scx,
    cellZ: scz,
    kind,
    worldX: wx,
    worldY,
    worldZ: wz,
    rotY,
    scale,
    footprintRadius: getFootprintRadius(kind, scale),
    colliders: buildCollidersForKind(kind, wx, worldY, wz, rotY, scale),
  };
}

/** Populates `out` with all deterministic structures within the active cell radius (default 5x5). */
export function getNearbyStructures(
  worldX: number,
  worldZ: number,
  out: StructureRecord[],
  radiusCells = STRUCTURE_ACTIVE_RADIUS
): StructureRecord[] {
  out.length = 0;
  const pcx = Math.round(worldX / STRUCTURE_CELL_SIZE);
  const pcz = Math.round(worldZ / STRUCTURE_CELL_SIZE);
  for (let dz = -radiusCells; dz <= radiusCells; dz++) {
    for (let dx = -radiusCells; dx <= radiusCells; dx++) {
      const rec = getStructureForCell(pcx + dx, pcz + dz);
      if (rec) out.push(rec);
    }
  }
  return out;
}

/**
 * Pure worker-safe footprint exclusion query shared with Phase 3 prop scattering.
 * Checks the 3x3 surrounding 320m cells to guarantee zero clipping near cell borders.
 */
export function isInsideStructureFootprint(
  worldX: number,
  worldZ: number,
  padding = 3.0
): boolean {
  const pcx = Math.round(worldX / STRUCTURE_CELL_SIZE);
  const pcz = Math.round(worldZ / STRUCTURE_CELL_SIZE);
  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      const rec = getStructureForCell(pcx + dx, pcz + dz);
      if (!rec) continue;
      const r = rec.footprintRadius + padding;
      const ddx = worldX - rec.worldX;
      const ddz = worldZ - rec.worldZ;
      if (ddx * ddx + ddz * ddz <= r * r) {
        return true;
      }
    }
  }
  return false;
}
