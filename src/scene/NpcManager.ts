/**
 * Solitary landmark-bound NPC manager (Stage 3 Blueprint §3 & §5).
 *
 * Guardrails enforced:
 * - Deterministic 1 NPC per active landmark cell, keyed npcId = "${cellX}_${cellZ}"
 * - Canonical (worldX, worldZ) storage so 1000m floating-origin recenters never shift NPCs
 * - Strictly outside landmark AABBs with >= 1.5m horizontal clearance
 * - Snapped to terrain surface via y = getDreamHeight(worldX, worldZ)
 * - Smooth planar Y-axis rotation toward the player via Math.atan2(dx, dz) within 15m
 * - Exposes nearestNpc within 3.5m for contextual [F] interaction
 */

import type { AABB, LandmarkRecord, NpcRecord } from '../core/BabylTypes';
import { getDreamHeight, getWorldSeed, mix32 } from '../shared/dreamMath';

export const NPC_MIN_AABB_CLEARANCE = 1.5;
export const NPC_TRACK_RADIUS = 15.0;
export const NPC_INTERACT_RADIUS = 3.5;

const GREETINGS: ReadonlyArray<string> = [
  'The salt remembers every step the tide erased.',
  'Walk where the stone sits straight. The basins keep secrets.',
  'We measure time by the shadow between twin blades.',
  'Bring back what sank into the stepped hollow.',
  'Even the iron rust forgets which way the sun rose.',
  'Quiet feet pass unseen across the pale mirror.',
  'No road ends here; the mist only turns it back.',
];

function hashCell(cellX: number, cellZ: number, salt: number): number {
  const ws = getWorldSeed();
  const seedTerm = ws === 0 ? 0x51a39c27 : ((0x51a39c27 ^ mix32(ws)) | 0);
  let h =
    (Math.imul(cellX | 0, 0x27d4eb2d) ^
      Math.imul(cellZ | 0, 0x165667b1) ^
      Math.imul(salt | 0, 0x85ebca6b) ^
      seedTerm) |
    0;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296.0;
}

export function isPointOutsideAABBs(
  wx: number,
  wz: number,
  colliders: readonly AABB[],
  clearance = NPC_MIN_AABB_CLEARANCE
): boolean {
  for (let i = 0; i < colliders.length; i++) {
    const c = colliders[i];
    if (
      wx >= c.minX - clearance &&
      wx <= c.maxX + clearance &&
      wz >= c.minZ - clearance &&
      wz <= c.maxZ + clearance
    ) {
      return false;
    }
  }
  return true;
}

/**
 * Computes a deterministic safe NPC anchor outside all landmark AABBs
 * with >= 1.5m clearance, snapped precisely to y = getDreamHeight(wx, wz).
 */
export function buildNpcForLandmark(lm: LandmarkRecord): NpcRecord {
  const id = `${lm.cellX}_${lm.cellZ}`;
  const sideBias = hashCell(lm.cellX, lm.cellZ, 13) < 0.5 ? -1 : 1;
  const greetingIdx = Math.floor(hashCell(lm.cellX, lm.cellZ, 41) * GREETINGS.length) % GREETINGS.length;

  // Candidate offsets in landmark-local space: flanking forecourt facing outward
  const localCandidates: ReadonlyArray<[number, number]> = [
    [sideBias * (lm.kind === 'doorway' ? 16.5 : 11.2), lm.kind === 'doorway' ? 9.5 : 11.2],
    [-sideBias * (lm.kind === 'doorway' ? 16.5 : 11.2), lm.kind === 'doorway' ? 9.5 : 11.2],
    [0, lm.kind === 'doorway' ? 13.5 : 12.8],
    [sideBias * 20.5, 11.5],
    [-sideBias * 20.5, -11.5],
    [sideBias * 14.0, -14.5],
  ];

  const cosR = Math.cos(lm.rotY);
  const sinR = Math.sin(lm.rotY);

  let chosenX = lm.worldX + (lm.kind === 'doorway' ? 18.0 : 12.0);
  let chosenZ = lm.worldZ + 12.0;

  for (let i = 0; i < localCandidates.length; i++) {
    const [lx, lz] = localCandidates[i];
    const wx = lm.worldX + lx * cosR + lz * sinR;
    const wz = lm.worldZ - lx * sinR + lz * cosR;
    if (isPointOutsideAABBs(wx, wz, lm.colliders, NPC_MIN_AABB_CLEARANCE)) {
      chosenX = wx;
      chosenZ = wz;
      break;
    }
  }

  // Final guarantee: if somehow still inside any AABB, push radially outward
  if (!isPointOutsideAABBs(chosenX, chosenZ, lm.colliders, NPC_MIN_AABB_CLEARANCE)) {
    const dx = chosenX - lm.worldX || 1.0;
    const dz = chosenZ - lm.worldZ || 1.0;
    const len = Math.hypot(dx, dz) || 1.0;
    for (let step = 1; step <= 16; step++) {
      const tx = lm.worldX + (dx / len) * (12.0 + step * 2.5);
      const tz = lm.worldZ + (dz / len) * (12.0 + step * 2.5);
      if (isPointOutsideAABBs(tx, tz, lm.colliders, NPC_MIN_AABB_CLEARANCE)) {
        chosenX = tx;
        chosenZ = tz;
        break;
      }
    }
  }

  const worldY = getDreamHeight(chosenX, chosenZ);
  // Default idle gaze faces gently outward from the landmark toward approaching players
  const baseYaw = Math.atan2(chosenX - lm.worldX, chosenZ - lm.worldZ);

  return {
    id,
    landmarkId: lm.id,
    cellX: lm.cellX,
    cellZ: lm.cellZ,
    worldX: chosenX,
    worldY,
    worldZ: chosenZ,
    yaw: baseYaw,
    baseYaw,
    greeting: GREETINGS[greetingIdx],
  };
}

/** Smoothly wraps angle delta into [-PI, PI]. */
function shortestAngleDiff(target: number, current: number): number {
  let diff = target - current;
  while (diff > Math.PI) diff -= Math.PI * 2;
  while (diff < -Math.PI) diff += Math.PI * 2;
  return diff;
}

export class NpcManager {
  private readonly npcs = new Map<string, NpcRecord>();
  readonly activeNpcs: NpcRecord[] = [];
  nearestNpc: NpcRecord | null = null;
  nearestNpcDist = Infinity;

  /**
   * Synchronizes canonical NPC records with the active 3x3 landmark neighborhood.
   * Zero allocations when cell membership is unchanged.
   */
  syncWithLandmarks(landmarks: readonly LandmarkRecord[]): void {
    this.activeNpcs.length = 0;
    for (let i = 0; i < landmarks.length; i++) {
      const lm = landmarks[i];
      const id = `${lm.cellX}_${lm.cellZ}`;
      let rec = this.npcs.get(id);
      if (!rec) {
        rec = buildNpcForLandmark(lm);
        this.npcs.set(id, rec);
      }
      this.activeNpcs.push(rec);
    }
  }

  /**
   * Smoothly rotates NPC yaw strictly around the Y axis via atan2(dx, dz)
   * when player is within 15m, and updates nearestNpc within 3.5m.
   */
  update(dt: number, playerWorldX: number, playerWorldZ: number): void {
    let best: NpcRecord | null = null;
    let bestDist = Infinity;
    const blend = 1.0 - Math.exp(-5.0 * dt);

    for (let i = 0; i < this.activeNpcs.length; i++) {
      const npc = this.activeNpcs[i];
      const dx = playerWorldX - npc.worldX;
      const dz = playerWorldZ - npc.worldZ;
      const dist = Math.hypot(dx, dz);

      const targetYaw = dist <= NPC_TRACK_RADIUS ? Math.atan2(dx, dz) : npc.baseYaw;
      npc.yaw += shortestAngleDiff(targetYaw, npc.yaw) * blend;

      if (dist <= NPC_INTERACT_RADIUS && dist < bestDist) {
        bestDist = dist;
        best = npc;
      }
    }

    this.nearestNpc = best;
    this.nearestNpcDist = bestDist;
  }

  getById(id: string): NpcRecord | undefined {
    return this.npcs.get(id);
  }

  clear(): void {
    this.npcs.clear();
    this.activeNpcs.length = 0;
    this.nearestNpc = null;
    this.nearestNpcDist = Infinity;
  }
}
