/**
 * Hybrid heightfield + analytical AABB collision resolver (Stage 2 Blueprint §2 Trap #1).
 *
 * - Resolves solid penetration against 40-foot doorway piers, lintels, plinths, and Resonance Monoliths.
 * - Exposes walkable top surfaces (plinth tops, lintel roofs) so players can climb and glide off them.
 * - Detects climbable vertical walls (both AABB faces and steep terrain cliffs using a smoothed 0.5m normal).
 * - Zero heap allocations in hot loop.
 */

import type { AABB, CollisionBody } from '../core/BabylTypes';
import { getDreamHeight, writeSmoothedClimbNormal } from '../shared/dreamMath';

export interface CollisionQueryResult {
  groundY: number;
  groundNormalY: number;
  grounded: boolean;
  onWall: boolean;
  wallNormalX: number;
  wallNormalZ: number;
  /** Y top of the wall currently being climbed (used for automatic ledge vaulting). */
  wallTopY: number;
  hitCeiling: boolean;
}

const _climbNormalBuf = new Float32Array(3);

export const PLAYER_RADIUS = 0.4;
export const PLAYER_HEIGHT = 1.85;
export const STEP_UP_HEIGHT = 0.62;

/**
 * Resolves player capsule center (worldX, worldY=feet, worldZ) in-place against terrain,
 * nearby macro landmark AABBs, and optional Phase 2 meso-scale structure AABBs.
 */
export function resolvePlayerCollision(
  state: { x: number; y: number; z: number; vy: number },
  landmarks: readonly CollisionBody[],
  moveDirX: number,
  moveDirZ: number,
  out: CollisionQueryResult,
  structures?: readonly CollisionBody[]
): void {
  let groundY = getDreamHeight(state.x, state.z);
  let groundOnBox = false;
  let onWall = false;
  let wallNX = 0;
  let wallNZ = 0;
  let wallTopY = groundY;
  let hitCeiling = false;

  const r = PLAYER_RADIUS;
  const h = PLAYER_HEIGHT;

  // 1. Resolve analytical AABBs across macro landmarks and optional meso structures
  const totalBodies = landmarks.length + (structures ? structures.length : 0);
  for (let i = 0; i < totalBodies; i++) {
    const body = i < landmarks.length ? landmarks[i] : structures![i - landmarks.length];
    const broadR = i < landmarks.length ? 58.0 : 42.0;
    const dx = state.x - body.worldX;
    const dz = state.z - body.worldZ;
    if (dx * dx + dz * dz > broadR * broadR) continue;

    const boxes: readonly AABB[] = body.colliders;
    for (let j = 0; j < boxes.length; j++) {
      const box = boxes[j];

      // Horizontal overlap check with capsule radius
      if (
        state.x + r <= box.minX ||
        state.x - r >= box.maxX ||
        state.z + r <= box.minZ ||
        state.z - r >= box.maxZ
      ) {
        // Also detect climb attachment slightly outside face (0.28m probe)
        if (
          box.climbable &&
          state.y + h * 0.5 > box.minY &&
          state.y < box.maxY - 0.15
        ) {
          const probe = 0.34;
          const clampedX = Math.max(box.minX, Math.min(box.maxX, state.x));
          const clampedZ = Math.max(box.minZ, Math.min(box.maxZ, state.z));
          const px = state.x - clampedX;
          const pz = state.z - clampedZ;
          const dist = Math.hypot(px, pz);
          if (dist > 0.0001 && dist < r + probe) {
            const nx = px / dist;
            const nz = pz / dist;
            // Only latch onto wall when pushing toward it
            if (moveDirX * nx + moveDirZ * nz < -0.35) {
              onWall = true;
              wallNX = nx;
              wallNZ = nz;
              wallTopY = box.maxY;
            }
          }
        }
        continue;
      }

      // Check walkable top surface (standing on top or stepping up low plinth)
      if (state.y >= box.maxY - STEP_UP_HEIGHT && state.y <= box.maxY + 0.18 && state.vy <= 0.6) {
        if (box.maxY > groundY) {
          groundY = box.maxY;
          groundOnBox = true;
        }
        continue;
      }

      // Vertical clearance check (underneath overhead lintel — allows walking cleanly through 40ft doorway!)
      if (state.y + h <= box.minY) {
        continue;
      }
      if (state.y >= box.maxY) {
        continue;
      }

      // Head bonk against underside of lintel
      if (state.y + h > box.minY && state.y + h * 0.65 < box.minY && state.vy > 0) {
        state.y = box.minY - h;
        state.vy = 0;
        hitCeiling = true;
        continue;
      }

      // Solid horizontal pushout along minimum penetration axis
      const overlapLeft = state.x + r - box.minX;
      const overlapRight = box.maxX - (state.x - r);
      const overlapBack = state.z + r - box.minZ;
      const overlapFront = box.maxZ - (state.z - r);
      const minOverlap = Math.min(overlapLeft, overlapRight, overlapBack, overlapFront);

      let nx = 0;
      let nz = 0;
      if (minOverlap === overlapLeft) {
        state.x = box.minX - r;
        nx = -1;
      } else if (minOverlap === overlapRight) {
        state.x = box.maxX + r;
        nx = 1;
      } else if (minOverlap === overlapBack) {
        state.z = box.minZ - r;
        nz = -1;
      } else {
        state.z = box.maxZ + r;
        nz = 1;
      }

      if (box.climbable && state.y < box.maxY - 0.15) {
        if (moveDirX * nx + moveDirZ * nz < -0.25) {
          onWall = true;
          wallNX = nx;
          wallNZ = nz;
          wallTopY = box.maxY;
        }
      }
    }
  }

  // 2. Steep procedural terrain cliff detection (using 0.5m smoothed climb normal)
  if (!onWall && (Math.abs(moveDirX) > 0.01 || Math.abs(moveDirZ) > 0.01)) {
    const aheadX = state.x + moveDirX * 0.65;
    const aheadZ = state.z + moveDirZ * 0.65;
    const aheadH = getDreamHeight(aheadX, aheadZ);
    const deltaH = aheadH - state.y;

    if (deltaH > 0.95) {
      writeSmoothedClimbNormal(aheadX, aheadZ, _climbNormalBuf, 0, 0.5);
      const ny = _climbNormalBuf[1];
      if (ny < 0.72) {
        const horizLen = Math.hypot(_climbNormalBuf[0], _climbNormalBuf[2]) || 1.0;
        const nx = _climbNormalBuf[0] / horizLen;
        const nz = _climbNormalBuf[2] / horizLen;
        if (moveDirX * nx + moveDirZ * nz < -0.28) {
          onWall = true;
          wallNX = nx;
          wallNZ = nz;
          // Sample slight inward crest to detect vault height
          wallTopY = getDreamHeight(state.x + moveDirX * 1.35, state.z + moveDirZ * 1.35);
        }
      }
    }
  }

  let groundNormalY = 1.0;
  if (!groundOnBox) {
    writeSmoothedClimbNormal(state.x, state.z, _climbNormalBuf, 0, 0.35);
    groundNormalY = _climbNormalBuf[1];
  }

  out.groundY = groundY;
  out.groundNormalY = groundNormalY;
  out.grounded = state.y <= groundY + 0.09 && state.vy <= 0.15;
  out.onWall = onWall;
  out.wallNormalX = wallNX;
  out.wallNormalZ = wallNZ;
  out.wallTopY = wallTopY;
  out.hitCeiling = hitCeiling;
}

/**
 * Zero-allocation headroom check above a candidate mantle ledge crest.
 * Rejects ledges whose top space is blocked by a ceiling, lintel, or cliff wall.
 */
export function hasClearMantleHeadroom(
  crestX: number,
  crestY: number,
  crestZ: number,
  landmarks: readonly CollisionBody[],
  structures?: readonly CollisionBody[]
): boolean {
  const terrainAtCrest = getDreamHeight(crestX, crestZ);
  if (terrainAtCrest > crestY + 0.65) return false;

  const r = PLAYER_RADIUS * 0.72;
  const footY = crestY + 0.08;
  const headY = crestY + PLAYER_HEIGHT;
  const totalBodies = landmarks.length + (structures ? structures.length : 0);
  for (let i = 0; i < totalBodies; i++) {
    const body = i < landmarks.length ? landmarks[i] : structures![i - landmarks.length];
    const broadR = i < landmarks.length ? 58.0 : 42.0;
    const dx = crestX - body.worldX;
    const dz = crestZ - body.worldZ;
    if (dx * dx + dz * dz > broadR * broadR) continue;
    const boxes = body.colliders;
    for (let j = 0; j < boxes.length; j++) {
      const box = boxes[j];
      if (crestX + r <= box.minX || crestX - r >= box.maxX || crestZ + r <= box.minZ || crestZ - r >= box.maxZ) {
        continue;
      }
      if (headY > box.minY && footY < box.maxY) {
        return false;
      }
    }
  }
  return true;
}
