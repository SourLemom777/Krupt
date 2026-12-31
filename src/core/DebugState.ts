/**
 * Zero-GC Creative / Debug Mode state & pure pool-selection helpers
 * for Babyl Engine (who Are).
 *
 * Defaults to completely off (`enabled: false`) so `worldSeed === 0`
 * deterministic parity is untouched during normal play and tests.
 */

export const FREE_CAM_SPEEDS = [14, 42, 112] as const;
export const FREE_CAM_SPEED_LABELS = ['1x', '3x', '8x'] as const;
export const FREE_CAM_BOOST_MULTIPLIER = 2.5;
export const CALL_MOB_RELOCATE_THRESHOLD_M = 30;

export type FreeCamSpeedTier = 0 | 1 | 2;
export type DebugMobType = 'hound' | 'aperture' | 'skitter' | 'drifter' | 'bend';

export interface DebugState {
  enabled: boolean;
  freeCam: boolean;
  freeCamSpeedTier: FreeCamSpeedTier;
  godMode: boolean;
  freezeWorldAI: boolean;
  panelOpen: boolean;
}

export function createDebugState(): DebugState {
  return {
    enabled: false,
    freeCam: false,
    freeCamSpeedTier: 0,
    godMode: false,
    freezeWorldAI: false,
    panelOpen: false,
  };
}

export interface CallOrSpawnSelection {
  index: number;
  kind: 'relocate' | 'spawn' | 'recycle';
}

/**
 * Pure zero-allocation selector for the Smart Call-or-Spawn fixed-pool policy:
 * 1. Unless `forceExtra`, if an active slot exists farther than `relocateThreshold`
 *    from `(targetX, targetZ)`, relocate the closest such distant active slot.
 * 2. Otherwise, pick the first inactive slot in the fixed pool.
 * 3. Otherwise (pool full), recycle the active slot farthest from `(targetX, targetZ)`.
 */
export function selectCallOrSpawnSlot(
  count: number,
  targetX: number,
  targetZ: number,
  forceExtra: boolean,
  relocateThreshold: number,
  isActive: (index: number) => boolean,
  getX: (index: number) => number,
  getZ: (index: number) => number,
  out: CallOrSpawnSelection
): CallOrSpawnSelection {
  const threshSq = relocateThreshold * relocateThreshold;
  let relocateIdx = -1;
  let relocateDistSq = Infinity;
  let freeIdx = -1;
  let furthestIdx = 0;
  let furthestDistSq = -1;

  for (let i = 0; i < count; i++) {
    if (!isActive(i)) {
      if (freeIdx === -1) freeIdx = i;
      continue;
    }
    const dx = getX(i) - targetX;
    const dz = getZ(i) - targetZ;
    const dSq = dx * dx + dz * dz;
    if (dSq > furthestDistSq) {
      furthestDistSq = dSq;
      furthestIdx = i;
    }
    if (!forceExtra && dSq > threshSq && dSq < relocateDistSq) {
      relocateDistSq = dSq;
      relocateIdx = i;
    }
  }

  if (relocateIdx !== -1) {
    out.index = relocateIdx;
    out.kind = 'relocate';
    return out;
  }
  if (freeIdx !== -1) {
    out.index = freeIdx;
    out.kind = 'spawn';
    return out;
  }
  out.index = furthestIdx;
  out.kind = 'recycle';
  return out;
}

/**
 * Default call/spawn offset distance (in meters) ahead of the active camera look vector.
 */
export function getMobCallDistance(type: DebugMobType): number {
  switch (type) {
    case 'hound':
      return 16;
    case 'skitter':
      return 12;
    case 'drifter':
      return 28;
    case 'aperture':
      return 36;
    case 'bend':
      return 22;
  }
}
