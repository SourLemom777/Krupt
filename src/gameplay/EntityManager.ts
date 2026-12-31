/**
 * Unified, zero-allocation Surrealist Entity Ecosystem core for who Are (Babyl Engine).
 *
 * Milestone 2 + Softmax Utility AI + World-First Natural Spawning:
 * - Fixed-capacity pools: 12 Salt-Skitters, 24 Folded Drifters, + reserved slots (3 Hounds, 1 Aperture)
 * - Deterministic 320m cell spawning purely by world coordinates (zero spawn-clearance bubbles)
 * - Canonical world-space coordinates + ±1000m floating-origin shiftOrigin() lockstep
 * - Zero-NavMesh 3-ray lookahead steering (0°, ±30° at 3.5m) against terrain, causeways & AABBs
 * - Salt-Skitter transitions emerge from UtilityBrain Softmax (no direct state assignments on events)
 * - Harvestable shed Mirror Salt pool (up to 8 nodes) dropped by cornered/flushed Salt-Skitters
 * - Pass 3 combat stimulus hooks (gunfire, projectile near-miss, projectile impact)
 *
 * Zero WebGL, zero DOM, zero per-frame heap allocations — unit-testable directly under node:test.
 */

import type { AABB, LandmarkRecord, StructureRecord } from '../core/BabylTypes';
import {
  getDreamHeight,
  getWorldSeed,
  isAmphitheaterZone,
  isStoneCauseway,
  mix32,
} from '../shared/dreamMath';
import { getNearestLandmark } from '../shared/landmarkGrid';
import { STRUCTURE_CELL_SIZE } from '../shared/structureGrid';
import {
  STIMULUS_MASK_BEAM,
  STIMULUS_MASK_GUNSHOT,
  STIMULUS_MASK_HOWL,
  STIMULUS_MASK_SANCTUARY,
  STIMULUS_MASK_TREMOR,
  StimulusType,
  createStimulusQueryOut,
  type EcosystemBus,
} from './EcosystemBus';
import {
  CALL_MOB_RELOCATE_THRESHOLD_M,
  selectCallOrSpawnSlot,
  type CallOrSpawnSelection,
} from '../core/DebugState';
import {
  BRAIN_SLOT_SKITTER_START,
  UtilityBrain,
  WOUND_DECAY_PER_SEC,
} from './UtilityBrain';

export const MAX_SKITTERS = 12;
export const MAX_DRIFTERS = 24;
export const MAX_HOUNDS_RESERVED = 3;
export const MAX_APERTURES_RESERVED = 1;
export const MAX_SHED_SALT = 8;

export const ENTITY_CELL_SIZE = STRUCTURE_CELL_SIZE; // 320m
export const ENTITY_ACTIVE_RADIUS = 1; // 3x3 cells (±480m) keeps active pools dense near player

// Steering constants
export const STEER_RAY_DIST = 3.5;
export const STEER_RAY_ANGLE_RAD = (30 * Math.PI) / 180;

// Salt-Skitter tuning
export const SKITTER_STARTLE_RADIUS = 4.0;
export const SKITTER_FLEE_DIST = 10.0;
export const SKITTER_SPEED = 5.4;
export const SKITTER_STOP_MOTION_HZ = 6.0;
export const SKITTER_CLACK_INTERVAL = 0.24;

// Folded Drifter tuning
export const DRIFTER_STOP_MOTION_HZ = 5.0;
export const DRIFTER_MIN_ALT = 6.0;
export const DRIFTER_MAX_ALT = 18.0;
export const DRIFTER_SCATTER_RADIUS = 60.0;
export const DRIFTER_SCATTER_DURATION = 4.5;

// Non-lethal stakes contract (shared with Milestone 3 threats)
export const DISRUPTION_HIT_STOP_SEC = 0.06;
export const DISRUPTION_KNOCKBACK_M = 4.0;
export const DISRUPTION_STAMINA_LOSS = 50.0;
export const FOG_BANISH_WINDOW_SEC = 8.0;
export const FOG_BANISH_MAX_HITS = 2;
export const FOG_BANISH_DURATION_SEC = 0.9;

/** Compact 8-float (32-byte) GPU instance stride matching fauna shaders. */
export const FAUNA_INSTANCE_FLOATS = 8;
export const FAUNA_INSTANCE_BYTES = FAUNA_INSTANCE_FLOATS * 4;

export type SkitterState = 'curled' | 'wary_freeze' | 'scuttle' | 'vanished';

export interface Vec2Out {
  x: number;
  z: number;
}

export interface SteerResult {
  dirX: number;
  dirZ: number;
  blocked: boolean;
}

export interface DisruptionResult {
  hitStopSec: number;
  triggerFogBanish: boolean;
  dropRelic: boolean;
}

export interface EntityUpdateContext {
  worldX: number;
  worldY: number;
  worldZ: number;
  originOffsetX: number;
  originOffsetZ: number;
  noiseRadius: number;
  isQuietWalk: boolean;
  playerSpeed: number;
  bendActive?: boolean;
  bendWorldX?: number;
  bendWorldZ?: number;
  bendRadius?: number;
  bus?: EcosystemBus;
  sampleGravityField?: (wx: number, wy: number, wz: number, outMod: Float32Array) => boolean;
}

export interface FaunaAudioCue {
  kind: 'skitter_clack' | 'drifter_snap';
  worldX: number;
  worldZ: number;
}

export interface ShedSaltRecord {
  active: boolean;
  worldX: number;
  worldY: number;
  worldZ: number;
  localX: number;
  localZ: number;
}

const ENTITY_SEED = 0x71b3e49d;
const TAU = Math.PI * 2.0;
const EMPTY_LANDMARKS: readonly LandmarkRecord[] = [];
const EMPTY_STRUCTURES: readonly StructureRecord[] = [];
/** Closest-first 3x3 cell traversal so player's own cell (0,0) always gets pool priority. */
const CELL_LOAD_ORDER: ReadonlyArray<readonly [number, number]> = [
  [0, 0],
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
  [1, 1],
  [-1, 1],
  [1, -1],
  [-1, -1],
];

const SKITTER_ACTION_CURLED = 0;
const SKITTER_ACTION_WARY = 1;
const SKITTER_ACTION_SCUTTLE = 2;
const SKITTER_ACTION_BURROW = 3;
const SKITTER_ACTION_COUNT = 4;

function makeCellKey(cx: number, cz: number): number {
  return (cx + 32768) * 65536 + (cz + 32768);
}

function cellHash(cx: number, cz: number, salt: number): number {
  const ws = getWorldSeed();
  const seedTerm = ws === 0 ? ENTITY_SEED : ((ENTITY_SEED ^ mix32(ws)) | 0);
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

function isPointBlockedByBoxes(
  x: number,
  y: number,
  z: number,
  boxes: readonly AABB[],
  pad: number
): boolean {
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    if (y < b.minY - 0.5 || y > b.maxY + 0.5) continue;
    if (x >= b.minX - pad && x <= b.maxX + pad && z >= b.minZ - pad && z <= b.maxZ + pad) {
      return true;
    }
  }
  return false;
}

export function isPointInsideAnyCollider(
  worldX: number,
  worldY: number,
  worldZ: number,
  landmarks: readonly LandmarkRecord[],
  structures: readonly StructureRecord[],
  pad = 0.85
): boolean {
  for (let i = 0; i < landmarks.length; i++) {
    if (isPointBlockedByBoxes(worldX, worldY, worldZ, landmarks[i].colliders, pad)) return true;
  }
  for (let i = 0; i < structures.length; i++) {
    if (isPointBlockedByBoxes(worldX, worldY, worldZ, structures[i].colliders, pad)) return true;
  }
  return false;
}

/**
 * Pure Zero-NavMesh 3-ray lookahead steering (0°, +30°, -30° at 3.5m).
 * Checks terrain height limits, stone causeway exclusions, and active AABBs.
 */
export function steerThreeRay(
  worldX: number,
  worldY: number,
  worldZ: number,
  desiredDirX: number,
  desiredDirZ: number,
  avoidCauseway: boolean,
  minGroundY: number,
  maxGroundY: number,
  maxStepDy: number,
  landmarks: readonly LandmarkRecord[],
  structures: readonly StructureRecord[],
  out: SteerResult
): SteerResult {
  const len = Math.hypot(desiredDirX, desiredDirZ) || 1.0;
  const bx = desiredDirX / len;
  const bz = desiredDirZ / len;
  const cosA = Math.cos(STEER_RAY_ANGLE_RAD);
  const sinA = Math.sin(STEER_RAY_ANGLE_RAD);

  // Test order: 0°, +30°, -30°
  const angles = [0, 1, -1];
  for (let i = 0; i < 3; i++) {
    const mode = angles[i];
    let dx = bx;
    let dz = bz;
    if (mode !== 0) {
      const s = mode * sinA;
      dx = bx * cosA - bz * s;
      dz = bx * s + bz * cosA;
    }
    const px = worldX + dx * STEER_RAY_DIST;
    const pz = worldZ + dz * STEER_RAY_DIST;
    const py = getDreamHeight(px, pz);

    if (py < minGroundY || py > maxGroundY) continue;
    if (Math.abs(py - worldY) > maxStepDy) continue;
    if (avoidCauseway && isStoneCauseway(px, pz)) continue;
    if (isPointInsideAnyCollider(px, Math.max(py, worldY), pz, landmarks, structures, 0.7)) continue;

    out.dirX = dx;
    out.dirZ = dz;
    out.blocked = false;
    return out;
  }

  out.dirX = -bx;
  out.dirZ = -bz;
  out.blocked = true;
  return out;
}

/**
 * Clamps a knocked-loose Stage 3B Relic to the nearest dry, unobstructed safe ground
 * (`y > 0.15m`, outside landmark/structure colliders with 1.0m clearance).
 */
export function findSafeRelicDropPosition(
  worldX: number,
  worldZ: number,
  landmarks: readonly LandmarkRecord[],
  structures: readonly StructureRecord[],
  out: Vec2Out
): Vec2Out {
  const baseY = getDreamHeight(worldX, worldZ);
  if (
    baseY > 0.15 &&
    !isPointInsideAnyCollider(worldX, baseY, worldZ, landmarks, structures, 1.0)
  ) {
    out.x = worldX;
    out.z = worldZ;
    return out;
  }

  // Concentric spiral search out to 36m for nearest dry unobstructed rim
  for (let r = 2.0; r <= 36.0; r += 2.0) {
    const steps = 12;
    for (let i = 0; i < steps; i++) {
      const ang = (i / steps) * TAU;
      const px = worldX + Math.cos(ang) * r;
      const pz = worldZ + Math.sin(ang) * r;
      const py = getDreamHeight(px, pz);
      if (py <= 0.15) continue;
      if (isPointInsideAnyCollider(px, py, pz, landmarks, structures, 1.0)) continue;
      out.x = px;
      out.z = pz;
      return out;
    }
  }

  // Guaranteed dry fallback: nearest landmark pad rim
  const lm = getNearestLandmark(worldX, worldZ);
  out.x = lm.worldX + Math.sin(lm.rotY) * 14.0;
  out.z = lm.worldZ + Math.cos(lm.rotY) * 14.0;
  return out;
}

/**
 * Finds the nearest safe stone causeway or landmark pad relative to caller coords
 * for silent Fog-Banish recovery.
 */
export function findNearestSafeBanishLocation(
  worldX: number,
  worldZ: number,
  out: Vec2Out
): Vec2Out {
  for (let r = 0; r <= 48.0; r += 6.0) {
    const count = r === 0 ? 1 : 12;
    for (let i = 0; i < count; i++) {
      const ang = (i / count) * TAU;
      const px = worldX + Math.cos(ang) * r;
      const pz = worldZ + Math.sin(ang) * r;
      if (isStoneCauseway(px, pz) && getDreamHeight(px, pz) > 0.25) {
        out.x = px;
        out.z = pz;
        return out;
      }
    }
  }
  const lm = getNearestLandmark(worldX, worldZ);
  out.x = lm.worldX + Math.sin(lm.rotY) * 16.0;
  out.z = lm.worldZ + Math.cos(lm.rotY) * 16.0;
  return out;
}

export interface SkitterSlot {
  active: boolean;
  cellKey: number;
  mobId: number;
  state: SkitterState;
  worldX: number;
  worldY: number;
  worldZ: number;
  localX: number;
  localZ: number;
  yaw: number;
  scale: number;
  saltCarried: boolean;
  fleeDirX: number;
  fleeDirZ: number;
  fleeTraveled: number;
  blockedTicks: number;
  animTime: number;
  clackCooldown: number;
  respawnTimer: number;
  originX: number;
  originZ: number;
  threatX: number;
  threatZ: number;
}

export interface DrifterSlot {
  active: boolean;
  cellKey: number;
  anchorX: number;
  anchorZ: number;
  worldX: number;
  worldY: number;
  worldZ: number;
  localX: number;
  localZ: number;
  orbitRadius: number;
  orbitSpeed: number;
  orbitAngle: number;
  baseAlt: number;
  scale: number;
  yaw: number;
  animTime: number;
  scatterTimer: number;
  scatterOffsetY: number;
}

function skitterStateToAction(state: SkitterState): number {
  switch (state) {
    case 'curled':
      return SKITTER_ACTION_CURLED;
    case 'wary_freeze':
      return SKITTER_ACTION_WARY;
    case 'scuttle':
      return SKITTER_ACTION_SCUTTLE;
    case 'vanished':
      return SKITTER_ACTION_BURROW;
  }
}

export class EntityManager {
  readonly brain: UtilityBrain;
  readonly skitters: SkitterSlot[] = [];
  readonly drifters: DrifterSlot[] = [];
  readonly shedSalt: ShedSaltRecord[] = [];

  /** Pre-allocated 8-float (32-byte) stride GPU instance arrays (zero GC). */
  readonly skitterInstanceData = new Float32Array(MAX_SKITTERS * FAUNA_INSTANCE_FLOATS);
  readonly drifterInstanceData = new Float32Array(MAX_DRIFTERS * FAUNA_INSTANCE_FLOATS);
  readonly shedSaltInstanceData = new Float32Array(MAX_SHED_SALT * 4);

  activeSkitterCount = 0;
  activeDrifterCount = 0;
  activeShedSaltCount = 0;

  // Non-lethal hit-stop / Fog-Banish timers (shared with Milestone 3 threats)
  hitStopTimer = 0;
  recentHitTimer = 0;
  recentHitCount = 0;
  fogBanishTimer = 0;

  // Pre-allocated cue ring (consumed by Engine.ts for stereo Web Audio)
  private readonly audioCues: FaunaAudioCue[] = [];
  private cueReadIdx = 0;
  private cueWriteIdx = 0;

  /** Zero-GC summoned flags preventing cell streaming from despawning called mobs. */
  readonly skitterSummoned = new Uint8Array(MAX_SKITTERS);
  readonly drifterSummoned = new Uint8Array(MAX_DRIFTERS);
  private readonly callSelectionScratch: CallOrSpawnSelection = { index: 0, kind: 'spawn' };
  private summonSerial = 0x500000;

  private readonly loadedCells = new Set<number>();
  private readonly activeCellScratch = new Set<number>();
  private readonly steerScratch: SteerResult = { dirX: 0, dirZ: -1, blocked: false };
  private readonly gravModScratch = new Float32Array(4);
  private readonly stimScratch = createStimulusQueryOut();
  private lastCellX = Number.NaN;
  private lastCellZ = Number.NaN;
  private time = 0;

  constructor(brain?: UtilityBrain) {
    this.brain = brain ?? new UtilityBrain();

    for (let i = 0; i < MAX_SKITTERS; i++) {
      this.skitters.push({
        active: false,
        cellKey: 0,
        mobId: i + 1,
        state: 'curled',
        worldX: 0,
        worldY: 0,
        worldZ: 0,
        localX: 0,
        localZ: 0,
        yaw: 0,
        scale: 1,
        saltCarried: true,
        fleeDirX: 0,
        fleeDirZ: -1,
        fleeTraveled: 0,
        blockedTicks: 0,
        animTime: 0,
        clackCooldown: 0,
        respawnTimer: 0,
        originX: 0,
        originZ: 0,
        threatX: 0,
        threatZ: 0,
      });
      this.brain.initSlot(BRAIN_SLOT_SKITTER_START + i, i + 1, SKITTER_ACTION_CURLED);
    }

    for (let i = 0; i < MAX_DRIFTERS; i++) {
      this.drifters.push({
        active: false,
        cellKey: 0,
        anchorX: 0,
        anchorZ: 0,
        worldX: 0,
        worldY: 0,
        worldZ: 0,
        localX: 0,
        localZ: 0,
        orbitRadius: 8,
        orbitSpeed: 0.25,
        orbitAngle: 0,
        baseAlt: 10,
        scale: 1,
        yaw: 0,
        animTime: 0,
        scatterTimer: 0,
        scatterOffsetY: 0,
      });
    }

    for (let i = 0; i < MAX_SHED_SALT; i++) {
      this.shedSalt.push({
        active: false,
        worldX: 0,
        worldY: 0,
        worldZ: 0,
        localX: 0,
        localZ: 0,
      });
    }

    for (let i = 0; i < 16; i++) {
      this.audioCues.push({ kind: 'skitter_clack', worldX: 0, worldZ: 0 });
    }
  }

  private pushCue(kind: FaunaAudioCue['kind'], worldX: number, worldZ: number): void {
    const nextWrite = (this.cueWriteIdx + 1) % this.audioCues.length;
    if (nextWrite === this.cueReadIdx) return;
    const cue = this.audioCues[this.cueWriteIdx];
    cue.kind = kind;
    cue.worldX = worldX;
    cue.worldZ = worldZ;
    this.cueWriteIdx = nextWrite;
  }

  /** Pops one pending fauna audio cue (zero allocations). Returns null when empty. */
  popAudioCue(): FaunaAudioCue | null {
    if (this.cueReadIdx === this.cueWriteIdx) return null;
    const cue = this.audioCues[this.cueReadIdx];
    this.cueReadIdx = (this.cueReadIdx + 1) % this.audioCues.length;
    return cue;
  }

  /** Registers a non-lethal Disruption Hit (60ms hit-stop, 2 hits / 8s -> Fog-Banish). */
  registerDisruptionHit(hasCarriedRelic: boolean): DisruptionResult {
    this.hitStopTimer = DISRUPTION_HIT_STOP_SEC;
    if (this.recentHitTimer > 0) {
      this.recentHitCount++;
    } else {
      this.recentHitCount = 1;
    }
    this.recentHitTimer = FOG_BANISH_WINDOW_SEC;

    const triggerFogBanish = this.recentHitCount >= FOG_BANISH_MAX_HITS;
    if (triggerFogBanish) {
      this.fogBanishTimer = FOG_BANISH_DURATION_SEC;
      this.recentHitCount = 0;
      this.recentHitTimer = 0;
    }
    return {
      hitStopSec: DISRUPTION_HIT_STOP_SEC,
      triggerFogBanish,
      dropRelic: hasCarriedRelic,
    };
  }

  /** Shifts all active entity local caches in lockstep with Engine.ts's ±1000m origin recenter. */
  shiftOrigin(shiftX: number, shiftZ: number): void {
    for (let i = 0; i < MAX_SKITTERS; i++) {
      const s = this.skitters[i];
      if (!s.active) continue;
      s.localX -= shiftX;
      s.localZ -= shiftZ;
    }
    for (let i = 0; i < MAX_DRIFTERS; i++) {
      const d = this.drifters[i];
      if (!d.active) continue;
      d.localX -= shiftX;
      d.localZ -= shiftZ;
    }
    for (let i = 0; i < MAX_SHED_SALT; i++) {
      const n = this.shedSalt[i];
      if (!n.active) continue;
      n.localX -= shiftX;
      n.localZ -= shiftZ;
    }
  }

  /**
   * Evaluates Softmax over the 4 Salt-Skitter actions and applies the winning behavior.
   * Never invoked directly to force a state; scores drive values & environmental pressure cleanly.
   */
  private evaluateSkitterSoftmax(
    slotIndex: number,
    inBend: boolean,
    distBend: number,
    fleeDone: boolean
  ): void {
    const s = this.skitters[slotIndex];
    const brainIdx = BRAIN_SLOT_SKITTER_START + slotIndex;
    this.brain.currentAction[brainIdx] = skitterStateToAction(s.state);

    const dread = this.brain.dread[brainIdx];
    const agg = this.brain.aggravation[brainIdx];
    const wound = this.brain.wound[brainIdx];
    const fix = this.brain.fixation[brainIdx];
    const bold = this.brain.boldness[brainIdx];

    const logits = this.brain.logitsScratch;
    logits[SKITTER_ACTION_CURLED] =
      0.95 -
      2.7 * dread -
      1.3 * agg -
      1.2 * wound +
      (inBend ? -9.0 : 0.0) +
      (fleeDone ? -9.0 : 0.0);

    logits[SKITTER_ACTION_WARY] =
      0.10 +
      1.25 * agg +
      0.95 * dread -
      1.5 * Math.max(0.0, dread - 0.55) +
      0.65 * fix -
      0.85 * wound +
      (inBend ? -9.0 : 0.0) +
      (fleeDone ? -9.0 : 0.0);

    logits[SKITTER_ACTION_SCUTTLE] =
      -1.35 +
      2.85 * dread +
      1.15 * agg +
      1.15 * wound +
      bold * 0.5 +
      (s.state === 'scuttle' && !fleeDone ? 0.65 : 0.0) +
      (inBend ? 2.6 : 0.0) +
      (fleeDone ? -9.0 : 0.0);

    logits[SKITTER_ACTION_BURROW] =
      -2.20 +
      1.65 * wound +
      (fleeDone ? 6.8 : 0.0) +
      (inBend && distBend < 14.0 ? 0.35 : -0.60);

    const prevState = s.state;
    const chosen = this.brain.evaluateSoftmax(brainIdx, logits, SKITTER_ACTION_COUNT);

    if (chosen === SKITTER_ACTION_CURLED) {
      s.state = 'curled';
    } else if (chosen === SKITTER_ACTION_WARY) {
      s.state = 'wary_freeze';
    } else if (chosen === SKITTER_ACTION_SCUTTLE) {
      s.state = 'scuttle';
      if (prevState !== 'scuttle') {
        const fx = s.worldX - s.threatX;
        const fz = s.worldZ - s.threatZ;
        const d = Math.hypot(fx, fz);
        if (d > 0.01) {
          s.fleeDirX = fx / d;
          s.fleeDirZ = fz / d;
        } else {
          s.fleeDirX = Math.sin(s.yaw);
          s.fleeDirZ = Math.cos(s.yaw);
        }
        s.fleeTraveled = 0;
        s.blockedTicks = 0;
        s.clackCooldown = 0;
        this.pushCue('skitter_clack', s.worldX, s.worldZ);
      }
    } else {
      if (s.saltCarried) {
        this.shedSaltFromSkitter(s);
      }
      s.state = 'vanished';
      s.respawnTimer = 45.0;
    }
  }

  /** Flushes Salt-Skitters within `radius` via Softmax dread/aggravation spikes (used by Wire-Hounds and tests). */
  triggerThreatFlush(worldX: number, worldZ: number, radius = 14.0): number {
    let flushed = 0;
    const r2 = radius * radius;
    for (let i = 0; i < MAX_SKITTERS; i++) {
      const s = this.skitters[i];
      if (!s.active || s.state === 'vanished') continue;
      const dx = s.worldX - worldX;
      const dz = s.worldZ - worldZ;
      if (dx * dx + dz * dz <= r2) {
        const brainIdx = BRAIN_SLOT_SKITTER_START + i;
        s.threatX = worldX;
        s.threatZ = worldZ;
        const prevState = s.state;
        const needDread = Math.max(0.0, 0.92 - this.brain.dread[brainIdx]);
        this.brain.applyStimulus(brainIdx, 0, 0.30, needDread + 0.15, 0, 0.25, 0.0);
        if (prevState === 'scuttle' && s.saltCarried) {
          this.shedSaltFromSkitter(s);
          flushed++;
        } else {
          this.evaluateSkitterSoftmax(i, false, Infinity, false);
          if (s.state === 'scuttle' && prevState !== 'scuttle') {
            flushed++;
          }
        }
      }
    }
    return flushed;
  }

  /** Pass 3 combat stimulus hook: gunfire crack within `radius` panics Salt-Skitters & scatters Drifters. */
  notifyGunshotNoise(worldX: number, worldZ: number, radius = 32.0): void {
    const r2 = radius * radius;
    for (let i = 0; i < MAX_SKITTERS; i++) {
      const s = this.skitters[i];
      if (!s.active || s.state === 'vanished') continue;
      const dx = s.worldX - worldX;
      const dz = s.worldZ - worldZ;
      if (dx * dx + dz * dz <= r2) {
        s.threatX = worldX;
        s.threatZ = worldZ;
        const brainIdx = BRAIN_SLOT_SKITTER_START + i;
        const dNeed = Math.max(0.0, 0.90 - this.brain.dread[brainIdx]);
        this.brain.applyStimulus(brainIdx, 0, 0.28, dNeed + 0.12, 0, 0.20, 0.08);
      }
    }
    this.triggerDrifterScatter(worldX, worldZ, Math.max(DRIFTER_SCATTER_RADIUS, radius * 1.6));
  }

  /** Pass 3 combat stimulus hook: projectile near-miss startles Salt-Skitters cleanly via Softmax. */
  notifyProjectileNearMiss(worldX: number, worldZ: number, radius = 4.5): void {
    const r2 = radius * radius;
    for (let i = 0; i < MAX_SKITTERS; i++) {
      const s = this.skitters[i];
      if (!s.active || s.state === 'vanished') continue;
      const dx = s.worldX - worldX;
      const dz = s.worldZ - worldZ;
      if (dx * dx + dz * dz <= r2) {
        s.threatX = worldX;
        s.threatZ = worldZ;
        this.brain.applyStimulus(BRAIN_SLOT_SKITTER_START + i, 0, 0.22, 0.85, 0, 0.15, 0.06);
      }
    }
  }

  /** Pass 3 combat stimulus hook: direct projectile impact on a Salt-Skitter slot. */
  notifyProjectileImpact(slotIndex: number, projectileSpeedMps: number, damageNorm: number): void {
    if (slotIndex < 0 || slotIndex >= MAX_SKITTERS) return;
    const s = this.skitters[slotIndex];
    if (!s.active || s.state === 'vanished') return;
    const dreadPulse = projectileSpeedMps >= 18.0 ? 0.85 : 0.45;
    this.brain.applyStimulus(
      BRAIN_SLOT_SKITTER_START + slotIndex,
      0,
      0.20,
      dreadPulse,
      Math.max(0.15, damageNorm),
      0.20,
      0.06
    );
  }

  /** Vaporizes active Salt-Skitters caught inside Bend's Core Crush zone (<= 14m). */
  vaporizeSkittersInRadius(centerX: number, centerZ: number, radius: number): number {
    let killed = 0;
    const r2 = radius * radius;
    for (let i = 0; i < MAX_SKITTERS; i++) {
      const s = this.skitters[i];
      if (!s.active || s.state === 'vanished') continue;
      const dx = s.worldX - centerX;
      const dz = s.worldZ - centerZ;
      if (dx * dx + dz * dz <= r2) {
        s.state = 'vanished';
        s.saltCarried = false;
        s.respawnTimer = 45.0;
        this.brain.currentAction[BRAIN_SLOT_SKITTER_START + i] = SKITTER_ACTION_BURROW;
        killed++;
      }
    }
    return killed;
  }

  /** Diegetic early-warning system: snaps all Folded Drifters within `radius` (60m) skyward. */
  triggerDrifterScatter(worldX: number, worldZ: number, radius = DRIFTER_SCATTER_RADIUS): number {
    let count = 0;
    const r2 = radius * radius;
    let firstX = worldX;
    let firstZ = worldZ;
    for (let i = 0; i < MAX_DRIFTERS; i++) {
      const d = this.drifters[i];
      if (!d.active || d.scatterTimer > 0.2) continue;
      const dx = d.worldX - worldX;
      const dz = d.worldZ - worldZ;
      if (dx * dx + dz * dz <= r2) {
        if (count === 0) {
          firstX = d.worldX;
          firstZ = d.worldZ;
        }
        d.scatterTimer = DRIFTER_SCATTER_DURATION;
        count++;
      }
    }
    if (count > 0) {
      this.pushCue('drifter_snap', firstX, firstZ);
    }
    return count;
  }

  private allocSkitterSlotIndex(): number {
    for (let i = 0; i < MAX_SKITTERS; i++) {
      if (!this.skitters[i].active) return i;
    }
    return -1;
  }

  private allocDrifterSlot(): DrifterSlot | null {
    for (let i = 0; i < MAX_DRIFTERS; i++) {
      if (!this.drifters[i].active) return this.drifters[i];
    }
    return null;
  }

  private spawnShedSalt(worldX: number, worldZ: number, originX: number, originZ: number): boolean {
    let slot: ShedSaltRecord | null = null;
    for (let i = 0; i < MAX_SHED_SALT; i++) {
      if (!this.shedSalt[i].active) {
        slot = this.shedSalt[i];
        break;
      }
    }
    if (!slot) return false;
    const y = Math.max(0.06, getDreamHeight(worldX, worldZ));
    slot.active = true;
    slot.worldX = worldX;
    slot.worldY = y;
    slot.worldZ = worldZ;
    slot.localX = worldX - originX;
    slot.localZ = worldZ - originZ;
    return true;
  }

  private shedSaltFromSkitter(s: SkitterSlot): void {
    if (!s.saltCarried) return;
    s.saltCarried = false;
    this.spawnShedSalt(s.worldX, s.worldZ, s.worldX - s.localX, s.worldZ - s.localZ);
  }

  /** Spawns 2-3 exposed Mirror Salt nodes along a vanished Bend crash rim. */
  spawnRimSaltNodes(centerX: number, centerZ: number, originX: number, originZ: number, count = 3): number {
    let placed = 0;
    for (let i = 0; i < count; i++) {
      const ang = (i / count) * TAU + 0.4;
      const r = 10.0 + i * 3.5;
      if (this.spawnShedSalt(centerX + Math.cos(ang) * r, centerZ + Math.sin(ang) * r, originX, originZ)) {
        placed++;
      }
    }
    return placed;
  }

  /** Finds nearest harvestable shed Mirror Salt node within `maxRadius`. */
  findNearestShedSalt(worldX: number, worldZ: number, maxRadius: number): number {
    let bestIdx = -1;
    let bestDist = maxRadius;
    for (let i = 0; i < MAX_SHED_SALT; i++) {
      const n = this.shedSalt[i];
      if (!n.active) continue;
      const d = Math.hypot(n.worldX - worldX, n.worldZ - worldZ);
      if (d <= bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  collectShedSalt(idx: number): boolean {
    if (idx < 0 || idx >= MAX_SHED_SALT) return false;
    const n = this.shedSalt[idx];
    if (!n.active) return false;
    n.active = false;
    return true;
  }

  private spawnCell(
    cx: number,
    cz: number,
    originX: number,
    originZ: number,
    landmarks: readonly LandmarkRecord[],
    structures: readonly StructureRecord[]
  ): void {
    const key = makeCellKey(cx, cz);
    const cellCenterX = cx * ENTITY_CELL_SIZE;
    const cellCenterZ = cz * ENTITY_CELL_SIZE;

    // 1. Salt-Skitter cluster (4-6 units along 0.05m <= y <= 0.45m wet-rim shoreline)
    let foundShore = false;
    let shoreX = cellCenterX;
    let shoreZ = cellCenterZ;
    for (let attempt = 0; attempt < 48; attempt++) {
      const ang = cellHash(cx, cz, 101 + attempt * 7) * TAU;
      const rad = 24.0 + cellHash(cx, cz, 211 + attempt * 11) * (ENTITY_CELL_SIZE * 0.46);
      const tx = cellCenterX + Math.cos(ang) * rad;
      const tz = cellCenterZ + Math.sin(ang) * rad;
      const ty = getDreamHeight(tx, tz);
      if (ty >= 0.05 && ty <= 0.45 && !isStoneCauseway(tx, tz)) {
        if (isPointInsideAnyCollider(tx, ty, tz, landmarks, structures, 0.85)) continue;
        shoreX = tx;
        shoreZ = tz;
        foundShore = true;
        break;
      }
    }

    // Secondary wet-rim radial scan when the initial 48 probes miss shoreline contours
    if (!foundShore) {
      const baseAng = cellHash(cx, cz, 389) * TAU;
      for (let r = 20.0; r <= 180.0 && !foundShore; r += 20.0) {
        for (let ai = 0; ai < 24; ai++) {
          const ang = baseAng + (ai / 24) * TAU;
          const tx = cellCenterX + Math.cos(ang) * r;
          const tz = cellCenterZ + Math.sin(ang) * r;
          const ty = getDreamHeight(tx, tz);
          if (ty >= 0.03 && ty <= 0.55 && !isStoneCauseway(tx, tz)) {
            if (isPointInsideAnyCollider(tx, ty, tz, landmarks, structures, 0.85)) continue;
            shoreX = tx;
            shoreZ = tz;
            foundShore = true;
            break;
          }
        }
      }
    }

    if (foundShore) {
      const clusterCount = 4 + Math.floor(cellHash(cx, cz, 307) * 3); // 4..6
      for (let i = 0; i < clusterCount; i++) {
        const slotIdx = this.allocSkitterSlotIndex();
        if (slotIdx < 0) break;
        const a = cellHash(cx, cz, 400 + i * 13) * TAU;
        const r = 1.6 + cellHash(cx, cz, 500 + i * 17) * 6.5;
        const wx = shoreX + Math.cos(a) * r;
        const wz = shoreZ + Math.sin(a) * r;
        const wy = getDreamHeight(wx, wz);
        if (wy < 0.02 || wy > 0.6 || isStoneCauseway(wx, wz)) continue;
        if (isPointInsideAnyCollider(wx, wy, wz, landmarks, structures, 0.85)) continue;

        const slot = this.skitters[slotIdx];
        const mobId = ((cx * 73856093) ^ (cz * 19349663) ^ (i * 83492791) ^ 0x41c64e6d) >>> 0;
        slot.active = true;
        slot.cellKey = key;
        slot.mobId = mobId;
        slot.state = 'curled';
        slot.worldX = wx;
        slot.worldY = wy;
        slot.worldZ = wz;
        slot.originX = wx;
        slot.originZ = wz;
        slot.threatX = wx;
        slot.threatZ = wz;
        slot.localX = wx - originX;
        slot.localZ = wz - originZ;
        slot.yaw = cellHash(cx, cz, 600 + i * 19) * TAU;
        slot.scale = 0.88 + cellHash(cx, cz, 700 + i * 23) * 0.28;
        slot.saltCarried = true;
        slot.fleeTraveled = 0;
        slot.blockedTicks = 0;
        slot.animTime = 0;
        slot.clackCooldown = 0;
        slot.respawnTimer = 0;
        this.brain.initSlot(BRAIN_SLOT_SKITTER_START + slotIdx, mobId, SKITTER_ACTION_CURLED);
      }
    }

    // 2. Folded Drifter flock (6-8 units drifting 6-18m above inland slopes & crater rims)
    let foundRidge = false;
    let ridgeX = cellCenterX;
    let ridgeZ = cellCenterZ;
    let ridgeY = 2.0;
    for (let attempt = 0; attempt < 24; attempt++) {
      const tx = cellCenterX + (cellHash(cx, cz, 809 + attempt * 5) * 2.0 - 1.0) * (ENTITY_CELL_SIZE * 0.44);
      const tz = cellCenterZ + (cellHash(cx, cz, 919 + attempt * 7) * 2.0 - 1.0) * (ENTITY_CELL_SIZE * 0.44);
      const ty = getDreamHeight(tx, tz);
      if (ty > 0.45 || isAmphitheaterZone(tx, tz)) {
        ridgeX = tx;
        ridgeZ = tz;
        ridgeY = Math.max(0.45, ty);
        foundRidge = true;
        break;
      }
    }

    if (foundRidge) {
      const flockCount = 6 + Math.floor(cellHash(cx, cz, 1013) * 3); // 6..8
      for (let i = 0; i < flockCount; i++) {
        const slot = this.allocDrifterSlot();
        if (!slot) break;
        const alt = DRIFTER_MIN_ALT + cellHash(cx, cz, 1100 + i * 11) * (DRIFTER_MAX_ALT - DRIFTER_MIN_ALT);
        const orbitR = 7.0 + cellHash(cx, cz, 1200 + i * 13) * 14.0;
        const ang = cellHash(cx, cz, 1300 + i * 17) * TAU;
        const wx = ridgeX + Math.cos(ang) * orbitR;
        const wz = ridgeZ + Math.sin(ang) * orbitR;
        slot.active = true;
        slot.cellKey = key;
        slot.anchorX = ridgeX;
        slot.anchorZ = ridgeZ;
        slot.orbitRadius = orbitR;
        slot.orbitSpeed = (0.14 + cellHash(cx, cz, 1400 + i * 19) * 0.12) * (i % 2 === 0 ? 1 : -1);
        slot.orbitAngle = ang;
        slot.baseAlt = ridgeY + alt;
        slot.worldX = wx;
        slot.worldY = slot.baseAlt;
        slot.worldZ = wz;
        slot.localX = wx - originX;
        slot.localZ = wz - originZ;
        slot.scale = 0.85 + cellHash(cx, cz, 1500 + i * 23) * 0.45;
        slot.yaw = ang + Math.PI * 0.5;
        slot.animTime = cellHash(cx, cz, 1600 + i * 29) * 3.0;
        slot.scatterTimer = 0;
        slot.scatterOffsetY = 0;
      }
    }
  }

  private unloadCell(key: number): void {
    for (let i = 0; i < MAX_SKITTERS; i++) {
      if (this.skitters[i].active && this.skitters[i].cellKey === key && !this.skitterSummoned[i]) {
        this.skitters[i].active = false;
      }
    }
    for (let i = 0; i < MAX_DRIFTERS; i++) {
      if (this.drifters[i].active && this.drifters[i].cellKey === key && !this.drifterSummoned[i]) {
        this.drifters[i].active = false;
      }
    }
  }

  private syncCells(
    worldX: number,
    worldZ: number,
    originX: number,
    originZ: number,
    landmarks: readonly LandmarkRecord[],
    structures: readonly StructureRecord[]
  ): void {
    const pcx = Math.round(worldX / ENTITY_CELL_SIZE);
    const pcz = Math.round(worldZ / ENTITY_CELL_SIZE);
    if (pcx === this.lastCellX && pcz === this.lastCellZ) return;
    this.lastCellX = pcx;
    this.lastCellZ = pcz;

    // Build active neighborhood set first
    this.activeCellScratch.clear();
    for (let i = 0; i < CELL_LOAD_ORDER.length; i++) {
      const [dx, dz] = CELL_LOAD_ORDER[i];
      this.activeCellScratch.add(makeCellKey(pcx + dx, pcz + dz));
    }

    // 1. Unload departing cells FIRST so their pool slots are reclaimed immediately
    for (const k of this.loadedCells) {
      if (!this.activeCellScratch.has(k)) {
        this.unloadCell(k);
        this.loadedCells.delete(k);
      }
    }

    // 2. Spawn newly entered cells closest-first around live player cell
    for (let i = 0; i < CELL_LOAD_ORDER.length; i++) {
      const [dx, dz] = CELL_LOAD_ORDER[i];
      const cx = pcx + dx;
      const cz = pcz + dz;
      const k = makeCellKey(cx, cz);
      if (!this.loadedCells.has(k)) {
        this.loadedCells.add(k);
        this.spawnCell(cx, cz, originX, originZ, landmarks, structures);
      }
    }
  }

  /** Resets all active pools cleanly around (worldX, worldZ). */
  reset(
    worldX: number,
    worldZ: number,
    originX: number,
    originZ: number,
    landmarks: readonly LandmarkRecord[] = EMPTY_LANDMARKS,
    structures: readonly StructureRecord[] = EMPTY_STRUCTURES
  ): void {
    this.loadedCells.clear();
    this.activeCellScratch.clear();
    this.lastCellX = Number.NaN;
    this.lastCellZ = Number.NaN;
    this.hitStopTimer = 0;
    this.recentHitTimer = 0;
    this.recentHitCount = 0;
    this.fogBanishTimer = 0;
    this.cueReadIdx = 0;
    this.cueWriteIdx = 0;
    for (let i = 0; i < MAX_SKITTERS; i++) {
      this.skitters[i].active = false;
      this.skitters[i].state = 'curled';
      this.skitterSummoned[i] = 0;
      this.brain.initSlot(BRAIN_SLOT_SKITTER_START + i, i + 1, SKITTER_ACTION_CURLED);
    }
    for (let i = 0; i < MAX_DRIFTERS; i++) {
      this.drifters[i].active = false;
      this.drifterSummoned[i] = 0;
    }
    for (let i = 0; i < MAX_SHED_SALT; i++) this.shedSalt[i].active = false;
    this.syncCells(worldX, worldZ, originX, originZ, landmarks, structures);
    this.packInstanceBuffers(originX, originZ);
  }

  /**
   * Smart Call-or-Spawn for Salt-Skitter (zero heap allocations).
   * Relocates an active distant skitter (> 30m), spawns into a free slot,
   * or recycles the furthest active slot when the pool is full.
   */
  callOrSpawnSkitter(
    targetX: number,
    targetZ: number,
    originX: number,
    originZ: number,
    forceExtra = false
  ): CallOrSpawnSelection {
    const sel = selectCallOrSpawnSlot(
      MAX_SKITTERS,
      targetX,
      targetZ,
      forceExtra,
      CALL_MOB_RELOCATE_THRESHOLD_M,
      (i) => this.skitters[i].active,
      (i) => this.skitters[i].worldX,
      (i) => this.skitters[i].worldZ,
      this.callSelectionScratch
    );
    const idx = sel.index;
    const s = this.skitters[idx];
    const wy = getDreamHeight(targetX, targetZ);
    const cellKey = makeCellKey(
      Math.round(targetX / ENTITY_CELL_SIZE),
      Math.round(targetZ / ENTITY_CELL_SIZE)
    );
    s.active = true;
    s.cellKey = cellKey;
    s.worldX = targetX;
    s.worldY = Math.max(0.02, wy);
    s.worldZ = targetZ;
    s.localX = targetX - originX;
    s.localZ = targetZ - originZ;
    s.originX = targetX;
    s.originZ = targetZ;
    s.threatX = targetX;
    s.threatZ = targetZ;
    s.fleeTraveled = 0;
    s.blockedTicks = 0;
    s.clackCooldown = 0;
    s.respawnTimer = 0;
    if (sel.kind !== 'relocate') {
      const mobId = (++this.summonSerial) >>> 0;
      s.mobId = mobId;
      s.state = 'curled';
      s.yaw = 0;
      s.scale = 1.0;
      s.saltCarried = true;
      s.animTime = 0;
      this.brain.initSlot(BRAIN_SLOT_SKITTER_START + idx, mobId, SKITTER_ACTION_CURLED);
    }
    this.skitterSummoned[idx] = 1;
    this.packInstanceBuffers(originX, originZ);
    return sel;
  }

  /**
   * Smart Call-or-Spawn for Folded Drifter (zero heap allocations).
   * Orbits 12m above terrain height at `(targetX, targetZ)`.
   */
  callOrSpawnDrifter(
    targetX: number,
    targetZ: number,
    originX: number,
    originZ: number,
    forceExtra = false
  ): CallOrSpawnSelection {
    const sel = selectCallOrSpawnSlot(
      MAX_DRIFTERS,
      targetX,
      targetZ,
      forceExtra,
      CALL_MOB_RELOCATE_THRESHOLD_M,
      (i) => this.drifters[i].active,
      (i) => this.drifters[i].worldX,
      (i) => this.drifters[i].worldZ,
      this.callSelectionScratch
    );
    const idx = sel.index;
    const d = this.drifters[idx];
    const groundY = Math.max(0.45, getDreamHeight(targetX, targetZ));
    const cellKey = makeCellKey(
      Math.round(targetX / ENTITY_CELL_SIZE),
      Math.round(targetZ / ENTITY_CELL_SIZE)
    );
    d.active = true;
    d.cellKey = cellKey;
    d.anchorX = targetX;
    d.anchorZ = targetZ;
    d.orbitRadius = 9.0;
    d.orbitAngle = 0;
    d.baseAlt = groundY + 12.0;
    d.worldX = targetX;
    d.worldY = d.baseAlt;
    d.worldZ = targetZ;
    d.localX = targetX - originX;
    d.localZ = targetZ - originZ;
    d.scatterTimer = 0;
    d.scatterOffsetY = 0;
    if (sel.kind !== 'relocate') {
      d.orbitSpeed = 0.22;
      d.scale = 1.05;
      d.yaw = 0;
      d.animTime = 0;
    }
    this.drifterSummoned[idx] = 1;
    this.packInstanceBuffers(originX, originZ);
    return sel;
  }

  /** Deactivates all debug-summoned skitters and drifters cleanly. */
  clearSummoned(originX: number, originZ: number): number {
    let cleared = 0;
    for (let i = 0; i < MAX_SKITTERS; i++) {
      if (this.skitterSummoned[i]) {
        this.skitters[i].active = false;
        this.skitterSummoned[i] = 0;
        cleared++;
      }
    }
    for (let i = 0; i < MAX_DRIFTERS; i++) {
      if (this.drifterSummoned[i]) {
        this.drifters[i].active = false;
        this.drifterSummoned[i] = 0;
        cleared++;
      }
    }
    if (cleared > 0) this.packInstanceBuffers(originX, originZ);
    return cleared;
  }

  /** Per-fixed-step zero-allocation simulation tick + GPU instance packing. */
  update(
    dt: number,
    ctx: EntityUpdateContext,
    landmarks: readonly LandmarkRecord[],
    structures: readonly StructureRecord[]
  ): void {
    this.time += dt;
    if (this.hitStopTimer > 0) this.hitStopTimer = Math.max(0, this.hitStopTimer - dt);
    if (this.recentHitTimer > 0) {
      this.recentHitTimer = Math.max(0, this.recentHitTimer - dt);
      if (this.recentHitTimer <= 0) this.recentHitCount = 0;
    }
    if (this.fogBanishTimer > 0) this.fogBanishTimer = Math.max(0, this.fogBanishTimer - dt);

    this.syncCells(ctx.worldX, ctx.worldZ, ctx.originOffsetX, ctx.originOffsetZ, landmarks, structures);

    const bendX = ctx.bendWorldX ?? 0;
    const bendZ = ctx.bendWorldZ ?? 0;
    const bendClearR = (ctx.bendRadius ?? 0) + 25.0;

    // 1. Update Salt-Skitters via Softmax Utility AI
    for (let i = 0; i < MAX_SKITTERS; i++) {
      const s = this.skitters[i];
      if (!s.active) continue;
      const brainIdx = BRAIN_SLOT_SKITTER_START + i;

      if (s.state === 'vanished') {
        s.respawnTimer -= dt;
        if (s.respawnTimer <= 0 && Math.hypot(ctx.worldX - s.originX, ctx.worldZ - s.originZ) > 36.0) {
          s.state = 'curled';
          s.worldX = s.originX;
          s.worldZ = s.originZ;
          s.worldY = getDreamHeight(s.originX, s.originZ);
          s.saltCarried = true;
          s.fleeTraveled = 0;
          s.blockedTicks = 0;
          this.brain.initSlot(brainIdx, s.mobId, SKITTER_ACTION_CURLED);
        }
        continue;
      }

      const dx = s.worldX - ctx.worldX;
      const dz = s.worldZ - ctx.worldZ;
      const dist = Math.hypot(dx, dz);

      const distBend = ctx.bendActive ? Math.hypot(s.worldX - bendX, s.worldZ - bendZ) : Infinity;
      const inBend = Boolean(ctx.bendActive && distBend <= bendClearR);

      // EcosystemBus stimuli: startle on loud events, calm near NPC sanctuaries
      if (ctx.bus) {
        if (
          ctx.bus.queryStrongest(
            s.worldX,
            s.worldZ,
            STIMULUS_MASK_GUNSHOT | STIMULUS_MASK_HOWL | STIMULUS_MASK_BEAM | STIMULUS_MASK_TREMOR,
            this.stimScratch
          )
        ) {
          s.threatX = this.stimScratch.worldX;
          s.threatZ = this.stimScratch.worldZ;
          this.brain.addDrives(brainIdx, 0, 0.25 * dt, 0.55 * dt * this.stimScratch.strength, 0, 0.15 * dt);
        } else if (ctx.bus.hasNearby(s.worldX, s.worldZ, STIMULUS_MASK_SANCTUARY)) {
          this.brain.addDrives(brainIdx, 0, -0.30 * dt, -0.35 * dt, 0, -0.25 * dt);
        }
      }

      // Continuous drive updates (never direct state overrides)
      if (inBend) {
        s.threatX = bendX;
        s.threatZ = bendZ;
        const need = Math.max(0.0, 1.0 - this.brain.dread[brainIdx]);
        if (need > 0.02) {
          this.brain.applyStimulus(brainIdx, 0, 0.25, need, 0, 0.25, 0.0);
        }
      } else if (dist <= SKITTER_STARTLE_RADIUS && !ctx.isQuietWalk && ctx.noiseRadius > 5.0) {
        s.threatX = ctx.worldX;
        s.threatZ = ctx.worldZ;
        const need = Math.max(0.0, 0.90 - this.brain.dread[brainIdx]);
        if (need > 0.25 && ctx.bus) {
          ctx.bus.emit(StimulusType.Bolt, s.worldX, s.worldZ, 18.0, 0.55, 1.2, s.mobId);
        }
        this.brain.applyStimulus(brainIdx, 0, 0.30, need + 0.05, 0, 0.25, 0.0);
      } else if (dist <= 9.0 && !ctx.isQuietWalk && ctx.noiseRadius > 8.0) {
        this.brain.addDrives(brainIdx, 0, 0.14 * dt, 0.40 * dt, 0, 0.20 * dt);
      } else {
        this.brain.addDrives(brainIdx, 0, -0.22 * dt, -0.25 * dt, -WOUND_DECAY_PER_SEC * dt, -0.15 * dt);
      }

      // Optional Bend gravity field swirl/lift (ROCHE_CORRAL / FLUKE_INVERSION)
      if (ctx.sampleGravityField && ctx.sampleGravityField(s.worldX, s.worldY, s.worldZ, this.gravModScratch)) {
        const gm = this.gravModScratch;
        if (gm[2] > 2.0) {
          s.worldX += gm[1] * dt * 0.45;
          s.worldZ += gm[3] * dt * 0.45;
          s.worldY = getDreamHeight(s.worldX, s.worldZ) + Math.min(8.5, gm[2] * 0.55);
        }
      }

      let fleeDone = false;
      if (s.state === 'scuttle') {
        s.animTime += dt;
        s.clackCooldown -= dt;
        if (s.clackCooldown <= 0) {
          s.clackCooldown = SKITTER_CLACK_INTERVAL;
          this.pushCue('skitter_clack', s.worldX, s.worldZ);
        }

        steerThreeRay(
          s.worldX,
          s.worldY,
          s.worldZ,
          s.fleeDirX,
          s.fleeDirZ,
          true,
          -0.25,
          0.9,
          0.65,
          landmarks,
          structures,
          this.steerScratch
        );
        if (this.steerScratch.blocked) {
          s.blockedTicks++;
        } else {
          s.fleeDirX = this.steerScratch.dirX;
          s.fleeDirZ = this.steerScratch.dirZ;
          const stepDist = SKITTER_SPEED * dt;
          s.worldX += s.fleeDirX * stepDist;
          s.worldZ += s.fleeDirZ * stepDist;
          s.worldY = getDreamHeight(s.worldX, s.worldZ);
          s.yaw = Math.atan2(s.fleeDirX, s.fleeDirZ);
          s.fleeTraveled += stepDist;
        }

        if (s.fleeTraveled >= SKITTER_FLEE_DIST || (s.blockedTicks >= 3 && s.saltCarried)) {
          fleeDone = true;
          this.brain.applyStimulus(brainIdx, 0, 0, 0.35, 0.30, 0, 0.0);
        }
      }

      // Softmax transition check (Heartbeat, Drive-Delta >= 0.28, or Reflex Poke)
      if (fleeDone || this.brain.stepShouldEvaluate(brainIdx, dt)) {
        this.evaluateSkitterSoftmax(i, inBend, distBend, fleeDone);
      }
    }

    // 2. Update Folded Drifters
    for (let i = 0; i < MAX_DRIFTERS; i++) {
      const d = this.drifters[i];
      if (!d.active) continue;
      d.animTime += dt;
      if (d.scatterTimer > 0) {
        d.scatterTimer = Math.max(0, d.scatterTimer - dt);
        d.scatterOffsetY += 14.0 * dt;
        d.worldY = d.baseAlt + d.scatterOffsetY;
      } else {
        d.scatterOffsetY = Math.max(0, d.scatterOffsetY - 6.0 * dt);
        d.orbitAngle += d.orbitSpeed * dt;
        d.worldX = d.anchorX + Math.cos(d.orbitAngle) * d.orbitRadius;
        d.worldZ = d.anchorZ + Math.sin(d.orbitAngle) * d.orbitRadius;
        d.worldY = d.baseAlt + d.scatterOffsetY + Math.sin(d.animTime * 0.7) * 0.65;
        d.yaw = d.orbitAngle + (d.orbitSpeed >= 0 ? Math.PI * 0.5 : -Math.PI * 0.5);
      }
    }

    this.packInstanceBuffers(ctx.originOffsetX, ctx.originOffsetZ);
  }

  /** Packs compact 32-byte GPU instance records with zero heap allocations. */
  packInstanceBuffers(originX: number, originZ: number): void {
    let sc = 0;
    for (let i = 0; i < MAX_SKITTERS; i++) {
      const s = this.skitters[i];
      if (!s.active || s.state === 'vanished') continue;
      s.localX = s.worldX - originX;
      s.localZ = s.worldZ - originZ;
      const o = sc * FAUNA_INSTANCE_FLOATS;
      this.skitterInstanceData[o + 0] = s.localX;
      this.skitterInstanceData[o + 1] = s.worldY;
      this.skitterInstanceData[o + 2] = s.localZ;
      this.skitterInstanceData[o + 3] = s.yaw;
      this.skitterInstanceData[o + 4] = s.scale;
      this.skitterInstanceData[o + 5] = s.state === 'scuttle' ? 1.0 : 0.0;
      this.skitterInstanceData[o + 6] = Math.floor(s.animTime * SKITTER_STOP_MOTION_HZ);
      this.skitterInstanceData[o + 7] = s.saltCarried ? 1.0 : 0.0;
      sc++;
    }
    this.activeSkitterCount = sc;

    let dc = 0;
    for (let i = 0; i < MAX_DRIFTERS; i++) {
      const d = this.drifters[i];
      if (!d.active) continue;
      d.localX = d.worldX - originX;
      d.localZ = d.worldZ - originZ;
      const o = dc * FAUNA_INSTANCE_FLOATS;
      this.drifterInstanceData[o + 0] = d.localX;
      this.drifterInstanceData[o + 1] = d.worldY;
      this.drifterInstanceData[o + 2] = d.localZ;
      this.drifterInstanceData[o + 3] = d.yaw;
      this.drifterInstanceData[o + 4] = d.scale;
      this.drifterInstanceData[o + 5] = d.scatterTimer > 0 ? 1.0 : 0.0;
      this.drifterInstanceData[o + 6] = Math.floor(d.animTime * DRIFTER_STOP_MOTION_HZ);
      this.drifterInstanceData[o + 7] = d.scatterTimer > 0 ? 1.0 : 0.0;
      dc++;
    }
    this.activeDrifterCount = dc;

    let nc = 0;
    for (let i = 0; i < MAX_SHED_SALT; i++) {
      const n = this.shedSalt[i];
      if (!n.active) continue;
      n.localX = n.worldX - originX;
      n.localZ = n.worldZ - originZ;
      const o = nc * 4;
      this.shedSaltInstanceData[o + 0] = n.localX;
      this.shedSaltInstanceData[o + 1] = n.worldY;
      this.shedSaltInstanceData[o + 2] = n.localZ;
      this.shedSaltInstanceData[o + 3] = 1.05;
      nc++;
    }
    this.activeShedSaltCount = nc;
  }
}
