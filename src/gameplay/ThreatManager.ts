/**
 * Active Threats & Emergent Mini-Ecosystem director for who Are (Babyl Engine).
 *
 * World-First Natural Spawning + Softmax Utility AI:
 * - Wire-Hound regulated pack (max 3 active, 1 attack token, start-stop bursts,
 *   orbit slots 12–16m / 4.5m separation, strict dry inland & non-causeway boundaries).
 * - The Aperture solitary apex sightline threat streaming deterministically by 640m
 *   macro-cell (zero spawn-distance gates, calm WIDE_SWEEP ecological baseline).
 * - Every transition emerges from UtilityBrain temperature-scaled Softmax over continuous
 *   drives (`hunger`/`calibration`, `aggravation`, `dread`, `wound`, `fixation`).
 * - Soft 18m NPC Sanctuary aura feeds `dread +0.60` smoothly into encroaching threats.
 * - Pass 3 combat stimulus hooks (gunfire noise, projectile near-miss, impact dread/wound).
 *
 * Zero WebGL, zero DOM, zero per-frame heap allocations — unit-testable in Node.
 */

import type { AABB, LandmarkRecord, StructureRecord } from '../core/BabylTypes';
import { getDreamHeight, getWorldSeed, isStoneCauseway, mix32 } from '../shared/dreamMath';
import { STRUCTURE_CELL_SIZE } from '../shared/structureGrid';
import {
  STIMULUS_MASK_GUNSHOT,
  STIMULUS_MASK_PULSE,
  STIMULUS_MASK_SANCTUARY,
  STIMULUS_MASK_TREMOR,
  createStimulusQueryOut,
  type EcosystemBus,
} from './EcosystemBus';
import {
  DRIFTER_SCATTER_RADIUS,
  ENTITY_CELL_SIZE,
  FAUNA_INSTANCE_FLOATS,
  MAX_HOUNDS_RESERVED,
  isPointInsideAnyCollider,
  steerThreeRay,
  type EntityManager,
  type SteerResult,
} from './EntityManager';
import {
  CALL_MOB_RELOCATE_THRESHOLD_M,
  selectCallOrSpawnSlot,
  type CallOrSpawnSelection,
} from '../core/DebugState';
import {
  BRAIN_SLOT_APERTURE,
  BRAIN_SLOT_HOUND_START,
  UtilityBrain,
  WOUND_DECAY_PER_SEC,
} from './UtilityBrain';

export const MAX_HOUNDS = MAX_HOUNDS_RESERVED; // 3
export const APERTURE_MACRO_CELL_SIZE = STRUCTURE_CELL_SIZE * 2; // 640m
export const NPC_SANCTUARY_RADIUS = 18.0;
export const NPC_SANCTUARY_DREAD_BONUS = 0.60;

// Wire-Hound tuning
export const HOUND_DORMANT_DIST = 65.0;
export const HOUND_OBSERVE_DIST = 28.0;
export const HOUND_STALK_ORBIT_MIN = 12.0;
export const HOUND_STALK_ORBIT_MAX = 16.0;
export const HOUND_SEPARATION_DIST = 4.5;
export const HOUND_BURST_DIST = 5.0;
export const HOUND_BURST_SPEED = 7.8;
export const HOUND_FREEZE_SEC = 0.8;
export const HOUND_COMMIT_TELEGRAPH_SEC = 0.65;
export const HOUND_LUNGE_DIST = 8.0;
export const HOUND_LUNGE_SPEED = 14.5;
export const HOUND_HESITATE_SEC = 1.2;
export const HOUND_HIT_RADIUS = 1.65;
export const HOUND_MAX_STEP_DY = 1.8;
export const HOUND_RESPAWN_SEC = 40.0;

// The Aperture tuning
export const APERTURE_SWEEP_DEG_PER_SEC = 18.0;
export const APERTURE_LOCK_RANGE = 85.0;
export const APERTURE_LOCK_ARC_COS = Math.cos((32 * Math.PI) / 180);
export const APERTURE_LOCK_SEC = 2.2;
export const APERTURE_SEVER_FLASH_SEC = 0.34;
export const APERTURE_RESET_SEC = 3.5;
export const APERTURE_SHUTTER_INTERVAL = 1.15;
export const APERTURE_EYE_HEIGHT = 4.6;
export const APERTURE_RAY_STEPS = 10;
export const APERTURE_BEAM_KILL_RADIUS = 1.6;
export const APERTURE_DASH_PARRY_THRESHOLD = 0.84;

export type HoundState =
  | 'dormant'
  | 'observe'
  | 'stalk'
  | 'commit'
  | 'lunge'
  | 'hesitate'
  | 'retreat'
  | 'vaporized';

export type ApertureState = 'sweep' | 'observe' | 'lock' | 'sever' | 'shutter_shield' | 'reset';

export type ThreatEventKind =
  | 'hound_ratchet'
  | 'hound_lunge'
  | 'aperture_shutter'
  | 'aperture_sever'
  | 'disruption_hit'
  | 'fog_banish'
  | 'hound_vaporized'
  | 'aperture_neutralized';

export interface ThreatEvent {
  kind: ThreatEventKind;
  worldX: number;
  worldZ: number;
  dirX: number;
  dirZ: number;
}

export interface ThreatNpcAnchor {
  worldX: number;
  worldZ: number;
}

export interface ThreatUpdateContext {
  worldX: number;
  worldY: number;
  worldZ: number;
  originOffsetX: number;
  originOffsetZ: number;
  postureHeight: number; // 1.85 normal, 0.90 in SKIM
  isQuietWalk: boolean;
  isDashOrSkim: boolean;
  noiseRadius: number;
  bendActive?: boolean;
  bendWorldX?: number;
  bendWorldZ?: number;
  bendRadius?: number;
  npcs?: ReadonlyArray<ThreatNpcAnchor>;
  bus?: EcosystemBus;
  sampleGravityField?: (wx: number, wy: number, wz: number, outMod: Float32Array) => boolean;
  isInZenithSanctuary?: (wx: number, wz: number) => boolean;
}

export interface GlanceTargetOut {
  found: boolean;
  worldX: number;
  worldZ: number;
  isApertureLock: boolean;
}

export interface HoundSlot {
  active: boolean;
  cellKey: number;
  mobId: number;
  state: HoundState;
  worldX: number;
  worldY: number;
  worldZ: number;
  localX: number;
  localZ: number;
  yaw: number;
  scale: number;
  slotAngle: number;
  orbitRadius: number;
  stateTimer: number;
  burstTraveled: number;
  burstActive: boolean;
  lungeDirX: number;
  lungeDirZ: number;
  lungeTraveled: number;
  lungeHitDealt: boolean;
  legPhase: number;
  commitGlint: number;
  respawnTimer: number;
  originX: number;
  originZ: number;
  hasAttackToken: boolean;
  flushCooldown: number;
  retreatDirX: number;
  retreatDirZ: number;
  hp: number;
}

export interface ApertureRecord {
  active: boolean;
  mobId: number;
  worldX: number;
  worldY: number;
  worldZ: number;
  localX: number;
  localZ: number;
  yaw: number;
  sweepAngle: number;
  prismAngle: number;
  shutterClose: number;
  shutterTickTimer: number;
  state: ApertureState;
  lockProgress: number; // 0..1
  stateTimer: number;
  hp: number;
  beamActive: boolean;
  beamStartLocalX: number;
  beamStartLocalY: number;
  beamStartLocalZ: number;
  beamEndLocalX: number;
  beamEndLocalY: number;
  beamEndLocalZ: number;
  beamEndWorldX: number;
  beamEndWorldY: number;
  beamEndWorldZ: number;
  beamWidth: number;
  beamAlpha: number;
}

const THREAT_SEED = 0x51a7c29f;
const TAU = Math.PI * 2.0;
const EMPTY_LANDMARKS: readonly LandmarkRecord[] = [];
const EMPTY_STRUCTURES: readonly StructureRecord[] = [];

// Wire-Hound Softmax action indices
const HOUND_ACTION_DORMANT = 0;
const HOUND_ACTION_OBSERVE = 1;
const HOUND_ACTION_STALK = 2;
const HOUND_ACTION_COMMIT = 3;
const HOUND_ACTION_HESITATE = 4;
const HOUND_ACTION_RETREAT = 5;
const HOUND_ACTION_COUNT = 6;

// Aperture Softmax action indices
const APERTURE_ACTION_SWEEP = 0;
const APERTURE_ACTION_OBSERVE = 1;
const APERTURE_ACTION_LOCK = 2;
const APERTURE_ACTION_SHUTTER = 3;
const APERTURE_ACTION_RESET = 4;
const APERTURE_ACTION_COUNT = 5;

function clamp01(v: number): number {
  return v < 0.0 ? 0.0 : v > 1.0 ? 1.0 : v;
}

function makeCellKey(cx: number, cz: number): number {
  return (cx + 32768) * 65536 + (cz + 32768);
}

function hash2(cx: number, cz: number, salt: number): number {
  const ws = getWorldSeed();
  const seedTerm = ws === 0 ? THREAT_SEED : ((THREAT_SEED ^ mix32(ws)) | 0);
  let h =
    (Math.imul(cx | 0, 0x27d4eb2d) ^
      Math.imul(cz | 0, 0x165667b1) ^
      Math.imul(salt | 0, 0x9e3779b1) ^
      seedTerm) |
    0;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296.0;
}

function wrapAnglePi(a: number): number {
  let r = (a + Math.PI) % TAU;
  if (r < 0) r += TAU;
  return r - Math.PI;
}

function pointHitsBoxes(x: number, y: number, z: number, boxes: readonly AABB[]): boolean {
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    if (x >= b.minX && x <= b.maxX && y >= b.minY && y <= b.maxY && z >= b.minZ && z <= b.maxZ) {
      return true;
    }
  }
  return false;
}

function houndStateToAction(state: HoundState): number {
  switch (state) {
    case 'dormant':
      return HOUND_ACTION_DORMANT;
    case 'observe':
      return HOUND_ACTION_OBSERVE;
    case 'stalk':
      return HOUND_ACTION_STALK;
    case 'commit':
    case 'lunge':
      return HOUND_ACTION_COMMIT;
    case 'hesitate':
      return HOUND_ACTION_HESITATE;
    case 'retreat':
    case 'vaporized':
      return HOUND_ACTION_RETREAT;
  }
}

function apertureStateToAction(state: ApertureState): number {
  switch (state) {
    case 'sweep':
      return APERTURE_ACTION_SWEEP;
    case 'observe':
      return APERTURE_ACTION_OBSERVE;
    case 'lock':
    case 'sever':
      return APERTURE_ACTION_LOCK;
    case 'shutter_shield':
      return APERTURE_ACTION_SHUTTER;
    case 'reset':
      return APERTURE_ACTION_RESET;
  }
}

/**
 * 10-step CPU line-of-sight raymarch from The Aperture's eye to the target point.
 * Samples `getDreamHeight()` and active landmark/structure AABBs so low crater lips,
 * causeway edges, and viaduct piers cleanly break lock (especially when Mirror Skimming at 0.9m!).
 */
export function hasApertureLineOfSight(
  startX: number,
  startY: number,
  startZ: number,
  endX: number,
  endY: number,
  endZ: number,
  landmarks: readonly LandmarkRecord[],
  structures: readonly StructureRecord[]
): boolean {
  for (let i = 1; i < APERTURE_RAY_STEPS; i++) {
    const t = i / APERTURE_RAY_STEPS;
    const sx = startX + (endX - startX) * t;
    const sy = startY + (endY - startY) * t;
    const sz = startZ + (endZ - startZ) * t;
    if (sy <= getDreamHeight(sx, sz) + 0.12) {
      return false;
    }
    for (let li = 0; li < landmarks.length; li++) {
      if (pointHitsBoxes(sx, sy, sz, landmarks[li].colliders)) return false;
    }
    for (let si = 0; si < structures.length; si++) {
      if (pointHitsBoxes(sx, sy, sz, structures[si].colliders)) return false;
    }
  }
  return true;
}

/** Distance from point P(px, py, pz) to segment AB in 3D (for Aperture friendly-fire beam test). */
export function pointToSegmentDist3D(
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number
): number {
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const lenSq = abx * abx + aby * aby + abz * abz;
  if (lenSq < 1e-6) return Math.hypot(px - ax, py - ay, pz - az);
  let t = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / lenSq;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  return Math.hypot(px - (ax + abx * t), py - (ay + aby * t), pz - (az + abz * t));
}

export class ThreatManager {
  readonly brain: UtilityBrain;
  readonly hounds: HoundSlot[] = [];
  readonly houndInstanceData = new Float32Array(MAX_HOUNDS * FAUNA_INSTANCE_FLOATS);
  activeHoundCount = 0;

  readonly aperture: ApertureRecord = {
    active: false,
    mobId: 0x6f1e2d3c,
    worldX: 0,
    worldY: 0,
    worldZ: 0,
    localX: 0,
    localZ: 0,
    yaw: 0,
    sweepAngle: 0,
    prismAngle: 0,
    shutterClose: 0,
    shutterTickTimer: 0.6,
    state: 'sweep',
    lockProgress: 0,
    stateTimer: 0,
    hp: 1.0,
    beamActive: false,
    beamStartLocalX: 0,
    beamStartLocalY: 0,
    beamStartLocalZ: 0,
    beamEndLocalX: 0,
    beamEndLocalY: 0,
    beamEndLocalZ: 0,
    beamEndWorldX: 0,
    beamEndWorldY: 0,
    beamEndWorldZ: 0,
    beamWidth: 0.08,
    beamAlpha: 0,
  };

  /** Silent monochrome flash & chalk-fog fade driven cleanly in POST_FRAGMENT_SHADER (0..1). */
  monoFlash = 0;
  chalkFade = 0;
  private severFlashTimer = 0;

  private activePackCellKey = -1;
  private lastMacroCellX = Number.NaN;
  private lastMacroCellZ = Number.NaN;
  private attackTokenIdx = -1;
  private attackCooldown = 0;

  // Pre-allocated zero-GC scratch & event ring
  private readonly steerScratch: SteerResult = { dirX: 0, dirZ: -1, blocked: false };
  private readonly gravModScratch = new Float32Array(4);
  private readonly stimScratch = createStimulusQueryOut();
  private readonly events: ThreatEvent[] = [];
  private evtReadIdx = 0;
  private evtWriteIdx = 0;

  constructor(brain?: UtilityBrain) {
    this.brain = brain ?? new UtilityBrain();
    for (let i = 0; i < MAX_HOUNDS; i++) {
      this.hounds.push({
        active: false,
        cellKey: 0,
        mobId: 100 + i,
        state: 'dormant',
        worldX: 0,
        worldY: 0,
        worldZ: 0,
        localX: 0,
        localZ: 0,
        yaw: 0,
        scale: 1,
        slotAngle: (i / MAX_HOUNDS) * TAU,
        orbitRadius: HOUND_STALK_ORBIT_MIN + (i % 2) * 2.0,
        stateTimer: 0,
        burstTraveled: 0,
        burstActive: false,
        lungeDirX: 0,
        lungeDirZ: 1,
        lungeTraveled: 0,
        lungeHitDealt: false,
        legPhase: 0,
        commitGlint: 0,
        respawnTimer: 0,
        originX: 0,
        originZ: 0,
        hasAttackToken: false,
        flushCooldown: 0,
        retreatDirX: 1,
        retreatDirZ: 0,
        hp: 1.0,
      });
      this.brain.initSlot(BRAIN_SLOT_HOUND_START + i, 100 + i, HOUND_ACTION_DORMANT);
    }
    this.brain.initSlot(BRAIN_SLOT_APERTURE, this.aperture.mobId, APERTURE_ACTION_SWEEP);

    for (let i = 0; i < 24; i++) {
      this.events.push({ kind: 'hound_ratchet', worldX: 0, worldZ: 0, dirX: 0, dirZ: 1 });
    }
  }

  private pushEvent(kind: ThreatEventKind, worldX: number, worldZ: number, dirX = 0, dirZ = 1): void {
    const next = (this.evtWriteIdx + 1) % this.events.length;
    if (next === this.evtReadIdx) return;
    const e = this.events[this.evtWriteIdx];
    e.kind = kind;
    e.worldX = worldX;
    e.worldZ = worldZ;
    e.dirX = dirX;
    e.dirZ = dirZ;
    this.evtWriteIdx = next;
  }

  popEvent(): ThreatEvent | null {
    if (this.evtReadIdx === this.evtWriteIdx) return null;
    const e = this.events[this.evtReadIdx];
    this.evtReadIdx = (this.evtReadIdx + 1) % this.events.length;
    return e;
  }

  private activateApertureAt(
    wx: number,
    wy: number,
    wz: number,
    initialYaw: number,
    originX: number,
    originZ: number,
    mobId: number
  ): void {
    const a = this.aperture;
    a.active = true;
    a.mobId = mobId;
    a.worldX = wx;
    a.worldY = Math.max(0.45, wy);
    a.worldZ = wz;
    a.localX = wx - originX;
    a.localZ = wz - originZ;
    a.yaw = initialYaw;
    a.sweepAngle = initialYaw;
    a.prismAngle = 0;
    a.shutterClose = 0;
    a.shutterTickTimer = 0.7;
    a.state = 'sweep';
    a.lockProgress = 0;
    a.stateTimer = 0;
    a.hp = 1.0;
    a.beamActive = false;
    a.beamAlpha = 0;
    this.brain.initSlot(BRAIN_SLOT_APERTURE, mobId, APERTURE_ACTION_SWEEP);
  }

  /** Resets active threats and streams deterministically around live `(worldX, worldZ)`. */
  reset(
    worldX: number,
    worldZ: number,
    originX: number,
    originZ: number,
    landmarks: readonly LandmarkRecord[] = EMPTY_LANDMARKS,
    structures: readonly StructureRecord[] = EMPTY_STRUCTURES
  ): void {
    this.activePackCellKey = -1;
    this.lastMacroCellX = Number.NaN;
    this.lastMacroCellZ = Number.NaN;
    this.attackTokenIdx = -1;
    this.attackCooldown = 0;
    this.evtReadIdx = 0;
    this.evtWriteIdx = 0;
    this.monoFlash = 0;
    this.chalkFade = 0;
    this.severFlashTimer = 0;

    for (let i = 0; i < MAX_HOUNDS; i++) {
      this.hounds[i].active = false;
      this.hounds[i].state = 'dormant';
      this.hounds[i].hasAttackToken = false;
      this.hounds[i].commitGlint = 0;
      this.houndSummoned[i] = 0;
      this.brain.initSlot(BRAIN_SLOT_HOUND_START + i, 100 + i, HOUND_ACTION_DORMANT);
    }

    this.aperture.active = false;
    this.apertureSummoned = false;
    this.syncApertureMacroCell(worldX, worldZ, originX, originZ, landmarks, structures);
    const pcx = Math.round(worldX / ENTITY_CELL_SIZE);
    const pcz = Math.round(worldZ / ENTITY_CELL_SIZE);
    this.trySpawnHoundPackForCell(pcx, pcz, originX, originZ, landmarks, structures);
    this.packInstanceBuffers(originX, originZ);
  }

  /** Zero-GC summoned flags preventing cell streaming from replacing called threats. */
  readonly houndSummoned = new Uint8Array(MAX_HOUNDS);
  apertureSummoned = false;
  private readonly callSelectionScratch: CallOrSpawnSelection = { index: 0, kind: 'spawn' };
  private summonSerial = 0x900000;

  /**
   * Smart Call-or-Spawn for Wire-Hound (zero heap allocations).
   * Initializes newly spawned hounds at calm baseline (`dormant`, zero aggravation).
   */
  callOrSpawnHound(
    targetX: number,
    targetZ: number,
    originX: number,
    originZ: number,
    yaw: number,
    forceExtra = false
  ): CallOrSpawnSelection {
    const sel = selectCallOrSpawnSlot(
      MAX_HOUNDS,
      targetX,
      targetZ,
      forceExtra,
      CALL_MOB_RELOCATE_THRESHOLD_M,
      (i) => this.hounds[i].active && this.hounds[i].state !== 'vaporized',
      (i) => this.hounds[i].worldX,
      (i) => this.hounds[i].worldZ,
      this.callSelectionScratch
    );
    const idx = sel.index;
    const h = this.hounds[idx];
    const groundY = Math.max(0.05, getDreamHeight(targetX, targetZ));
    const cellKey = makeCellKey(
      Math.round(targetX / ENTITY_CELL_SIZE),
      Math.round(targetZ / ENTITY_CELL_SIZE)
    );
    h.active = true;
    h.cellKey = cellKey;
    h.worldX = targetX;
    h.worldY = groundY;
    h.worldZ = targetZ;
    h.localX = targetX - originX;
    h.localZ = targetZ - originZ;
    h.originX = targetX;
    h.originZ = targetZ;
    h.yaw = yaw;
    h.respawnTimer = 0;
    h.commitGlint = 0;
    h.lungeHitDealt = false;
    if (sel.kind !== 'relocate') {
      const mobId = (++this.summonSerial) >>> 0;
      h.mobId = mobId;
      h.state = 'dormant';
      h.scale = 1.02;
      h.slotAngle = (idx / MAX_HOUNDS) * TAU;
      h.orbitRadius = 12.0 + idx * 2.0;
      h.stateTimer = 0;
      h.burstTraveled = 0;
      h.burstActive = true;
      h.lungeTraveled = 0;
      h.legPhase = 0;
      if (this.attackTokenIdx === idx) this.attackTokenIdx = -1;
      h.hasAttackToken = false;
      h.flushCooldown = 0;
      h.retreatDirX = Math.sin(yaw);
      h.retreatDirZ = Math.cos(yaw);
      h.hp = 1.0;
      this.brain.initSlot(BRAIN_SLOT_HOUND_START + idx, mobId, HOUND_ACTION_DORMANT);
    }
    this.houndSummoned[idx] = 1;
    this.packInstanceBuffers(originX, originZ);
    return sel;
  }

  /**
   * Smart Call-or-Spawn for The Aperture (solitary slot, zero heap allocations).
   * Always initializes calm `sweep` baseline on new spawn.
   */
  callOrSpawnAperture(
    targetX: number,
    targetZ: number,
    originX: number,
    originZ: number,
    yaw: number
  ): 'relocate' | 'spawn' {
    const a = this.aperture;
    const groundY = Math.max(0.45, getDreamHeight(targetX, targetZ));
    if (a.active) {
      const dist = Math.hypot(a.worldX - targetX, a.worldZ - targetZ);
      a.worldX = targetX;
      a.worldY = groundY;
      a.worldZ = targetZ;
      a.localX = targetX - originX;
      a.localZ = targetZ - originZ;
      if (dist > CALL_MOB_RELOCATE_THRESHOLD_M) {
        a.yaw = yaw;
        a.sweepAngle = yaw;
      }
      this.apertureSummoned = true;
      this.packInstanceBuffers(originX, originZ);
      return 'relocate';
    }
    const mobId = (++this.summonSerial) >>> 0;
    this.activateApertureAt(targetX, groundY, targetZ, yaw, originX, originZ, mobId);
    this.apertureSummoned = true;
    this.packInstanceBuffers(originX, originZ);
    return 'spawn';
  }

  /**
   * Applies a natural Softmax drive stimulus (`aggravation +0.60`, `reflexDelay = 0.10`)
   * to the nearest active threat so AI escalates organically (never hardcodes attack state).
   */
  pokeNearestThreatAggro(worldX: number, worldZ: number): 'hound' | 'aperture' | 'none' {
    let bestKind: 'hound' | 'aperture' | 'none' = 'none';
    let bestIdx = -1;
    let bestDistSq = Infinity;
    for (let i = 0; i < MAX_HOUNDS; i++) {
      const h = this.hounds[i];
      if (!h.active || h.state === 'vaporized') continue;
      const dx = h.worldX - worldX;
      const dz = h.worldZ - worldZ;
      const d2 = dx * dx + dz * dz;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestKind = 'hound';
        bestIdx = i;
      }
    }
    if (this.aperture.active) {
      const dx = this.aperture.worldX - worldX;
      const dz = this.aperture.worldZ - worldZ;
      const d2 = dx * dx + dz * dz;
      if (d2 < bestDistSq) {
        bestKind = 'aperture';
      }
    }
    if (bestKind === 'hound' && bestIdx >= 0) {
      this.brain.applyStimulus(BRAIN_SLOT_HOUND_START + bestIdx, 0.20, 0.60, 0, 0, 0.35, 0.10);
    } else if (bestKind === 'aperture') {
      this.brain.applyStimulus(BRAIN_SLOT_APERTURE, 0.25, 0.60, 0, 0, 0.35, 0.10);
    }
    return bestKind;
  }

  /** Deactivates all debug-summoned hounds and Aperture cleanly. */
  clearSummoned(originX: number, originZ: number): number {
    let cleared = 0;
    for (let i = 0; i < MAX_HOUNDS; i++) {
      if (this.houndSummoned[i]) {
        const h = this.hounds[i];
        h.active = false;
        h.hasAttackToken = false;
        if (this.attackTokenIdx === i) this.attackTokenIdx = -1;
        this.houndSummoned[i] = 0;
        cleared++;
      }
    }
    if (this.apertureSummoned) {
      this.aperture.active = false;
      this.aperture.beamActive = false;
      this.aperture.beamAlpha = 0;
      this.apertureSummoned = false;
      cleared++;
    }
    if (cleared > 0) this.packInstanceBuffers(originX, originZ);
    return cleared;
  }

  /** Shifts all active threat local caches in lockstep with Engine.ts's ±1000m floating-origin shift. */
  shiftOrigin(shiftX: number, shiftZ: number): void {
    for (let i = 0; i < MAX_HOUNDS; i++) {
      const h = this.hounds[i];
      if (!h.active) continue;
      h.localX -= shiftX;
      h.localZ -= shiftZ;
    }
    const a = this.aperture;
    if (a.active) {
      a.localX -= shiftX;
      a.localZ -= shiftZ;
      a.beamStartLocalX -= shiftX;
      a.beamStartLocalZ -= shiftZ;
      a.beamEndLocalX -= shiftX;
      a.beamEndLocalZ -= shiftZ;
    }
  }

  /** True when any threat is actively pressuring the player (drives +1.4m camera pullback). */
  isThreatActiveForCamera(): boolean {
    if (this.aperture.active && (this.aperture.state === 'lock' || this.aperture.state === 'sever')) {
      return true;
    }
    for (let i = 0; i < MAX_HOUNDS; i++) {
      const h = this.hounds[i];
      if (h.active && (h.state === 'stalk' || h.state === 'commit' || h.state === 'lunge')) {
        return true;
      }
    }
    return false;
  }

  /** Priority head glance within 30m: active Aperture lock > closest Wire-Hound. */
  getHighestPriorityGlanceTarget(worldX: number, worldZ: number, out: GlanceTargetOut): boolean {
    out.found = false;
    out.isApertureLock = false;
    if (this.aperture.active && this.aperture.state === 'lock') {
      out.found = true;
      out.worldX = this.aperture.worldX;
      out.worldZ = this.aperture.worldZ;
      out.isApertureLock = true;
      return true;
    }
    let bestDist = 30.0;
    for (let i = 0; i < MAX_HOUNDS; i++) {
      const h = this.hounds[i];
      if (!h.active || h.state === 'vaporized') continue;
      const d = Math.hypot(h.worldX - worldX, h.worldZ - worldZ);
      if (d > 0.5 && d < bestDist) {
        bestDist = d;
        out.found = true;
        out.worldX = h.worldX;
        out.worldZ = h.worldZ;
      }
    }
    return out.found;
  }

  /** Triggers brief silent monochrome flash + chalk-fog fade on Fog-Banish (no text). */
  triggerSilentBanishVisual(): void {
    this.monoFlash = 1.0;
    this.chalkFade = 1.0;
    this.severFlashTimer = 0.0;
  }

  /**
   * Notifies surviving hounds when a packmate is neutralized (`dread +0.40` Softmax shift).
   */
  private notifyPackmateNeutralized(deadIdx: number): void {
    for (let i = 0; i < MAX_HOUNDS; i++) {
      if (i === deadIdx) continue;
      const other = this.hounds[i];
      if (!other.active || other.state === 'vaporized') continue;
      this.brain.applyStimulus(
        BRAIN_SLOT_HOUND_START + i,
        0,
        0.10,
        0.40,
        0,
        -0.15,
        0.08
      );
    }
  }

  /** Pass 3 combat stimulus hook: gunfire crack within `radius` alerts/agitates threats via Softmax. */
  notifyGunshotNoise(worldX: number, worldZ: number, radius = 48.0): void {
    const r2 = radius * radius;
    for (let i = 0; i < MAX_HOUNDS; i++) {
      const h = this.hounds[i];
      if (!h.active || h.state === 'vaporized') continue;
      const dx = h.worldX - worldX;
      const dz = h.worldZ - worldZ;
      const d2 = dx * dx + dz * dz;
      if (d2 <= r2) {
        const bIdx = BRAIN_SLOT_HOUND_START + i;
        const bold = this.brain.boldness[bIdx];
        const dreadBump = bold < 0 ? 0.24 : 0.08;
        this.brain.applyStimulus(bIdx, 0.04, 0.28, dreadBump, 0, 0.30, 0.09);
      }
    }
    if (this.aperture.active) {
      const dx = this.aperture.worldX - worldX;
      const dz = this.aperture.worldZ - worldZ;
      if (dx * dx + dz * dz <= radius * radius * 2.25) {
        this.brain.applyStimulus(BRAIN_SLOT_APERTURE, 0.08, 0.22, 0.06, 0, 0.24, 0.09);
      }
    }
  }

  /** Pass 3 combat stimulus hook: projectile near-miss pokes threat dread + aggravation reflex. */
  notifyProjectileNearMiss(worldX: number, worldZ: number, radius = 5.5): void {
    const r2 = radius * radius;
    for (let i = 0; i < MAX_HOUNDS; i++) {
      const h = this.hounds[i];
      if (!h.active || h.state === 'vaporized') continue;
      const dx = h.worldX - worldX;
      const dz = h.worldZ - worldZ;
      if (dx * dx + dz * dz <= r2) {
        this.brain.applyStimulus(BRAIN_SLOT_HOUND_START + i, 0, 0.22, 0.26, 0, 0.16, 0.08);
      }
    }
  }

  /**
   * Pass 3 combat stimulus hook: direct projectile hit on a Wire-Hound slot.
   * Separates velocity-scaled kinetic dread (`>= 18 m/s`) from chip aggravation and physical wound.
   */
  notifyProjectileImpact(
    slotIndex: number,
    projectileSpeedMps: number,
    damageNorm: number,
    killed = false
  ): boolean {
    if (slotIndex < 0 || slotIndex >= MAX_HOUNDS) return false;
    const h = this.hounds[slotIndex];
    if (!h.active || h.state === 'vaporized') return false;
    h.hp = Math.max(0, h.hp - Math.max(0, damageNorm));
    if (killed || h.hp <= 0) {
      h.hp = 0;
      h.state = 'vaporized';
      h.respawnTimer = HOUND_RESPAWN_SEC;
      h.commitGlint = 0;
      if (this.attackTokenIdx === slotIndex) {
        this.attackTokenIdx = -1;
        h.hasAttackToken = false;
      }
      this.pushEvent('hound_vaporized', h.worldX, h.worldZ, 0, 1);
      this.notifyPackmateNeutralized(slotIndex);
      return true;
    }

    const highVelocity = projectileSpeedMps >= 18.0;
    const dreadPulse = highVelocity
      ? 0.30 + 0.25 * clamp01((projectileSpeedMps - 18.0) / 28.0)
      : 0.06;
    const aggrPulse = highVelocity ? 0.14 : 0.26 + 0.20 * clamp01(damageNorm);
    this.brain.applyStimulus(
      BRAIN_SLOT_HOUND_START + slotIndex,
      0,
      aggrPulse,
      dreadPulse,
      Math.max(0.10, damageNorm),
      0.18,
      0.08
    );
    return false;
  }

  /** Pass 3 combat stimulus hook: projectile impact on Aperture outer frame or exposed lens. */
  notifyApertureImpact(projectileSpeedMps: number, hitOpenedLens: boolean): boolean {
    if (!this.aperture.active) return false;
    const a = this.aperture;
    const lensOpen = hitOpenedLens && a.shutterClose < 0.55;
    if (lensOpen) {
      a.hp = Math.max(0, a.hp - 0.22);
      if (a.hp <= 0) {
        a.active = false;
        a.beamActive = false;
        a.beamAlpha = 0;
        a.lockProgress = 0;
        this.pushEvent('aperture_neutralized', a.worldX, a.worldZ, 0, 1);
        return true;
      }
    }
    const highVel = projectileSpeedMps >= 18.0;
    const dreadPulse = lensOpen
      ? 0.55
      : highVel
        ? 0.28 + 0.18 * clamp01((projectileSpeedMps - 18.0) / 28.0)
        : 0.10;
    const woundPulse = lensOpen ? 0.35 : 0.08;
    this.brain.applyStimulus(
      BRAIN_SLOT_APERTURE,
      0.10,
      0.18,
      dreadPulse,
      woundPulse,
      lensOpen ? -0.20 : 0.20,
      0.08
    );
    return false;
  }

  private trySpawnHoundPackForCell(
    cx: number,
    cz: number,
    originX: number,
    originZ: number,
    landmarks: readonly LandmarkRecord[],
    structures: readonly StructureRecord[]
  ): void {
    const key = makeCellKey(cx, cz);
    if (this.activePackCellKey === key) return;

    const cellX = cx * ENTITY_CELL_SIZE;
    const cellZ = cz * ENTITY_CELL_SIZE;
    let foundDry = false;
    let packX = cellX;
    let packZ = cellZ;

    // 1. Primary cell search (64 deterministic probes on dry non-causeway terrain)
    for (let attempt = 0; attempt < 64; attempt++) {
      const ang = hash2(cx, cz, 31 + attempt * 7) * TAU;
      const rad = 28.0 + hash2(cx, cz, 97 + attempt * 11) * (ENTITY_CELL_SIZE * 0.48);
      const tx = cellX + Math.cos(ang) * rad;
      const tz = cellZ + Math.sin(ang) * rad;
      if (isStoneCauseway(tx, tz)) continue;
      const ty = getDreamHeight(tx, tz);
      if (ty > 0.45 && !isPointInsideAnyCollider(tx, ty, tz, landmarks, structures, 1.0)) {
        packX = tx;
        packZ = tz;
        foundDry = true;
        break;
      }
    }

    // 2. Fallback radial scan (90-360m around cell center) for flat/wet seeds
    if (!foundDry) {
      for (let r = 90.0; r <= 360.0 && !foundDry; r += 30.0) {
        for (let ai = 0; ai < 20; ai++) {
          const ang = hash2(cx, cz, 503) * TAU + (ai / 20) * TAU;
          const tx = cellX + Math.cos(ang) * r;
          const tz = cellZ + Math.sin(ang) * r;
          if (isStoneCauseway(tx, tz)) continue;
          const ty = getDreamHeight(tx, tz);
          if (ty > 0.45 && !isPointInsideAnyCollider(tx, ty, tz, landmarks, structures, 1.0)) {
            packX = tx;
            packZ = tz;
            foundDry = true;
            break;
          }
        }
      }
    }

    if (!foundDry) return;

    this.activePackCellKey = key;
    this.attackTokenIdx = -1;
    this.attackCooldown = 0.6;
    const count = 2 + Math.floor(hash2(cx, cz, 233) * 2); // 2 or 3 hounds
    for (let i = 0; i < MAX_HOUNDS; i++) {
      if (this.houndSummoned[i]) continue; // preserve debug-summoned hounds across cell streaming
      const h = this.hounds[i];
      if (i >= count) {
        h.active = false;
        continue;
      }
      const ang = (i / count) * TAU + hash2(cx, cz, 307 + i * 5) * 0.6;
      const offR = 3.5 + i * 2.2;
      let hx = packX + Math.cos(ang) * offR;
      let hz = packZ + Math.sin(ang) * offR;
      let hy = getDreamHeight(hx, hz);
      if (
        hy <= 0.45 ||
        isStoneCauseway(hx, hz) ||
        isPointInsideAnyCollider(hx, hy, hz, landmarks, structures, 1.0)
      ) {
        hx = packX;
        hz = packZ;
        hy = getDreamHeight(packX, packZ);
      }
      const mobId = ((cx * 91827364) ^ (cz * 45612379) ^ (i * 27491311) ^ 0x5f3759df) >>> 0;
      h.active = true;
      h.cellKey = key;
      h.mobId = mobId;
      h.state = 'dormant';
      h.worldX = hx;
      h.worldY = hy;
      h.worldZ = hz;
      h.localX = hx - originX;
      h.localZ = hz - originZ;
      h.originX = hx;
      h.originZ = hz;
      h.yaw = ang;
      h.scale = 0.96 + hash2(cx, cz, 401 + i * 7) * 0.14;
      h.slotAngle = (i / count) * TAU;
      h.orbitRadius =
        HOUND_STALK_ORBIT_MIN + (i / Math.max(1, count - 1)) * (HOUND_STALK_ORBIT_MAX - HOUND_STALK_ORBIT_MIN);
      h.stateTimer = 0;
      h.burstTraveled = 0;
      h.burstActive = true;
      h.lungeTraveled = 0;
      h.lungeHitDealt = false;
      h.legPhase = 0;
      h.commitGlint = 0;
      h.respawnTimer = 0;
      h.hasAttackToken = false;
      h.flushCooldown = 0;
      h.retreatDirX = Math.cos(ang);
      h.retreatDirZ = Math.sin(ang);
      h.hp = 1.0;
      this.brain.initSlot(BRAIN_SLOT_HOUND_START + i, mobId, HOUND_ACTION_DORMANT);
    }
  }

  /**
   * Streams one Aperture deterministically per 640m macro-cell purely by world cell coordinates.
   * Prefers high plateaus / ridges (`y > 9.0m`) or dry overlooks, starting in calm WIDE_SWEEP.
   */
  private syncApertureMacroCell(
    worldX: number,
    worldZ: number,
    originX: number,
    originZ: number,
    landmarks: readonly LandmarkRecord[],
    structures: readonly StructureRecord[]
  ): void {
    if (this.apertureSummoned && this.aperture.active) return; // preserve summoned Aperture
    const mcx = Math.round(worldX / APERTURE_MACRO_CELL_SIZE);
    const mcz = Math.round(worldZ / APERTURE_MACRO_CELL_SIZE);
    if (mcx === this.lastMacroCellX && mcz === this.lastMacroCellZ) return;
    this.lastMacroCellX = mcx;
    this.lastMacroCellZ = mcz;

    const baseX = mcx * APERTURE_MACRO_CELL_SIZE;
    const baseZ = mcz * APERTURE_MACRO_CELL_SIZE;

    let bestX = baseX + (hash2(mcx, mcz, 701) * 2 - 1) * 180.0;
    let bestZ = baseZ + (hash2(mcx, mcz, 811) * 2 - 1) * 180.0;
    let bestY = getDreamHeight(bestX, bestZ);
    let bestScore = -1e9;

    // Probe 36 deterministic candidate perches across the macro-cell for high plateau / dry overlook
    for (let attempt = 0; attempt < 36; attempt++) {
      const ang = hash2(mcx, mcz, 601 + attempt * 7) * TAU;
      const rad = 32.0 + hash2(mcx, mcz, 733 + attempt * 11) * 240.0;
      const tx = baseX + Math.cos(ang) * rad;
      const tz = baseZ + Math.sin(ang) * rad;
      if (isStoneCauseway(tx, tz)) continue;
      const ty = getDreamHeight(tx, tz);
      if (isPointInsideAnyCollider(tx, ty, tz, landmarks, structures, 2.0)) continue;

      let score = ty * 2.2;
      if (ty > 9.0) {
        score += 42.0; // Strongly prefer high plateau / viaduct-level overlook
      } else if (ty > 0.45) {
        score += 12.0; // Dry inland terrain
      }
      if (score > bestScore) {
        bestScore = score;
        bestX = tx;
        bestZ = tz;
        bestY = ty;
      }
    }

    const initialYaw = hash2(mcx, mcz, 907) * TAU;
    const mobId = ((mcx * 48271111) ^ (mcz * 71928373) ^ 0x6f1e2d3c) >>> 0;
    this.activateApertureAt(bestX, Math.max(0.45, bestY), bestZ, initialYaw, originX, originZ, mobId);
  }

  /** Vaporizes any active Wire-Hound caught along The Aperture's SEVER beam (friendly-fire!). */
  private applyApertureFriendlyFire(
    startX: number,
    startY: number,
    startZ: number,
    endX: number,
    endY: number,
    endZ: number
  ): number {
    let killed = 0;
    for (let i = 0; i < MAX_HOUNDS; i++) {
      const h = this.hounds[i];
      if (!h.active || h.state === 'vaporized') continue;
      const dist = pointToSegmentDist3D(
        h.worldX,
        h.worldY + 0.65,
        h.worldZ,
        startX,
        startY,
        startZ,
        endX,
        endY,
        endZ
      );
      if (dist <= APERTURE_BEAM_KILL_RADIUS) {
        h.state = 'vaporized';
        h.respawnTimer = HOUND_RESPAWN_SEC;
        h.commitGlint = 0;
        if (this.attackTokenIdx === i) {
          this.attackTokenIdx = -1;
          h.hasAttackToken = false;
        }
        this.pushEvent('hound_vaporized', h.worldX, h.worldZ, 0, 1);
        this.notifyPackmateNeutralized(i);
        killed++;
      }
    }
    return killed;
  }

  /** Obliterates any active Wire-Hound caught inside Bend's Core Crush zone (<= 14m). */
  vaporizeHoundsInRadius(centerX: number, centerZ: number, radius: number): number {
    let killed = 0;
    const r2 = radius * radius;
    for (let i = 0; i < MAX_HOUNDS; i++) {
      const h = this.hounds[i];
      if (!h.active || h.state === 'vaporized') continue;
      const dx = h.worldX - centerX;
      const dz = h.worldZ - centerZ;
      if (dx * dx + dz * dz <= r2) {
        h.state = 'vaporized';
        h.respawnTimer = HOUND_RESPAWN_SEC;
        h.commitGlint = 0;
        if (this.attackTokenIdx === i) {
          this.attackTokenIdx = -1;
          h.hasAttackToken = false;
        }
        this.pushEvent('hound_vaporized', h.worldX, h.worldZ, 0, 1);
        this.notifyPackmateNeutralized(i);
        killed++;
      }
    }
    return killed;
  }

  update(
    dt: number,
    ctx: ThreatUpdateContext,
    entities: EntityManager,
    landmarks: readonly LandmarkRecord[],
    structures: readonly StructureRecord[]
  ): void {
    // Decay silent monochrome flash + chalk-fog fade smoothly (no UI/text)
    if (this.severFlashTimer > 0) {
      this.severFlashTimer = Math.max(0, this.severFlashTimer - dt);
      this.monoFlash = Math.min(1, this.severFlashTimer / 0.18);
    } else if (this.monoFlash > 0) {
      this.monoFlash = Math.max(0, this.monoFlash - dt * 3.8);
    }
    if (this.chalkFade > 0) {
      this.chalkFade = Math.max(0, this.chalkFade - dt * 1.15);
    }

    // 1. Stream active Wire-Hound pack near live player world position
    const pcx = Math.round(ctx.worldX / ENTITY_CELL_SIZE);
    const pcz = Math.round(ctx.worldZ / ENTITY_CELL_SIZE);
    const currentKey = makeCellKey(pcx, pcz);
    if (this.activePackCellKey !== currentKey) {
      const refHound = this.hounds[0];
      if (
        !this.houndSummoned[0] &&
        (!refHound.active || Math.hypot(ctx.worldX - refHound.originX, ctx.worldZ - refHound.originZ) > 220.0)
      ) {
        this.trySpawnHoundPackForCell(pcx, pcz, ctx.originOffsetX, ctx.originOffsetZ, landmarks, structures);
      }
    }

    if (this.attackCooldown > 0) this.attackCooldown -= dt;

    // 2. Update Wire-Hound Pack via Softmax Utility AI
    this.updateHounds(dt, ctx, entities, landmarks, structures);

    // 3. Update Solitary Apex Threat: The Aperture via Softmax Utility AI
    this.syncApertureMacroCell(ctx.worldX, ctx.worldZ, ctx.originOffsetX, ctx.originOffsetZ, landmarks, structures);
    this.updateAperture(dt, ctx, entities, landmarks, structures);

    // 4. Pack 32-byte GPU instance buffer (zero GC)
    this.packInstanceBuffers(ctx.originOffsetX, ctx.originOffsetZ);
  }

  private evaluateHoundSoftmax(
    slotIndex: number,
    distP: number,
    dirPX: number,
    dirPZ: number,
    targetYaw: number,
    inBend: boolean,
    inSanctuary: boolean,
    sanctuaryProx: number,
    playerSafeZone: boolean,
    entities: EntityManager
  ): void {
    const h = this.hounds[slotIndex];
    const bIdx = BRAIN_SLOT_HOUND_START + slotIndex;
    this.brain.currentAction[bIdx] = houndStateToAction(h.state);

    const hunger = this.brain.hunger[bIdx];
    const agg = this.brain.aggravation[bIdx];
    const dread = this.brain.dread[bIdx];
    const wound = this.brain.wound[bIdx];
    const fix = this.brain.fixation[bIdx];
    const bold = this.brain.boldness[bIdx];

    const canAcquireToken = this.attackTokenIdx < 0 || this.attackTokenIdx === slotIndex;
    const allowCommit =
      !inBend &&
      !inSanctuary &&
      canAcquireToken &&
      !playerSafeZone &&
      distP <= 11.2 &&
      this.attackCooldown <= 0;

    const logits = this.brain.logitsScratch;
    logits[HOUND_ACTION_DORMANT] =
      0.85 -
      1.65 * fix -
      1.75 * agg -
      0.85 * dread +
      (distP > HOUND_DORMANT_DIST ? 3.4 : -0.35) +
      (inBend ? 0.45 : 0.0);

    logits[HOUND_ACTION_OBSERVE] =
      -0.15 +
      1.55 * fix +
      0.55 * hunger -
      0.65 * agg -
      1.20 * dread -
      0.95 * wound +
      (distP > HOUND_DORMANT_DIST ? -6.0 : 0.0) +
      (inBend ? -9.0 : 0.0);

    logits[HOUND_ACTION_STALK] =
      -0.65 +
      1.35 * agg +
      1.25 * fix +
      0.75 * hunger +
      bold * 0.65 -
      1.40 * dread -
      1.05 * wound +
      (distP <= 28.0 ? 0.45 : -0.60) +
      (distP > HOUND_DORMANT_DIST ? -6.0 : 0.0) +
      (inBend || inSanctuary ? -5.0 : 0.0);

    logits[HOUND_ACTION_COMMIT] = allowCommit
      ? -0.45 +
        1.85 * hunger +
        1.55 * agg +
        1.15 * fix +
        bold * 1.15 -
        2.10 * dread -
        1.45 * wound +
        (distP <= 10.5 ? 1.75 : -0.90)
      : -1e6;

    logits[HOUND_ACTION_HESITATE] =
      -0.55 +
      1.15 * wound +
      0.90 * dread -
      0.75 * agg +
      (h.state === 'hesitate' && h.stateTimer > 0 ? 1.65 : -0.40);

    logits[HOUND_ACTION_RETREAT] =
      -1.65 +
      2.80 * dread +
      1.85 * wound -
      bold * 0.90 +
      (inSanctuary ? 1.60 * sanctuaryProx : 0.0) +
      (inBend ? 3.80 : 0.0);

    const prevState = h.state;
    const chosen = this.brain.evaluateSoftmax(bIdx, logits, HOUND_ACTION_COUNT);

    if (chosen !== HOUND_ACTION_COMMIT && this.attackTokenIdx === slotIndex) {
      this.attackTokenIdx = -1;
      h.hasAttackToken = false;
      h.commitGlint = 0;
    }

    if (chosen === HOUND_ACTION_DORMANT) {
      h.state = 'dormant';
      h.commitGlint = 0;
    } else if (chosen === HOUND_ACTION_OBSERVE) {
      h.state = 'observe';
      h.commitGlint = 0;
      h.yaw = targetYaw;
      if (prevState === 'dormant') {
        this.pushEvent('hound_ratchet', h.worldX, h.worldZ, dirPX, dirPZ);
        entities?.triggerDrifterScatter(h.worldX, h.worldZ, DRIFTER_SCATTER_RADIUS);
      }
    } else if (chosen === HOUND_ACTION_STALK) {
      h.state = 'stalk';
      h.commitGlint = 0;
      if (prevState === 'dormant') {
        this.pushEvent('hound_ratchet', h.worldX, h.worldZ, dirPX, dirPZ);
        entities?.triggerDrifterScatter(h.worldX, h.worldZ, DRIFTER_SCATTER_RADIUS);
      }
      if (prevState !== 'stalk') {
        h.burstActive = true;
        h.burstTraveled = 0;
        h.stateTimer = 0;
      }
    } else if (chosen === HOUND_ACTION_COMMIT) {
      if (prevState !== 'commit' && prevState !== 'lunge') {
        this.attackTokenIdx = slotIndex;
        h.hasAttackToken = true;
        h.state = 'commit';
        h.stateTimer = HOUND_COMMIT_TELEGRAPH_SEC;
        h.lungeDirX = dirPX;
        h.lungeDirZ = dirPZ;
        h.lungeTraveled = 0;
        h.lungeHitDealt = false;
        h.yaw = targetYaw;
        entities?.triggerDrifterScatter(h.worldX, h.worldZ, DRIFTER_SCATTER_RADIUS);
      }
    } else if (chosen === HOUND_ACTION_HESITATE) {
      h.state = 'hesitate';
      h.commitGlint = 0;
      if (prevState !== 'hesitate') {
        h.stateTimer = HOUND_HESITATE_SEC;
      }
    } else {
      h.state = 'retreat';
      h.commitGlint = 0;
    }
  }

  private updateHounds(
    dt: number,
    ctx: ThreatUpdateContext,
    entities: EntityManager,
    landmarks: readonly LandmarkRecord[],
    structures: readonly StructureRecord[]
  ): void {
    // Release token if holder became inactive/vaporized
    if (
      this.attackTokenIdx >= 0 &&
      (!this.hounds[this.attackTokenIdx].active ||
        this.hounds[this.attackTokenIdx].state === 'vaporized' ||
        (this.hounds[this.attackTokenIdx].state !== 'commit' && this.hounds[this.attackTokenIdx].state !== 'lunge'))
    ) {
      this.hounds[this.attackTokenIdx].hasAttackToken = false;
      this.attackTokenIdx = -1;
    }

    const obsRange = ctx.isQuietWalk ? HOUND_OBSERVE_DIST * 0.58 : HOUND_OBSERVE_DIST;
    const playerOnSafeSurface = isStoneCauseway(ctx.worldX, ctx.worldZ) || ctx.worldY <= 0.1;
    const bendX = ctx.bendWorldX ?? 0;
    const bendZ = ctx.bendWorldZ ?? 0;
    const bendClearR = (ctx.bendRadius ?? 0) + 25.0;
    const npcs = ctx.npcs;

    for (let i = 0; i < MAX_HOUNDS; i++) {
      const h = this.hounds[i];
      if (!h.active) continue;
      const bIdx = BRAIN_SLOT_HOUND_START + i;

      if (h.state === 'vaporized') {
        h.respawnTimer -= dt;
        if (h.respawnTimer <= 0 && Math.hypot(ctx.worldX - h.originX, ctx.worldZ - h.originZ) > 45.0) {
          h.state = 'dormant';
          h.hp = 1.0;
          h.worldX = h.originX;
          h.worldZ = h.originZ;
          h.worldY = getDreamHeight(h.originX, h.originZ);
          h.commitGlint = 0;
          this.brain.initSlot(bIdx, h.mobId, HOUND_ACTION_DORMANT);
        }
        continue;
      }

      const toPX = ctx.worldX - h.worldX;
      const toPZ = ctx.worldZ - h.worldZ;
      const distP = Math.hypot(toPX, toPZ) || 0.001;
      const dirPX = toPX / distP;
      const dirPZ = toPZ / distP;
      const targetYaw = Math.atan2(dirPX, dirPZ);

      // Emergent loop: patrolling hounds flush Salt-Skitters off dry rims into water via Softmax
      if (h.flushCooldown > 0) {
        h.flushCooldown -= dt;
      } else {
        h.flushCooldown = 0.7;
        entities?.triggerThreatFlush(h.worldX, h.worldZ, 14.0);
      }

      // 1. Evaluate Bend Ecosystem Override pressure (feeds dread -> 1.0)
      let inBend = false;
      if (ctx.bendActive) {
        const bx = h.worldX - bendX;
        const bz = h.worldZ - bendZ;
        const bd = Math.hypot(bx, bz);
        if (bd <= bendClearR) {
          inBend = true;
          h.retreatDirX = bd > 0.01 ? bx / bd : 1.0;
          h.retreatDirZ = bd > 0.01 ? bz / bd : 0.0;
          const needDread = Math.max(0.0, 1.0 - this.brain.dread[bIdx]);
          if (needDread > 0.02) {
            this.brain.applyStimulus(bIdx, 0, -0.20, needDread, 0, -0.35, 0.0);
          }
        }
      }

      // 1b. ZENITH_LOGGING 65m stillness sanctuary calms aggro harmlessly
      if (ctx.isInZenithSanctuary && ctx.isInZenithSanctuary(h.worldX, h.worldZ)) {
        this.brain.addDrives(bIdx, 0, -0.6 * dt, 0.45 * dt, 0, -0.5 * dt);
      }

      // 1c. EcosystemBus sensory reactions (gunfire/pulse alert, sanctuary/tremor calm)
      if (ctx.bus) {
        if (ctx.bus.queryStrongest(h.worldX, h.worldZ, STIMULUS_MASK_GUNSHOT | STIMULUS_MASK_PULSE, this.stimScratch)) {
          this.brain.addDrives(bIdx, 0, 0.35 * dt * this.stimScratch.strength, 0, 0, 0.25 * dt);
        }
        if (ctx.bus.hasNearby(h.worldX, h.worldZ, STIMULUS_MASK_SANCTUARY | STIMULUS_MASK_TREMOR)) {
          this.brain.addDrives(bIdx, 0, -0.35 * dt, 0.32 * dt, 0, -0.25 * dt);
        }
      }

      // 1d. FLUKE_INVERSION / ROCHE_CORRAL levitates hounds harmlessly above ground
      let isLevitated = false;
      if (ctx.sampleGravityField && ctx.sampleGravityField(h.worldX, h.worldY, h.worldZ, this.gravModScratch)) {
        const gm = this.gravModScratch;
        if (gm[2] > 4.0) {
          isLevitated = true;
          const groundY = getDreamHeight(h.worldX, h.worldZ);
          const targetLiftY = groundY + Math.min(12.0, gm[2] * 0.9);
          h.worldY += (targetLiftY - h.worldY) * Math.min(1, dt * 3.5);
          h.worldX += gm[1] * dt * 0.5;
          h.worldZ += gm[3] * dt * 0.5;
          h.yaw += dt * 1.9;
          h.legPhase += dt * 14.0;
          this.brain.addDrives(bIdx, 0, -0.45 * dt, 0.5 * dt, 0, -0.4 * dt);
        }
      }
      if (!isLevitated && ctx.sampleGravityField) {
        const gY = getDreamHeight(h.worldX, h.worldZ);
        if (h.worldY > gY + 0.05) {
          h.worldY = Math.max(gY, h.worldY - 9.5 * dt);
        }
      }

      // 2. Soft 18m NPC Sanctuary Aura feeding dread +0.60 smoothly
      let inSanctuary = false;
      let sanctuaryProx = 0.0;
      let sanctuaryPushX = -dirPX;
      let sanctuaryPushZ = -dirPZ;
      if (npcs && npcs.length > 0) {
        let bestNpcDist = NPC_SANCTUARY_RADIUS;
        for (let ni = 0; ni < npcs.length; ni++) {
          const npc = npcs[ni];
          const nx = h.worldX - npc.worldX;
          const nz = h.worldZ - npc.worldZ;
          const nd = Math.hypot(nx, nz);
          if (nd < bestNpcDist) {
            bestNpcDist = nd;
            inSanctuary = true;
            sanctuaryProx = 1.0 - nd / NPC_SANCTUARY_RADIUS;
            const inv = 1.0 / Math.max(0.01, nd);
            sanctuaryPushX = nx * inv;
            sanctuaryPushZ = nz * inv;
          }
        }
      }

      if (inSanctuary && !inBend) {
        h.retreatDirX = sanctuaryPushX;
        h.retreatDirZ = sanctuaryPushZ;
        const targetSanctuaryDread = NPC_SANCTUARY_DREAD_BONUS * (0.45 + 0.55 * sanctuaryProx);
        if (this.brain.dread[bIdx] < targetSanctuaryDread) {
          const ramp = Math.min(targetSanctuaryDread - this.brain.dread[bIdx], NPC_SANCTUARY_DREAD_BONUS * dt * 3.0);
          this.brain.addDrives(bIdx, 0, -0.15 * dt, ramp, 0, -0.20 * dt);
        }
      }

      // 3. Continuous drive evolution (hunger, fixation, aggravation, wound, dread decay)
      let dHunger = 0.008 * dt;
      let dFix = 0.0;
      let dAgg = 0.0;
      let dDread = inBend || inSanctuary ? 0.0 : -0.18 * dt;
      const dWound = -WOUND_DECAY_PER_SEC * dt;

      if (!inBend && !inSanctuary) {
        if (distP <= 12.0) {
          // Close engagement builds pressure briskly unless player slips into Quiet Walk
          const quietScale = ctx.isQuietWalk ? 0.25 : 1.0;
          dFix += 0.60 * quietScale * dt;
          dAgg += (ctx.noiseRadius > 8.0 ? 0.72 : 0.45 * quietScale) * dt;
        } else if (distP <= obsRange || (ctx.noiseRadius >= 22.0 && distP <= HOUND_OBSERVE_DIST * 1.25)) {
          // Medium-range observation intensifies fixation cleanly
          const noiseBoost = ctx.noiseRadius >= 22.0 ? 0.42 : ctx.isQuietWalk ? 0.16 : 0.30;
          dFix += noiseBoost * dt;
          dAgg += (ctx.isQuietWalk ? -0.12 : 0.28) * dt;
          dHunger += 0.006 * dt;
        } else if (distP > HOUND_DORMANT_DIST) {
          dFix -= 0.20 * dt;
          dAgg -= 0.22 * dt;
        } else {
          if (ctx.isQuietWalk) dAgg -= 0.14 * dt;
          dFix -= 0.04 * dt;
        }

        // Fallback default retreat direction points directly away from player
        h.retreatDirX = -dirPX;
        h.retreatDirZ = -dirPZ;
      }

      this.brain.addDrives(bIdx, dHunger, dAgg, dDread, dWound, dFix);

      // Instant detection reflex poke when dormant hound first senses loud/close threat
      if (
        !inBend &&
        h.state === 'dormant' &&
        (distP <= obsRange || (ctx.noiseRadius >= 22.0 && distP <= HOUND_OBSERVE_DIST * 1.25))
      ) {
        this.brain.applyStimulus(bIdx, 0, 0.24, 0, 0, 0.34, 0.0);
      }

      // 4. Advance current physical behavior
      if (h.state === 'commit') {
        // Check emergency interrupt only if Bend overrides drives cleanly
        if (inBend && this.brain.stepShouldEvaluate(bIdx, dt)) {
          this.evaluateHoundSoftmax(
            i,
            distP,
            dirPX,
            dirPZ,
            targetYaw,
            inBend,
            inSanctuary,
            sanctuaryProx,
            playerOnSafeSurface,
            entities
          );
          continue;
        }
        h.stateTimer -= dt;
        h.commitGlint = Math.max(0, Math.min(1, 1.0 - h.stateTimer / HOUND_COMMIT_TELEGRAPH_SEC));
        if (h.stateTimer <= 0) {
          h.state = 'lunge';
          h.lungeTraveled = 0;
          h.lungeHitDealt = false;
          this.pushEvent('hound_lunge', h.worldX, h.worldZ, h.lungeDirX, h.lungeDirZ);
        }
        continue;
      }

      if (h.state === 'lunge') {
        if (inBend && this.brain.stepShouldEvaluate(bIdx, dt)) {
          this.evaluateHoundSoftmax(
            i,
            distP,
            dirPX,
            dirPZ,
            targetYaw,
            inBend,
            inSanctuary,
            sanctuaryProx,
            playerOnSafeSurface,
            entities
          );
          continue;
        }
        h.commitGlint = 1.0;
        const step = HOUND_LUNGE_SPEED * dt;
        const nx = h.worldX + h.lungeDirX * step;
        const nz = h.worldZ + h.lungeDirZ * step;
        const ny = getDreamHeight(nx, nz);

        if (isStoneCauseway(nx, nz) || ny <= 0.1 || Math.abs(ny - h.worldY) > HOUND_MAX_STEP_DY) {
          h.commitGlint = 0;
          if (this.attackTokenIdx === i) this.attackTokenIdx = -1;
          h.hasAttackToken = false;
          this.attackCooldown = 1.4;
          // Lunge boundary abort triggers hesitation via Softmax
          this.brain.applyStimulus(bIdx, 0, -0.25, 0.25, 0.15, -0.20, 0.0);
          h.stateTimer = HOUND_HESITATE_SEC;
          this.evaluateHoundSoftmax(
            i,
            distP,
            dirPX,
            dirPZ,
            targetYaw,
            inBend,
            inSanctuary,
            sanctuaryProx,
            playerOnSafeSurface,
            entities
          );
          continue;
        }

        h.worldX = nx;
        h.worldZ = nz;
        h.worldY = ny;
        h.lungeTraveled += step;
        h.legPhase += dt * 26.0;

        if (!h.lungeHitDealt && Math.hypot(ctx.worldX - h.worldX, ctx.worldZ - h.worldZ) <= HOUND_HIT_RADIUS) {
          h.lungeHitDealt = true;
          this.pushEvent('disruption_hit', h.worldX, h.worldZ, h.lungeDirX, h.lungeDirZ);
          this.brain.addDrives(bIdx, -0.25, -0.15, 0, 0, 0);
        }

        if (h.lungeTraveled >= HOUND_LUNGE_DIST || h.lungeHitDealt) {
          h.commitGlint = 0;
          if (this.attackTokenIdx === i) this.attackTokenIdx = -1;
          h.hasAttackToken = false;
          this.attackCooldown = 1.4;
          // Completion of physical lunge nudges drives & resolves through Softmax into hesitate/stalk
          this.brain.applyStimulus(bIdx, 0, -0.20, 0.20, 0.12, -0.15, 0.0);
          h.stateTimer = HOUND_HESITATE_SEC;
          this.evaluateHoundSoftmax(
            i,
            distP,
            dirPX,
            dirPZ,
            targetYaw,
            inBend,
            inSanctuary,
            sanctuaryProx,
            playerOnSafeSurface,
            entities
          );
        }
        continue;
      }

      if (h.state === 'observe') {
        h.yaw = targetYaw;
        h.stateTimer = Math.max(0, h.stateTimer - dt);
      } else if (h.state === 'hesitate') {
        h.commitGlint = 0;
        h.stateTimer = Math.max(0, h.stateTimer - dt);
      } else if (h.state === 'stalk') {
        h.yaw = targetYaw;
        if (!h.burstActive) {
          h.stateTimer -= dt;
          if (h.stateTimer <= 0) {
            h.burstActive = true;
            h.burstTraveled = 0;
          }
        } else {
          h.slotAngle += dt * 0.22 * (i % 2 === 0 ? 1 : -1);
          const orbitGoalX = ctx.worldX + Math.cos(h.slotAngle) * h.orbitRadius;
          const orbitGoalZ = ctx.worldZ + Math.sin(h.slotAngle) * h.orbitRadius;
          let gx = orbitGoalX - h.worldX;
          let gz = orbitGoalZ - h.worldZ;
          const glen = Math.hypot(gx, gz) || 1.0;
          gx /= glen;
          gz /= glen;

          // Pack separation push (4.5m minimum)
          for (let j = 0; j < MAX_HOUNDS; j++) {
            if (j === i) continue;
            const o = this.hounds[j];
            if (!o.active || o.state === 'vaporized') continue;
            const sdx = h.worldX - o.worldX;
            const sdz = h.worldZ - o.worldZ;
            const sd = Math.hypot(sdx, sdz);
            if (sd > 0.01 && sd < HOUND_SEPARATION_DIST) {
              const push = (HOUND_SEPARATION_DIST - sd) / HOUND_SEPARATION_DIST;
              gx += (sdx / sd) * push * 1.8;
              gz += (sdz / sd) * push * 1.8;
            }
          }
          const nlen = Math.hypot(gx, gz) || 1.0;
          gx /= nlen;
          gz /= nlen;

          steerThreeRay(
            h.worldX,
            h.worldY,
            h.worldZ,
            gx,
            gz,
            true,
            0.12,
            120.0,
            HOUND_MAX_STEP_DY,
            landmarks,
            structures,
            this.steerScratch
          );

          if (!this.steerScratch.blocked) {
            const step = HOUND_BURST_SPEED * dt;
            const nx = h.worldX + this.steerScratch.dirX * step;
            const nz = h.worldZ + this.steerScratch.dirZ * step;
            const ny = getDreamHeight(nx, nz);
            if (!isStoneCauseway(nx, nz) && ny > 0.1 && Math.abs(ny - h.worldY) <= HOUND_MAX_STEP_DY) {
              h.worldX = nx;
              h.worldZ = nz;
              h.worldY = ny;
              h.legPhase += dt * 18.0;
              h.burstTraveled += step;
              h.yaw = Math.atan2(this.steerScratch.dirX, this.steerScratch.dirZ);
            } else {
              h.burstTraveled = HOUND_BURST_DIST;
            }
          } else {
            h.burstTraveled = HOUND_BURST_DIST;
          }

          if (h.burstTraveled >= HOUND_BURST_DIST) {
            h.burstActive = false;
            h.stateTimer = HOUND_FREEZE_SEC;
          }
        }
      } else if (h.state === 'retreat') {
        steerThreeRay(
          h.worldX,
          h.worldY,
          h.worldZ,
          h.retreatDirX,
          h.retreatDirZ,
          true,
          0.12,
          120.0,
          HOUND_MAX_STEP_DY,
          landmarks,
          structures,
          this.steerScratch
        );
        const fleeSpeed = HOUND_BURST_SPEED * (inBend ? 1.25 : 1.05);
        const step = fleeSpeed * dt;
        const dx = this.steerScratch.blocked ? h.retreatDirX : this.steerScratch.dirX;
        const dz = this.steerScratch.blocked ? h.retreatDirZ : this.steerScratch.dirZ;
        const fx = h.worldX + dx * step;
        const fz = h.worldZ + dz * step;
        const fy = getDreamHeight(fx, fz);
        if (!isStoneCauseway(fx, fz) && fy > 0.1 && Math.abs(fy - h.worldY) <= HOUND_MAX_STEP_DY) {
          h.worldX = fx;
          h.worldZ = fz;
          h.worldY = fy;
          h.yaw = Math.atan2(dx, dz);
          h.legPhase += dt * 22.0;
        }
      }

      // 5. Softmax transition check (Heartbeat, Drive-Delta >= 0.28, or Reflex Poke)
      if (this.brain.stepShouldEvaluate(bIdx, dt)) {
        this.evaluateHoundSoftmax(
          i,
          distP,
          dirPX,
          dirPZ,
          targetYaw,
          inBend,
          inSanctuary,
          sanctuaryProx,
          playerOnSafeSurface,
          entities
        );
      }
    }
  }

  private evaluateApertureSoftmax(
    playerVisible: boolean,
    inBend: boolean,
    inSanctuary: boolean,
    sanctuaryProx: number,
    quietPlayer: boolean,
    entities: EntityManager,
    playerX: number,
    playerZ: number
  ): void {
    const a = this.aperture;
    const bIdx = BRAIN_SLOT_APERTURE;
    this.brain.currentAction[bIdx] = apertureStateToAction(a.state);

    const calibration = this.brain.hunger[bIdx];
    const agg = this.brain.aggravation[bIdx];
    const dread = this.brain.dread[bIdx];
    const wound = this.brain.wound[bIdx];
    const fix = this.brain.fixation[bIdx];
    const bold = this.brain.boldness[bIdx];

    const logits = this.brain.logitsScratch;
    logits[APERTURE_ACTION_SWEEP] =
      0.85 -
      1.6 * fix -
      1.2 * agg -
      2.2 * dread -
      1.5 * wound +
      (!playerVisible ? 1.35 : -1.2) +
      (inBend ? -3.0 : 0.0);

    const observeFirstBias = a.state === 'sweep' && quietPlayer ? 1.85 : 0.0;
    logits[APERTURE_ACTION_OBSERVE] =
      -0.25 +
      observeFirstBias +
      1.2 * fix +
      0.5 * agg -
      0.8 * calibration -
      1.6 * dread -
      1.0 * wound +
      (playerVisible ? 0.35 : -2.5) +
      (inBend || inSanctuary ? -5.0 : 0.0);

    const sweepQuietPenalty = a.state === 'sweep' && quietPlayer ? -1.85 : 0.0;
    logits[APERTURE_ACTION_LOCK] =
      playerVisible && !inBend && !inSanctuary
        ? 0.60 + sweepQuietPenalty + 1.80 * fix + 1.10 * calibration + 0.90 * agg + bold * 0.5 - 2.20 * dread - 1.40 * wound
        : -1e6;

    logits[APERTURE_ACTION_SHUTTER] =
      -1.15 +
      3.80 * dread +
      2.40 * wound +
      (inSanctuary ? 1.50 * sanctuaryProx : 0.0) +
      (inBend ? 4.20 : 0.0);

    logits[APERTURE_ACTION_RESET] =
      -1.60 +
      (a.state === 'reset' && a.stateTimer > 0 ? 3.20 : -0.60) +
      (playerVisible ? -1.2 : 0.25);

    const prevState = a.state;
    const chosen = this.brain.evaluateSoftmax(bIdx, logits, APERTURE_ACTION_COUNT);

    if (chosen === APERTURE_ACTION_SWEEP) {
      a.state = 'sweep';
      a.lockProgress = 0;
      a.beamActive = false;
      a.beamAlpha = 0;
    } else if (chosen === APERTURE_ACTION_OBSERVE) {
      a.state = 'observe';
      a.beamActive = false;
      a.beamAlpha = 0;
    } else if (chosen === APERTURE_ACTION_LOCK) {
      if (prevState !== 'lock') {
        a.state = 'lock';
        a.lockProgress = 0;
        a.stateTimer = 0;
        entities?.triggerDrifterScatter(playerX, playerZ, DRIFTER_SCATTER_RADIUS);
        entities?.triggerDrifterScatter(a.worldX, a.worldZ, DRIFTER_SCATTER_RADIUS);
      }
    } else if (chosen === APERTURE_ACTION_SHUTTER) {
      a.state = 'shutter_shield';
      a.lockProgress = 0;
      a.beamActive = false;
      a.beamAlpha = 0;
      if (a.shutterClose < 0.26) {
        a.shutterClose = 0.26;
      }
    } else {
      a.state = 'reset';
      if (prevState !== 'reset') {
        a.stateTimer = APERTURE_RESET_SEC;
      }
      a.beamActive = false;
      a.beamAlpha = 0;
      a.lockProgress = 0;
    }
  }

  private updateAperture(
    dt: number,
    ctx: ThreatUpdateContext,
    entities: EntityManager,
    landmarks: readonly LandmarkRecord[],
    structures: readonly StructureRecord[]
  ): void {
    const a = this.aperture;
    if (!a.active) return;

    const eyeX = a.worldX;
    const eyeY = a.worldY + APERTURE_EYE_HEIGHT;
    const eyeZ = a.worldZ;
    const toPX = ctx.worldX - eyeX;
    const toPZ = ctx.worldZ - eyeZ;
    const horizDist = Math.hypot(toPX, toPZ) || 0.001;
    const playerChestY = ctx.worldY + ctx.postureHeight * 0.65;

    a.prismAngle += dt * (a.state === 'lock' ? 2.6 + a.lockProgress * 6.5 : 0.75);

    const checkPlayerVisible = (): boolean => {
      if (horizDist > APERTURE_LOCK_RANGE) return false;
      const fwdX = Math.sin(a.yaw);
      const fwdZ = Math.cos(a.yaw);
      const dot = (toPX * fwdX + toPZ * fwdZ) / horizDist;
      if ((a.state === 'sweep' || a.state === 'observe') && dot < APERTURE_LOCK_ARC_COS) return false;
      return hasApertureLineOfSight(eyeX, eyeY, eyeZ, ctx.worldX, playerChestY, ctx.worldZ, landmarks, structures);
    };

    // Check Bend domain override
    let inBend = false;
    if (ctx.bendActive) {
      const bd = Math.hypot(a.worldX - (ctx.bendWorldX ?? 0), a.worldZ - (ctx.bendWorldZ ?? 0));
      if (bd <= (ctx.bendRadius ?? 0) + 25.0) {
        inBend = true;
      }
    }

    // Soft 18m NPC Sanctuary aura around player when standing near an NPC
    let inSanctuary = false;
    let sanctuaryProx = 0.0;
    const npcs = ctx.npcs;
    if (npcs && npcs.length > 0) {
      for (let ni = 0; ni < npcs.length; ni++) {
        const nd = Math.hypot(ctx.worldX - npcs[ni].worldX, ctx.worldZ - npcs[ni].worldZ);
        if (nd < NPC_SANCTUARY_RADIUS) {
          const p = 1.0 - nd / NPC_SANCTUARY_RADIUS;
          if (p > sanctuaryProx) {
            sanctuaryProx = p;
            inSanctuary = true;
          }
        }
      }
    }

    const bIdx = BRAIN_SLOT_APERTURE;
    const playerVisible = !inBend && checkPlayerVisible();

    if (inBend) {
      const needDread = Math.max(0.0, 1.0 - this.brain.dread[bIdx]);
      if (needDread > 0.02) {
        this.brain.applyStimulus(bIdx, 0, -0.20, needDread, 0, -0.40, 0.0);
      }
    } else if (inSanctuary) {
      const targetSanc = NPC_SANCTUARY_DREAD_BONUS * (0.45 + 0.55 * sanctuaryProx);
      if (this.brain.dread[bIdx] < targetSanc) {
        this.brain.addDrives(bIdx, 0, -0.12 * dt, Math.min(targetSanc - this.brain.dread[bIdx], 1.5 * dt), 0, -0.20 * dt);
      }
    } else {
      this.brain.addDrives(bIdx, 0.005 * dt, 0, -0.18 * dt, -WOUND_DECAY_PER_SEC * dt, 0);
    }

    if (playerVisible) {
      if (a.state === 'sweep' || a.state === 'observe') {
        // Sightline acquisition stimulus -> triggers immediate Softmax lock evaluation
        this.brain.applyStimulus(bIdx, 0.12, 0.30, 0, 0, 0.48, 0.0);
      } else {
        this.brain.addDrives(bIdx, 0.04 * dt, 0.10 * dt, 0, 0, 0.25 * dt);
      }
    } else if (a.state === 'lock') {
      // LOS broken behind pier or crater rim -> drop fixation sharply & re-evaluate via Softmax
      this.brain.applyStimulus(bIdx, 0, -0.25, 0.08, 0, -0.45, 0.0);
    } else {
      this.brain.addDrives(bIdx, 0, -0.10 * dt, 0, 0, -0.20 * dt);
    }

    // Physical execution of current state
    if (a.state === 'sweep') {
      a.shutterClose = Math.max(0, a.shutterClose - dt * 2.4);
      a.lockProgress = 0;
      a.beamActive = false;
      a.beamAlpha = 0;
      a.sweepAngle += ((APERTURE_SWEEP_DEG_PER_SEC * Math.PI) / 180) * dt;
      a.yaw = a.sweepAngle;

      a.shutterTickTimer -= dt;
      if (a.shutterTickTimer <= 0) {
        a.shutterTickTimer = APERTURE_SHUTTER_INTERVAL;
        if (horizDist < 170.0) {
          this.pushEvent('aperture_shutter', a.worldX, a.worldZ, 0, 1);
        }
      }
    } else if (a.state === 'observe') {
      a.shutterClose = Math.max(0, a.shutterClose - dt * 3.0);
      const desiredYaw = Math.atan2(toPX, toPZ);
      a.yaw += wrapAnglePi(desiredYaw - a.yaw) * Math.min(1, dt * 3.2);
      a.beamActive = false;
      a.beamAlpha = 0;
    } else if (a.state === 'lock') {
      const desiredYaw = Math.atan2(toPX, toPZ);
      a.yaw += wrapAnglePi(desiredYaw - a.yaw) * Math.min(1, dt * 6.5);
      a.shutterClose = Math.max(0, a.shutterClose - dt * 4.0);

      if (playerVisible) {
        a.lockProgress = Math.min(1.0, a.lockProgress + dt / APERTURE_LOCK_SEC);
        a.beamActive = true;
        a.beamWidth = 0.045 + a.lockProgress * 0.055;
        a.beamAlpha = 0.38 + a.lockProgress * 0.60;
        a.beamEndWorldX = ctx.worldX;
        a.beamEndWorldY = playerChestY;
        a.beamEndWorldZ = ctx.worldZ;

        if (a.lockProgress >= 1.0) {
          a.state = 'sever';
          a.stateTimer = 0.24;
          a.shutterClose = 1.0;
          a.beamWidth = 0.26;
          a.beamAlpha = 1.0;
          this.severFlashTimer = APERTURE_SEVER_FLASH_SEC;
          this.monoFlash = 1.0;
          this.pushEvent('aperture_sever', a.worldX, a.worldZ, toPX / horizDist, toPZ / horizDist);

          this.applyApertureFriendlyFire(eyeX, eyeY, eyeZ, ctx.worldX, playerChestY, ctx.worldZ);

          if (ctx.isDashOrSkim) {
            this.pushEvent('disruption_hit', a.worldX, a.worldZ, toPX / horizDist, toPZ / horizDist);
          } else {
            this.chalkFade = 1.0;
            this.pushEvent('fog_banish', a.worldX, a.worldZ, toPX / horizDist, toPZ / horizDist);
          }
          // Discharge calibration/fixation after beam fire
          this.brain.addDrives(bIdx, -0.30, -0.25, 0, 0, -0.45);
          return;
        }
      }
    } else if (a.state === 'sever') {
      a.shutterClose = 1.0;
      a.stateTimer -= dt;
      a.beamAlpha = Math.max(0, a.stateTimer / 0.24);
      a.beamWidth = 0.26 * (0.4 + 0.6 * a.beamAlpha);
      if (a.stateTimer <= 0) {
        a.state = 'reset';
        a.stateTimer = APERTURE_RESET_SEC;
        a.beamActive = false;
        a.beamAlpha = 0;
        a.lockProgress = 0;
        this.brain.currentAction[bIdx] = APERTURE_ACTION_RESET;
      }
      return;
    } else if (a.state === 'shutter_shield') {
      a.shutterClose = Math.min(1.0, a.shutterClose + dt * 2.6);
      a.lockProgress = 0;
      a.beamActive = false;
      a.beamAlpha = 0;
    } else if (a.state === 'reset') {
      a.stateTimer -= dt;
      a.shutterClose = Math.max(0, Math.min(1, a.stateTimer / APERTURE_RESET_SEC));
      a.beamActive = false;
      a.beamAlpha = 0;
      if (a.stateTimer <= 0) {
        a.sweepAngle = a.yaw;
        this.brain.applyStimulus(bIdx, 0, -0.15, -0.15, 0, -0.10, 0.0);
      }
    }

    if (this.brain.stepShouldEvaluate(bIdx, dt)) {
      this.evaluateApertureSoftmax(
        playerVisible,
        inBend,
        inSanctuary,
        sanctuaryProx,
        ctx.isQuietWalk && ctx.noiseRadius <= 0.1,
        entities,
        ctx.worldX,
        ctx.worldZ
      );
    }
  }

  /** Packs 32-byte GPU instance buffer for Wire-Hounds & local coords for The Aperture. */
  packInstanceBuffers(originX: number, originZ: number): void {
    let hc = 0;
    for (let i = 0; i < MAX_HOUNDS; i++) {
      const h = this.hounds[i];
      if (!h.active || h.state === 'vaporized') continue;
      h.localX = h.worldX - originX;
      h.localZ = h.worldZ - originZ;
      const poseMode =
        h.state === 'dormant' || h.state === 'hesitate'
          ? 0.0
          : h.state === 'lunge' || h.state === 'retreat'
            ? 2.0
            : 1.0;
      const o = hc * FAUNA_INSTANCE_FLOATS;
      this.houndInstanceData[o + 0] = h.localX;
      this.houndInstanceData[o + 1] = h.worldY;
      this.houndInstanceData[o + 2] = h.localZ;
      this.houndInstanceData[o + 3] = h.yaw;
      this.houndInstanceData[o + 4] = h.scale;
      this.houndInstanceData[o + 5] = h.commitGlint;
      this.houndInstanceData[o + 6] = h.legPhase;
      this.houndInstanceData[o + 7] = poseMode;
      hc++;
    }
    this.activeHoundCount = hc;

    const a = this.aperture;
    if (a.active) {
      a.localX = a.worldX - originX;
      a.localZ = a.worldZ - originZ;
      a.beamStartLocalX = a.localX;
      a.beamStartLocalY = a.worldY + APERTURE_EYE_HEIGHT;
      a.beamStartLocalZ = a.localZ;
      a.beamEndLocalX = a.beamEndWorldX - originX;
      a.beamEndLocalY = a.beamEndWorldY;
      a.beamEndLocalZ = a.beamEndWorldZ - originZ;
    }
  }
}
