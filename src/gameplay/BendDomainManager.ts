/**
 * Bend — Top of the Reality Chain (Domain Manager, 8-Node Spine & Peacekeeper Brain).
 *
 * Implements:
 * - Deterministic 1280m x 1280m Void Cells (35%–45% uniform world-first occupancy)
 * - Strict 200m cell inset + soft inward steering (280m) + pairwise repulsion (< 480m)
 *   so two Bends stay >= 400m apart (>= 180m solid ground between max-size 110m glass pools)
 * - Pre-allocated 2 active Bend slots, each with an articulated 8-node spine
 *   (32 floats, 7.8m node spacing, lockstep ±1000m origin shifting)
 * - 16-slot LRU episodic memory keyed by 1280m Void Cell
 *   (trust, familiarity, lastHotspotXZ, hotspotHeat, scoldCount)
 * - 6-drive Peacekeeper Softmax brain
 *   (serenity, curiosity, playfulness, vigilance, irritation, deference)
 * - Shared global Aerial/Breach Token (prevents simultaneous leaps or sky-arcs)
 * - Steered SKY_ARC_GLIDE (28 m/s, 8–16s, 2.8s 360° corkscrew barrel roll,
 *   18m Micro-Gravity Slipstream: 0.40× player sink + 3.5 m/s tailwind, 0.35× bullet gravity)
 * - 5 whale × gravity behaviors:
 *   GRAVITY_SPYHOP, ZENITH_LOGGING (65m stillness sanctuary), FLUKE_INVERSION (levitating hounds),
 *   ROCHE_CORRAL (orbital salt/droplet vortex), TIDAL_LENS_SONG (90m / 0.30× gravity pulse)
 * - Unified zero-GC sampleBendGravityField(wx, wy, wz, outMod)
 * - Dynamic 48-droplet pool modes (splash, suspended, vortex, spyhop, ring)
 * - Full compatibility with 5-phase breach loop & 3 concentric crash hazard zones
 *
 * Zero WebGL, zero DOM, zero per-frame heap allocations — unit-testable in Node.
 */

import {
  CALL_MOB_RELOCATE_THRESHOLD_M,
  selectCallOrSpawnSlot,
  type CallOrSpawnSelection,
} from '../core/DebugState';
import { getDreamHeight, getWorldSeed, mix32 } from '../shared/dreamMath';
import { STRUCTURE_CELL_SIZE } from '../shared/structureGrid';
import {
  STIMULUS_MASK_BEAM,
  STIMULUS_MASK_GUNSHOT,
  STIMULUS_MASK_HOWL,
  STIMULUS_MASK_PULSE,
  STIMULUS_MASK_SANCTUARY,
  type EcosystemBus,
} from './EcosystemBus';

export const BEND_CELL_SIZE = STRUCTURE_CELL_SIZE * 4; // 1280m (8x 160m chunks)
export const BEND_CELL_HALF = BEND_CELL_SIZE * 0.5; // 640m
export const BEND_CELL_INSET = 200.0; // max patrol offset = ±440m inside cell
export const BEND_SOFT_TURN_START = 280.0; // inward steering starts 280m from cell edge
export const BEND_PAIR_REPULSION_DIST = 480.0;
export const BEND_MIN_CENTER_DIST = 400.0;
export const BEND_SHADER_SWAP_DIST = 240.0;
export const BEND_ACTIVE_SLOTS = 2;
export const BEND_MAX_DROPLETS = 48;
export const BEND_DROPLET_FLOATS = 4; // (localX, localY, localZ, scale)
export const BEND_MAX_BREACHES_PER_SPAWN = 2;

export const BEND_SPINE_NODES = 8;
export const BEND_SPINE_FLOATS = BEND_SPINE_NODES * 4; // 32 floats (x, y, z, unwrapped roll)
export const BEND_SPINE_UP_FLOATS = BEND_SPINE_NODES * 3; // 24 floats (8 x vec3 parallel-transported up)
export const BEND_SPINE_SPACING = 7.8; // 7 * 7.8m = 54.6m unscaled articulated spine
export const BEND_MEMORY_SLOTS = 16;

/** Shared scaled spine segment spacing used identically by initSpineStraight and updateSpine. */
export function getSpineSegmentSpacing(scale: number): number {
  return BEND_SPINE_SPACING * Math.max(0.75, scale);
}

export const BEND_BREACH_LOCK_SEC = 2.4;
export const BEND_AIRBORNE_ARC_SEC = 2.6;
export const BEND_IMPACT_CRASH_SEC = 1.8;
export const BEND_POST_CRASH_FADE_SEC = 4.5;

export const BEND_SKY_ARC_SPEED = 28.0;
export const BEND_SKY_ARC_MIN_SEC = 8.0;
export const BEND_SKY_ARC_MAX_SEC = 16.0;
export const BEND_BARREL_ROLL_SEC = 2.8;
export const BEND_SLIPSTREAM_RADIUS = 18.0;
export const BEND_SLIPSTREAM_GRAV_MULT = 0.35;
export const BEND_SLIPSTREAM_SINK_MULT = 0.40;
export const BEND_SLIPSTREAM_TAILWIND_MPS = 3.5;

export const BEND_ZENITH_SANCTUARY_RADIUS = 65.0;
export const BEND_FLUKE_RING_RADIUS = 46.0;
export const BEND_ROCHE_RADIUS = 52.0;
export const BEND_TIDAL_SONG_RADIUS = 90.0;
export const BEND_TIDAL_SONG_GRAV_MULT = 0.30;

export const BEND_CORE_CRUSH_RADIUS = 14.0;
export const BEND_MID_SHOCK_RADIUS = 32.0;
export const BEND_OUTER_WAKE_RADIUS = 60.0;
export const BEND_HAZARD_MAX_ALT = 16.0;
export const BEND_MID_STUN_SEC = 2.2;
export const BEND_OUTER_KNOCKBACK_SPEED = 18.0;
export const BEND_OUTER_VERTICAL_LAUNCH = 6.0;

export type BendVariant = 'deep_glider' | 'shallow_breaker';
export type BendPhase =
  | 'submerged_idle'
  | 'breach_lock'
  | 'airborne_arc'
  | 'impact_crash'
  | 'post_crash_roll';

export type BendBehavior =
  | 'SERENE_ROAM'
  | 'CURIOUS_SHADOW'
  | 'PLAYFUL_ROLL'
  | 'INTERCEPT_PEACE'
  | 'WARNING_TREMOR'
  | 'SKY_ARC_GLIDE'
  | 'GRAVITY_SPYHOP'
  | 'ZENITH_LOGGING'
  | 'FLUKE_INVERSION'
  | 'ROCHE_CORRAL'
  | 'TIDAL_LENS_SONG'
  | 'CORRECTIVE_BREACH';

export type BendDebugBehavior =
  | 'SKY_ARC_GLIDE'
  | 'GRAVITY_SPYHOP'
  | 'ZENITH_LOGGING'
  | 'FLUKE_INVERSION'
  | 'ROCHE_CORRAL'
  | 'TIDAL_LENS_SONG';

export type BendDropletMode = 'splash' | 'suspended' | 'vortex' | 'spyhop' | 'ring';

export type BendEventKind =
  | 'breach_lock'
  | 'glass_crackle'
  | 'airborne_launch'
  | 'impact_crash'
  | 'core_crush'
  | 'mid_shockwave'
  | 'outer_wake'
  | 'spawn_rim_loot'
  | 'warning_rumble'
  | 'pulse_echo'
  | 'lens_song'
  | 'sky_arc_launch'
  | 'gravity_pulse';

export interface BendEvent {
  kind: BendEventKind;
  worldX: number;
  worldZ: number;
  dirX: number;
  dirZ: number;
  radius: number;
  variant: BendVariant;
}

export interface BendDrives {
  serenity: number;
  curiosity: number;
  playfulness: number;
  vigilance: number;
  irritation: number;
  deference: number;
}

export interface BendCellMemory {
  valid: boolean;
  cellKey: number;
  cellX: number;
  cellZ: number;
  lastUsedTick: number;
  trust: number; // 0..1
  familiarity: number; // 0..1
  lastHotspotX: number;
  lastHotspotZ: number;
  hotspotHeat: number; // 0..1
  scoldCount: number;
}

export interface BendSlot {
  active: boolean;
  vanished: boolean;
  cellX: number;
  cellZ: number;
  cellKey: number;
  variant: BendVariant;
  phase: BendPhase;
  behavior: BendBehavior;
  behaviorTimer: number;
  behaviorDuration: number;
  behaviorCommitment: number;

  drives: BendDrives;
  rollAngle: number; // strictly continuous unwrapped angle (rad)
  rollDir: number; // +1 or -1
  rollTimer: number; // active 2.8s corkscrew barrel roll countdown
  rollStarted: boolean; // gates delayed roll launch in PLAYFUL_ROLL 3-stage arc
  playfulPulseSent: boolean; // mid-roll Glass Updraft Ripple trigger
  tailPhase: number; // continuously integrated phase for shader cable wave & tail sway
  undulateAmpCur: number; // exponentially damped sway amplitude
  wingletFlare: number; // 0..1 flares on warning/roll/lens song
  coreGlow: number; // 0 = bleached porcelain resting, 1 = sodium-orange irritation
  slipstreamDirX: number;
  slipstreamDirZ: number;
  orbitalAngle: number;
  pulseEchoCooldown: number;
  rumbleCooldown: number;
  lensSongCooldown: number;
  dropletSpawnTimer: number;

  worldX: number;
  worldY: number;
  worldZ: number;
  localX: number;
  localZ: number;
  yaw: number;
  pitch: number;
  scale: number;

  /** 8-node articulated spine in canonical world space [x, y, z, unwrappedRoll] (32 floats). */
  spineWorld: Float32Array;
  /** 8-node articulated spine in origin-shifted local space [lx, y, lz, unwrappedRoll] (32 floats). */
  spineLocal: Float32Array;
  /** 8 parallel-transported twist-free reference up vectors [ux, uy, uz] (24 floats). */
  spineUp: Float32Array;
  headUpX: number;
  headUpY: number;
  headUpZ: number;

  baseDepth: number;
  currentDepthOffset: number; // -28m when deferring to neighbor's breach
  domainRadius: number;
  maxDomainRadius: number;
  domainAlpha: number;
  baseSpeed: number;
  headingYaw: number;
  turnRate: number;
  volatility: number;
  agitation: number; // rises on sprint / heavy landing / pulse for Shallow Breaker

  phaseTimer: number;
  idleDuration: number;
  breachCount: number;
  shouldVanishAfterRoll: boolean;
  crackleTimer: number;

  // Locked breach crash coordinates (never cheats/homes mid-air)
  crashWorldX: number;
  crashWorldZ: number;
  crashGroundY: number;
  launchStartX: number;
  launchStartZ: number;
  launchStartY: number;
  hazardEvaluated: boolean;
}

export interface BendDroplet {
  active: boolean;
  mode: BendDropletMode;
  slotIndex: number;
  orbitAngle: number;
  orbitRadius: number;
  orbitHeight: number;
  worldX: number;
  worldY: number;
  worldZ: number;
  vx: number;
  vy: number;
  vz: number;
  life: number;
  maxLife: number;
  scale: number;
}

export interface BendDomainUniformOut {
  active: boolean;
  slotIndex: number;
  localX: number;
  localZ: number;
  radius: number;
  alpha: number;
  fractureProgress: number; // 0..1 during BREACH_LOCK
  isBreachLock: boolean;
  variant: BendVariant;
}

export interface BendPlayerContext {
  worldX: number;
  worldY: number;
  worldZ: number;
  originOffsetX: number;
  originOffsetZ: number;
  localGroundY: number;
  isSprinting: boolean;
  bus?: EcosystemBus;
}

const BEND_SEED = 0x3b81d7c5;
const TAU = Math.PI * 2.0;

const SOFTMAX_CANDIDATES: readonly BendBehavior[] = [
  'SERENE_ROAM',
  'CURIOUS_SHADOW',
  'PLAYFUL_ROLL',
  'INTERCEPT_PEACE',
  'WARNING_TREMOR',
  'SKY_ARC_GLIDE',
  'GRAVITY_SPYHOP',
  'ZENITH_LOGGING',
  'FLUKE_INVERSION',
  'ROCHE_CORRAL',
  'TIDAL_LENS_SONG',
  'CORRECTIVE_BREACH',
];

function makeCellKey(cx: number, cz: number): number {
  return (cx + 32768) * 65536 + (cz + 32768);
}

function cellHash(cx: number, cz: number, salt: number): number {
  const ws = getWorldSeed();
  const seedTerm = ws === 0 ? BEND_SEED : ((BEND_SEED ^ mix32(ws)) | 0);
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

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** Deterministic 35%–45% world-first occupancy per 1280m Void Cell (zero spawn-cell skip). */
export function isBendCellPopulated(cellX: number, cellZ: number): boolean {
  return cellHash(cellX, cellZ, 17) < 0.42;
}

/** Creates a fresh reusable 4-float gravity field output `[gScale, impX, impY, impZ]`. */
export function createBendGravityMod(): Float32Array {
  const arr = new Float32Array(4);
  arr[0] = 1.0;
  return arr;
}

export class BendDomainManager {
  readonly slots: BendSlot[] = [];
  readonly droplets: BendDroplet[] = [];
  readonly dropletInstanceData = new Float32Array(BEND_MAX_DROPLETS * BEND_DROPLET_FLOATS);
  activeDropletCount = 0;

  /** Pre-allocated 16-slot LRU episodic memory table keyed by 1280m Void Cell. */
  readonly memoryTable: BendCellMemory[] = [];
  memoryTick = 0;
  memoryEvictionCount = 0;

  /** Shared global Aerial/Breach Token holder index (-1 = none). Only one Bend may breach or sky-arc at a time. */
  breachTokenSlot = -1;
  /** Silent monochrome flash driven by IMPACT_CRASH (0..1). */
  crashMonoFlash = 0;
  /** Residual player hard-stun timer (2.2s on Mid Shockwave). */
  playerStunTimer = 0;

  private time = 0;
  private rngState = 0x92d4a7f1;
  private readonly softmaxScores = new Float32Array(SOFTMAX_CANDIDATES.length);
  private readonly softmaxProbs = new Float32Array(SOFTMAX_CANDIDATES.length);

  /** Zero-GC summoned flags keeping debug-called Bends immune to cell unloading. */
  readonly slotSummoned = new Uint8Array(BEND_ACTIVE_SLOTS);
  private readonly callSelectionScratch: CallOrSpawnSelection = { index: 0, kind: 'spawn' };

  private readonly vanishedCells = new Set<number>();
  private readonly events: BendEvent[] = [];
  private evtReadIdx = 0;
  private evtWriteIdx = 0;

  constructor() {
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      this.slots.push({
        active: false,
        vanished: false,
        cellX: 0,
        cellZ: 0,
        cellKey: 0,
        variant: 'deep_glider',
        phase: 'submerged_idle',
        behavior: 'SERENE_ROAM',
        behaviorTimer: 10.0,
        behaviorDuration: 10.0,
        behaviorCommitment: 0.0,
        drives: {
          serenity: 0.65,
          curiosity: 0.35,
          playfulness: 0.30,
          vigilance: 0.25,
          irritation: 0.05,
          deference: 0.20,
        },
        rollAngle: 0,
        rollDir: 1,
        rollTimer: 0,
        rollStarted: false,
        playfulPulseSent: false,
        tailPhase: 0,
        undulateAmpCur: 0.35,
        wingletFlare: 0,
        coreGlow: 0,
        slipstreamDirX: 0,
        slipstreamDirZ: 1,
        orbitalAngle: 0,
        pulseEchoCooldown: 0,
        rumbleCooldown: 0,
        lensSongCooldown: 0,
        dropletSpawnTimer: 0,
        worldX: 0,
        worldY: -18,
        worldZ: 0,
        localX: 0,
        localZ: 0,
        yaw: 0,
        pitch: 0,
        scale: 1.15,
        spineWorld: new Float32Array(BEND_SPINE_FLOATS),
        spineLocal: new Float32Array(BEND_SPINE_FLOATS),
        spineUp: new Float32Array(BEND_SPINE_UP_FLOATS),
        headUpX: 0,
        headUpY: 1,
        headUpZ: 0,
        baseDepth: 18,
        currentDepthOffset: 0,
        domainRadius: 110,
        maxDomainRadius: 110,
        domainAlpha: 0,
        baseSpeed: 5.5,
        headingYaw: 0,
        turnRate: 0.08,
        volatility: 0.25,
        agitation: 0,
        phaseTimer: 0,
        idleDuration: 30,
        breachCount: 0,
        shouldVanishAfterRoll: false,
        crackleTimer: 0.4,
        crashWorldX: 0,
        crashWorldZ: 0,
        crashGroundY: 0,
        launchStartX: 0,
        launchStartZ: 0,
        launchStartY: -14,
        hazardEvaluated: false,
      });
    }
    for (let i = 0; i < BEND_MEMORY_SLOTS; i++) {
      this.memoryTable.push({
        valid: false,
        cellKey: 0,
        cellX: 0,
        cellZ: 0,
        lastUsedTick: 0,
        trust: 0.5,
        familiarity: 0.0,
        lastHotspotX: 0,
        lastHotspotZ: 0,
        hotspotHeat: 0,
        scoldCount: 0,
      });
    }
    for (let i = 0; i < BEND_MAX_DROPLETS; i++) {
      this.droplets.push({
        active: false,
        mode: 'splash',
        slotIndex: 0,
        orbitAngle: 0,
        orbitRadius: 10,
        orbitHeight: 4,
        worldX: 0,
        worldY: 0,
        worldZ: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        life: 0,
        maxLife: 1.5,
        scale: 1,
      });
    }
    for (let i = 0; i < 32; i++) {
      this.events.push({
        kind: 'breach_lock',
        worldX: 0,
        worldZ: 0,
        dirX: 0,
        dirZ: 1,
        radius: 0,
        variant: 'deep_glider',
      });
    }
  }

  private rand(): number {
    let x = this.rngState | 0;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngState = x;
    return ((x >>> 0) % 100000) / 100000.0;
  }

  private pushEvent(
    kind: BendEventKind,
    worldX: number,
    worldZ: number,
    radius: number,
    variant: BendVariant,
    dirX = 0,
    dirZ = 1
  ): void {
    const next = (this.evtWriteIdx + 1) % this.events.length;
    if (next === this.evtReadIdx) return;
    const e = this.events[this.evtWriteIdx];
    e.kind = kind;
    e.worldX = worldX;
    e.worldZ = worldZ;
    e.dirX = dirX;
    e.dirZ = dirZ;
    e.radius = radius;
    e.variant = variant;
    this.evtWriteIdx = next;
  }

  popEvent(): BendEvent | null {
    if (this.evtReadIdx === this.evtWriteIdx) return null;
    const e = this.events[this.evtReadIdx];
    this.evtReadIdx = (this.evtReadIdx + 1) % this.events.length;
    return e;
  }

  /** Gets or allocates an LRU episodic memory slot for `(cellX, cellZ)` (max 16 slots). */
  touchCellMemory(cellX: number, cellZ: number): BendCellMemory {
    const key = makeCellKey(cellX, cellZ);
    this.memoryTick++;

    let freeIdx = -1;
    let lruIdx = 0;
    let lruTick = Infinity;

    for (let i = 0; i < BEND_MEMORY_SLOTS; i++) {
      const m = this.memoryTable[i];
      if (m.valid && m.cellKey === key) {
        m.lastUsedTick = this.memoryTick;
        return m;
      }
      if (!m.valid && freeIdx < 0) freeIdx = i;
      if (m.lastUsedTick < lruTick) {
        lruTick = m.lastUsedTick;
        lruIdx = i;
      }
    }

    const chosenIdx = freeIdx >= 0 ? freeIdx : lruIdx;
    if (freeIdx < 0) this.memoryEvictionCount++;

    const m = this.memoryTable[chosenIdx];
    m.valid = true;
    m.cellKey = key;
    m.cellX = cellX;
    m.cellZ = cellZ;
    m.lastUsedTick = this.memoryTick;
    m.trust = 0.5;
    m.familiarity = 0.0;
    m.lastHotspotX = cellX * BEND_CELL_SIZE;
    m.lastHotspotZ = cellZ * BEND_CELL_SIZE;
    m.hotspotHeat = 0.0;
    m.scoldCount = 0;
    return m;
  }

  getCellMemory(cellX: number, cellZ: number): BendCellMemory | null {
    const key = makeCellKey(cellX, cellZ);
    for (let i = 0; i < BEND_MEMORY_SLOTS; i++) {
      const m = this.memoryTable[i];
      if (m.valid && m.cellKey === key) return m;
    }
    return null;
  }

  getActiveMemoryCount(): number {
    let n = 0;
    for (let i = 0; i < BEND_MEMORY_SLOTS; i++) {
      if (this.memoryTable[i].valid) n++;
    }
    return n;
  }

  /** Smoothstep helper matching GLSL smoothstep(edge0, edge1, x) supporting descending edges. */
  private static smoothstep(edge0: number, edge1: number, x: number): number {
    const denom = edge1 - edge0;
    const t = Math.abs(denom) > 1e-6 ? clamp01((x - edge0) / denom) : 0;
    return t * t * (3.0 - 2.0 * t);
  }

  /** Smoothly damps slot.worldY toward targetY with bounded max vertical speed (m/s). */
  private static dampY(s: BendSlot, targetY: number, dt: number, rate: number, maxSpeed: number): void {
    const alpha = 1.0 - Math.exp(-rate * dt);
    const maxStep = maxSpeed * dt;
    const dy = (targetY - s.worldY) * alpha;
    s.worldY += dy > maxStep ? maxStep : dy < -maxStep ? -maxStep : dy;
  }

  /** Smoothly damps slot.pitch toward targetPitch with bounded max angular rate (rad/s). */
  private static dampPitch(s: BendSlot, targetPitch: number, dt: number, rate = 4.0, maxRate = 1.4): void {
    const alpha = 1.0 - Math.exp(-rate * dt);
    const maxStep = maxRate * dt;
    const dp = (targetPitch - s.pitch) * alpha;
    s.pitch += dp > maxStep ? maxStep : dp < -maxStep ? -maxStep : dp;
  }

  /** Smoothly damps slot.yaw toward targetYaw across shortest arc with bounded angular rate (rad/s). */
  private static dampYaw(s: BendSlot, targetYaw: number, dt: number, rate = 3.8, maxRate = 1.8): void {
    const alpha = 1.0 - Math.exp(-rate * dt);
    const maxStep = maxRate * dt;
    const dyaw = wrapAnglePi(targetYaw - s.yaw) * alpha;
    s.yaw += dyaw > maxStep ? maxStep : dyaw < -maxStep ? -maxStep : dyaw;
  }

  /** Initializes all 8 spine nodes cleanly scaled behind head with twist-free parallel-transported up vectors. */
  private initSpineStraight(s: BendSlot, originX: number, originZ: number): void {
    const fx = Math.sin(s.yaw) * Math.cos(s.pitch);
    const fy = -Math.sin(s.pitch);
    const fz = Math.cos(s.yaw) * Math.cos(s.pitch);
    const spacing = getSpineSegmentSpacing(s.scale);
    const halfLen = (BEND_SPINE_NODES - 1) * spacing * 0.5;
    const headX = s.worldX + fx * halfLen;
    const headY = s.worldY + fy * halfLen;
    const headZ = s.worldZ + fz * halfLen;

    // Initial orthogonal reference up vector for parallel transport
    let ux = 0.0 - fx * fy;
    let uy = 1.0 - fy * fy;
    let uz = 0.0 - fz * fy;
    let uLen = Math.hypot(ux, uy, uz);
    if (uLen < 1e-4) {
      ux = 1.0 - fx * fx;
      uy = 0.0 - fy * fx;
      uz = 0.0 - fz * fx;
      uLen = Math.hypot(ux, uy, uz) || 1.0;
    }
    ux /= uLen;
    uy /= uLen;
    uz /= uLen;
    s.headUpX = ux;
    s.headUpY = uy;
    s.headUpZ = uz;

    // Zero unwrapped roll on straight initialization
    s.rollAngle = 0;

    for (let k = 0; k < BEND_SPINE_NODES; k++) {
      const dist = k * spacing;
      const nx = headX - fx * dist;
      const ny = headY - fy * dist;
      const nz = headZ - fz * dist;
      const o = k * 4;
      s.spineWorld[o + 0] = nx;
      s.spineWorld[o + 1] = ny;
      s.spineWorld[o + 2] = nz;
      s.spineWorld[o + 3] = 0;
      s.spineLocal[o + 0] = nx - originX;
      s.spineLocal[o + 1] = ny;
      s.spineLocal[o + 2] = nz - originZ;
      s.spineLocal[o + 3] = 0;
      const uo = k * 3;
      s.spineUp[uo + 0] = ux;
      s.spineUp[uo + 1] = uy;
      s.spineUp[uo + 2] = uz;
    }
  }

  /** Updates the 8-node spine via follow-the-leader constraints, parallel-transported up vectors, and unwrapped roll ripple. */
  private updateSpine(s: BendSlot, dt: number, originX: number, originZ: number): void {
    const fx = Math.sin(s.yaw) * Math.cos(s.pitch);
    const fy = -Math.sin(s.pitch);
    const fz = Math.cos(s.yaw) * Math.cos(s.pitch);
    const spacing = getSpineSegmentSpacing(s.scale);
    const halfLen = (BEND_SPINE_NODES - 1) * spacing * 0.5;

    // Prow (node 0) leads the body center smoothly
    const headX = s.worldX + fx * halfLen;
    const headY = s.worldY + fy * halfLen;
    const headZ = s.worldZ + fz * halfLen;

    const sw = s.spineWorld;
    const sl = s.spineLocal;
    const su = s.spineUp;
    sw[0] = headX;
    sw[1] = headY;
    sw[2] = headZ;
    sw[3] = s.rollAngle;

    const targetAmp =
      s.behavior === 'ZENITH_LOGGING' ? 0.08 :
      s.behavior === 'SKY_ARC_GLIDE' ? 0.55 :
      s.behavior === 'PLAYFUL_ROLL' ? 0.72 : 0.35;
    s.undulateAmpCur += (targetAmp - s.undulateAmpCur) * (1.0 - Math.exp(-3.5 * dt));

    const tailFreq =
      s.behavior === 'ZENITH_LOGGING' ? 0.75 :
      s.behavior === 'SKY_ARC_GLIDE' ? 2.4 :
      s.behavior === 'PLAYFUL_ROLL' ? 2.6 : 1.9;
    s.tailPhase += tailFreq * dt;

    const rightX = Math.cos(s.yaw);
    const rightZ = -Math.sin(s.yaw);
    const rollAlpha = 1.0 - Math.exp(-10.5 * dt);
    const alignAlpha = 1.0 - Math.exp(-4.0 * dt);

    for (let k = 1; k < BEND_SPINE_NODES; k++) {
      const po = (k - 1) * 4;
      const co = k * 4;
      const px = sw[po + 0];
      const py = sw[po + 1];
      const pz = sw[po + 2];

      let cx = sw[co + 0];
      let cy = sw[co + 1];
      let cz = sw[co + 2];

      // Continuous phase tail sway perpendicular to heading (framerate-independent)
      const sway = Math.sin(s.tailPhase - k * 0.65) * s.undulateAmpCur * (1.0 - Math.exp(-2.4 * dt));
      cx += rightX * sway;
      cz += rightZ * sway;

      // Follow-the-leader distance constraint keeps exact 7.8m*max(0.75, scale) spacing
      let dx = cx - px;
      let dy = cy - py;
      let dz = cz - pz;
      const len = Math.hypot(dx, dy, dz);
      if (len < 1e-4) {
        dx = -fx;
        dy = -fy;
        dz = -fz;
      } else {
        dx /= len;
        dy /= len;
        dz /= len;
      }
      // Gently align prow/neck segments during vertical behaviors
      if (s.behavior === 'GRAVITY_SPYHOP' || s.behavior === 'ZENITH_LOGGING') {
        const align = k <= 2 ? 0.45 : 0.22;
        dx += (-fx - dx) * align * alignAlpha;
        dy += (-fy - dy) * align * alignAlpha;
        dz += (-fz - dz) * align * alignAlpha;
        const nlen = Math.hypot(dx, dy, dz) || 1.0;
        dx /= nlen;
        dy /= nlen;
        dz /= nlen;
      }

      sw[co + 0] = px + dx * spacing;
      sw[co + 1] = py + dy * spacing;
      sw[co + 2] = pz + dz * spacing;
      // Unwrapped exponential lag roll propagation (zero ±PI wrapping, zero ribbon twist)
      sw[co + 3] += (sw[po + 3] - sw[co + 3]) * rollAlpha;
    }

    // Parallel transport twist-free up frame from head to fluke
    // 1. Head tangent T0 = normalize(node[0] - node[1])
    let t0x = sw[0] - sw[4];
    let t0y = sw[1] - sw[5];
    let t0z = sw[2] - sw[6];
    let t0l = Math.hypot(t0x, t0y, t0z);
    if (t0l < 1e-4) {
      t0x = fx; t0y = fy; t0z = fz;
    } else {
      t0x /= t0l; t0y /= t0l; t0z /= t0l;
    }

    // 2. Project headUp onto plane orthogonal to T0
    const d0 = s.headUpX * t0x + s.headUpY * t0y + s.headUpZ * t0z;
    let hux = s.headUpX - d0 * t0x;
    let huy = s.headUpY - d0 * t0y;
    let huz = s.headUpZ - d0 * t0z;
    let huLen = Math.hypot(hux, huy, huz);
    if (huLen < 1e-4) {
      const rx = Math.abs(t0x) < 0.9 ? 1.0 : 0.0;
      const rz = Math.abs(t0x) < 0.9 ? 0.0 : 1.0;
      const dr = rx * t0x + rz * t0z;
      hux = rx - dr * t0x;
      huy = -dr * t0y;
      huz = rz - dr * t0z;
      huLen = Math.hypot(hux, huy, huz) || 1.0;
    }
    hux /= huLen; huy /= huLen; huz /= huLen;

    // 3. Gentle upright gravity recovery ONLY when non-vertical (|T0.y| < 0.85)
    const absT0y = Math.abs(t0y);
    if (absT0y < 0.85) {
      const recW = BendDomainManager.smoothstep(0.85, 0.35, absT0y) * (1.0 - Math.exp(-1.8 * dt));
      let wux = -t0x * t0y;
      let wuy = 1.0 - t0y * t0y;
      let wuz = -t0z * t0y;
      const wuLen = Math.hypot(wux, wuy, wuz);
      if (wuLen > 1e-4) {
        wux /= wuLen; wuy /= wuLen; wuz /= wuLen;
        // Keep shortest hemisphere so recovery never flips 180° when inverted
        if (hux * wux + huy * wuy + huz * wuz < 0) {
          wux = -wux; wuy = -wuy; wuz = -wuz;
        }
        hux += (wux - hux) * recW;
        huy += (wuy - huy) * recW;
        huz += (wuz - huz) * recW;
        const rn = Math.hypot(hux, huy, huz) || 1.0;
        hux /= rn; huy /= rn; huz /= rn;
      }
    }
    s.headUpX = hux;
    s.headUpY = huy;
    s.headUpZ = huz;
    su[0] = hux;
    su[1] = huy;
    su[2] = huz;

    // 4. Parallel transport down spine nodes 1..7
    for (let k = 1; k < BEND_SPINE_NODES; k++) {
      const prevO = (k - 1) * 4;
      const nextO = Math.min(BEND_SPINE_NODES - 1, k + 1) * 4;
      let tix = sw[prevO + 0] - sw[nextO + 0];
      let tiy = sw[prevO + 1] - sw[nextO + 1];
      let tiz = sw[prevO + 2] - sw[nextO + 2];
      const til = Math.hypot(tix, tiy, tiz);
      if (til < 1e-4) {
        tix = t0x; tiy = t0y; tiz = t0z;
      } else {
        tix /= til; tiy /= til; tiz /= til;
      }

      const puo = (k - 1) * 3;
      const pux = su[puo + 0];
      const puy = su[puo + 1];
      const puz = su[puo + 2];
      const di = pux * tix + puy * tiy + puz * tiz;
      let uix = pux - di * tix;
      let uiy = puy - di * tiy;
      let uiz = puz - di * tiz;
      let uLen = Math.hypot(uix, uiy, uiz);
      if (uLen < 1e-4) {
        uix = pux; uiy = puy; uiz = puz; uLen = 1.0;
      }
      const cuo = k * 3;
      su[cuo + 0] = uix / uLen;
      su[cuo + 1] = uiy / uLen;
      su[cuo + 2] = uiz / uLen;
    }

    for (let k = 0; k < BEND_SPINE_NODES; k++) {
      const o = k * 4;
      sl[o + 0] = sw[o + 0] - originX;
      sl[o + 1] = sw[o + 1];
      sl[o + 2] = sw[o + 2] - originZ;
      sl[o + 3] = sw[o + 3];
    }
  }

  reset(entryWorldX: number, entryWorldZ: number, originX: number, originZ: number): void {
    this.rngState = mix32((getWorldSeed() ^ 0x92d4a7f1) >>> 0) || 0x92d4a7f1;
    this.breachTokenSlot = -1;
    this.crashMonoFlash = 0;
    this.playerStunTimer = 0;
    this.evtReadIdx = 0;
    this.evtWriteIdx = 0;
    this.memoryTick = 0;
    this.memoryEvictionCount = 0;
    this.vanishedCells.clear();
    for (let i = 0; i < BEND_MEMORY_SLOTS; i++) {
      this.memoryTable[i].valid = false;
      this.memoryTable[i].lastUsedTick = 0;
    }
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      this.slots[i].active = false;
      this.slots[i].vanished = false;
      this.slotSummoned[i] = 0;
    }
    for (let i = 0; i < BEND_MAX_DROPLETS; i++) {
      this.droplets[i].active = false;
    }
    this.activeDropletCount = 0;
    this.syncActiveSlots(entryWorldX, entryWorldZ, originX, originZ);
  }

  /**
   * Smart Call-or-Spawn for Bend (submerged at `groundY - 12m`, natural `submerged_idle` baseline).
   */
  callOrSpawnBend(
    targetX: number,
    targetZ: number,
    originX: number,
    originZ: number,
    headingYaw: number,
    forceExtra = false
  ): CallOrSpawnSelection {
    const sel = selectCallOrSpawnSlot(
      BEND_ACTIVE_SLOTS,
      targetX,
      targetZ,
      forceExtra,
      CALL_MOB_RELOCATE_THRESHOLD_M,
      (i) => this.slots[i].active,
      (i) => this.slots[i].worldX,
      (i) => this.slots[i].worldZ,
      this.callSelectionScratch
    );
    const idx = sel.index;
    const s = this.slots[idx];
    const groundY = getDreamHeight(targetX, targetZ);
    const cx = Math.round(targetX / BEND_CELL_SIZE);
    const cz = Math.round(targetZ / BEND_CELL_SIZE);

    s.active = true;
    s.vanished = false;
    s.cellX = cx;
    s.cellZ = cz;
    s.cellKey = makeCellKey(cx, cz);
    this.touchCellMemory(cx, cz);
    s.worldX = targetX;
    s.worldZ = targetZ;
    s.localX = targetX - originX;
    s.localZ = targetZ - originZ;
    s.headingYaw = headingYaw;
    s.yaw = headingYaw;
    s.pitch = 0;
    s.rollAngle = 0;
    s.rollTimer = 0;
    s.baseDepth = 12.0;
    s.currentDepthOffset = 0;
    s.worldY = groundY - s.baseDepth;
    if (sel.kind !== 'relocate') {
      s.variant = 'shallow_breaker';
      s.phase = 'submerged_idle';
      s.behavior = 'SERENE_ROAM';
      s.behaviorTimer = 14.0;
      s.behaviorDuration = 14.0;
      s.behaviorCommitment = 0.0;
      s.scale = 0.96;
      s.maxDomainRadius = 92.0;
      s.domainRadius = s.maxDomainRadius;
      s.domainAlpha = 1.0;
      s.baseSpeed = 7.5;
      s.turnRate = 0.08;
      s.volatility = 0.75;
      s.agitation = 0;
      s.idleDuration = 28.0;
      s.phaseTimer = 28.0;
      s.breachCount = 0;
      s.shouldVanishAfterRoll = false;
      s.crackleTimer = 0.4;
      s.hazardEvaluated = false;
      s.wingletFlare = 0;
      s.coreGlow = 0;
      if (this.breachTokenSlot === idx) this.breachTokenSlot = -1;
    }
    this.initSpineStraight(s, originX, originZ);
    this.slotSummoned[idx] = 1;
    return sel;
  }

  /**
   * Debug helper: ensures a Bend is beneath `(targetX, targetZ)`, grants the Breach Token
   * cleanly if available/forced, and initiates `breach_lock`.
   */
  triggerDebugBreach(
    targetX: number,
    targetZ: number,
    originX: number,
    originZ: number,
    headingYaw: number
  ): boolean {
    const slotIdx = this.ensureDebugBendNear(targetX, targetZ, originX, originZ, headingYaw);
    const s = this.slots[slotIdx];
    s.phase = 'submerged_idle';
    s.behavior = 'CORRECTIVE_BREACH';
    s.breachCount = 0;
    s.domainAlpha = 1.0;
    s.currentDepthOffset = 0;
    s.agitation = 0.9;
    this.breachTokenSlot = -1;
    return this.startBreachLock(slotIdx);
  }

  /**
   * Debug helper: triggers SKY_ARC_GLIDE or any of the 5 whale × gravity behaviors directly.
   * Ensures an active Bend sits near the camera look target and transitions spine, gravity
   * field, and droplet visuals immediately.
   */
  triggerDebugBehavior(
    behavior: BendDebugBehavior,
    targetX: number,
    targetZ: number,
    originX: number,
    originZ: number,
    headingYaw: number
  ): boolean {
    const slotIdx = this.ensureDebugBendNear(targetX, targetZ, originX, originZ, headingYaw);
    const s = this.slots[slotIdx];
    s.worldX = targetX;
    s.worldZ = targetZ;
    s.localX = targetX - originX;
    s.localZ = targetZ - originZ;
    s.cellX = Math.round(targetX / BEND_CELL_SIZE);
    s.cellZ = Math.round(targetZ / BEND_CELL_SIZE);
    s.cellKey = makeCellKey(s.cellX, s.cellZ);
    // Broadside 3/4 showcase angle so the full 55m silhouette sweeps across the viewport
    const showcaseYaw = headingYaw + Math.PI * 0.42;
    s.headingYaw = showcaseYaw;
    s.yaw = showcaseYaw;
    s.rollAngle = 0;
    s.phase = 'submerged_idle';
    s.domainAlpha = 1.0;
    s.domainRadius = s.maxDomainRadius;
    s.currentDepthOffset = 0;
    s.hazardEvaluated = false;

    const ok = this.enterBehavior(slotIdx, behavior, true);
    if (ok) {
      // Push immediate visual state so the first frame after clicking DEV reads clearly above ground
      const gY = getDreamHeight(s.worldX, s.worldZ);
      if (behavior === 'GRAVITY_SPYHOP') {
        s.behaviorTimer = s.behaviorDuration * 0.65;
        s.worldY = gY + 14.0;
        s.pitch = -1.2;
        this.spawnModeDroplets(slotIdx, s.worldX, gY + 1.5, s.worldZ, 28, 'spyhop');
      } else if (behavior === 'ZENITH_LOGGING') {
        s.behaviorTimer = s.behaviorDuration * 0.72;
        s.worldY = gY + 26.0;
        s.pitch = -1.42;
        this.spawnModeDroplets(slotIdx, s.worldX, gY + 10.0, s.worldZ, 32, 'suspended');
      } else if (behavior === 'FLUKE_INVERSION') {
        s.worldY = gY + 6.5;
        s.rollAngle = Math.PI;
        this.spawnModeDroplets(slotIdx, s.worldX, gY + 1.2, s.worldZ, 36, 'ring');
        this.pushEvent('gravity_pulse', s.worldX, s.worldZ, BEND_FLUKE_RING_RADIUS, s.variant);
      } else if (behavior === 'ROCHE_CORRAL') {
        s.worldY = gY + 9.5;
        s.orbitalAngle = showcaseYaw;
        this.spawnModeDroplets(slotIdx, s.worldX, gY + 3.0, s.worldZ, 40, 'vortex');
      } else if (behavior === 'TIDAL_LENS_SONG') {
        s.worldY = gY + 14.0;
        s.wingletFlare = 1.0;
        this.spawnModeDroplets(slotIdx, s.worldX, gY + 4.0, s.worldZ, 36, 'suspended');
        this.pushEvent('lens_song', s.worldX, s.worldZ, BEND_TIDAL_SONG_RADIUS, s.variant);
      } else if (behavior === 'SKY_ARC_GLIDE') {
        s.behaviorTimer = s.behaviorDuration * 0.85;
        s.worldY = gY + 16.0;
        s.pitch = -0.32;
        s.rollTimer = BEND_BARREL_ROLL_SEC;
        this.spawnModeDroplets(slotIdx, s.worldX, gY + 2.0, s.worldZ, 30, 'splash');
        this.pushEvent('sky_arc_launch', s.worldX, s.worldZ, BEND_SLIPSTREAM_RADIUS, s.variant);
      }
      this.initSpineStraight(s, originX, originZ);
    }
    return ok;
  }

  private ensureDebugBendNear(
    targetX: number,
    targetZ: number,
    originX: number,
    originZ: number,
    headingYaw: number
  ): number {
    let slotIdx = -1;
    let bestDist = 140.0;
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (!s.active) continue;
      const d = Math.hypot(s.worldX - targetX, s.worldZ - targetZ);
      if (d < bestDist) {
        bestDist = d;
        slotIdx = i;
      }
    }
    if (slotIdx < 0) {
      slotIdx = this.callOrSpawnBend(targetX, targetZ, originX, originZ, headingYaw).index;
    }
    this.slotSummoned[slotIdx] = 1;
    return slotIdx;
  }

  /** Transitions a Bend slot into a chosen behavior respecting the global Aerial/Breach Token. */
  enterBehavior(slotIdx: number, behavior: BendBehavior, forceToken = false): boolean {
    if (slotIdx < 0 || slotIdx >= BEND_ACTIVE_SLOTS) return false;
    const s = this.slots[slotIdx];
    if (!s.active) return false;

    const needsToken = behavior === 'SKY_ARC_GLIDE' || behavior === 'CORRECTIVE_BREACH';
    if (needsToken) {
      if (forceToken) {
        if (this.breachTokenSlot >= 0 && this.breachTokenSlot !== slotIdx) {
          const other = this.slots[this.breachTokenSlot];
          if (other.behavior === 'SKY_ARC_GLIDE') other.behavior = 'SERENE_ROAM';
        }
        this.breachTokenSlot = slotIdx;
      } else if (this.breachTokenSlot >= 0 && this.breachTokenSlot !== slotIdx) {
        return false;
      } else {
        this.breachTokenSlot = slotIdx;
      }
    } else if (this.breachTokenSlot === slotIdx && s.phase === 'submerged_idle') {
      this.breachTokenSlot = -1;
    }

    s.behavior = behavior;
    s.behaviorCommitment = 1.0;

    switch (behavior) {
      case 'SERENE_ROAM':
        s.behaviorDuration = 12.0 + this.rand() * 10.0;
        break;
      case 'CURIOUS_SHADOW':
        s.behaviorDuration = 10.0 + this.rand() * 6.0;
        break;
      case 'PLAYFUL_ROLL':
        s.behaviorDuration = 6.5;
        s.rollStarted = false;
        s.playfulPulseSent = false;
        break;
      case 'INTERCEPT_PEACE':
        s.behaviorDuration = 9.0;
        break;
      case 'WARNING_TREMOR':
        s.behaviorDuration = 4.2;
        this.pushEvent('warning_rumble', s.worldX, s.worldZ, s.domainRadius + 40.0, s.variant);
        break;
      case 'SKY_ARC_GLIDE':
        s.behaviorDuration =
          BEND_SKY_ARC_MIN_SEC + this.rand() * (BEND_SKY_ARC_MAX_SEC - BEND_SKY_ARC_MIN_SEC);
        s.rollTimer = BEND_BARREL_ROLL_SEC;
        s.rollDir = this.rand() < 0.5 ? 1 : -1;
        s.slipstreamDirX = Math.sin(s.headingYaw);
        s.slipstreamDirZ = Math.cos(s.headingYaw);
        break;
      case 'GRAVITY_SPYHOP':
        s.behaviorDuration = 9.5;
        break;
      case 'ZENITH_LOGGING':
        s.behaviorDuration = 14.0;
        break;
      case 'FLUKE_INVERSION':
        s.behaviorDuration = 8.5;
        break;
      case 'ROCHE_CORRAL':
        s.behaviorDuration = 12.5;
        s.orbitalAngle = s.yaw; // seed smoothly from current heading to eliminate entry yaw snap
        break;
      case 'TIDAL_LENS_SONG':
        s.behaviorDuration = 11.5;
        s.lensSongCooldown = 3.5;
        break;
      case 'CORRECTIVE_BREACH':
        s.behaviorDuration = BEND_BREACH_LOCK_SEC;
        this.pushEvent('warning_rumble', s.worldX, s.worldZ, s.domainRadius + 50.0, s.variant);
        return this.startBreachLock(slotIdx);
    }
    s.behaviorTimer = s.behaviorDuration;
    return true;
  }

  /** Evaluates the 6-drive Peacekeeper Softmax brain to pick the next behavior. */
  private chooseSoftmaxBehavior(slotIdx: number, distPlayer: number): BendBehavior {
    const s = this.slots[slotIdx];
    const d = s.drives;
    const mem = this.touchCellMemory(s.cellX, s.cellZ);
    const deferring = this.breachTokenSlot >= 0 && this.breachTokenSlot !== slotIdx;
    const playerNear = distPlayer <= s.domainRadius + 90.0;

    // Raw utility logits for all 12 candidate behaviors
    const sc = this.softmaxScores;
    sc[0] = 0.75 + d.serenity * 1.4; // SERENE_ROAM
    sc[1] = 0.25 + d.curiosity * 1.65 + mem.familiarity * 0.45 + (playerNear ? 0.5 : -0.6); // CURIOUS_SHADOW
    sc[2] = 0.15 + d.playfulness * 1.55 + mem.trust * 0.55; // PLAYFUL_ROLL
    sc[3] = 0.05 + d.vigilance * 1.25 + mem.hotspotHeat * 0.85; // INTERCEPT_PEACE
    sc[4] = 0.0 + d.irritation * 1.65 + d.vigilance * 0.55; // WARNING_TREMOR
    sc[5] = deferring ? -9.0 : 0.2 + d.playfulness * 1.35 + d.serenity * 0.6; // SKY_ARC_GLIDE
    sc[6] = 0.15 + d.curiosity * 1.35 + (playerNear ? 0.35 : -0.4); // GRAVITY_SPYHOP
    sc[7] = 0.20 + d.serenity * 1.30 + d.deference * 0.75; // ZENITH_LOGGING
    sc[8] = 0.10 + d.playfulness * 0.95 + d.vigilance * 0.90; // FLUKE_INVERSION
    sc[9] = 0.10 + d.curiosity * 0.90 + d.playfulness * 1.0; // ROCHE_CORRAL
    sc[10] = 0.12 + d.serenity * 1.15 + d.curiosity * 0.90 + mem.trust * 0.4; // TIDAL_LENS_SONG
    sc[11] =
      deferring || s.breachCount >= BEND_MAX_BREACHES_PER_SPAWN
        ? -9.0
        : -0.4 + d.irritation * 2.4 + mem.scoldCount * 0.35; // CORRECTIVE_BREACH

    // Temperature-scaled Softmax (T = 0.58 balances personality & variety)
    const invTemp = 1.0 / 0.58;
    let maxL = -Infinity;
    for (let i = 0; i < sc.length; i++) {
      if (sc[i] > maxL) maxL = sc[i];
    }
    let sum = 0;
    for (let i = 0; i < sc.length; i++) {
      const e = Math.exp((sc[i] - maxL) * invTemp);
      this.softmaxProbs[i] = e;
      sum += e;
    }
    const r = this.rand() * sum;
    let acc = 0;
    for (let i = 0; i < sc.length; i++) {
      acc += this.softmaxProbs[i];
      if (r <= acc) return SOFTMAX_CANDIDATES[i];
    }
    return 'SERENE_ROAM';
  }

  /** Deactivates all debug-summoned Bend slots cleanly. */
  clearSummoned(): number {
    let cleared = 0;
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      if (this.slotSummoned[i]) {
        this.slots[i].active = false;
        this.slotSummoned[i] = 0;
        if (this.breachTokenSlot === i) this.breachTokenSlot = -1;
        cleared++;
      }
    }
    return cleared;
  }

  /** Shifts all active Bend local caches and 8-node spines in lockstep with ±1000m origin shifts. */
  shiftOrigin(shiftX: number, shiftZ: number): void {
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (!s.active) continue;
      s.localX -= shiftX;
      s.localZ -= shiftZ;
      for (let k = 0; k < BEND_SPINE_NODES; k++) {
        const o = k * 4;
        s.spineLocal[o + 0] -= shiftX;
        s.spineLocal[o + 2] -= shiftZ;
      }
    }
  }

  /** Provokes nearby Shallow Breakers & raises vigilance/irritation when player acts loudly. */
  notifyPlayerActivity(worldX: number, worldZ: number, amount: number): void {
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (!s.active) continue;
      if (Math.hypot(worldX - s.worldX, worldZ - s.worldZ) <= s.domainRadius + 45.0) {
        s.agitation = Math.min(1.0, s.agitation + amount * s.volatility);
        s.drives.vigilance = clamp01(s.drives.vigilance + amount * 0.25);
        s.drives.irritation = clamp01(s.drives.irritation + amount * 0.22 * s.volatility);
        const mem = this.touchCellMemory(s.cellX, s.cellZ);
        mem.lastHotspotX = worldX;
        mem.lastHotspotZ = worldZ;
        mem.hotspotHeat = clamp01(mem.hotspotHeat + amount * 0.3);
      }
    }
  }

  /** Returns true if `(wx, wy, wz)` lies inside an active Bend `SKY_ARC_GLIDE` 18m slipstream tube. */
  isInsideSlipstream(wx: number, wy: number, wz: number): boolean {
    const r2 = BEND_SLIPSTREAM_RADIUS * BEND_SLIPSTREAM_RADIUS;
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (!s.active || s.behavior !== 'SKY_ARC_GLIDE') continue;
      const sl = s.spineWorld;
      for (let k = 0; k < BEND_SPINE_NODES; k++) {
        const o = k * 4;
        const dx = wx - sl[o + 0];
        const dy = wy - sl[o + 1];
        const dz = wz - sl[o + 2];
        if (dx * dx + dy * dy + dz * dz <= r2) return true;
      }
    }
    return false;
  }

  /**
   * Unified zero-allocation gravity field sampler shared by projectiles, player glides,
   * chasing hounds, skitters, and Bend's 48 instanced droplets.
   *
   * Writes `[gravityMultiplier, impulseX, impulseY, impulseZ]` into `outMod`.
   * Returns `true` if any Bend gravity behavior modified `(wx, wy, wz)`.
   */
  sampleBendGravityField(wx: number, wy: number, wz: number, outMod: Float32Array): boolean {
    let gMult = 1.0;
    let ix = 0.0;
    let iy = 0.0;
    let iz = 0.0;
    let affected = false;

    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (!s.active) continue;

      if (s.behavior === 'SKY_ARC_GLIDE') {
        // 18m Micro-Gravity Slipstream along all 8 spine nodes
        const r2 = BEND_SLIPSTREAM_RADIUS * BEND_SLIPSTREAM_RADIUS;
        let minD2 = Infinity;
        const sw = s.spineWorld;
        for (let k = 0; k < BEND_SPINE_NODES; k++) {
          const o = k * 4;
          const dx = wx - sw[o + 0];
          const dy = wy - sw[o + 1];
          const dz = wz - sw[o + 2];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < minD2) minD2 = d2;
        }
        if (minD2 <= r2) {
          gMult = Math.min(gMult, BEND_SLIPSTREAM_GRAV_MULT);
          const falloff = 1.0 - Math.sqrt(minD2) / BEND_SLIPSTREAM_RADIUS;
          const boost = BEND_SLIPSTREAM_TAILWIND_MPS * (0.4 + 0.6 * falloff);
          ix += s.slipstreamDirX * boost;
          iz += s.slipstreamDirZ * boost;
          affected = true;
        }
      } else if (s.behavior === 'GRAVITY_SPYHOP') {
        const dx = wx - s.worldX;
        const dz = wz - s.worldZ;
        const d = Math.hypot(dx, dz);
        if (d <= 32.0 && wy >= s.worldY - 22.0 && wy <= s.worldY + 34.0) {
          const f = 1.0 - d / 32.0;
          gMult = Math.min(gMult, 0.55 + (1.0 - f) * 0.45);
          iy += 4.5 * f;
          affected = true;
        }
      } else if (s.behavior === 'ZENITH_LOGGING') {
        const d = Math.hypot(wx - s.worldX, wz - s.worldZ);
        if (d <= BEND_ZENITH_SANCTUARY_RADIUS) {
          const f = 1.0 - d / BEND_ZENITH_SANCTUARY_RADIUS;
          gMult = Math.min(gMult, 0.62 + (1.0 - f) * 0.38);
          affected = true;
        }
      } else if (s.behavior === 'FLUKE_INVERSION') {
        const dx = wx - s.worldX;
        const dz = wz - s.worldZ;
        const d = Math.hypot(dx, dz);
        if (d <= BEND_FLUKE_RING_RADIUS && wy <= s.worldY + 26.0) {
          const f = 1.0 - d / BEND_FLUKE_RING_RADIUS;
          gMult = Math.min(gMult, 0.25 + (1.0 - f) * 0.75);
          iy += 12.0 * f;
          affected = true;
        }
      } else if (s.behavior === 'ROCHE_CORRAL') {
        const dx = wx - s.worldX;
        const dz = wz - s.worldZ;
        const d = Math.hypot(dx, dz);
        if (d <= BEND_ROCHE_RADIUS) {
          const invD = d > 0.01 ? 1.0 / d : 0.0;
          const f = 1.0 - d / BEND_ROCHE_RADIUS;
          const tangX = -dz * invD;
          const tangZ = dx * invD;
          gMult = Math.min(gMult, 0.40 + (1.0 - f) * 0.60);
          ix += (tangX * 8.5 - dx * invD * 2.2) * f;
          iz += (tangZ * 8.5 - dz * invD * 2.2) * f;
          iy += 6.2 * f;
          affected = true;
        }
      } else if (s.behavior === 'TIDAL_LENS_SONG') {
        const d = Math.hypot(wx - s.worldX, wz - s.worldZ);
        if (d <= BEND_TIDAL_SONG_RADIUS) {
          const f = 1.0 - d / BEND_TIDAL_SONG_RADIUS;
          const targetG = BEND_TIDAL_SONG_GRAV_MULT + (1.0 - f) * (1.0 - BEND_TIDAL_SONG_GRAV_MULT);
          gMult = Math.min(gMult, targetG);
          affected = true;
        }
      }
    }

    outMod[0] = gMult;
    outMod[1] = ix;
    outMod[2] = iy;
    outMod[3] = iz;
    return affected;
  }

  /** Returns true if `(wx, wz)` is within an active `ZENITH_LOGGING` 65m stillness sanctuary. */
  isInsideZenithSanctuary(wx: number, wz: number): boolean {
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (!s.active || s.behavior !== 'ZENITH_LOGGING') continue;
      if (Math.hypot(wx - s.worldX, wz - s.worldZ) <= BEND_ZENITH_SANCTUARY_RADIUS) return true;
    }
    return false;
  }

  /** Returns true if `(wx, wz)` sits inside an active `FLUKE_INVERSION` or `ROCHE_CORRAL` levitation zone. */
  isInsideLevitationRing(wx: number, wz: number): boolean {
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (!s.active) continue;
      if (s.behavior === 'FLUKE_INVERSION') {
        if (Math.hypot(wx - s.worldX, wz - s.worldZ) <= BEND_FLUKE_RING_RADIUS) return true;
      } else if (s.behavior === 'ROCHE_CORRAL') {
        if (Math.hypot(wx - s.worldX, wz - s.worldZ) <= BEND_ROCHE_RADIUS) return true;
      }
    }
    return false;
  }

  /** Initializes one Bend slot deterministically from a 1280m Void Cell index. */
  private initSlotFromCell(slot: BendSlot, cx: number, cz: number, originX: number, originZ: number): void {
    const key = makeCellKey(cx, cz);
    const isShallow = cellHash(cx, cz, 43) >= 0.6; // ~40% Shallow Breaker, ~60% Deep Glider
    const variant: BendVariant = isShallow ? 'shallow_breaker' : 'deep_glider';
    const centerX = cx * BEND_CELL_SIZE;
    const centerZ = cz * BEND_CELL_SIZE;
    const maxOff = BEND_CELL_HALF - BEND_CELL_INSET; // 440m
    const wx = centerX + (cellHash(cx, cz, 101) * 2.0 - 1.0) * (maxOff * 0.65);
    const wz = centerZ + (cellHash(cx, cz, 149) * 2.0 - 1.0) * (maxOff * 0.65);
    const heading = cellHash(cx, cz, 197) * TAU;
    const groundY = getDreamHeight(wx, wz);

    this.touchCellMemory(cx, cz);

    slot.active = true;
    slot.vanished = false;
    slot.cellX = cx;
    slot.cellZ = cz;
    slot.cellKey = key;
    slot.variant = variant;
    slot.phase = 'submerged_idle';
    slot.behavior = 'SERENE_ROAM';
    slot.behaviorDuration = 12.0 + cellHash(cx, cz, 389) * 10.0;
    slot.behaviorTimer = slot.behaviorDuration;
    slot.behaviorCommitment = 0.0;
    slot.drives.serenity = isShallow ? 0.45 : 0.72;
    slot.drives.curiosity = 0.35 + cellHash(cx, cz, 401) * 0.25;
    slot.drives.playfulness = 0.28 + cellHash(cx, cz, 409) * 0.32;
    slot.drives.vigilance = isShallow ? 0.42 : 0.25;
    slot.drives.irritation = 0.04;
    slot.drives.deference = 0.22;
    slot.rollAngle = 0;
    slot.rollDir = cellHash(cx, cz, 413) < 0.5 ? 1 : -1;
    slot.rollTimer = 0;
    slot.rollStarted = false;
    slot.playfulPulseSent = false;
    slot.tailPhase = cellHash(cx, cz, 419) * TAU;
    slot.undulateAmpCur = 0.35;
    slot.wingletFlare = 0;
    slot.coreGlow = 0;
    slot.slipstreamDirX = Math.sin(heading);
    slot.slipstreamDirZ = Math.cos(heading);
    slot.orbitalAngle = cellHash(cx, cz, 421) * TAU;
    slot.pulseEchoCooldown = 0;
    slot.rumbleCooldown = 0;
    slot.lensSongCooldown = 0;
    slot.dropletSpawnTimer = 0;

    slot.worldX = wx;
    slot.worldZ = wz;
    slot.localX = wx - originX;
    slot.localZ = wz - originZ;
    slot.baseDepth = isShallow
      ? 8.0 + cellHash(cx, cz, 233) * 3.0 // 8..11m
      : 16.0 + cellHash(cx, cz, 233) * 4.0; // 16..20m
    slot.currentDepthOffset = 0;
    slot.worldY = groundY - slot.baseDepth;
    slot.yaw = heading;
    slot.headingYaw = heading;
    slot.pitch = 0;
    slot.scale = isShallow ? 0.90 : 1.15;
    slot.maxDomainRadius = isShallow ? 85.0 : 110.0;
    slot.domainRadius = slot.maxDomainRadius;
    slot.domainAlpha = 1.0;
    slot.baseSpeed = isShallow
      ? 8.0 + cellHash(cx, cz, 271) * 1.0 // 8..9 m/s
      : 5.0 + cellHash(cx, cz, 271) * 1.0; // 5..6 m/s
    slot.turnRate = (cellHash(cx, cz, 311) * 2 - 1) * 0.14;
    slot.volatility = isShallow ? 0.85 : 0.25;
    slot.agitation = 0;
    slot.idleDuration = 22.0 + cellHash(cx, cz, 353) * 20.0; // 22..42s
    slot.phaseTimer = slot.idleDuration;
    slot.breachCount = 0;
    slot.shouldVanishAfterRoll = false;
    slot.crackleTimer = 0.4;
    slot.hazardEvaluated = false;

    this.initSpineStraight(slot, originX, originZ);
  }

  /** Keeps the 2 pre-allocated active Bend slots assigned to the 2 nearest populated 1280m cells. */
  private syncActiveSlots(playerWX: number, playerWZ: number, originX: number, originZ: number): void {
    const pcx = Math.round(playerWX / BEND_CELL_SIZE);
    const pcz = Math.round(playerWZ / BEND_CELL_SIZE);

    let bestKey1 = -1; let bestCX1 = 0; let bestCZ1 = 0; let bestD1 = Infinity;
    let bestKey2 = -1; let bestCX2 = 0; let bestCZ2 = 0; let bestD2 = Infinity;

    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        const cx = pcx + dx;
        const cz = pcz + dz;
        if (!isBendCellPopulated(cx, cz)) continue;
        const key = makeCellKey(cx, cz);
        if (this.vanishedCells.has(key)) continue;
        const d = Math.hypot(cx * BEND_CELL_SIZE - playerWX, cz * BEND_CELL_SIZE - playerWZ);
        if (d < bestD1) {
          bestD2 = bestD1; bestKey2 = bestKey1; bestCX2 = bestCX1; bestCZ2 = bestCZ1;
          bestD1 = d; bestKey1 = key; bestCX1 = cx; bestCZ1 = cz;
        } else if (d < bestD2) {
          bestD2 = d; bestKey2 = key; bestCX2 = cx; bestCZ2 = cz;
        }
      }
    }

    const wantedKeys = [bestKey1, bestKey2];
    const wantedCX = [bestCX1, bestCX2];
    const wantedCZ = [bestCZ1, bestCZ2];

    for (let w = 0; w < 2; w++) {
      const wk = wantedKeys[w];
      if (wk < 0) continue;
      let alreadyLoaded = false;
      for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
        if (this.slots[i].active && this.slots[i].cellKey === wk) {
          alreadyLoaded = true;
          break;
        }
      }
      if (alreadyLoaded) continue;
      // Assign to a free slot or one not in wantedKeys (never evict a debug-summoned Bend)
      let target = -1;
      for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
        const s = this.slots[i];
        if (this.slotSummoned[i]) continue;
        if (!s.active || (s.cellKey !== wantedKeys[0] && s.cellKey !== wantedKeys[1])) {
          target = i;
          break;
        }
      }
      if (target >= 0) {
        if (this.breachTokenSlot === target) this.breachTokenSlot = -1;
        this.initSlotFromCell(this.slots[target], wantedCX[w], wantedCZ[w], originX, originZ);
      }
    }

    // Release slots that fell out of nearest-2 neighborhood (preserve summoned Bends)
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (s.active && !this.slotSummoned[i] && s.cellKey !== wantedKeys[0] && s.cellKey !== wantedKeys[1]) {
        s.active = false;
        if (this.breachTokenSlot === i) this.breachTokenSlot = -1;
      }
    }
  }

  /** Spawns parabolic breach droplets (splash arc mode). */
  private spawnBreachDroplets(cx: number, cy: number, cz: number, count: number, burstSpeed: number): void {
    let spawned = 0;
    for (let i = 0; i < BEND_MAX_DROPLETS && spawned < count; i++) {
      const d = this.droplets[i];
      if (d.active && spawned < count - 8) continue;
      const ang = this.rand() * TAU;
      const rad = 2.0 + this.rand() * 14.0;
      const spd = (0.45 + this.rand() * 0.85) * burstSpeed;
      d.active = true;
      d.mode = 'splash';
      d.slotIndex = 0;
      d.worldX = cx + Math.cos(ang) * rad;
      d.worldY = cy + this.rand() * 2.5;
      d.worldZ = cz + Math.sin(ang) * rad;
      d.vx = Math.cos(ang) * spd;
      d.vy = 10.0 + this.rand() * 22.0;
      d.vz = Math.sin(ang) * spd;
      d.life = 0;
      d.maxLife = 1.2 + this.rand() * 1.4;
      d.scale = 0.6 + this.rand() * 1.3;
      spawned++;
    }
  }

  /** Spawns mode-specific gravity droplets tied to a Bend slot. */
  private spawnModeDroplets(
    slotIdx: number,
    cx: number,
    cy: number,
    cz: number,
    count: number,
    mode: BendDropletMode
  ): void {
    let spawned = 0;
    for (let i = 0; i < BEND_MAX_DROPLETS && spawned < count; i++) {
      const d = this.droplets[i];
      if (d.active && d.mode === mode && d.slotIndex === slotIdx) continue;
      const ang = this.rand() * TAU;
      const rad =
        mode === 'ring' ? 6.0 + this.rand() * 28.0 :
        mode === 'vortex' ? 10.0 + this.rand() * 34.0 :
        mode === 'suspended' ? 6.0 + this.rand() * 38.0 :
        mode === 'spyhop' ? 3.0 + this.rand() * 18.0 :
        2.0 + this.rand() * 14.0;
      d.active = true;
      d.mode = mode;
      d.slotIndex = slotIdx;
      d.orbitAngle = ang;
      d.orbitRadius = rad;
      d.orbitHeight = mode === 'suspended' ? 2.0 + this.rand() * 28.0 : 1.0 + this.rand() * 12.0;
      d.worldX = cx + Math.cos(ang) * rad;
      d.worldY = cy + (mode === 'suspended' ? this.rand() * 18.0 : this.rand() * 3.0);
      d.worldZ = cz + Math.sin(ang) * rad;
      d.vx = Math.cos(ang) * (mode === 'ring' ? 10.0 : mode === 'splash' ? 12.0 : 0.4);
      d.vy = mode === 'spyhop' ? 4.5 + this.rand() * 4.5 : mode === 'ring' ? 6.5 + this.rand() * 4.0 : 0.2;
      d.vz = Math.sin(ang) * (mode === 'ring' ? 10.0 : mode === 'splash' ? 12.0 : 0.4);
      d.life = 0;
      d.maxLife = mode === 'splash' ? 1.4 : 2.8 + this.rand() * 2.2;
      d.scale = mode === 'suspended' ? 0.5 + this.rand() * 0.9 : 0.65 + this.rand() * 1.15;
      spawned++;
    }
  }

  /** True if `(worldX, worldZ)` sits inside any active Bend glass domain (+ extra clearance pad). */
  isPointInsideBendDomain(worldX: number, worldZ: number, extraPad = 0): boolean {
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (!s.active || s.domainAlpha <= 0.1 || s.domainRadius <= 1.0) continue;
      const r = s.domainRadius + extraPad;
      const dx = worldX - s.worldX;
      const dz = worldZ - s.worldZ;
      if (dx * dx + dz * dz <= r * r) return true;
    }
    return false;
  }

  /** Returns the closest active Bend domain inside 240m for the single `uBendDomain` uniform. */
  getPrimaryDomainUniform(
    worldX: number,
    worldZ: number,
    originX: number,
    originZ: number,
    out: BendDomainUniformOut
  ): boolean {
    out.active = false;
    out.slotIndex = -1;
    out.alpha = 0;
    out.radius = 0;
    out.fractureProgress = 0;
    out.isBreachLock = false;

    let bestDist = BEND_SHADER_SWAP_DIST;
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (!s.active || s.domainRadius <= 0.5 || s.domainAlpha <= 0.01) continue;
      const d = Math.hypot(worldX - s.worldX, worldZ - s.worldZ) - s.domainRadius;
      if (d < bestDist) {
        bestDist = d;
        out.active = true;
        out.slotIndex = i;
        out.localX = (s.phase === 'breach_lock' ? s.crashWorldX : s.worldX) - originX;
        out.localZ = (s.phase === 'breach_lock' ? s.crashWorldZ : s.worldZ) - originZ;
        out.radius = s.domainRadius;
        out.alpha = s.domainAlpha;
        out.isBreachLock = s.phase === 'breach_lock' || s.behavior === 'WARNING_TREMOR';
        out.fractureProgress =
          s.phase === 'breach_lock'
            ? Math.max(0, Math.min(1, 1.0 - s.phaseTimer / BEND_BREACH_LOCK_SEC))
            : s.behavior === 'WARNING_TREMOR'
              ? 0.35
              : 0;
        out.variant = s.variant;
      }
    }
    return out.active;
  }

  /** Returns true if any active Bend is currently in `BREACH_LOCK` (silences ambient wind & scatters drifters). */
  isAnyBreachLockActive(): boolean {
    return (
      this.breachTokenSlot >= 0 &&
      this.slots[this.breachTokenSlot]?.active &&
      this.slots[this.breachTokenSlot]?.phase === 'breach_lock'
    );
  }

  /** Directly initiates BREACH_LOCK on a slot (used by gameplay triggers & unit tests). */
  startBreachLock(slotIdx: number): boolean {
    if (slotIdx < 0 || slotIdx >= BEND_ACTIVE_SLOTS) return false;
    const s = this.slots[slotIdx];
    if (!s.active || s.phase !== 'submerged_idle') return false;
    if (this.breachTokenSlot >= 0 && this.breachTokenSlot !== slotIdx) return false;
    if (s.breachCount >= BEND_MAX_BREACHES_PER_SPAWN) return false;

    this.breachTokenSlot = slotIdx;
    s.phase = 'breach_lock';
    s.behavior = 'CORRECTIVE_BREACH';
    s.phaseTimer = BEND_BREACH_LOCK_SEC;
    s.crackleTimer = 0.25;
    s.hazardEvaluated = false;
    s.crashWorldX = s.worldX + Math.sin(s.headingYaw) * 18.0;
    s.crashWorldZ = s.worldZ + Math.cos(s.headingYaw) * 18.0;
    s.crashGroundY = getDreamHeight(s.crashWorldX, s.crashWorldZ);
    s.launchStartX = s.worldX;
    s.launchStartZ = s.worldZ;
    s.launchStartY = s.crashGroundY - 14.0;
    this.pushEvent('breach_lock', s.crashWorldX, s.crashWorldZ, s.domainRadius, s.variant);
    if (s.rumbleCooldown <= 0) {
      s.rumbleCooldown = 3.5;
      this.pushEvent('warning_rumble', s.crashWorldX, s.crashWorldZ, s.domainRadius + 40.0, s.variant);
    }
    return true;
  }

  /** Ingests ecological stimuli from the shared zero-GC EcosystemBus into drives & memory. */
  private ingestBusStimuli(s: BendSlot, bus: EcosystemBus, dt: number): void {
    const pulse = bus.sumInfluence(s.worldX, s.worldZ, STIMULUS_MASK_PULSE);
    if (pulse > 0.05) {
      s.drives.curiosity = clamp01(s.drives.curiosity + pulse * dt * 0.65);
      s.drives.playfulness = clamp01(s.drives.playfulness + pulse * dt * 0.35);
      const mem = this.touchCellMemory(s.cellX, s.cellZ);
      mem.trust = clamp01(mem.trust + dt * 0.08);
      mem.familiarity = clamp01(mem.familiarity + dt * 0.12);
      if (s.pulseEchoCooldown <= 0 && s.phase === 'submerged_idle') {
        s.pulseEchoCooldown = 6.5;
        this.pushEvent('pulse_echo', s.worldX, s.worldZ, s.domainRadius + 60.0, s.variant);
        if (s.behavior === 'SERENE_ROAM') {
          s.behavior = 'CURIOUS_SHADOW';
          s.behaviorTimer = 9.0;
        }
      }
    }

    const loud = bus.sumInfluence(s.worldX, s.worldZ, STIMULUS_MASK_GUNSHOT | STIMULUS_MASK_HOWL | STIMULUS_MASK_BEAM);
    if (loud > 0.05) {
      s.drives.vigilance = clamp01(s.drives.vigilance + loud * dt * 0.45);
      s.drives.irritation = clamp01(s.drives.irritation + loud * dt * 0.25 * s.volatility);
      s.agitation = clamp01(s.agitation + loud * dt * 0.25 * s.volatility);
      const mem = this.touchCellMemory(s.cellX, s.cellZ);
      mem.hotspotHeat = clamp01(mem.hotspotHeat + loud * dt * 0.2);
    }

    const calm = bus.sumInfluence(s.worldX, s.worldZ, STIMULUS_MASK_SANCTUARY);
    if (calm > 0.05) {
      s.drives.serenity = clamp01(s.drives.serenity + calm * dt * 0.35);
      s.drives.deference = clamp01(s.drives.deference + calm * dt * 0.30);
      s.drives.irritation = clamp01(s.drives.irritation - calm * dt * 0.35);
    }
  }

  /** Computes inward cell-inset + pairwise >= 400m repulsion steering vector. */
  private steerWithinCellAndRepulse(
    slotIdx: number,
    baseSteerX: number,
    baseSteerZ: number,
    out: [number, number]
  ): void {
    const s = this.slots[slotIdx];
    const cellCX = s.cellX * BEND_CELL_SIZE;
    const cellCZ = s.cellZ * BEND_CELL_SIZE;
    const relX = s.worldX - cellCX;
    const relZ = s.worldZ - cellCZ;
    const softLimit = BEND_CELL_HALF - BEND_SOFT_TURN_START; // 360m
    let steerX = baseSteerX;
    let steerZ = baseSteerZ;

    if (Math.abs(relX) > softLimit) {
      steerX += (relX > 0 ? -1 : 1) * ((Math.abs(relX) - softLimit) / 140.0) * 1.4;
    }
    if (Math.abs(relZ) > softLimit) {
      steerZ += (relZ > 0 ? -1 : 1) * ((Math.abs(relZ) - softLimit) / 140.0) * 1.4;
    }

    for (let j = 0; j < BEND_ACTIVE_SLOTS; j++) {
      if (j === slotIdx) continue;
      const o = this.slots[j];
      if (!o.active) continue;
      const rx = s.worldX - o.worldX;
      const rz = s.worldZ - o.worldZ;
      const rd = Math.hypot(rx, rz);
      if (rd > 0.01 && rd < BEND_PAIR_REPULSION_DIST) {
        const w = ((BEND_PAIR_REPULSION_DIST - rd) / BEND_PAIR_REPULSION_DIST) * 3.0;
        steerX += (rx / rd) * w;
        steerZ += (rz / rd) * w;
      }
    }
    out[0] = steerX;
    out[1] = steerZ;
  }

  private readonly steerScratch: [number, number] = [0, 1];

  update(dt: number, ctx: BendPlayerContext): void {
    this.time += dt;
    if (this.crashMonoFlash > 0) this.crashMonoFlash = Math.max(0, this.crashMonoFlash - dt * 2.8);
    if (this.playerStunTimer > 0) this.playerStunTimer = Math.max(0, this.playerStunTimer - dt);

    this.syncActiveSlots(ctx.worldX, ctx.worldZ, ctx.originOffsetX, ctx.originOffsetZ);

    // Release Aerial/Breach token if holder deactivated or returned to calm submerged idle
    if (this.breachTokenSlot >= 0) {
      const h = this.slots[this.breachTokenSlot];
      if (
        !h.active ||
        (h.phase === 'submerged_idle' && h.behavior !== 'SKY_ARC_GLIDE') ||
        h.phase === 'post_crash_roll'
      ) {
        this.breachTokenSlot = -1;
      }
    }

    // 1. Update each active Bend slot (max 2)
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (!s.active) continue;

      if (s.pulseEchoCooldown > 0) s.pulseEchoCooldown = Math.max(0, s.pulseEchoCooldown - dt);
      if (s.rumbleCooldown > 0) s.rumbleCooldown = Math.max(0, s.rumbleCooldown - dt);
      if (s.lensSongCooldown > 0) s.lensSongCooldown = Math.max(0, s.lensSongCooldown - dt);
      if (s.dropletSpawnTimer > 0) s.dropletSpawnTimer = Math.max(0, s.dropletSpawnTimer - dt);

      if (ctx.bus) {
        this.ingestBusStimuli(s, ctx.bus, dt);
      }

      // Passive drive relaxation
      const d = s.drives;
      d.serenity += (0.62 - d.serenity) * Math.min(1, dt * 0.05);
      d.curiosity += (0.35 - d.curiosity) * Math.min(1, dt * 0.04);
      d.playfulness += (0.30 - d.playfulness) * Math.min(1, dt * 0.04);
      d.vigilance += (0.25 - d.vigilance) * Math.min(1, dt * 0.06);
      d.irritation = Math.max(0.02, d.irritation - dt * 0.035);
      d.deference += (0.22 - d.deference) * Math.min(1, dt * 0.04);

      // Visual shader feedback targets (core sodium-orange glow & porcelain winglet flare)
      const targetCoreGlow =
        s.phase === 'breach_lock' || s.phase === 'impact_crash' ? 1.0 :
        s.behavior === 'WARNING_TREMOR' ? 0.85 :
        s.behavior === 'TIDAL_LENS_SONG' ? 0.65 :
        clamp01(d.irritation * 0.85 + s.agitation * 0.35);
      s.coreGlow += (targetCoreGlow - s.coreGlow) * (1.0 - Math.exp(-3.2 * dt));

      const targetFlare =
        s.rollTimer > 0 ? 1.0 :
        s.phase === 'breach_lock' || s.behavior === 'WARNING_TREMOR' ? 0.92 :
        s.behavior === 'TIDAL_LENS_SONG' || s.behavior === 'FLUKE_INVERSION' ? 0.8 :
        0.1;
      s.wingletFlare += (targetFlare - s.wingletFlare) * (1.0 - Math.exp(-4.5 * dt));

      // Continuous unwrapped roll integration & upright/inverted settle (zero ±PI wrap snap)
      if (s.rollTimer > 0) {
        s.rollTimer = Math.max(0, s.rollTimer - dt);
        s.rollAngle += (s.rollDir * TAU / BEND_BARREL_ROLL_SEC) * dt;
      } else if (s.behavior === 'FLUKE_INVERSION') {
        const nearestInverted = Math.round((s.rollAngle - Math.PI) / TAU) * TAU + Math.PI;
        s.rollAngle += (nearestInverted - s.rollAngle) * (1.0 - Math.exp(-3.2 * dt));
      } else {
        const nearestUpright = Math.round(s.rollAngle / TAU) * TAU;
        s.rollAngle += (nearestUpright - s.rollAngle) * (1.0 - Math.exp(-5.0 * dt));
      }

      const deferringToNeighbor = this.breachTokenSlot >= 0 && this.breachTokenSlot !== i;

      if (s.phase === 'submerged_idle') {
        s.agitation = Math.max(0, s.agitation - dt * 0.08);
        const targetDepthOff = deferringToNeighbor ? -28.0 : 0.0;
        s.currentDepthOffset += (targetDepthOff - s.currentDepthOffset) * Math.min(1, dt * 1.4);
        const targetAlpha = deferringToNeighbor ? 0.35 : 1.0;
        s.domainAlpha += (targetAlpha - s.domainAlpha) * Math.min(1, dt * 2.0);
        s.domainRadius += (s.maxDomainRadius - s.domainRadius) * Math.min(1, dt * 1.2);

        const cellCX = s.cellX * BEND_CELL_SIZE;
        const cellCZ = s.cellZ * BEND_CELL_SIZE;
        const maxHard = BEND_CELL_HALF - BEND_CELL_INSET; // 440m
        const distPlayer = Math.hypot(ctx.worldX - s.worldX, ctx.worldZ - s.worldZ);
        const groundHere = getDreamHeight(s.worldX, s.worldZ);

        // Behavior-specific motion & gravity spectacle
        if (s.behavior === 'SKY_ARC_GLIDE') {
          s.behaviorTimer -= dt;
          s.behaviorCommitment = Math.max(0, s.behaviorTimer / Math.max(0.1, s.behaviorDuration));
          const u = 1.0 - Math.max(0, s.behaviorTimer / Math.max(0.1, s.behaviorDuration));

          this.steerWithinCellAndRepulse(
            i,
            Math.sin(s.headingYaw) + Math.sin(this.time * 0.45) * 0.35,
            Math.cos(s.headingYaw) + Math.cos(this.time * 0.35) * 0.35,
            this.steerScratch
          );
          const desiredYaw = Math.atan2(this.steerScratch[0], this.steerScratch[1]);
          s.headingYaw += wrapAnglePi(desiredYaw - s.headingYaw) * (1.0 - Math.exp(-0.9 * dt));
          s.slipstreamDirX = Math.sin(s.headingYaw);
          s.slipstreamDirZ = Math.cos(s.headingYaw);

          const moveStep = BEND_SKY_ARC_SPEED * dt;
          s.worldX = Math.max(cellCX - maxHard, Math.min(cellCX + maxHard, s.worldX + s.slipstreamDirX * moveStep));
          s.worldZ = Math.max(cellCZ - maxHard, Math.min(cellCZ + maxHard, s.worldZ + s.slipstreamDirZ * moveStep));

          // Sweeping aerial arch peaking at +38m, descending smoothly at end
          const arch = Math.sin(u * Math.PI);
          const targetY = getDreamHeight(s.worldX, s.worldZ) - 4.0 + arch * 42.0;
          BendDomainManager.dampY(s, targetY, dt, 3.5, 18.0);
          BendDomainManager.dampPitch(s, -Math.cos(u * Math.PI) * 0.42, dt, 3.6, 1.4);
          BendDomainManager.dampYaw(s, s.headingYaw, dt, 3.8, 1.8);

          if (s.dropletSpawnTimer <= 0) {
            s.dropletSpawnTimer = 0.25;
            this.spawnModeDroplets(i, s.worldX, s.worldY, s.worldZ, 3, 'splash');
          }
          if (s.behaviorTimer <= 0) {
            if (this.breachTokenSlot === i) this.breachTokenSlot = -1;
            this.enterBehavior(i, 'SERENE_ROAM');
          }
        } else if (s.behavior === 'GRAVITY_SPYHOP') {
          s.behaviorTimer -= dt;
          const u = 1.0 - Math.max(0, s.behaviorTimer / Math.max(0.1, s.behaviorDuration));
          const lift = Math.sin(u * Math.PI);
          BendDomainManager.dampY(s, groundHere - 8.0 + lift * 26.0, dt, 3.8, 16.0);
          BendDomainManager.dampPitch(s, -1.25 * lift, dt, 4.0, 1.8);
          BendDomainManager.dampYaw(s, s.yaw + dt * 0.25, dt, 6.0, 1.8);
          if (s.dropletSpawnTimer <= 0) {
            s.dropletSpawnTimer = 0.35;
            this.spawnModeDroplets(i, s.worldX, groundHere + 1.0, s.worldZ, 4, 'spyhop');
          }
          if (s.behaviorTimer <= 0) this.enterBehavior(i, 'SERENE_ROAM');
        } else if (s.behavior === 'ZENITH_LOGGING') {
          s.behaviorTimer -= dt;
          const u = 1.0 - Math.max(0, s.behaviorTimer / Math.max(0.1, s.behaviorDuration));
          const hover =
            Math.sin(Math.min(1, u * 4.0) * Math.PI * 0.5) *
            Math.sin(Math.min(1, (1 - u) * 4.0) * Math.PI * 0.5);
          BendDomainManager.dampY(s, groundHere - 6.0 + hover * 34.0, dt, 3.2, 16.0);
          BendDomainManager.dampPitch(s, -1.42 * hover, dt, 3.5, 1.8);
          BendDomainManager.dampYaw(s, s.yaw + dt * 0.08, dt, 6.0, 1.8);
          if (s.dropletSpawnTimer <= 0) {
            s.dropletSpawnTimer = 0.45;
            this.spawnModeDroplets(i, s.worldX, groundHere + 4.0, s.worldZ, 3, 'suspended');
          }
          if (s.behaviorTimer <= 0) this.enterBehavior(i, 'SERENE_ROAM');
        } else if (s.behavior === 'FLUKE_INVERSION') {
          s.behaviorTimer -= dt;
          BendDomainManager.dampY(s, groundHere + 4.0 + Math.sin(this.time * 1.4) * 3.0, dt, 3.5, 16.0);
          BendDomainManager.dampPitch(s, 0.28 * Math.sin(this.time * 1.8), dt, 4.0, 1.8);
          BendDomainManager.dampYaw(s, s.yaw + dt * 0.55, dt, 6.0, 1.8);
          if (s.dropletSpawnTimer <= 0) {
            s.dropletSpawnTimer = 0.30;
            this.spawnModeDroplets(i, s.worldX, groundHere + 1.0, s.worldZ, 5, 'ring');
          }
          if (s.behaviorTimer <= 0) this.enterBehavior(i, 'SERENE_ROAM');
        } else if (s.behavior === 'ROCHE_CORRAL') {
          s.behaviorTimer -= dt;
          s.orbitalAngle += dt * 0.72;
          const orbitSpeed = 12.0 * dt;
          const dx = Math.sin(s.orbitalAngle) * orbitSpeed;
          const dz = Math.cos(s.orbitalAngle) * orbitSpeed;
          s.worldX = Math.max(cellCX - maxHard, Math.min(cellCX + maxHard, s.worldX + dx));
          s.worldZ = Math.max(cellCZ - maxHard, Math.min(cellCZ + maxHard, s.worldZ + dz));
          s.headingYaw = s.orbitalAngle;
          BendDomainManager.dampYaw(s, s.orbitalAngle, dt, 4.0, 1.8);
          BendDomainManager.dampY(s, groundHere + 6.5 + Math.sin(this.time * 1.6) * 2.5, dt, 3.5, 16.0);
          BendDomainManager.dampPitch(s, -0.18, dt, 4.0, 1.8);
          if (s.dropletSpawnTimer <= 0) {
            s.dropletSpawnTimer = 0.28;
            this.spawnModeDroplets(i, s.worldX, groundHere + 2.5, s.worldZ, 5, 'vortex');
          }
          if (s.behaviorTimer <= 0) this.enterBehavior(i, 'SERENE_ROAM');
        } else if (s.behavior === 'TIDAL_LENS_SONG') {
          s.behaviorTimer -= dt;
          BendDomainManager.dampY(s, groundHere + 12.0 + Math.sin(this.time * 0.9) * 3.0, dt, 3.2, 16.0);
          BendDomainManager.dampPitch(s, Math.sin(this.time * 0.8) * 0.16, dt, 3.8, 1.8);
          BendDomainManager.dampYaw(s, s.yaw + dt * 0.18, dt, 6.0, 1.8);
          if (s.lensSongCooldown <= 0) {
            s.lensSongCooldown = 3.8;
            this.pushEvent('lens_song', s.worldX, s.worldZ, BEND_TIDAL_SONG_RADIUS, s.variant);
          }
          if (s.dropletSpawnTimer <= 0) {
            s.dropletSpawnTimer = 0.35;
            this.spawnModeDroplets(i, s.worldX, groundHere + 3.0, s.worldZ, 4, 'suspended');
          }
          if (s.behaviorTimer <= 0) this.enterBehavior(i, 'SERENE_ROAM');
        } else {
          // Submerged calm patrol (SERENE_ROAM / CURIOUS_SHADOW / 3-stage PLAYFUL_ROLL / INTERCEPT_PEACE / WARNING_TREMOR)
          s.behaviorTimer -= dt;
          s.behaviorCommitment = Math.max(0, s.behaviorTimer / Math.max(0.1, s.behaviorDuration));

          let baseX = Math.sin(s.headingYaw);
          let baseZ = Math.cos(s.headingYaw);
          let speedScale = 1.0;
          let targetDepth = getDreamHeight(s.worldX, s.worldZ) - s.baseDepth + s.currentDepthOffset;
          let targetPitch = Math.sin(this.time * 0.55 + i) * 0.05;

          if (s.behavior === 'CURIOUS_SHADOW' && distPlayer < s.domainRadius + 120.0) {
            baseX += (ctx.worldX - s.worldX) * 0.015;
            baseZ += (ctx.worldZ - s.worldZ) * 0.015;
            targetDepth += 4.5;
            targetPitch = -0.22 + Math.sin(this.time * 0.65) * 0.04;
            speedScale = 1.12;
          } else if (s.behavior === 'PLAYFUL_ROLL') {
            // 3-stage 6.5s arc: 0–1.5s buoyant rise & carve, 1.5–4.3s 360° roll + updraft ripple, 4.3–6.5s settle
            const elapsed = Math.max(0, s.behaviorDuration - s.behaviorTimer);
            const carveYaw = s.headingYaw + Math.sin(elapsed * 0.9) * 0.38;
            baseX = Math.sin(carveYaw);
            baseZ = Math.cos(carveYaw);
            if (elapsed < 1.5) {
              const p = elapsed / 1.5;
              targetDepth = groundHere - s.baseDepth + (s.baseDepth - 4.2) * p;
              targetPitch = -0.24 * (1.0 - p * 0.4);
              speedScale = 1.25;
            } else if (elapsed < 4.3) {
              targetDepth = groundHere - 4.2;
              targetPitch = 0.0;
              speedScale = 1.25;
              if (!s.rollStarted) {
                s.rollStarted = true;
                s.rollTimer = BEND_BARREL_ROLL_SEC;
                s.rollDir = this.rand() < 0.5 ? 1 : -1;
              }
              if (!s.playfulPulseSent && elapsed >= 2.9) {
                s.playfulPulseSent = true;
                this.spawnModeDroplets(i, s.worldX, groundHere + 0.8, s.worldZ, 18, 'ring');
                this.pushEvent('gravity_pulse', s.worldX, s.worldZ, BEND_FLUKE_RING_RADIUS * 0.75, s.variant);
              }
            } else {
              const p = Math.min(1, (elapsed - 4.3) / 2.2);
              targetDepth = groundHere - 4.2 - (s.baseDepth - 4.2) * p;
              targetPitch = 0.16 * (1.0 - p);
              speedScale = 1.0 + 0.25 * (1.0 - p);
            }
          } else if (s.behavior === 'INTERCEPT_PEACE') {
            const mem = this.touchCellMemory(s.cellX, s.cellZ);
            baseX += (mem.lastHotspotX - s.worldX) * 0.012;
            baseZ += (mem.lastHotspotZ - s.worldZ) * 0.012;
          } else if (s.behavior === 'WARNING_TREMOR') {
            speedScale = 1.35;
          }

          this.steerWithinCellAndRepulse(i, baseX, baseZ, this.steerScratch);
          const desiredYaw =
            Math.atan2(this.steerScratch[0], this.steerScratch[1]) +
            Math.sin(this.time * 0.17 + i * 2.1) * 0.18;
          s.headingYaw += wrapAnglePi(desiredYaw - s.headingYaw) * (1.0 - Math.exp(-1.15 * dt));

          const moveStep = s.baseSpeed * speedScale * dt;
          s.worldX = Math.max(cellCX - maxHard, Math.min(cellCX + maxHard, s.worldX + Math.sin(s.headingYaw) * moveStep));
          s.worldZ = Math.max(cellCZ - maxHard, Math.min(cellCZ + maxHard, s.worldZ + Math.cos(s.headingYaw) * moveStep));

          BendDomainManager.dampY(s, targetDepth + Math.sin(this.time * 0.65 + i) * 0.9, dt, 3.5, 16.0);
          BendDomainManager.dampYaw(s, s.headingYaw, dt, 3.8, 1.8);
          BendDomainManager.dampPitch(s, targetPitch, dt, 4.0, 1.8);

          if (s.behaviorTimer <= 0 && !deferringToNeighbor && distPlayer <= s.domainRadius + 160.0) {
            const nextBeh = this.chooseSoftmaxBehavior(i, distPlayer);
            if (nextBeh === 'CORRECTIVE_BREACH') {
              this.startBreachLock(i);
            } else {
              this.enterBehavior(i, nextBeh, false);
            }
          }
        }

        // Provocation / natural breach countdown (strictly within 260m of player & holding token)
        if (s.phase === 'submerged_idle' && s.behavior !== 'SKY_ARC_GLIDE') {
          if (ctx.isSprinting && distPlayer <= s.domainRadius + 20.0) {
            s.agitation = Math.min(1.0, s.agitation + dt * 0.22 * s.volatility);
          }
          s.phaseTimer -= dt * (1.0 + s.agitation * 2.2);
          if (
            s.phaseTimer <= 0 &&
            !deferringToNeighbor &&
            distPlayer <= s.domainRadius + 110.0 &&
            s.breachCount < BEND_MAX_BREACHES_PER_SPAWN
          ) {
            this.startBreachLock(i);
          } else if (s.phaseTimer <= 0) {
            s.phaseTimer = 10.0;
          }
        }
      } else if (s.phase === 'breach_lock') {
        s.phaseTimer -= dt;
        s.crackleTimer -= dt;
        if (s.crackleTimer <= 0) {
          s.crackleTimer = 0.22 + (s.phaseTimer / BEND_BREACH_LOCK_SEC) * 0.32;
          this.pushEvent('glass_crackle', s.crashWorldX, s.crashWorldZ, s.domainRadius, s.variant);
        }
        const prog = 1.0 - Math.max(0, s.phaseTimer / BEND_BREACH_LOCK_SEC);
        const targetY = s.crashGroundY - s.baseDepth + prog * (s.baseDepth - 12.0);
        BendDomainManager.dampY(s, targetY, dt, 4.5, 22.0);
        // Smoothly pitch nose upward during final 1.0s before airborne_arc launch
        const preLaunchPitch = s.phaseTimer <= 1.0 ? -1.10 * (1.0 - s.phaseTimer) : -0.25 * prog;
        BendDomainManager.dampPitch(s, preLaunchPitch, dt, 4.2, 1.8);
        BendDomainManager.dampYaw(
          s,
          Math.atan2(s.crashWorldX - s.worldX, s.crashWorldZ - s.worldZ),
          dt,
          4.0,
          1.8
        );

        if (s.phaseTimer <= 0) {
          s.phase = 'airborne_arc';
          s.phaseTimer = BEND_AIRBORNE_ARC_SEC;
          s.launchStartX = s.worldX;
          s.launchStartZ = s.worldZ;
          s.launchStartY = s.worldY;
          this.spawnBreachDroplets(s.crashWorldX, s.crashGroundY + 1.2, s.crashWorldZ, 32, 16.0);
          this.pushEvent('airborne_launch', s.crashWorldX, s.crashWorldZ, s.domainRadius, s.variant);
        }
      } else if (s.phase === 'airborne_arc') {
        s.phaseTimer -= dt;
        const u = Math.max(0, Math.min(1, 1.0 - s.phaseTimer / BEND_AIRBORNE_ARC_SEC));
        // Heavy parabolic arc: y = -14m -> +40m -> 0m (peak at u = 0.5)
        const arcHeight = 4.0 * u * (1.0 - u) * 54.0 - 14.0 * (1.0 - u) - 4.0 * u;
        s.worldX = s.launchStartX + (s.crashWorldX - s.launchStartX) * u;
        s.worldZ = s.launchStartZ + (s.crashWorldZ - s.launchStartZ) * u;
        BendDomainManager.dampY(s, s.crashGroundY + arcHeight, dt, 10.0, 28.0);
        // Continuous velocity-tangent pitch (no -56° launch or -50° impact snaps)
        const vy = (4.0 * (1.0 - 2.0 * u) * 54.0 + 10.0) / BEND_AIRBORNE_ARC_SEC;
        const hSpeed = Math.max(
          4.0,
          Math.hypot(s.crashWorldX - s.launchStartX, s.crashWorldZ - s.launchStartZ) / BEND_AIRBORNE_ARC_SEC
        );
        BendDomainManager.dampPitch(s, Math.atan2(-vy, hSpeed), dt, 5.0, 1.8);
        BendDomainManager.dampYaw(
          s,
          Math.atan2(s.crashWorldX - s.launchStartX, s.crashWorldZ - s.launchStartZ),
          dt,
          5.0,
          1.8
        );

        if (s.phaseTimer <= 0) {
          s.phase = 'impact_crash';
          s.phaseTimer = BEND_IMPACT_CRASH_SEC;
          s.hazardEvaluated = false;
          this.crashMonoFlash = 1.0;
          this.spawnBreachDroplets(s.crashWorldX, s.crashGroundY + 1.5, s.crashWorldZ, 48, 26.0);
          this.pushEvent('impact_crash', s.crashWorldX, s.crashWorldZ, BEND_OUTER_WAKE_RADIUS, s.variant);
          this.evaluateCrashHazards(s, ctx);
        }
      } else if (s.phase === 'impact_crash') {
        s.phaseTimer -= dt;
        const u = 1.0 - Math.max(0, s.phaseTimer / BEND_IMPACT_CRASH_SEC);
        BendDomainManager.dampY(s, s.crashGroundY - u * s.baseDepth * 1.15, dt, 4.5, 28.0);
        BendDomainManager.dampPitch(s, 0.45 * (1.0 - u), dt, 3.8, 1.8);

        if (s.phaseTimer <= 0) {
          s.breachCount++;
          s.phase = 'post_crash_roll';
          s.phaseTimer = BEND_POST_CRASH_FADE_SEC;
          s.shouldVanishAfterRoll =
            s.breachCount >= BEND_MAX_BREACHES_PER_SPAWN || this.rand() < 0.6;
          if (s.shouldVanishAfterRoll) {
            this.pushEvent('spawn_rim_loot', s.crashWorldX, s.crashWorldZ, 18.0, s.variant);
          }
          if (this.breachTokenSlot === i) this.breachTokenSlot = -1;
        }
      } else if (s.phase === 'post_crash_roll') {
        s.phaseTimer -= dt;
        if (s.shouldVanishAfterRoll) {
          const frac = Math.max(0, s.phaseTimer / BEND_POST_CRASH_FADE_SEC);
          s.domainRadius = s.maxDomainRadius * frac;
          s.domainAlpha = frac;
          BendDomainManager.dampY(s, s.crashGroundY - s.baseDepth - (1.0 - frac) * 35.0, dt, 4.0, 20.0);
          if (s.phaseTimer <= 0) {
            s.vanished = true;
            s.active = false;
            this.vanishedCells.add(s.cellKey);
          }
        } else if (s.phaseTimer <= 0) {
          s.phase = 'submerged_idle';
          s.behavior = 'SERENE_ROAM';
          s.phaseTimer = 24.0 + this.rand() * 18.0;
          s.agitation = 0;
          s.domainRadius = s.maxDomainRadius;
          s.domainAlpha = 1.0;
        }
      }

      // Update 8-node spine in lockstep with origin offset
      this.updateSpine(s, dt, ctx.originOffsetX, ctx.originOffsetZ);
    }

    // 2. Step 48 instanced droplets across all 5 visual modes (zero GC)
    let dc = 0;
    for (let i = 0; i < BEND_MAX_DROPLETS; i++) {
      const d = this.droplets[i];
      if (!d.active) continue;
      d.life += dt;
      if (d.life >= d.maxLife) {
        d.active = false;
        continue;
      }

      const owner = this.slots[d.slotIndex];
      if (d.mode === 'vortex' && owner && owner.active) {
        d.orbitAngle += dt * 1.65;
        d.orbitHeight += dt * 3.8;
        d.worldX = owner.worldX + Math.cos(d.orbitAngle) * d.orbitRadius;
        d.worldZ = owner.worldZ + Math.sin(d.orbitAngle) * d.orbitRadius;
        d.worldY = getDreamHeight(owner.worldX, owner.worldZ) + d.orbitHeight;
      } else if (d.mode === 'suspended') {
        d.worldY += Math.sin(this.time * 1.2 + i) * 0.45 * dt;
        d.worldX += Math.cos(this.time * 0.5 + i) * 0.25 * dt;
      } else if (d.mode === 'spyhop') {
        d.vy = Math.min(9.0, d.vy + 2.2 * dt); // upward gravity drift
        d.worldX += d.vx * dt;
        d.worldY += d.vy * dt;
        d.worldZ += d.vz * dt;
      } else if (d.mode === 'ring') {
        d.vy -= 4.5 * dt; // soft floaty ring arc
        d.worldX += d.vx * dt;
        d.worldY += d.vy * dt;
        d.worldZ += d.vz * dt;
      } else {
        // Default parabolic splash arc
        d.vy -= 26.0 * dt;
        d.worldX += d.vx * dt;
        d.worldY += d.vy * dt;
        d.worldZ += d.vz * dt;
      }

      const o = dc * BEND_DROPLET_FLOATS;
      const frac = d.life / d.maxLife;
      const fade = d.mode === 'suspended' ? Math.sin(frac * Math.PI) : 1.0 - frac;
      this.dropletInstanceData[o + 0] = d.worldX - ctx.originOffsetX;
      this.dropletInstanceData[o + 1] = d.worldY;
      this.dropletInstanceData[o + 2] = d.worldZ - ctx.originOffsetZ;
      this.dropletInstanceData[o + 3] = d.scale * Math.max(0.05, fade);
      dc++;
    }
    this.activeDropletCount = dc;

    // 3. Refresh local coords against origin offset every frame
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = this.slots[i];
      if (!s.active) continue;
      s.localX = s.worldX - ctx.originOffsetX;
      s.localZ = s.worldZ - ctx.originOffsetZ;
    }
  }

  /** Evaluates the 3 concentric crash hazard zones (only affects targets < 16m above local ground). */
  private evaluateCrashHazards(s: BendSlot, ctx: BendPlayerContext): void {
    if (s.hazardEvaluated) return;
    s.hazardEvaluated = true;

    const altAboveGround = ctx.worldY - ctx.localGroundY;
    if (altAboveGround >= BEND_HAZARD_MAX_ALT) return;

    const dx = ctx.worldX - s.crashWorldX;
    const dz = ctx.worldZ - s.crashWorldZ;
    const dist = Math.hypot(dx, dz) || 0.001;
    const dirX = dx / dist;
    const dirZ = dz / dist;

    if (dist <= BEND_CORE_CRUSH_RADIUS) {
      this.pushEvent('core_crush', s.crashWorldX, s.crashWorldZ, BEND_CORE_CRUSH_RADIUS, s.variant, dirX, dirZ);
    } else if (dist <= BEND_MID_SHOCK_RADIUS) {
      this.playerStunTimer = BEND_MID_STUN_SEC;
      this.pushEvent('mid_shockwave', s.crashWorldX, s.crashWorldZ, BEND_MID_SHOCK_RADIUS, s.variant, dirX, dirZ);
    } else if (dist <= BEND_OUTER_WAKE_RADIUS) {
      this.pushEvent('outer_wake', s.crashWorldX, s.crashWorldZ, BEND_OUTER_WAKE_RADIUS, s.variant, dirX, dirZ);
    }
  }
}
