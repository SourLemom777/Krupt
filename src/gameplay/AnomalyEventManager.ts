/**
 * Pure, unit-testable Phase 4 Uncanny Random Events state machine.
 *
 * Guarantees:
 * - Single-slot exclusivity (at most 1 anomaly active/fading/cooling down at any time)
 * - Calm roaming cadence strictly in [90s, 180s] advancing only unpaused & outdoors
 * - Rare immediate basin trigger (12% roll once per entry at y <= 0.3m, exit > 0.6m, 120s cooldown)
 * - Canonical (worldX, worldZ) positions for Mirage & Causeway Pulse (immune to ±1000m origin shifts)
 * - Zero per-frame heap allocations; injectable RNG for deterministic Node tests
 */

import type { AnomalyId } from '../core/BabylTypes';

export type { AnomalyId };

export type AnomalyPhase = 'IDLE' | 'FADING_IN' | 'ACTIVE' | 'FADING_OUT' | 'COOLDOWN';

export const FADE_IN_SEC = 3.0;
export const FADE_OUT_SEC = 4.0;
export const COOLDOWN_SEC = 30.0;

export const CADENCE_MIN_SEC = 90.0;
export const CADENCE_MAX_SEC = 180.0;

export const BASIN_ENTRY_Y = 0.3;
export const BASIN_EXIT_Y = 0.6;
export const BASIN_ROLL_CHANCE = 0.12;
export const BASIN_COOLDOWN_SEC = 120.0;

export const MIRAGE_SPAWN_DIST = 70.0;
export const MIRAGE_DISSOLVE_RADIUS = 8.0;
export const MIRAGE_NPC_MAX_DIST = 500.0;

export const PULSE_SPEED_MPS = 14.0;
export const MAX_TAILWIND_BOOST = 0.2;
export const MAX_WIND_MULTIPLIER = 2.6;
export const STILL_MIRROR_SUN_DIP_RAD = -0.104719755; // -6 degrees

export const ANOMALY_DURATIONS: Readonly<Record<Exclude<AnomalyId, 'none'>, number>> = {
  skyward_drift: 45.0,
  echo_mirage: 30.0,
  ash_squall: 30.0,
  causeway_pulse: 20.0,
  still_mirror: 35.0,
};

export interface AnomalyState {
  activeId: AnomalyId;
  phase: AnomalyPhase;
  envelope: number; // 0..1 smooth ease-in/out multiplier
  eventTime: number; // seconds elapsed since event start (excluding cooldown)
  duration: number;
  windMultiplier: number; // 1.0..2.6
  windDirX: number;
  windDirZ: number;
  glideTailwindBoost: number; // 0.0..0.20
  waterCalmFactor: number; // 0.0..1.0
  sunElevOffset: number; // 0.0..-0.105 rad
  saltGlintBoost: number; // 0.0..1.0
  pulseOriginX: number; // canonical worldX
  pulseOriginZ: number; // canonical worldZ
  pulseRadius: number;
  mirageWorldX: number; // canonical worldX
  mirageWorldY: number;
  mirageWorldZ: number; // canonical worldZ
  mirageYaw: number;
  mirageActive: boolean;
  skySlabProgress: number; // 0..1
}

export interface AnomalyContext {
  worldX: number;
  worldY: number;
  worldZ: number;
  playerFacingYaw: number;
  onStoneCauseway: boolean;
  hasActiveQuestTarget: boolean;
  questTargetWorldX: number;
  questTargetWorldZ: number;
  nearestUnvisitedNpcDist: number;
  nearestUnvisitedNpcWorldX: number;
  nearestUnvisitedNpcWorldZ: number;
  paused: boolean;
  inTitle: boolean;
  isOutdoors: boolean;
}

export interface AnomalyCallbacks {
  onEventStart?: (id: AnomalyId) => void;
  onEventEnd?: (id: AnomalyId) => void;
  onMirageDissolve?: (worldX: number, worldY: number, worldZ: number) => void;
  onCausewayBell?: () => void;
}

export function createInitialAnomalyState(): AnomalyState {
  return {
    activeId: 'none',
    phase: 'IDLE',
    envelope: 0,
    eventTime: 0,
    duration: 0,
    windMultiplier: 1.0,
    windDirX: 0.70710678,
    windDirZ: -0.70710678,
    glideTailwindBoost: 0,
    waterCalmFactor: 0,
    sunElevOffset: 0,
    saltGlintBoost: 0,
    pulseOriginX: 0,
    pulseOriginZ: 0,
    pulseRadius: 0,
    mirageWorldX: 0,
    mirageWorldY: 0,
    mirageWorldZ: 0,
    mirageYaw: 0,
    mirageActive: false,
    skySlabProgress: 0,
  };
}

/**
 * Pure tailwind boost helper: returns +20% aligned, 0% crosswind/headwind, scaled by envelope.
 */
export function computeTailwindBoost(
  glideDirX: number,
  glideDirZ: number,
  windDirX: number,
  windDirZ: number,
  envelope: number
): number {
  const gLen = Math.hypot(glideDirX, glideDirZ);
  const wLen = Math.hypot(windDirX, windDirZ);
  if (gLen < 1e-4 || wLen < 1e-4 || envelope <= 0) return 0;
  const dot = (glideDirX * windDirX + glideDirZ * windDirZ) / (gLen * wLen);
  if (dot <= 0) return 0;
  const env = envelope > 1 ? 1 : envelope;
  return MAX_TAILWIND_BOOST * env * dot;
}

/**
 * Applies a subtle elevation dip (in radians) to a unit sun direction vector without mutating it.
 * Clamps elevation above horizon so lighting never inverts underneath the Mirror Flats.
 */
export function applySunElevationDip(
  baseSunDir: ArrayLike<number>,
  elevOffsetRad: number,
  outDir: Float32Array
): void {
  const bx = baseSunDir[0];
  const by = baseSunDir[1];
  const bz = baseSunDir[2];
  if (Math.abs(elevOffsetRad) < 1e-5) {
    outDir[0] = bx;
    outDir[1] = by;
    outDir[2] = bz;
    return;
  }
  const baseLen = Math.hypot(bx, by, bz) || 1.0;
  const nx = bx / baseLen;
  const ny = Math.max(-1, Math.min(1, by / baseLen));
  const nz = bz / baseLen;

  const baseElev = Math.asin(ny);
  const nextElev = Math.max(0.03, Math.min(Math.PI * 0.49, baseElev + elevOffsetRad));
  const horizBase = Math.hypot(nx, nz);
  const cosNext = Math.cos(nextElev);
  const sinNext = Math.sin(nextElev);

  if (horizBase < 1e-4) {
    outDir[0] = cosNext;
    outDir[1] = sinNext;
    outDir[2] = 0;
  } else {
    const scale = cosNext / horizBase;
    outDir[0] = nx * scale;
    outDir[1] = sinNext;
    outDir[2] = nz * scale;
  }
}

function easeSmooth(t: number): number {
  const c = t < 0 ? 0 : t > 1 ? 1 : t;
  return c * c * (3 - 2 * c);
}

export class AnomalyEventManager {
  readonly state: AnomalyState = createInitialAnomalyState();
  private rng: () => number;
  private readonly callbacks: AnomalyCallbacks;
  private readonly eligiblePool: AnomalyId[] = [];

  private phaseTimer = 0;
  private cadenceTimer = 0;
  private basinCooldownTimer = 0;
  private wasInBasin = false;
  private mirageDissolved = false;

  constructor(rng: () => number = Math.random, callbacks: AnomalyCallbacks = {}) {
    this.rng = rng;
    this.callbacks = callbacks;
    this.cadenceTimer = this.rollCadence();
  }

  /** Replaces the PRNG source (e.g., on New World seed reset) without allocating a new manager. */
  setRng(rng: () => number): void {
    this.rng = rng;
  }

  private rollCadence(): number {
    const r = Math.max(0, Math.min(0.999999, this.rng()));
    return CADENCE_MIN_SEC + r * (CADENCE_MAX_SEC - CADENCE_MIN_SEC);
  }

  get remainingCadenceSec(): number {
    return this.cadenceTimer;
  }

  get remainingBasinCooldownSec(): number {
    return this.basinCooldownTimer;
  }

  reset(): void {
    const s = this.state;
    s.activeId = 'none';
    s.phase = 'IDLE';
    s.envelope = 0;
    s.eventTime = 0;
    s.duration = 0;
    s.windMultiplier = 1.0;
    s.glideTailwindBoost = 0;
    s.waterCalmFactor = 0;
    s.sunElevOffset = 0;
    s.saltGlintBoost = 0;
    s.pulseRadius = 0;
    s.mirageActive = false;
    s.skySlabProgress = 0;

    this.phaseTimer = 0;
    this.cadenceTimer = this.rollCadence();
    this.basinCooldownTimer = 0;
    this.wasInBasin = false;
    this.mirageDissolved = false;
  }

  /**
   * Canonical coordinates are origin-invariant (worldPos never shifts during ±1000m recenters).
   * Renderers subtract current (originOffsetX, originOffsetZ) each frame.
   */
  shiftOrigin(_shiftX: number, _shiftZ: number): void {
    // Intentionally canonical-invariant no-op (kept explicit for Engine contract symmetry).
  }

  /**
   * Attempts to immediately launch a specific event if currently IDLE.
   * Respects single-slot exclusivity — returns false if any event/fade/cooldown is active.
   */
  forceStart(
    id: Exclude<AnomalyId, 'none'>,
    ctx: AnomalyContext,
    getGroundY: (wx: number, wz: number) => number
  ): boolean {
    if (this.state.phase !== 'IDLE') return false;
    this.startEvent(id, ctx, getGroundY);
    return true;
  }

  private collectEligible(ctx: AnomalyContext): void {
    this.eligiblePool.length = 0;
    if (!ctx.isOutdoors) return;

    // 1. Skyward Monolith Drift — anywhere outdoors y >= -4m
    if (ctx.worldY >= -4.0) {
      this.eligiblePool.push('skyward_drift');
    }
    // 2. Resonance Echo Mirage — active Stage 3B quest OR unvisited NPC within 500m
    if (
      ctx.hasActiveQuestTarget ||
      ctx.nearestUnvisitedNpcDist <= MIRAGE_NPC_MAX_DIST
    ) {
      this.eligiblePool.push('echo_mirage');
    }
    // 3. Ash-Wind Squall — open plateaus or Mirror Flats (y < 10m)
    if (ctx.worldY < 10.0) {
      this.eligiblePool.push('ash_squall');
    }
    // 4. Causeway Pulse Wave — standing on exposed stone causeway
    if (ctx.worldY <= 1.05 && ctx.onStoneCauseway) {
      this.eligiblePool.push('causeway_pulse');
    }
    // 5. Still-Mirror Inversion — in or beside shallow Mirror Flat
    if (ctx.worldY <= BASIN_ENTRY_Y) {
      this.eligiblePool.push('still_mirror');
    }
  }

  private resolveMirageTarget(
    ctx: AnomalyContext,
    getGroundY: (wx: number, wz: number) => number
  ): boolean {
    let tx = 0;
    let tz = 0;
    if (ctx.hasActiveQuestTarget) {
      tx = ctx.questTargetWorldX;
      tz = ctx.questTargetWorldZ;
    } else if (ctx.nearestUnvisitedNpcDist <= MIRAGE_NPC_MAX_DIST) {
      tx = ctx.nearestUnvisitedNpcWorldX;
      tz = ctx.nearestUnvisitedNpcWorldZ;
    } else {
      return false;
    }

    const dx = tx - ctx.worldX;
    const dz = tz - ctx.worldZ;
    const dist = Math.hypot(dx, dz);
    const dirX = dist > 1e-3 ? dx / dist : Math.sin(ctx.playerFacingYaw);
    const dirZ = dist > 1e-3 ? dz / dist : Math.cos(ctx.playerFacingYaw);
    const spawnDist = dist > 14.0 ? Math.min(MIRAGE_SPAWN_DIST, dist - 8.0) : MIRAGE_SPAWN_DIST;

    const mx = ctx.worldX + dirX * spawnDist;
    const mz = ctx.worldZ + dirZ * spawnDist;
    const my = Math.max(0.0, getGroundY(mx, mz));

    const s = this.state;
    s.mirageWorldX = mx;
    s.mirageWorldY = my;
    s.mirageWorldZ = mz;
    // Mirage faces calmly back toward the wanderer
    s.mirageYaw = Math.atan2(ctx.worldX - mx, ctx.worldZ - mz);
    s.mirageActive = true;
    return true;
  }

  private startEvent(
    id: Exclude<AnomalyId, 'none'>,
    ctx: AnomalyContext,
    getGroundY: (wx: number, wz: number) => number
  ): void {
    const s = this.state;
    s.activeId = id;
    s.phase = 'FADING_IN';
    s.envelope = 0;
    s.eventTime = 0;
    s.duration = ANOMALY_DURATIONS[id];
    s.windMultiplier = 1.0;
    s.glideTailwindBoost = 0;
    s.waterCalmFactor = 0;
    s.sunElevOffset = 0;
    s.saltGlintBoost = 0;
    s.pulseRadius = 0;
    s.mirageActive = false;
    s.skySlabProgress = 0;

    this.phaseTimer = 0;
    this.mirageDissolved = false;

    if (id === 'echo_mirage') {
      if (!this.resolveMirageTarget(ctx, getGroundY)) {
        // Guardrail: abort cleanly if no valid target
        s.activeId = 'none';
        s.phase = 'IDLE';
        return;
      }
    } else if (id === 'ash_squall') {
      const angle = this.rng() * Math.PI * 2.0;
      s.windDirX = Math.cos(angle);
      s.windDirZ = Math.sin(angle);
    } else if (id === 'causeway_pulse') {
      s.pulseOriginX = ctx.worldX;
      s.pulseOriginZ = ctx.worldZ;
      s.pulseRadius = 0;
      this.callbacks.onCausewayBell?.();
    }

    this.callbacks.onEventStart?.(id);
  }

  update(
    dt: number,
    ctx: AnomalyContext,
    getGroundY: (wx: number, wz: number) => number
  ): AnomalyState {
    const s = this.state;
    if (ctx.paused || ctx.inTitle || dt <= 0) {
      return s;
    }

    // Track basin entry/exit hysteresis independently of active event
    if (this.basinCooldownTimer > 0) {
      this.basinCooldownTimer = Math.max(0, this.basinCooldownTimer - dt);
    }
    const inBasinNow = ctx.worldY <= BASIN_ENTRY_Y;
    const exitedBasin = ctx.worldY > BASIN_EXIT_Y;
    let freshBasinEntry = false;
    if (inBasinNow && !this.wasInBasin) {
      freshBasinEntry = true;
      this.wasInBasin = true;
    } else if (exitedBasin) {
      this.wasInBasin = false;
    }

    if (s.phase === 'IDLE') {
      if (!ctx.isOutdoors) return s;

      // Rare immediate basin trigger on fresh entry into shallow Mirror Flat (y <= 0.3m)
      if (freshBasinEntry && this.basinCooldownTimer <= 0) {
        const roll = this.rng();
        if (roll < BASIN_ROLL_CHANCE) {
          this.basinCooldownTimer = BASIN_COOLDOWN_SEC;
          this.cadenceTimer = this.rollCadence();
          this.startEvent('still_mirror', ctx, getGroundY);
          return s;
        }
        // Missed roll still arms brief per-entry cooldown so stepping along rim never spams
        this.basinCooldownTimer = BASIN_COOLDOWN_SEC;
      }

      this.cadenceTimer -= dt;
      if (this.cadenceTimer <= 0) {
        this.collectEligible(ctx);
        this.cadenceTimer = this.rollCadence();
        if (this.eligiblePool.length > 0) {
          const idx = Math.floor(Math.min(0.999999, Math.max(0, this.rng())) * this.eligiblePool.length);
          const pick = this.eligiblePool[idx] as Exclude<AnomalyId, 'none'>;
          this.startEvent(pick, ctx, getGroundY);
        }
      }
      return s;
    }

    if (s.phase === 'COOLDOWN') {
      this.phaseTimer += dt;
      if (this.phaseTimer >= COOLDOWN_SEC) {
        s.phase = 'IDLE';
        s.activeId = 'none';
        s.envelope = 0;
        this.phaseTimer = 0;
      }
      return s;
    }

    // Active lifecycle phases: FADING_IN -> ACTIVE -> FADING_OUT
    this.phaseTimer += dt;
    s.eventTime += dt;

    if (s.phase === 'FADING_IN') {
      const t = this.phaseTimer / FADE_IN_SEC;
      s.envelope = easeSmooth(t);
      if (this.phaseTimer >= FADE_IN_SEC) {
        s.phase = 'ACTIVE';
        s.envelope = 1.0;
        this.phaseTimer = 0;
      }
    } else if (s.phase === 'ACTIVE') {
      s.envelope = 1.0;
      if (this.phaseTimer >= s.duration) {
        s.phase = 'FADING_OUT';
        this.phaseTimer = 0;
      }
    } else if (s.phase === 'FADING_OUT') {
      const t = 1.0 - this.phaseTimer / FADE_OUT_SEC;
      s.envelope = easeSmooth(t);
      if (this.phaseTimer >= FADE_OUT_SEC) {
        const finishedId = s.activeId;
        s.phase = 'COOLDOWN';
        s.envelope = 0;
        s.windMultiplier = 1.0;
        s.glideTailwindBoost = 0;
        s.waterCalmFactor = 0;
        s.sunElevOffset = 0;
        s.saltGlintBoost = 0;
        s.pulseRadius = 0;
        s.mirageActive = false;
        s.skySlabProgress = 0;
        s.activeId = 'none';
        this.phaseTimer = 0;
        this.callbacks.onEventEnd?.(finishedId);
        return s;
      }
    }

    // Apply per-anomaly continuous state channels scaled strictly by envelope
    const env = s.envelope;
    const totalSpan = FADE_IN_SEC + s.duration + FADE_OUT_SEC;
    s.windMultiplier = 1.0;
    s.glideTailwindBoost = 0;
    s.waterCalmFactor = 0;
    s.sunElevOffset = 0;
    s.saltGlintBoost = 0;

    if (s.activeId === 'skyward_drift') {
      s.skySlabProgress = Math.max(0, Math.min(1, s.eventTime / totalSpan));
    } else if (s.activeId === 'ash_squall') {
      s.windMultiplier = 1.0 + (MAX_WIND_MULTIPLIER - 1.0) * env;
      s.glideTailwindBoost = MAX_TAILWIND_BOOST * env;
    } else if (s.activeId === 'causeway_pulse') {
      s.pulseRadius = s.eventTime * PULSE_SPEED_MPS;
    } else if (s.activeId === 'still_mirror') {
      s.waterCalmFactor = env;
      s.sunElevOffset = STILL_MIRROR_SUN_DIP_RAD * env;
      s.saltGlintBoost = env;
    } else if (s.activeId === 'echo_mirage') {
      const targetGone =
        !ctx.hasActiveQuestTarget && ctx.nearestUnvisitedNpcDist > MIRAGE_NPC_MAX_DIST;
      if (targetGone && s.phase !== 'FADING_OUT') {
        s.phase = 'FADING_OUT';
        this.phaseTimer = 0;
      }
      if (s.mirageActive && !this.mirageDissolved) {
        const md = Math.hypot(ctx.worldX - s.mirageWorldX, ctx.worldZ - s.mirageWorldZ);
        if (md < MIRAGE_DISSOLVE_RADIUS) {
          this.mirageDissolved = true;
          s.mirageActive = false;
          s.phase = 'FADING_OUT';
          this.phaseTimer = 0;
          this.callbacks.onMirageDissolve?.(s.mirageWorldX, s.mirageWorldY, s.mirageWorldZ);
        }
      }
    }

    return s;
  }
}
