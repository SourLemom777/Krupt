/**
 * Pure, unit-testable momentum-driven kinetic traversal FSM for who Are (Babyl Engine).
 * States: IDLE, RUN, SPRINT, DASH, SKIM, MANTLE, JUMP, FALL, GLIDE, CLIMB
 *
 * Traversal Verbs & Tuning:
 * - Dash-Vault (Slingshot): JUMP within 180ms of DASH preserves 85% horiz burst (~13.6 m/s), vy=6.8, drag=1.6
 * - Mirror Skim / Silt Slide: hold DASH on landing or while sprinting on water (y<=0.08m) / steep slope (normal.y<0.85)
 *   for 0.9–1.4s at 1.35x sprint speed with lowered 0.9m posture height
 * - Seamless Auto-Mantle: moving/jumping into 0.85–2.1m ledge with clear headroom executes 0.32s vault
 * - Dynamic Pitch Glide: stick forward dives (-18°, up to 16 m/s); stick back flares (+12°, up to +2.2m lift burst)
 * - Quiet Walk (Acoustic Layer): stick < 45% cuts noiseRadius from 26m (SPRINT) to 5m (WALK)
 * - Free-Roaming Stamina: 0 drain on RUN/flat SPRINT/neutral GLIDE; active spend DASH(25), SKIM(15), CLIMB(14/s), Hit(50)
 * - Exhaustion (stamina === 0): 1.8s lockout disabling DASH/SKIM, capping speed at RUN
 * - Zero per-frame heap allocations; canonical-space safe across ±1000m origin shifts
 */

import type { CollisionBody, LandmarkRecord, PlayerState } from '../core/BabylTypes';
import { damp } from '../core/math';
import { getDreamHeight } from '../shared/dreamMath';
import {
  hasClearMantleHeadroom,
  resolvePlayerCollision,
  type CollisionQueryResult,
} from './Collision';

export interface PlayerInputState {
  moveX: number; // world-space normalized wish dir X
  moveZ: number; // world-space normalized wish dir Z
  moveMag: number; // 0..1
  /** Optional raw forward/back stick pitch (-1 forward dive .. +1 back flare) for Dynamic Pitch Glide. */
  stickPitch?: number;
  sprintHeld: boolean;
  dashHeld?: boolean;
  dashPressed: boolean;
  jumpPressed: boolean;
  jumpHeld: boolean;
}

export const COYOTE_TIME_SEC = 0.12;
export const JUMP_BUFFER_SEC = 0.15;
export const DASH_BUFFER_SEC = 0.15;
export const LEDGE_SMOOTH_WINDOW_SEC = 0.09;
export const MAX_SMOOTH_STEP_HEIGHT = 0.85;

// Exact traversal verb tuning
export const RUN_SPEED = 8.2;
export const SPRINT_SPEED = 13.8;
export const DASH_SPEED = 16.0;
export const DASH_DURATION_SEC = 0.22;
export const DASH_COOLDOWN_SEC = 0.55;

// Responsive ground kinematics & pivot reversal boost
export const GROUND_ACCEL = 44.0;
export const GROUND_DECEL = 36.0;
export const PIVOT_TURN_BOOST = 2.2;
export const PIVOT_REVERSAL_COS = Math.cos((135 * Math.PI) / 180); // ~ -0.7071
export const LANDING_RECOVERY_MIN_SEC = 0.06;
export const LANDING_RECOVERY_MAX_SEC = 0.16;

// Tuned jump gravity multipliers
export const GRAVITY_BASE = 26.0;
export const GRAVITY_APEX_MULT = 0.82;
export const GRAVITY_FALL_MULT = 1.35;
export const JUMP_APEX_VY_THRESHOLD = 1.8;

export const DASH_VAULT_WINDOW_SEC = 0.18;
export const DASH_VAULT_CARRY_RATIO = 0.85;
export const DASH_VAULT_VY = 6.8;
export const DASH_VAULT_DRAG = 1.6;

// Continuous physics-driven SLIDE & Hydroplane Vault
export const SKIM_SPEED_MULT = 1.35;
export const SKIM_POSTURE_HEIGHT = 0.9;
export const SLIDE_POSTURE_HEIGHT = 0.9;
export const SKIM_WATER_MAX_Y = 0.08;
export const SKIM_STEEP_NORMAL_Y = 0.85;
export const SLIDE_MIRROR_DRAG = 0.42;
export const SLIDE_DRY_DRAG = 1.85;
export const SLIDE_SLOPE_ACCEL = 14.5;
export const SLIDE_DOWNHILL_MAX_SPEED = 16.5;
export const SLIDE_EXIT_SPEED = 3.5;
export const SLIDE_MIN_INIT_SEC = 0.18;
export const HYDROPLANE_VAULT_CARRY_RATIO = 0.9;
export const HYDROPLANE_VAULT_VY = 8.4;
export const STANDING_POSTURE_HEIGHT = 1.85;

// Recoil-Braked Air Fire
export const AIR_RECOIL_GRAV_REDUCTION = 0.35;
export const AIR_RECOIL_MAX_SEC = 0.65;
export const AIR_RECOIL_ACCEL = 2.0;

// Porcelain Fracture & The Unraveling
export const KNITTING_CALM_SEC = 6.5;
export const KNITTING_SANCTUARY_SEC = 2.5;
export const UNRAVEL_FIRST_SEC = 7.0;
export const UNRAVEL_SECOND_SEC = 4.2;
export const UNRAVEL_WINDOW_SEC = 45.0;
export const UNRAVEL_CRAWL_SPEED_MULT = 0.55;
export const UNRAVEL_EMERGENCY_ROUNDS = 8;
export const MASK_SHARD_RECLAIM_RADIUS = 1.4;
export const MASK_SHARD_SHOTS_TO_RECLAIM = 2;

export const MANTLE_MIN_HEIGHT = 0.85;
export const MANTLE_MAX_HEIGHT = 2.1;
export const MANTLE_DURATION_SEC = 0.32;

export const GLIDE_NEUTRAL_SPEED = 12.6;
export const GLIDE_DIVE_MAX_SPEED = 16.0;
export const GLIDE_DIVE_PITCH_DEG = -18.0;
export const GLIDE_FLARE_PITCH_DEG = 12.0;
export const GLIDE_FLARE_LIFT_MAX = 2.2;

export const QUIET_WALK_STICK_THRESHOLD = 0.45;
export const NOISE_RADIUS_IDLE = 0.0;
export const NOISE_RADIUS_QUIET = 5.0;
export const NOISE_RADIUS_RUN = 12.0;
export const NOISE_RADIUS_DASH = 22.0;
export const NOISE_RADIUS_SPRINT = 26.0;

// Free-roaming stamina rework
export const STAMINA_COST_DASH = 25.0;
export const STAMINA_COST_SKIM = 15.0;
export const STAMINA_DRAIN_CLIMB_PER_SEC = 14.0;
export const STAMINA_COST_DISRUPTION = 50.0;
export const EXHAUSTION_LOCKOUT_SEC = 1.8;

/** Guardrail #5: World Interact (F / mobile pill) is disabled while airborne or mid-mantle. */
export function isGroundedForInteract(state: PlayerState): boolean {
  return state !== 'JUMP' && state !== 'FALL' && state !== 'GLIDE' && state !== 'MANTLE';
}

export class PlayerFSM {
  x = 0;
  y = 0;
  /** Smoothed vertical presentation offset for gentle < 0.85m causeway ledge steps (90ms window). */
  visualY = 0;
  z = 0;
  vx = 0;
  vy = 0;
  vz = 0;
  facingYaw = Math.PI; // -Z facing by default
  state: PlayerState = 'IDLE';

  /** Current effective collision/posture height (1.85m standing, 0.9m during SLIDE / Unraveling). */
  postureHeight = STANDING_POSTURE_HEIGHT;
  /** Acoustic detection radius in meters (5m Quiet Walk -> 26m Sprint). */
  noiseRadius = 0.0;
  /** True when stick deflection is below 45% in grounded locomotion. */
  isQuietWalk = false;
  /** Current dynamic glide pitch in degrees (-18 dive .. +12 flare). */
  glidePitchDeg = 0.0;
  /** Current surface vertical normal cached from Collision.ts (1.0 flat, < 0.85 steep slope). */
  groundNormalY = 1.0;

  /** Exhaustion lockout remaining seconds (> 0 disables DASH/SLIDE & caps speed at RUN). */
  exhaustTimer = 0.0;

  /** Porcelain Fracture state (0 = intact, 1 = fractured, 2 = critical). */
  fractureLevel: 0 | 1 | 2 = 0;
  /** The Unraveling state & timer. */
  unravelActive = false;
  unravelTimer = 0.0;
  unravelMaxSec = UNRAVEL_FIRST_SEC;
  unravelCountInWindow = 0;
  unravelWindowTimer = 0.0;
  invulnTimer = 0.0;

  /** Dropped Mask Shard world-local position during The Unraveling. */
  maskShardActive = false;
  maskShardX = 0.0;
  maskShardY = 0.0;
  maskShardZ = 0.0;
  maskShardHits = 0;

  /** One-shot events consumed by Engine for micro-haptics, FOV punch, spring & audio cues. */
  justVaulted = false;
  justDashVaulted = false;
  justStartedMantle = false;
  justExhausted = false;
  justLandedImpactVy = 0.0;
  justKnittedHeal = false;
  justUnraveledTrigger = false;
  justReclaimedUnravel = false;
  justBanishedShatter = false;
  justFractureHit = false;

  /** True if player is inside active dash-parry timing window. */
  get isDashParryActive(): boolean {
    return this.dashTimer > 0;
  }

  stamina = 100;
  staminaDrainMultiplier = 1.0;
  /** Phase 4 Ash-Wind Squall glide tailwind boost (0.0 .. 0.20) & unit wind vector. */
  glideTailwindBoost = 0.0;
  windDirX = 1.0;
  windDirZ = 0.0;
  /** Bend Leviathan unified gravity field modifiers (updated each fixedStep by Engine). */
  bendGravityMult = 1.0;
  bendSlipstreamActive = false;
  bendImpulseX = 0.0;
  bendImpulseY = 0.0;
  bendImpulseZ = 0.0;

  private staminaRegenDelay = 0;
  private dashTimer = 0;
  private dashElapsed = 0;
  private dashCooldown = 0;
  private dashDirX = 0;
  private dashDirZ = -1;
  private dashVaultActive = false;

  private slideElapsed = 0;
  private slideDirX = 0;
  private slideDirZ = -1;

  private airBrakeActiveTimer = 0;
  private airBrakeBudget = AIR_RECOIL_MAX_SEC;

  private knittingTimer = 0;

  private mantleTimer = 0;
  private mantleStartX = 0;
  private mantleStartY = 0;
  private mantleStartZ = 0;
  private mantleEndX = 0;
  private mantleEndY = 0;
  private mantleEndZ = 0;
  private mantleExitSpeed = 0;

  private coyoteTimer = 0;
  private jumpBufferTimer = 0;
  private dashBufferTimer = 0;
  private suppressSlideUntilDashRelease = false;
  private jumpHoldGlideArmed = false;
  private climbCooldown = 0;
  private flareLiftBudget = GLIDE_FLARE_LIFT_MAX;
  private flarePrevY = 0;
  private landingRecoveryTimer = 0;
  private wasAirborne = false;
  private prevAirVy = 0;

  // Pre-allocated collision output buffer (zero GC per tick)
  private readonly colResult: CollisionQueryResult = {
    groundY: 0,
    groundNormalY: 1,
    grounded: true,
    onWall: false,
    wallNormalX: 0,
    wallNormalZ: 0,
    wallTopY: 0,
    hitCeiling: false,
  };

  get isExhausted(): boolean {
    return this.exhaustTimer > 0;
  }

  get isDashReady(): boolean {
    return !this.unravelActive && !this.isExhausted && this.dashCooldown <= 0 && this.stamina > 0;
  }

  get isSkimActive(): boolean {
    return this.state === 'SLIDE' || this.state === 'SKIM';
  }

  get isSliding(): boolean {
    return this.state === 'SLIDE' || this.state === 'SKIM';
  }

  reset(x: number, y: number, z: number, facingYaw: number): void {
    this.x = x;
    this.y = y;
    this.visualY = y;
    this.z = z;
    this.vx = 0;
    this.vy = 0;
    this.vz = 0;
    this.facingYaw = facingYaw;
    this.state = 'IDLE';
    this.postureHeight = STANDING_POSTURE_HEIGHT;
    this.noiseRadius = NOISE_RADIUS_IDLE;
    this.isQuietWalk = false;
    this.glidePitchDeg = 0;
    this.groundNormalY = 1.0;

    this.exhaustTimer = 0;
    this.fractureLevel = 0;
    this.unravelActive = false;
    this.unravelTimer = 0;
    this.unravelMaxSec = UNRAVEL_FIRST_SEC;
    this.unravelCountInWindow = 0;
    this.unravelWindowTimer = 0;
    this.invulnTimer = 0;
    this.maskShardActive = false;
    this.maskShardX = 0;
    this.maskShardY = 0;
    this.maskShardZ = 0;
    this.maskShardHits = 0;
    this.suppressSlideUntilDashRelease = false;

    this.justVaulted = false;
    this.justDashVaulted = false;
    this.justStartedMantle = false;
    this.justExhausted = false;
    this.justLandedImpactVy = 0;
    this.justKnittedHeal = false;
    this.justUnraveledTrigger = false;
    this.justReclaimedUnravel = false;
    this.justBanishedShatter = false;
    this.justFractureHit = false;

    this.stamina = 100;
    this.staminaRegenDelay = 0;
    this.dashTimer = 0;
    this.dashElapsed = 99;
    this.dashCooldown = 0;
    this.dashVaultActive = false;
    this.slideElapsed = 0;
    this.airBrakeActiveTimer = 0;
    this.airBrakeBudget = AIR_RECOIL_MAX_SEC;
    this.knittingTimer = 0;
    this.mantleTimer = 0;
    this.coyoteTimer = 0;
    this.jumpBufferTimer = 0;
    this.dashBufferTimer = 0;
    this.jumpHoldGlideArmed = false;
    this.climbCooldown = 0;
    this.flareLiftBudget = GLIDE_FLARE_LIFT_MAX;
    this.flarePrevY = y;
    this.landingRecoveryTimer = 0;
    this.wasAirborne = false;
    this.prevAirVy = 0;
  }

  shiftOrigin(shiftX: number, shiftZ: number): void {
    this.x -= shiftX;
    this.z -= shiftZ;
    this.mantleStartX -= shiftX;
    this.mantleStartZ -= shiftZ;
    this.mantleEndX -= shiftX;
    this.mantleEndZ -= shiftZ;
    this.maskShardX -= shiftX;
    this.maskShardZ -= shiftZ;
  }

  /**
   * Recoil-Braked Air Fire: reduces downward gravity by 35% for up to 0.65s per jump
   * and applies 2.0 m/s^2 opposite-aim horizontal recoil braking/propulsion.
   */
  notifyAirShot(aimDirX: number, aimDirZ: number, shotDt = 0.142): void {
    if (this.state !== 'JUMP' && this.state !== 'FALL') return;
    if (this.airBrakeBudget > 0) {
      this.airBrakeActiveTimer = Math.max(this.airBrakeActiveTimer, 0.18);
    }
    const len = Math.hypot(aimDirX, aimDirZ) || 1.0;
    const impulse = AIR_RECOIL_ACCEL * shotDt;
    this.vx -= (aimDirX / len) * impulse;
    this.vz -= (aimDirZ / len) * impulse;
  }

  /** Combat hit escalating Porcelain Fracture (0 -> 1 -> 2 -> Unraveling) with knockback. */
  applyCombatHit(
    knockDirX: number,
    knockDirZ: number,
    knockSpeed = 12.0,
    source: 'hound' | 'aperture_beam' | 'aperture_sever' | 'bend' = 'hound',
    originOffsetX = 0,
    originOffsetZ = 0
  ): void {
    if (this.invulnTimer > 0 && source !== 'aperture_sever') {
      return;
    }

    const len = Math.hypot(knockDirX, knockDirZ) || 1.0;
    this.vx = (knockDirX / len) * knockSpeed;
    this.vz = (knockDirZ / len) * knockSpeed;
    this.vy = Math.max(this.vy, 3.2);
    this.dashTimer = 0;
    this.mantleTimer = 0;
    this.knittingTimer = 0;
    this.consumeStamina(STAMINA_COST_DISRUPTION * 0.55);

    if (source === 'aperture_sever') {
      if (this.unravelActive || this.fractureLevel >= 1) {
        this.triggerBanishShatter();
      } else {
        this.fractureLevel = 2;
        this.invulnTimer = 0.65;
        this.justFractureHit = true;
      }
      if (!this.unravelActive) this.state = 'FALL';
      return;
    }

    if (this.unravelActive) {
      this.unravelTimer = Math.max(0, this.unravelTimer - 1.8);
      this.invulnTimer = 0.45;
      this.justFractureHit = true;
      if (this.unravelTimer <= 0) {
        this.triggerBanishShatter();
      }
      return;
    }

    if (this.fractureLevel === 0) {
      this.fractureLevel = 1;
      this.invulnTimer = 0.55;
      this.justFractureHit = true;
      this.state = 'FALL';
    } else if (this.fractureLevel === 1) {
      this.fractureLevel = 2;
      this.invulnTimer = 0.55;
      this.justFractureHit = true;
      this.state = 'FALL';
    } else {
      this.enterUnraveling(knockDirX / len, knockDirZ / len, originOffsetX, originOffsetZ);
    }
  }

  /** Legacy Disruption Hit hook routed cleanly into Porcelain Fracture escalation. */
  applyDisruptionHit(knockDirX: number, knockDirZ: number, knockSpeed = 12.0): void {
    const len = Math.hypot(knockDirX, knockDirZ) || 1.0;
    this.vx = (knockDirX / len) * knockSpeed;
    this.vz = (knockDirZ / len) * knockSpeed;
    this.vy = Math.max(this.vy, 3.2);
    this.dashTimer = 0;
    this.mantleTimer = 0;
    this.postureHeight = STANDING_POSTURE_HEIGHT;
    this.consumeStamina(STAMINA_COST_DISRUPTION);
    this.state = 'FALL';
  }

  /** Bend Mid Shockwave (14–32m): zero stamina, heavy brief stop, knock outward. */
  applyBendMidStun(knockDirX: number, knockDirZ: number): void {
    const len = Math.hypot(knockDirX, knockDirZ) || 1.0;
    this.vx = (knockDirX / len) * 6.0;
    this.vz = (knockDirZ / len) * 6.0;
    this.vy = 2.0;
    this.stamina = 0;
    this.exhaustTimer = 2.2;
    this.dashTimer = 0;
    this.mantleTimer = 0;
    this.postureHeight = STANDING_POSTURE_HEIGHT;
    this.state = 'FALL';
  }

  /** Bend Outer Wake (32–60m): 18 m/s outward impulse + 6m vertical launch, ZERO stamina drain. */
  applyBendOuterWake(knockDirX: number, knockDirZ: number): void {
    const len = Math.hypot(knockDirX, knockDirZ) || 1.0;
    this.vx = (knockDirX / len) * 18.0;
    this.vz = (knockDirZ / len) * 18.0;
    this.vy = 11.2; // peaks ~6m above launch ground under gravity
    this.dashTimer = 0;
    this.mantleTimer = 0;
    this.postureHeight = STANDING_POSTURE_HEIGHT;
    this.state = 'FALL';
  }

  /**
   * Advances Porcelain Fracture knitting, Unraveling countdown, and Mask Shard reclaim.
   * Call once per fixed simulation frame with live combat/sanctuary status.
   */
  stepCombatVitals(dt: number, inActiveCombat: boolean, nearSanctuary: boolean): void {
    if (dt <= 0) return;

    if (this.invulnTimer > 0) {
      this.invulnTimer = Math.max(0, this.invulnTimer - dt);
    }

    if (this.unravelWindowTimer > 0) {
      this.unravelWindowTimer = Math.max(0, this.unravelWindowTimer - dt);
      if (this.unravelWindowTimer <= 0) {
        this.unravelCountInWindow = 0;
      }
    }

    if (this.unravelActive) {
      this.unravelTimer = Math.max(0, this.unravelTimer - dt);
      if (this.maskShardActive) {
        const dist = Math.hypot(this.x - this.maskShardX, this.z - this.maskShardZ);
        if (dist <= MASK_SHARD_RECLAIM_RADIUS) {
          this.reclaimFromUnraveling();
          return;
        }
      }
      if (this.unravelTimer <= 0) {
        this.triggerBanishShatter();
      }
      return;
    }

    // Diegetic Porcelain Knitting: 6.5s calm cooldown (2.5s near NPC 18m Sanctuary)
    if (this.fractureLevel > 0) {
      const calm =
        !inActiveCombat &&
        this.state !== 'SPRINT' &&
        this.state !== 'DASH' &&
        this.state !== 'SLIDE' &&
        this.state !== 'SKIM';
      if (calm) {
        this.knittingTimer += dt;
        const needed = nearSanctuary ? KNITTING_SANCTUARY_SEC : KNITTING_CALM_SEC;
        if (this.knittingTimer >= needed) {
          this.knittingTimer = 0;
          this.fractureLevel = (this.fractureLevel - 1) as 0 | 1 | 2;
          this.justKnittedHeal = true;
        }
      } else {
        this.knittingTimer = Math.max(0, this.knittingTimer - dt * 0.5);
      }
    } else {
      this.knittingTimer = 0;
    }
  }

  /** Shooting the Mask Shard twice reclaims the mask cleanly from range. */
  notifyMaskShardShot(): boolean {
    if (!this.unravelActive || !this.maskShardActive) return false;
    this.maskShardHits += 1;
    if (this.maskShardHits >= MASK_SHARD_SHOTS_TO_RECLAIM) {
      this.reclaimFromUnraveling();
      return true;
    }
    return false;
  }

  /** Shatter-Break kill (1 Wire-Hound or 1 Aperture) immediately restores Fracture 1. */
  notifyEnemyKilled(): boolean {
    if (!this.unravelActive) return false;
    this.reclaimFromUnraveling();
    return true;
  }

  private enterUnraveling(
    knockDirX: number,
    knockDirZ: number,
    originOffsetX = 0,
    originOffsetZ = 0
  ): void {
    this.unravelCountInWindow += 1;
    this.unravelWindowTimer = UNRAVEL_WINDOW_SEC;

    // 3rd Unraveling within 45s triggers immediate silent Shatter + Fog-Banish
    if (this.unravelCountInWindow >= 3) {
      this.triggerBanishShatter();
      return;
    }

    const duration = this.unravelCountInWindow === 1 ? UNRAVEL_FIRST_SEC : UNRAVEL_SECOND_SEC;
    this.unravelActive = true;
    this.unravelMaxSec = duration;
    this.unravelTimer = duration;
    this.fractureLevel = 2;
    this.dashTimer = 0;
    this.mantleTimer = 0;
    this.postureHeight = SLIDE_POSTURE_HEIGHT;
    this.invulnTimer = 0.5;
    this.justUnraveledTrigger = true;

    // Drop cracked Mask Shard 6.5–8.5m away in scatter direction so player crawls or shoots to reclaim
    const scatterAng = Math.atan2(knockDirX, knockDirZ) + 0.48;
    const dist = 6.5 + (this.unravelCountInWindow === 2 ? 1.8 : 0.7);
    this.maskShardX = this.x + Math.sin(scatterAng) * dist;
    this.maskShardZ = this.z + Math.cos(scatterAng) * dist;
    this.maskShardY = Math.max(0.05, getDreamHeight(this.maskShardX + originOffsetX, this.maskShardZ + originOffsetZ));
    this.maskShardHits = 0;
    this.maskShardActive = true;
  }

  private reclaimFromUnraveling(): void {
    this.unravelActive = false;
    this.unravelTimer = 0;
    this.maskShardActive = false;
    this.maskShardHits = 0;
    this.fractureLevel = 1;
    this.knittingTimer = 0;
    this.invulnTimer = 0.9;
    this.postureHeight = STANDING_POSTURE_HEIGHT;
    this.justReclaimedUnravel = true;
  }

  private triggerBanishShatter(): void {
    this.unravelActive = false;
    this.unravelTimer = 0;
    this.maskShardActive = false;
    this.maskShardHits = 0;
    this.fractureLevel = 0;
    this.knittingTimer = 0;
    this.unravelCountInWindow = 0;
    this.unravelWindowTimer = 0;
    this.stamina = 100;
    this.exhaustTimer = 0;
    this.invulnTimer = 1.5;
    this.postureHeight = STANDING_POSTURE_HEIGHT;
    this.justBanishedShatter = true;
  }

  step(
    dt: number,
    input: PlayerInputState,
    landmarks: readonly LandmarkRecord[],
    structures?: readonly CollisionBody[]
  ): void {
    if (dt <= 0) return;

    if (this.dashCooldown > 0) this.dashCooldown = Math.max(0, this.dashCooldown - dt);
    if (this.climbCooldown > 0) this.climbCooldown = Math.max(0, this.climbCooldown - dt);
    if (this.staminaRegenDelay > 0) this.staminaRegenDelay = Math.max(0, this.staminaRegenDelay - dt);
    if (this.exhaustTimer > 0) this.exhaustTimer = Math.max(0, this.exhaustTimer - dt);
    if (this.landingRecoveryTimer > 0) this.landingRecoveryTimer = Math.max(0, this.landingRecoveryTimer - dt);
    if (this.airBrakeActiveTimer > 0) this.airBrakeActiveTimer = Math.max(0, this.airBrakeActiveTimer - dt);

    // 150ms mobile-friendly jump & dash input buffers (disabled during knee-crawl Unraveling)
    if (!this.unravelActive && input.jumpPressed) {
      this.jumpBufferTimer = JUMP_BUFFER_SEC;
    } else if (this.jumpBufferTimer > 0) {
      this.jumpBufferTimer = Math.max(0, this.jumpBufferTimer - dt);
    }

    if (!this.unravelActive && input.dashPressed) {
      this.dashBufferTimer = DASH_BUFFER_SEC;
    } else if (this.dashBufferTimer > 0) {
      this.dashBufferTimer = Math.max(0, this.dashBufferTimer - dt);
    }

    const moving = input.moveMag > 0.01;
    const wishX = moving ? input.moveX : 0;
    const wishZ = moving ? input.moveZ : 0;
    const dashHeld = Boolean(input.dashHeld) && !this.unravelActive;
    if (!dashHeld) {
      this.suppressSlideUntilDashRelease = false;
    }

    // 0. Active Seamless Auto-Mantle (0.32s crisp procedural vault onto 0.85–2.1m ledge)
    if (this.mantleTimer > 0) {
      this.mantleTimer = Math.max(0, this.mantleTimer - dt);
      const rawT = 1.0 - this.mantleTimer / MANTLE_DURATION_SEC;
      const t = Math.max(0, Math.min(1, rawT));
      const easeX = t * t * (3.0 - 2.0 * t);
      const easeY = 1.0 - (1.0 - t) * (1.0 - t); // fast vertical clear, smooth settle
      this.x = this.mantleStartX + (this.mantleEndX - this.mantleStartX) * easeX;
      this.z = this.mantleStartZ + (this.mantleEndZ - this.mantleStartZ) * easeX;
      this.y = this.mantleStartY + (this.mantleEndY - this.mantleStartY) * easeY;
      this.visualY = this.y;
      this.vx = Math.sin(this.facingYaw) * this.mantleExitSpeed;
      this.vz = Math.cos(this.facingYaw) * this.mantleExitSpeed;
      this.vy = 0;
      this.state = 'MANTLE';
      this.postureHeight = STANDING_POSTURE_HEIGHT;
      this.noiseRadius = NOISE_RADIUS_RUN;
      this.isQuietWalk = false;
      if (this.mantleTimer <= 0) {
        this.state = moving ? 'RUN' : 'IDLE';
        this.coyoteTimer = COYOTE_TIME_SEC;
      }
      this.regenStaminaIfAllowed(dt);
      return;
    }

    // 1. Query ground, slope normal & wall contacts prior to state transition
    resolvePlayerCollision(this, landmarks, wishX, wishZ, this.colResult, structures);
    const col = this.colResult;
    this.groundNormalY = col.groundNormalY;

    // Detect airborne -> grounded touchdown for landing spring, recovery & micro-trauma
    if (col.grounded && this.wasAirborne && this.prevAirVy < -1.5) {
      this.justLandedImpactVy = this.prevAirVy;
      if (this.prevAirVy < -3.0) {
        this.landingRecoveryTimer = Math.min(
          LANDING_RECOVERY_MAX_SEC,
          Math.max(LANDING_RECOVERY_MIN_SEC, Math.abs(this.prevAirVy) * 0.012)
        );
      }
    }

    if (col.grounded) {
      this.coyoteTimer = COYOTE_TIME_SEC;
      this.jumpHoldGlideArmed = false;
      this.dashVaultActive = false;
      this.flareLiftBudget = GLIDE_FLARE_LIFT_MAX;
      this.airBrakeBudget = AIR_RECOIL_MAX_SEC;
      this.airBrakeActiveTimer = 0;
    } else if (this.coyoteTimer > 0) {
      this.coyoteTimer = Math.max(0, this.coyoteTimer - dt);
    }

    // Unraveling Knee-Crawl Mode: 0.55x walk speed, DASH/JUMP/GLIDE/CLIMB locked
    if (this.unravelActive) {
      this.postureHeight = SLIDE_POSTURE_HEIGHT;
      this.noiseRadius = NOISE_RADIUS_QUIET;
      this.isQuietWalk = true;
      const crawlSpeed = moving ? RUN_SPEED * UNRAVEL_CRAWL_SPEED_MULT * Math.max(0.45, input.moveMag) : 0;
      const targetVx = wishX * crawlSpeed;
      const targetVz = wishZ * crawlSpeed;
      this.vx = damp(this.vx, targetVx, 14.0, dt);
      this.vz = damp(this.vz, targetVz, 14.0, dt);
      if (!col.grounded) {
        this.vy = Math.max(this.vy - GRAVITY_BASE * dt, -24.0);
        this.state = 'FALL';
      } else {
        this.vy = 0;
        this.state = moving ? 'RUN' : 'IDLE';
      }
      if (moving) {
        const targetYaw = Math.atan2(wishX, wishZ);
        let diff = targetYaw - this.facingYaw;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        this.facingYaw += diff * (1 - Math.exp(-10 * dt));
      }
      this.integrateAndClamp(dt, wishX, wishZ, landmarks, structures);
      return;
    }

    // 2. Seamless Auto-Mantle detection on ledges 0.85m..2.1m tall with clear top space
    if (
      col.onWall &&
      moving &&
      this.state !== 'SLIDE' &&
      this.state !== 'SKIM' &&
      this.climbCooldown <= 0
    ) {
      const ledgeHeight = col.wallTopY - this.y;
      if (ledgeHeight >= MANTLE_MIN_HEIGHT && ledgeHeight <= MANTLE_MAX_HEIGHT) {
        const inwardX = -col.wallNormalX;
        const inwardZ = -col.wallNormalZ;
        const crestX = this.x + inwardX * 0.95;
        const crestZ = this.z + inwardZ * 0.95;
        if (hasClearMantleHeadroom(crestX, col.wallTopY, crestZ, landmarks, structures)) {
          this.startMantle(crestX, col.wallTopY, crestZ, inwardX, inwardZ, Math.max(4.5, Math.hypot(this.vx, this.vz) * 0.65));
          return;
        }
      }
    }

    // 3. Continuous Physics-Driven SLIDE / Mirror Skim
    if (this.state === 'SLIDE' || this.state === 'SKIM') {
      this.slideElapsed += dt;
      this.postureHeight = SLIDE_POSTURE_HEIGHT;
      this.noiseRadius = NOISE_RADIUS_DASH;
      this.isQuietWalk = false;

      // Directional carving
      let speed = Math.hypot(this.vx, this.vz);
      if (moving) {
        const curAng = Math.atan2(this.slideDirX, this.slideDirZ);
        const targetAng = Math.atan2(wishX, wishZ);
        let diff = targetAng - curAng;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        const nextAng = curAng + diff * (1.0 - Math.exp(-3.2 * dt));
        this.slideDirX = Math.sin(nextAng);
        this.slideDirZ = Math.cos(nextAng);
        this.facingYaw = nextAng;
      }

      const onWater = this.y <= SKIM_WATER_MAX_Y;
      // Downhill slope gradient acceleration (pure heightfield sample, zero GC)
      const hDx = (getDreamHeight(this.x + 0.45, this.z) - getDreamHeight(this.x - 0.45, this.z)) / 0.9;
      const hDz = (getDreamHeight(this.x, this.z + 0.45) - getDreamHeight(this.x, this.z - 0.45)) / 0.9;
      const slopeMag = Math.hypot(hDx, hDz);
      if (slopeMag > 0.14 || col.groundNormalY < SKIM_STEEP_NORMAL_Y) {
        const downX = -hDx / (slopeMag + 1e-5);
        const downZ = -hDz / (slopeMag + 1e-5);
        const steepness = Math.min(1.0, Math.max(0.2, slopeMag));
        this.vx += downX * SLIDE_SLOPE_ACCEL * steepness * dt;
        this.vz += downZ * SLIDE_SLOPE_ACCEL * steepness * dt;
        speed = Math.hypot(this.vx, this.vz);
        if (speed > SLIDE_DOWNHILL_MAX_SPEED) {
          const cap = SLIDE_DOWNHILL_MAX_SPEED / speed;
          this.vx *= cap;
          this.vz *= cap;
          speed = SLIDE_DOWNHILL_MAX_SPEED;
        }
        if (speed > 0.1) {
          this.slideDirX = this.vx / speed;
          this.slideDirZ = this.vz / speed;
        }
      } else {
        // Align momentum smoothly into carved heading & apply surface drag
        const drag = onWater ? SLIDE_MIRROR_DRAG : SLIDE_DRY_DRAG;
        speed *= Math.exp(-drag * dt);
        this.vx = this.slideDirX * speed;
        this.vz = this.slideDirZ * speed;
      }

      this.vy = col.grounded ? 0 : Math.max(this.vy - 24.0 * dt, -14.0);

      // Hydroplane Vault: JUMP from SLIDE carries 90% horizontal speed + vy=8.4
      if (this.jumpBufferTimer > 0 && this.coyoteTimer > 0) {
        this.jumpBufferTimer = 0;
        this.coyoteTimer = 0;
        this.postureHeight = STANDING_POSTURE_HEIGHT;
        this.vx *= HYDROPLANE_VAULT_CARRY_RATIO;
        this.vz *= HYDROPLANE_VAULT_CARRY_RATIO;
        this.vy = HYDROPLANE_VAULT_VY;
        this.dashVaultActive = true;
        this.justVaulted = true;
        this.state = 'JUMP';
        this.jumpHoldGlideArmed = true;
      } else if (
        speed < SLIDE_EXIT_SPEED ||
        (!dashHeld && this.slideElapsed >= SLIDE_MIN_INIT_SEC && !onWater) ||
        (!dashHeld && this.slideElapsed >= 0.45) ||
        this.isExhausted
      ) {
        this.postureHeight = STANDING_POSTURE_HEIGHT;
        this.state = col.grounded ? (moving ? 'RUN' : 'IDLE') : 'FALL';
      }

      this.integrateAndClamp(dt, wishX, wishZ, landmarks, structures);
      this.regenStaminaIfAllowed(dt);
      return;
    }

    // Ensure standing posture outside SLIDE
    this.postureHeight = STANDING_POSTURE_HEIGHT;

    // 4. Continuous SLIDE trigger: hold DASH on landing OR while sprinting/moving fast on water / steep slope
    const landedNow = col.grounded && this.wasAirborne && this.prevAirVy < -2.0;
    const onSkimSurface = this.y <= SKIM_WATER_MAX_Y || col.groundNormalY < SKIM_STEEP_NORMAL_Y;
    const curHorizSpeed = Math.hypot(this.vx, this.vz);
    const canEngageSlide =
      !this.isExhausted &&
      this.stamina >= 1.0 &&
      this.state !== 'CLIMB' &&
      this.state !== 'DASH' &&
      ((landedNow && (dashHeld || this.dashBufferTimer > 0)) ||
        (col.grounded &&
          curHorizSpeed > RUN_SPEED * 0.9 &&
          ((this.state === 'SPRINT' && dashHeld && !this.suppressSlideUntilDashRelease) ||
            (onSkimSurface && (dashHeld || this.dashBufferTimer > 0)))));

    if (canEngageSlide) {
      this.dashBufferTimer = 0;
      const baseDirX = moving ? wishX : Math.sin(this.facingYaw);
      const baseDirZ = moving ? wishZ : Math.cos(this.facingYaw);
      this.slideDirX = baseDirX;
      this.slideDirZ = baseDirZ;
      this.facingYaw = Math.atan2(baseDirX, baseDirZ);
      const entrySpeed = Math.max(curHorizSpeed, SPRINT_SPEED * SKIM_SPEED_MULT);
      this.slideElapsed = 0;
      this.postureHeight = SLIDE_POSTURE_HEIGHT;
      this.noiseRadius = NOISE_RADIUS_DASH;
      this.isQuietWalk = false;
      this.consumeStamina(STAMINA_COST_SKIM);
      this.state = 'SLIDE';
      this.vx = this.slideDirX * entrySpeed;
      this.vz = this.slideDirZ * entrySpeed;
      this.integrateAndClamp(dt, wishX, wishZ, landmarks, structures);
      return;
    }

    // 5. Dash trigger (150ms buffer, Frame-1 cancel out of landing recovery, costs 25 stamina, blocked while exhausted)
    if (this.dashBufferTimer > 0 && this.isDashReady && this.state !== 'CLIMB' && this.dashTimer <= 0) {
      this.dashBufferTimer = 0;
      this.landingRecoveryTimer = 0;
      this.dashTimer = DASH_DURATION_SEC;
      this.dashElapsed = 0;
      this.dashCooldown = DASH_COOLDOWN_SEC;
      this.dashVaultActive = false;
      this.dashDirX = moving ? wishX : Math.sin(this.facingYaw);
      this.dashDirZ = moving ? wishZ : Math.cos(this.facingYaw);
      this.facingYaw = Math.atan2(this.dashDirX, this.dashDirZ);
      this.consumeStamina(STAMINA_COST_DASH);
      this.state = 'DASH';
      this.suppressSlideUntilDashRelease = true;
      this.noiseRadius = NOISE_RADIUS_DASH;
      this.isQuietWalk = false;
    }

    // 6. Climbing latch (vertical AABB or steep cliff > 2.1m)
    const canStartClimb =
      this.climbCooldown <= 0 &&
      !this.isExhausted &&
      this.stamina > 2 &&
      col.onWall &&
      moving &&
      this.state !== 'DASH';

    if (this.state === 'CLIMB') {
      this.noiseRadius = NOISE_RADIUS_RUN;
      this.isQuietWalk = false;
      if (this.jumpBufferTimer > 0) {
        this.jumpBufferTimer = 0;
        this.climbCooldown = 0.25;
        this.vy = 10.6;
        this.vx = col.wallNormalX * 5.8;
        this.vz = col.wallNormalZ * 5.8;
        this.state = 'JUMP';
        this.jumpHoldGlideArmed = true;
      } else if (!col.onWall || this.stamina <= 0.1 || (col.grounded && !moving)) {
        if (moving && this.stamina > 0.1 && this.y >= col.wallTopY - 0.95 && col.wallTopY > col.groundY + 0.4) {
          const inwardX = -col.wallNormalX;
          const inwardZ = -col.wallNormalZ;
          this.startMantle(this.x + inwardX * 0.95, col.wallTopY, this.z + inwardZ * 0.95, inwardX, inwardZ, 4.8);
          return;
        }
        this.state = col.grounded ? 'IDLE' : 'FALL';
      } else {
        const climbSpeed = 4.6;
        if (moving) {
          this.vy = climbSpeed;
          this.consumeStamina(STAMINA_DRAIN_CLIMB_PER_SEC * dt);
          this.facingYaw = Math.atan2(-col.wallNormalX, -col.wallNormalZ);
          this.x -= col.wallNormalX * 0.6 * dt;
          this.z -= col.wallNormalZ * 0.6 * dt;
        } else {
          this.vy = 0;
          this.consumeStamina(2.5 * dt);
        }
        this.vx = 0;
        this.vz = 0;
        this.y += this.vy * dt;
        this.visualY = this.y;
        if (this.y >= col.wallTopY - 0.35 && moving) {
          const inwardX = -col.wallNormalX;
          const inwardZ = -col.wallNormalZ;
          this.startMantle(this.x + inwardX * 0.95, col.wallTopY, this.z + inwardZ * 0.95, inwardX, inwardZ, 4.8);
        }
        this.wasAirborne = false;
        return;
      }
    } else if (canStartClimb && (!col.grounded || col.wallTopY - this.y > 1.2)) {
      this.state = 'CLIMB';
      this.vy = 3.8;
      this.vx = 0;
      this.vz = 0;
      this.facingYaw = Math.atan2(-col.wallNormalX, -col.wallNormalZ);
      this.consumeStamina(STAMINA_DRAIN_CLIMB_PER_SEC * dt);
      this.wasAirborne = false;
      return;
    }

    // 7. Dash active phase + Dash-Vault (Slingshot) window (180ms)
    if (this.dashTimer > 0) {
      this.dashElapsed += dt;
      this.dashTimer = Math.max(0, this.dashTimer - dt);

      if (this.jumpBufferTimer > 0 && this.dashElapsed <= DASH_VAULT_WINDOW_SEC && !this.isExhausted) {
        this.jumpBufferTimer = 0;
        this.coyoteTimer = 0;
        this.dashTimer = 0;
        const carrySpeed = DASH_SPEED * DASH_VAULT_CARRY_RATIO;
        this.vx = this.dashDirX * carrySpeed;
        this.vz = this.dashDirZ * carrySpeed;
        this.vy = DASH_VAULT_VY;
        this.dashVaultActive = true;
        this.justDashVaulted = true;
        this.jumpHoldGlideArmed = true;
        this.state = 'JUMP';
        this.noiseRadius = NOISE_RADIUS_DASH;
        this.isQuietWalk = false;
      } else {
        this.vx = this.dashDirX * DASH_SPEED;
        this.vz = this.dashDirZ * DASH_SPEED;
        this.vy = col.grounded ? 0 : Math.max(this.vy - 10.0 * dt, -4.0);
        this.state = 'DASH';
        this.noiseRadius = NOISE_RADIUS_DASH;
        this.isQuietWalk = false;
      }
    } else {
      // 8. Standard locomotion (IDLE / RUN / SPRINT / JUMP / FALL / GLIDE)
      let justJumped = false;
      if (this.jumpBufferTimer > 0 && this.coyoteTimer > 0) {
        this.jumpBufferTimer = 0;
        this.coyoteTimer = 0;
        this.landingRecoveryTimer = 0;
        this.vy = 11.4;
        this.state = 'JUMP';
        this.jumpHoldGlideArmed = false;
        this.dashVaultActive = false;
        justJumped = true;
      }

      if (!col.grounded || justJumped) {
        this.isQuietWalk = false;
        this.noiseRadius = NOISE_RADIUS_RUN;

        if (!justJumped && (!input.jumpHeld || this.vy < -0.5)) {
          this.jumpHoldGlideArmed = true;
        }

        const wantGlide =
          !justJumped &&
          this.jumpHoldGlideArmed &&
          (input.jumpHeld || input.jumpPressed) &&
          (this.state === 'GLIDE' || this.vy < (this.dashVaultActive ? 8.0 : 1.2));

        if (wantGlide) {
          if (this.state !== 'GLIDE') {
            this.flarePrevY = this.y;
          }
          this.state = 'GLIDE';
          this.dashVaultActive = false;

          const pitchIn = Math.max(-1.0, Math.min(1.0, input.stickPitch ?? 0.0));
          const targetPitchDeg =
            pitchIn < 0 ? pitchIn * Math.abs(GLIDE_DIVE_PITCH_DEG) : pitchIn * GLIDE_FLARE_PITCH_DEG;
          this.glidePitchDeg = damp(this.glidePitchDeg, targetPitchDeg, 6.5, dt);

          const windAlign = Math.max(0.0, wishX * this.windDirX + wishZ * this.windDirZ);
          const diveFrac = Math.max(0.0, -pitchIn);
          const flareFrac = Math.max(0.0, pitchIn);

          const baseCruise = GLIDE_NEUTRAL_SPEED + (GLIDE_DIVE_MAX_SPEED - GLIDE_NEUTRAL_SPEED) * diveFrac - flareFrac * 3.8;
          const glideSpeed = baseCruise * (1.0 + this.glideTailwindBoost * windAlign);

          let targetVy = -2.55 - diveFrac * 3.45;
          if (this.bendSlipstreamActive) {
            targetVy *= 0.40; // Micro-Gravity Slipstream: 0.40x sink rate
          }
          if (flareFrac > 0.15 && this.flareLiftBudget > 0.05) {
            const liftVy = 4.2 * flareFrac;
            targetVy = liftVy;
            const gained = Math.max(0, this.y - this.flarePrevY);
            this.flareLiftBudget = Math.max(0, this.flareLiftBudget - gained);
          }
          this.flarePrevY = this.y;

          this.vy = damp(this.vy, targetVy + this.bendImpulseY * 0.25, 6.0, dt);
          const steerX = moving ? wishX : Math.sin(this.facingYaw);
          const steerZ = moving ? wishZ : Math.cos(this.facingYaw);
          const slipX = this.bendSlipstreamActive ? this.bendImpulseX : 0.0;
          const slipZ = this.bendSlipstreamActive ? this.bendImpulseZ : 0.0;
          this.vx = damp(this.vx, steerX * glideSpeed + slipX, 3.8, dt);
          this.vz = damp(this.vz, steerZ * glideSpeed + slipZ, 3.8, dt);
        } else {
          this.glidePitchDeg = damp(this.glidePitchDeg, 0, 8.0, dt);
          if (!justJumped) {
            const gravMult =
              Math.abs(this.vy) < JUMP_APEX_VY_THRESHOLD
                ? GRAVITY_APEX_MULT
                : this.vy < 0
                  ? GRAVITY_FALL_MULT
                  : 1.0;
            let recoilBrakeMult = 1.0;
            if (this.airBrakeActiveTimer > 0 && this.airBrakeBudget > 0) {
              recoilBrakeMult = 1.0 - AIR_RECOIL_GRAV_REDUCTION;
              this.airBrakeBudget = Math.max(0, this.airBrakeBudget - dt);
            }
            this.vy += (this.bendImpulseY * 0.35 - GRAVITY_BASE * gravMult * recoilBrakeMult * this.bendGravityMult) * dt;
            if (this.vy < -36.0) this.vy = -36.0;
          }
          this.state = this.vy > 0.25 ? 'JUMP' : 'FALL';
          if (this.dashVaultActive) {
            const dragFactor = Math.exp(-DASH_VAULT_DRAG * dt);
            this.vx *= dragFactor;
            this.vz *= dragFactor;
            if (moving) {
              this.vx = damp(this.vx, wishX * Math.max(Math.hypot(this.vx, this.vz), RUN_SPEED), 1.8, dt);
              this.vz = damp(this.vz, wishZ * Math.max(Math.hypot(this.vx, this.vz), RUN_SPEED), 1.8, dt);
            }
          } else {
            const airSpeed = !this.isExhausted && input.sprintHeld ? 10.5 : RUN_SPEED;
            this.vx = damp(this.vx, wishX * airSpeed, 4.2, dt);
            this.vz = damp(this.vz, wishZ * airSpeed, 4.2, dt);
          }
        }
      } else {
        // Grounded locomotion (0 stamina drain on RUN and flat SPRINT!)
        this.glidePitchDeg = 0;
        const quietWalk = moving && !input.sprintHeld && input.moveMag < QUIET_WALK_STICK_THRESHOLD;
        const sprinting = moving && input.sprintHeld && !this.isExhausted;
        const recoveryScale = this.landingRecoveryTimer > 0 ? 0.88 : 1.0;
        const baseSpeed = sprinting ? SPRINT_SPEED : moving ? RUN_SPEED * Math.max(0.38, input.moveMag) : 0;
        const targetSpeed = baseSpeed * recoveryScale;
        const targetVx = wishX * targetSpeed;
        const targetVz = wishZ * targetSpeed;

        let rate = moving ? GROUND_ACCEL : GROUND_DECEL;
        if (moving && sprinting) {
          const curHoriz = Math.hypot(this.vx, this.vz);
          if (curHoriz > RUN_SPEED * 0.5) {
            const dot = (this.vx * wishX + this.vz * wishZ) / curHoriz;
            if (dot < PIVOT_REVERSAL_COS) {
              rate *= PIVOT_TURN_BOOST;
            }
          }
        }

        const dvx = targetVx - this.vx;
        const dvz = targetVz - this.vz;
        const dvLen = Math.hypot(dvx, dvz);
        const maxDelta = rate * dt;
        if (dvLen <= maxDelta || dvLen < 1e-6) {
          this.vx = targetVx;
          this.vz = targetVz;
        } else {
          const scale = maxDelta / dvLen;
          this.vx += dvx * scale;
          this.vz += dvz * scale;
        }
        this.vy = 0;

        this.isQuietWalk = quietWalk;
        if (sprinting) {
          this.state = 'SPRINT';
          this.noiseRadius = NOISE_RADIUS_SPRINT;
        } else if (moving) {
          this.state = 'RUN';
          this.noiseRadius = quietWalk ? NOISE_RADIUS_QUIET : NOISE_RADIUS_RUN;
        } else {
          this.state = 'IDLE';
          this.noiseRadius = NOISE_RADIUS_IDLE;
        }
      }

      if (moving) {
        const targetYaw = Math.atan2(wishX, wishZ);
        let diff = targetYaw - this.facingYaw;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        this.facingYaw += diff * (1 - Math.exp(-12 * dt));
      }
    }

    this.integrateAndClamp(dt, wishX, wishZ, landmarks, structures);
    this.regenStaminaIfAllowed(dt);
  }

  private startMantle(
    crestX: number,
    crestY: number,
    crestZ: number,
    inwardX: number,
    inwardZ: number,
    exitSpeed: number
  ): void {
    this.mantleTimer = MANTLE_DURATION_SEC;
    this.mantleStartX = this.x;
    this.mantleStartY = this.y;
    this.mantleStartZ = this.z;
    this.mantleEndX = crestX;
    this.mantleEndY = crestY;
    this.mantleEndZ = crestZ;
    this.mantleExitSpeed = exitSpeed;
    this.facingYaw = Math.atan2(inwardX, inwardZ);
    this.dashTimer = 0;
    this.climbCooldown = 0.28;
    this.justVaulted = true;
    this.justStartedMantle = true;
    this.state = 'MANTLE';
    this.wasAirborne = false;
  }

  private integrateAndClamp(
    dt: number,
    wishX: number,
    wishZ: number,
    landmarks: readonly LandmarkRecord[],
    structures?: readonly CollisionBody[]
  ): void {
    this.prevAirVy = this.vy;
    this.x += this.vx * dt;
    this.z += this.vz * dt;
    this.y += this.vy * dt;

    resolvePlayerCollision(this, landmarks, wishX, wishZ, this.colResult, structures);
    if (this.y <= this.colResult.groundY) {
      if (this.wasAirborne && this.prevAirVy < -1.5 && this.justLandedImpactVy === 0) {
        this.justLandedImpactVy = this.prevAirVy;
        if (this.prevAirVy < -3.0) {
          this.landingRecoveryTimer = Math.min(
            LANDING_RECOVERY_MAX_SEC,
            Math.max(LANDING_RECOVERY_MIN_SEC, Math.abs(this.prevAirVy) * 0.012)
          );
        }
      }
      this.y = this.colResult.groundY;
      this.vy = 0;
    }

    this.wasAirborne = !this.colResult.grounded;
    this.groundNormalY = this.colResult.groundNormalY;

    // Smooth visual Y over 90ms when stepping across < 0.85m causeway ledges
    const dyVisual = this.y - this.visualY;
    if (this.colResult.grounded && Math.abs(dyVisual) < MAX_SMOOTH_STEP_HEIGHT) {
      const blend = 1.0 - Math.exp(-dt / (LEDGE_SMOOTH_WINDOW_SEC * 0.333));
      this.visualY += dyVisual * blend;
    } else {
      this.visualY = this.y;
    }
  }

  private regenStaminaIfAllowed(dt: number): void {
    if (this.staminaRegenDelay <= 0 && this.stamina < 100 && this.state !== 'CLIMB') {
      const rate = this.state === 'IDLE' ? 28.0 : 20.0;
      this.stamina = Math.min(100, this.stamina + rate * dt);
    }
  }

  consumeVaultedEvent(): boolean {
    if (!this.justVaulted) return false;
    this.justVaulted = false;
    return true;
  }

  consumeDashVaultEvent(): boolean {
    if (!this.justDashVaulted) return false;
    this.justDashVaulted = false;
    return true;
  }

  consumeMantleStartedEvent(): boolean {
    if (!this.justStartedMantle) return false;
    this.justStartedMantle = false;
    return true;
  }

  consumeExhaustedEvent(): boolean {
    if (!this.justExhausted) return false;
    this.justExhausted = false;
    return true;
  }

  consumeKnittedHealEvent(): boolean {
    if (!this.justKnittedHeal) return false;
    this.justKnittedHeal = false;
    return true;
  }

  consumeUnraveledTriggerEvent(): boolean {
    if (!this.justUnraveledTrigger) return false;
    this.justUnraveledTrigger = false;
    return true;
  }

  consumeReclaimedUnravelEvent(): boolean {
    if (!this.justReclaimedUnravel) return false;
    this.justReclaimedUnravel = false;
    return true;
  }

  consumeBanishedShatterEvent(): boolean {
    if (!this.justBanishedShatter) return false;
    this.justBanishedShatter = false;
    return true;
  }

  consumeFractureHitEvent(): boolean {
    if (!this.justFractureHit) return false;
    this.justFractureHit = false;
    return true;
  }

  get isInLandingRecovery(): boolean {
    return this.landingRecoveryTimer > 0;
  }

  consumeLandingImpactVy(): number {
    const v = this.justLandedImpactVy;
    this.justLandedImpactVy = 0;
    return v;
  }

  private consumeStamina(amount: number): void {
    const prev = this.stamina;
    this.stamina = Math.max(0, this.stamina - amount * this.staminaDrainMultiplier);
    this.staminaRegenDelay = 0.55;
    if (prev > 0 && this.stamina === 0) {
      this.exhaustTimer = EXHAUSTION_LOCKOUT_SEC;
      this.justExhausted = true;
    }
  }
}
