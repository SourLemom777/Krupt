/**
 * Decelerating Chalk-Lead Ballistics & 48-Slot Zero-GC Projectile Pool (Babyl Engine).
 *
 * Physics:
 * - Launch velocity: 34 m/s along aim direction (+6° bore zeroing + manual -8°..+18° pitch nudge)
 *   plus 30% player horizontal velocity inheritance at launch (rewarding Slide-by drive-bys
 *   and backward kiting tracer curtains).
 * - Fixed-step integration: aerodynamic drag `exp(-1.25 * dt)` & gravity `-13.5 m/s^2`.
 * - Swept segment intersection against Wire-Hound porcelain masks/bodies, The Aperture prism
 *   core & shutter frame, Salt-Skitters, dropped Mask Shard, Landmark/Structure AABBs,
 *   terrain heightfield & Mirror Flats water surface.
 * - Zero per-frame heap allocations; instances pack cleanly into 1 instanced WebGL2 draw call.
 */

import type { LandmarkRecord, StructureRecord } from '../core/BabylTypes';
import { MIRROR_FLAT_WATER_Y, getDreamHeight } from '../shared/dreamMath';
import type { EntityManager } from './EntityManager';
import type { ThreatManager } from './ThreatManager';

export const PROJECTILE_POOL_SIZE = 48;
export const TRACER_INSTANCE_FLOATS = 8;
export const TRACER_INSTANCE_BYTES = TRACER_INSTANCE_FLOATS * 4;

export const MAGAZINE_SIZE = 30;
export const INFINITE_RESERVE = 999;
export const FIRE_INTERVAL_SEC = 0.142; // ~420 RPM open-bolt Grease Gun
export const RELOAD_DURATION_SEC = 1.6;
export const MUZZLE_SPEED_MPS = 34.0;
export const BORE_ZERO_RAD = (6.0 * Math.PI) / 180;
export const PITCH_NUDGE_MIN_RAD = (-8.0 * Math.PI) / 180;
export const PITCH_NUDGE_MAX_RAD = (18.0 * Math.PI) / 180;
export const PLAYER_VEL_INHERIT = 0.30;
export const AIR_DRAG_PER_SEC = 1.25;
export const GRAVITY_MPS2 = 13.5;
export const MAX_SLUG_AGE_SEC = 2.6;

/**
 * Computes base aim pitch (before BORE_ZERO_RAD) so a heavy decelerating slug (34 m/s, 1.25 drag)
 * launched from muzzle hits `(horizDist, deltaY)` cleanly under `gravityMult` (default 1.0).
 */
export function computeBallisticAimPitch(
  horizDist: number,
  deltaY: number,
  gravityMult = 1.0
): number {
  const d = Math.max(0.5, horizDist);
  const k = AIR_DRAG_PER_SEC;
  const v0 = MUZZLE_SPEED_MPS;
  const gEff = GRAVITY_MPS2 * Math.max(0.05, gravityMult);
  let theta = Math.atan2(deltaY, d);
  for (let iter = 0; iter < 6; iter++) {
    const vh = Math.max(4.0, v0 * Math.cos(theta));
    const ratio = Math.min(0.94, (d * k) / vh);
    const tFlight = Math.min(MAX_SLUG_AGE_SEC, -Math.log(Math.max(0.06, 1.0 - ratio)) / k);
    const reqVy = (deltaY + 0.5 * gEff * tFlight * tFlight) / Math.max(0.02, tFlight);
    const reqVh = (d * k) / Math.max(0.02, 1.0 - Math.exp(-k * tFlight));
    const nextTheta = Math.max(-0.6, Math.min(0.85, Math.atan2(reqVy, reqVh)));
    theta = theta * 0.35 + nextTheta * 0.65;
  }
  return theta - BORE_ZERO_RAD;
}

export type ImpactSurfaceKind = 'water' | 'stone' | 'body' | 'weakpoint' | 'armor' | 'mask_shard';

export interface ProjectileImpactEvent {
  kind: ImpactSurfaceKind;
  worldX: number;
  worldY: number;
  worldZ: number;
  weakPoint: boolean;
  killed: boolean;
}

export interface ProjectileStepContext {
  originOffsetX: number;
  originOffsetZ: number;
  maskShardActive: boolean;
  maskShardLocalX: number;
  maskShardY: number;
  maskShardLocalZ: number;
  /** Optional zero-GC Bend gravity sampler writing `[gMult, impX, impY, impZ]`. */
  sampleGravityField?: (wx: number, wy: number, wz: number, outMod: Float32Array) => boolean;
}

const IMPACT_EVENT_CAP = 24;

/**
 * Kay-Kajiya slab intersection for segment `A -> B` against axis-aligned box `[min, max]`.
 * Returns normalized hit fraction `t in [0, 1]` or `-1` on miss.
 */
export function segmentIntersectsAABB(
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number
): number {
  let tMin = 0.0;
  let tMax = 1.0;

  const dx = bx - ax;
  if (Math.abs(dx) < 1e-8) {
    if (ax < minX || ax > maxX) return -1;
  } else {
    const invD = 1.0 / dx;
    let t1 = (minX - ax) * invD;
    let t2 = (maxX - ax) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return -1;
  }

  const dy = by - ay;
  if (Math.abs(dy) < 1e-8) {
    if (ay < minY || ay > maxY) return -1;
  } else {
    const invD = 1.0 / dy;
    let t1 = (minY - ay) * invD;
    let t2 = (maxY - ay) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return -1;
  }

  const dz = bz - az;
  if (Math.abs(dz) < 1e-8) {
    if (az < minZ || az > maxZ) return -1;
  } else {
    const invD = 1.0 / dz;
    let t1 = (minZ - az) * invD;
    let t2 = (maxZ - az) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return -1;
  }

  return tMin;
}

function pointToSegmentDistSq3D(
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
  let t = 0;
  if (lenSq > 1e-8) {
    t = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / lenSq;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
  }
  const cx = ax + abx * t - px;
  const cy = ay + aby * t - py;
  const cz = az + abz * t - pz;
  return cx * cx + cy * cy + cz * cz;
}

export class ProjectileSystem {
  // Pre-allocated 48-slot pool (canonical local space relative to originOffset)
  readonly localX = new Float32Array(PROJECTILE_POOL_SIZE);
  readonly localY = new Float32Array(PROJECTILE_POOL_SIZE);
  readonly localZ = new Float32Array(PROJECTILE_POOL_SIZE);
  readonly prevLocalX = new Float32Array(PROJECTILE_POOL_SIZE);
  readonly prevLocalY = new Float32Array(PROJECTILE_POOL_SIZE);
  readonly prevLocalZ = new Float32Array(PROJECTILE_POOL_SIZE);
  readonly velX = new Float32Array(PROJECTILE_POOL_SIZE);
  readonly velY = new Float32Array(PROJECTILE_POOL_SIZE);
  readonly velZ = new Float32Array(PROJECTILE_POOL_SIZE);
  readonly age = new Float32Array(PROJECTILE_POOL_SIZE);
  readonly active = new Uint8Array(PROJECTILE_POOL_SIZE);
  readonly nearMissed = new Uint8Array(PROJECTILE_POOL_SIZE);

  /** GPU instance staging buffer (384 floats, zero allocations per frame). */
  readonly instanceData = new Float32Array(PROJECTILE_POOL_SIZE * TRACER_INSTANCE_FLOATS);
  activeCount = 0;

  private writeIdx = 0;

  // Grease Gun magazine & open-bolt cadence state
  magazine = MAGAZINE_SIZE;
  reserve = INFINITE_RESERVE;
  fireCooldown = 0;
  reloading = false;
  reloadTimer = 0;
  reloadStageEvent: 'none' | 'eject' | 'seat' = 'none';
  private reloadSeatTriggered = false;
  recoilKick = 0;
  manualPitchNudgeRad = 0;

  // Pre-allocated impact event queue drained each fixedStep by Engine
  private readonly impactEvents: ProjectileImpactEvent[] = [];
  private evtRead = 0;
  private evtWrite = 0;
  private readonly gravModScratch = new Float32Array(4);

  constructor() {
    for (let i = 0; i < IMPACT_EVENT_CAP; i++) {
      this.impactEvents.push({
        kind: 'stone',
        worldX: 0,
        worldY: 0,
        worldZ: 0,
        weakPoint: false,
        killed: false,
      });
    }
  }

  reset(): void {
    this.active.fill(0);
    this.nearMissed.fill(0);
    this.age.fill(0);
    this.activeCount = 0;
    this.writeIdx = 0;
    this.magazine = MAGAZINE_SIZE;
    this.reserve = INFINITE_RESERVE;
    this.fireCooldown = 0;
    this.reloading = false;
    this.reloadTimer = 0;
    this.reloadStageEvent = 'none';
    this.reloadSeatTriggered = false;
    this.recoilKick = 0;
    this.manualPitchNudgeRad = 0;
    this.evtRead = 0;
    this.evtWrite = 0;
  }

  /** Shifts all in-flight projectile coordinates cleanly across ±1000m origin recenters. */
  shiftOrigin(shiftX: number, shiftZ: number): void {
    for (let i = 0; i < PROJECTILE_POOL_SIZE; i++) {
      if (this.active[i] === 0) continue;
      this.localX[i] -= shiftX;
      this.localZ[i] -= shiftZ;
      this.prevLocalX[i] -= shiftX;
      this.prevLocalZ[i] -= shiftZ;
    }
  }

  adjustManualPitch(deltaRad: number): void {
    this.manualPitchNudgeRad = Math.max(
      PITCH_NUDGE_MIN_RAD,
      Math.min(PITCH_NUDGE_MAX_RAD, this.manualPitchNudgeRad + deltaRad)
    );
  }

  get reloadProgress(): number {
    if (!this.reloading) return 0;
    return Math.max(0, Math.min(1, 1.0 - this.reloadTimer / RELOAD_DURATION_SEC));
  }

  startReload(): boolean {
    if (this.reloading || this.magazine >= MAGAZINE_SIZE || this.reserve <= 0) {
      return false;
    }
    this.reloading = true;
    this.reloadTimer = RELOAD_DURATION_SEC;
    this.reloadSeatTriggered = false;
    this.reloadStageEvent = 'eject';
    return true;
  }

  /** Guarantees >= minRounds inside mag on entering The Unraveling so Shard reclaim is never soft-locked. */
  grantEmergencyRounds(minRounds = 8): void {
    if (this.magazine < minRounds) {
      this.magazine = minRounds;
      this.reloading = false;
      this.reloadTimer = 0;
    }
  }

  private pushImpact(
    kind: ImpactSurfaceKind,
    worldX: number,
    worldY: number,
    worldZ: number,
    weakPoint: boolean,
    killed: boolean
  ): void {
    const next = (this.evtWrite + 1) % IMPACT_EVENT_CAP;
    if (next === this.evtRead) return;
    const ev = this.impactEvents[this.evtWrite];
    ev.kind = kind;
    ev.worldX = worldX;
    ev.worldY = worldY;
    ev.worldZ = worldZ;
    ev.weakPoint = weakPoint;
    ev.killed = killed;
    this.evtWrite = next;
  }

  popImpactEvent(): ProjectileImpactEvent | null {
    if (this.evtRead === this.evtWrite) return null;
    const ev = this.impactEvents[this.evtRead];
    this.evtRead = (this.evtRead + 1) % IMPACT_EVENT_CAP;
    return ev;
  }

  /**
   * Attempts to fire a 34 m/s chalk-lead slug from `(muzzleX, muzzleY, muzzleZ)`.
   * Returns `true` when a round actually discharges this step.
   */
  tryFire(
    muzzleLocalX: number,
    muzzleLocalY: number,
    muzzleLocalZ: number,
    aimYaw: number,
    aimBasePitchRad: number,
    playerVx: number,
    playerVz: number
  ): boolean {
    if (this.reloading || this.fireCooldown > 0) return false;
    if (this.magazine <= 0) {
      this.startReload();
      return false;
    }

    const totalPitch = aimBasePitchRad + BORE_ZERO_RAD + this.manualPitchNudgeRad;
    const cosP = Math.cos(totalPitch);
    const sinP = Math.sin(totalPitch);
    const dirX = Math.sin(aimYaw) * cosP;
    const dirY = sinP;
    const dirZ = Math.cos(aimYaw) * cosP;

    const slot = this.writeIdx;
    this.writeIdx = (this.writeIdx + 1) % PROJECTILE_POOL_SIZE;

    this.localX[slot] = muzzleLocalX;
    this.localY[slot] = muzzleLocalY;
    this.localZ[slot] = muzzleLocalZ;
    this.prevLocalX[slot] = muzzleLocalX;
    this.prevLocalY[slot] = muzzleLocalY;
    this.prevLocalZ[slot] = muzzleLocalZ;
    this.velX[slot] = dirX * MUZZLE_SPEED_MPS + playerVx * PLAYER_VEL_INHERIT;
    this.velY[slot] = dirY * MUZZLE_SPEED_MPS;
    this.velZ[slot] = dirZ * MUZZLE_SPEED_MPS + playerVz * PLAYER_VEL_INHERIT;
    this.age[slot] = 0;
    this.active[slot] = 1;
    this.nearMissed[slot] = 0;

    this.magazine -= 1;
    this.fireCooldown = FIRE_INTERVAL_SEC;
    this.recoilKick = 1.0;

    if (this.magazine === 0) {
      this.startReload();
    }
    this.syncInstanceData();
    return true;
  }

  /**
   * Fixed-step ballistic update, aerodynamic drag/gravity integration, and swept collision.
   * Zero heap allocations.
   */
  step(
    dt: number,
    ctx: ProjectileStepContext,
    threats: ThreatManager,
    entities: EntityManager,
    landmarks: readonly LandmarkRecord[],
    structures: readonly StructureRecord[]
  ): void {
    if (dt <= 0) return;

    this.reloadStageEvent = 'none';
    if (this.fireCooldown > 0) {
      this.fireCooldown = Math.max(0, this.fireCooldown - dt);
    }
    if (this.recoilKick > 0) {
      this.recoilKick = Math.max(0, this.recoilKick - dt / 0.09);
    }
    if (this.reloading) {
      this.reloadTimer -= dt;
      if (!this.reloadSeatTriggered && this.reloadTimer <= RELOAD_DURATION_SEC * 0.25) {
        this.reloadSeatTriggered = true;
        this.reloadStageEvent = 'seat';
      }
      if (this.reloadTimer <= 0) {
        this.reloading = false;
        this.reloadTimer = 0;
        this.magazine = MAGAZINE_SIZE;
      }
    }

    const drag = Math.exp(-AIR_DRAG_PER_SEC * dt);
    const ox = ctx.originOffsetX;
    const oz = ctx.originOffsetZ;

    for (let i = 0; i < PROJECTILE_POOL_SIZE; i++) {
      if (this.active[i] === 0) continue;

      this.age[i] += dt;
      if (this.age[i] >= MAX_SLUG_AGE_SEC) {
        this.active[i] = 0;
        continue;
      }

      const axLocal = this.localX[i];
      const ayLocal = this.localY[i];
      const azLocal = this.localZ[i];
      this.prevLocalX[i] = axLocal;
      this.prevLocalY[i] = ayLocal;
      this.prevLocalZ[i] = azLocal;

      let gMult = 1.0;
      let impX = 0.0;
      let impY = 0.0;
      let impZ = 0.0;
      if (ctx.sampleGravityField) {
        const gm = this.gravModScratch;
        if (ctx.sampleGravityField(axLocal + ox, ayLocal, azLocal + oz, gm)) {
          gMult = gm[0];
          impX = gm[1];
          impY = gm[2];
          impZ = gm[3];
        }
      }

      const vx = this.velX[i] * drag + impX * dt * 0.25;
      const vy = this.velY[i] + (impY * 0.45 - GRAVITY_MPS2 * gMult) * dt;
      const vz = this.velZ[i] * drag + impZ * dt * 0.25;
      this.velX[i] = vx;
      this.velY[i] = vy;
      this.velZ[i] = vz;

      const bxLocal = axLocal + vx * dt;
      const byLocal = ayLocal + vy * dt;
      const bzLocal = azLocal + vz * dt;
      this.localX[i] = bxLocal;
      this.localY[i] = byLocal;
      this.localZ[i] = bzLocal;

      const speed = Math.hypot(vx, vy, vz);
      const axW = axLocal + ox;
      const azW = azLocal + oz;
      const bxW = bxLocal + ox;
      const bzW = bzLocal + oz;

      let bestT = 2.0;
      let hitKind: ImpactSurfaceKind | null = null;
      let hitHoundIdx = -1;
      let hitSkitterIdx = -1;
      let hitApertureCore = false;
      let hitDamage = 0;

      // 1. Dropped Mask Shard reclaim check (shot twice from range restores Fracture 1)
      if (ctx.maskShardActive) {
        const distSq = pointToSegmentDistSq3D(
          ctx.maskShardLocalX,
          ctx.maskShardY + 0.35,
          ctx.maskShardLocalZ,
          axLocal,
          ayLocal,
          azLocal,
          bxLocal,
          byLocal,
          bzLocal
        );
        if (distSq <= 0.92 * 0.92) {
          this.active[i] = 0;
          this.pushImpact(
            'mask_shard',
            ctx.maskShardLocalX + ox,
            ctx.maskShardY + 0.35,
            ctx.maskShardLocalZ + oz,
            true,
            false
          );
          continue;
        }
      }

      // 2. Wire-Hound rotated mask weak point & chassis body checks
      for (let hIdx = 0; hIdx < threats.hounds.length; hIdx++) {
        const h = threats.hounds[hIdx];
        if (!h.active || h.state === 'vaporized') continue;
        const dx = bxW - h.worldX;
        const dz = bzW - h.worldZ;
        if (dx * dx + dz * dz > 16.0) continue;

        const invS = 1.0 / Math.max(0.5, h.scale);
        const cosY = Math.cos(h.yaw);
        const sinY = Math.sin(h.yaw);
        const adx = axW - h.worldX;
        const adz = azW - h.worldZ;
        const alx = (adx * cosY - adz * sinY) * invS;
        const aly = (ayLocal - h.worldY) * invS;
        const alz = (adx * sinY + adz * cosY) * invS;
        const blx = (dx * cosY - dz * sinY) * invS;
        const bly = (byLocal - h.worldY) * invS;
        const blz = (dx * sinY + dz * cosY) * invS;

        // Porcelain face-plate weak point (#E2DDD2 at (0, 0.98, 0.53))
        const tMask = segmentIntersectsAABB(
          alx, aly, alz, blx, bly, blz,
          -0.24, 0.72, 0.34,
           0.24, 1.24, 0.74
        );
        if (tMask >= 0 && tMask < bestT) {
          bestT = tMask;
          hitKind = 'weakpoint';
          hitHoundIdx = hIdx;
          hitSkitterIdx = -1;
          hitDamage = 0.72;
        }

        // Main skeletal iron chassis & tripod frame
        const tBody = segmentIntersectsAABB(
          alx, aly, alz, blx, bly, blz,
          -0.38, 0.0, -0.56,
           0.38, 1.16, 0.46
        );
        if (tBody >= 0 && tBody < bestT) {
          bestT = tBody;
          hitKind = 'body';
          hitHoundIdx = hIdx;
          hitSkitterIdx = -1;
          hitDamage = 0.24;
        }
      }

      // 3. The Aperture core prism & hollow shutter frame
      const ap = threats.aperture;
      if (ap.active) {
        const adx = bxW - ap.worldX;
        const adz = bzW - ap.worldZ;
        if (adx * adx + adz * adz <= 64.0) {
          const cosY = Math.cos(ap.yaw);
          const sinY = Math.sin(ap.yaw);
          const sax = axW - ap.worldX;
          const saz = azW - ap.worldZ;
          const alx = sax * cosY - saz * sinY;
          const aly = ayLocal - ap.worldY;
          const alz = sax * sinY + saz * cosY;
          const blx = adx * cosY - adz * sinY;
          const bly = byLocal - ap.worldY;
          const blz = adx * sinY + adz * cosY;

          // Spinning center sodium prism at y=4.6
          const tCore = segmentIntersectsAABB(
            alx, aly, alz, blx, bly, blz,
            -1.15, 3.15, -1.15,
             1.15, 6.05,  1.15
          );
          if (tCore >= 0 && tCore < bestT) {
            bestT = tCore;
            const lensExposed = ap.shutterClose < 0.55;
            hitKind = lensExposed ? 'weakpoint' : 'armor';
            hitHoundIdx = -1;
            hitSkitterIdx = -1;
            hitApertureCore = lensExposed;
          } else {
            // Outer stone/iron frame blocks (hollow opening excluded when shutters open)
            const tFrame = segmentIntersectsAABB(
              alx, aly, alz, blx, bly, blz,
              -3.95, 0.0, -1.1,
               3.95, 8.35, 1.1
            );
            if (tFrame >= 0 && tFrame < bestT) {
              const hx = alx + (blx - alx) * tFrame;
              const hy = aly + (bly - aly) * tFrame;
              const insideHollowWindow = Math.abs(hx) < 2.75 && hy > 1.85 && hy < 7.35;
              if (!insideHollowWindow || ap.shutterClose >= 0.55) {
                bestT = tFrame;
                hitKind = 'armor';
                hitHoundIdx = -1;
                hitSkitterIdx = -1;
                hitApertureCore = false;
              }
            }
          }
        }
      }

      // 4. Salt-Skitter check
      for (let sIdx = 0; sIdx < entities.skitters.length; sIdx++) {
        const s = entities.skitters[sIdx];
        if (!s.active || s.state === 'vanished') continue;
        const distSq = pointToSegmentDistSq3D(
          s.worldX,
          s.worldY + 0.35,
          s.worldZ,
          axW,
          ayLocal,
          azW,
          bxW,
          byLocal,
          bzW
        );
        if (distSq <= 0.52 * 0.52) {
          const tEst = 0.5;
          if (tEst < bestT) {
            bestT = tEst;
            hitKind = 'body';
            hitSkitterIdx = sIdx;
            hitHoundIdx = -1;
            hitApertureCore = false;
            hitDamage = 0.45;
          }
        }
      }

      // 5. Landmark & Structure AABB collision
      for (let li = 0; li < landmarks.length; li++) {
        const lm = landmarks[li];
        const ldx = bxW - lm.worldX;
        const ldz = bzW - lm.worldZ;
        if (ldx * ldx + ldz * ldz > 58.0 * 58.0) continue;
        const boxes = lm.colliders;
        for (let bi = 0; bi < boxes.length; bi++) {
          const box = boxes[bi];
          const tBox = segmentIntersectsAABB(
            axW, ayLocal, azW, bxW, byLocal, bzW,
            box.minX, box.minY, box.minZ, box.maxX, box.maxY, box.maxZ
          );
          if (tBox >= 0 && tBox < bestT) {
            bestT = tBox;
            hitKind = 'stone';
            hitHoundIdx = -1;
            hitSkitterIdx = -1;
            hitApertureCore = false;
          }
        }
      }
      for (let si = 0; si < structures.length; si++) {
        const st = structures[si];
        const sdx = bxW - st.worldX;
        const sdz = bzW - st.worldZ;
        if (sdx * sdx + sdz * sdz > 44.0 * 44.0) continue;
        const boxes = st.colliders;
        for (let bi = 0; bi < boxes.length; bi++) {
          const box = boxes[bi];
          const tBox = segmentIntersectsAABB(
            axW, ayLocal, azW, bxW, byLocal, bzW,
            box.minX, box.minY, box.minZ, box.maxX, box.maxY, box.maxZ
          );
          if (tBox >= 0 && tBox < bestT) {
            bestT = tBox;
            hitKind = 'stone';
            hitHoundIdx = -1;
            hitSkitterIdx = -1;
            hitApertureCore = false;
          }
        }
      }

      // 6. Terrain & Mirror Flats water surface intersection
      const groundAtB = getDreamHeight(bxW, bzW);
      const surfaceAtB = Math.max(groundAtB, MIRROR_FLAT_WATER_Y + 0.02);
      if (byLocal <= surfaceAtB) {
        const groundAtA = getDreamHeight(axW, azW);
        const surfaceAtA = Math.max(groundAtA, MIRROR_FLAT_WATER_Y + 0.02);
        const dA = ayLocal - surfaceAtA;
        const dB = byLocal - surfaceAtB;
        const tSurf = dA > 0 && dB <= 0 ? Math.max(0, Math.min(1, dA / (dA - dB))) : 1.0;
        if (tSurf < bestT) {
          bestT = tSurf;
          const hxW = axW + (bxW - axW) * tSurf;
          const hzW = azW + (bzW - azW) * tSurf;
          const gy = getDreamHeight(hxW, hzW);
          hitKind = gy <= MIRROR_FLAT_WATER_Y + 0.02 ? 'water' : 'stone';
          hitHoundIdx = -1;
          hitSkitterIdx = -1;
          hitApertureCore = false;
        }
      }

      if (hitKind !== null) {
        const tClamped = Math.max(0, Math.min(1, bestT));
        const hxW = axW + (bxW - axW) * tClamped;
        const hy = ayLocal + (byLocal - ayLocal) * tClamped;
        const hzW = azW + (bzW - azW) * tClamped;
        let killed = false;

        if (hitHoundIdx >= 0) {
          killed = threats.notifyProjectileImpact(hitHoundIdx, speed, hitDamage);
        } else if (hitSkitterIdx >= 0) {
          entities.notifyProjectileImpact(hitSkitterIdx, speed, hitDamage);
        } else if (ap.active && (hitApertureCore || hitKind === 'armor')) {
          killed = threats.notifyApertureImpact(speed, hitApertureCore);
        }

        this.pushImpact(hitKind, hxW, hy, hzW, hitKind === 'weakpoint', killed);
        this.active[i] = 0;
        continue;
      }

      // Near-miss Softmax agitation / dread check (fires once when slug passes within ~5.2m of a threat/skitter)
      if (this.nearMissed[i] === 0) {
        const midX = (axW + bxW) * 0.5;
        const midZ = (azW + bzW) * 0.5;
        let triggered = false;
        for (let hi = 0; hi < threats.hounds.length; hi++) {
          const h = threats.hounds[hi];
          if (!h.active || h.state === 'vaporized') continue;
          const dx = h.worldX - midX;
          const dz = h.worldZ - midZ;
          if (dx * dx + dz * dz <= 5.2 * 5.2) {
            triggered = true;
            break;
          }
        }
        if (!triggered) {
          for (let si = 0; si < entities.skitters.length; si++) {
            const s = entities.skitters[si];
            if (!s.active || s.state === 'vanished') continue;
            const dx = s.worldX - midX;
            const dz = s.worldZ - midZ;
            if (dx * dx + dz * dz <= 4.5 * 4.5) {
              triggered = true;
              break;
            }
          }
        }
        if (triggered) {
          threats.notifyProjectileNearMiss(midX, midZ, 5.2);
          entities.notifyProjectileNearMiss(midX, midZ, 4.5);
          this.nearMissed[i] = 1;
        }
      }
    }

    this.syncInstanceData();
  }

  /** Zero-GC pack of active tracer quads into contiguous GPU instance array (8 floats/instance). */
  syncInstanceData(): void {
    let count = 0;
    const out = this.instanceData;
    const tailScale = 0.08;
    for (let i = 0; i < PROJECTILE_POOL_SIZE; i++) {
      if (this.active[i] === 0) continue;
      const vx = this.velX[i];
      const vy = this.velY[i];
      const vz = this.velZ[i];
      const speed = Math.hypot(vx, vy, vz);
      const tailLen = Math.max(1.0, Math.min(3.2, speed * tailScale));
      const invSpd = speed > 0.001 ? 1.0 / speed : 0;
      const o = count * TRACER_INSTANCE_FLOATS;
      out[o] = this.localX[i];
      out[o + 1] = this.localY[i];
      out[o + 2] = this.localZ[i];
      out[o + 3] = 0.22; // full quad width (aQuad.x spans [-0.5, 0.5]) in meters
      out[o + 4] = -vx * invSpd * tailLen;
      out[o + 5] = -vy * invSpd * tailLen;
      out[o + 6] = -vz * invSpd * tailLen;
      out[o + 7] = Math.max(0.55, Math.min(1.0, speed / MUZZLE_SPEED_MPS));
      count++;
    }
    this.activeCount = count;
  }
}
