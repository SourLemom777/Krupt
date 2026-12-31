/**
 * EcosystemBus — Zero-Allocation 16-Slot Typed-Array Sensory Ring Buffer (Babyl Engine).
 *
 * Decouples all ecological stimuli across the Mirror Flats without O(N^2) pairwise coupling
 * or per-frame heap allocations:
 *   - gunfire (Grease Gun open-bolt bursts)
 *   - footsteps (sprint / heavy landing / quiet walk)
 *   - Resonance Pulses (causeway harmonic waves)
 *   - Skitter bolts (panic flee impulses)
 *   - pack howls & deaths (Wire-Hound alerts and collapses)
 *   - Aperture beams (SEVER sweeps and lock flares)
 *   - Bend tremors (breach lock / crash / sky-arc / gravity songs)
 *   - NPC sanctuaries (calm stillness radii)
 *
 * Maintains both canonical world (x, z) and origin-shifted local (x, z) in lockstep
 * across every ±1000m floating-origin recenter.
 */

export const ECOSYSTEM_BUS_CAPACITY = 16;

export enum StimulusType {
  Gunshot = 0,
  Footstep = 1,
  Pulse = 2,
  Bolt = 3,
  Howl = 4,
  Death = 5,
  Beam = 6,
  Tremor = 7,
  Sanctuary = 8,
}

export const STIMULUS_MASK_GUNSHOT = 1 << StimulusType.Gunshot;
export const STIMULUS_MASK_FOOTSTEP = 1 << StimulusType.Footstep;
export const STIMULUS_MASK_PULSE = 1 << StimulusType.Pulse;
export const STIMULUS_MASK_BOLT = 1 << StimulusType.Bolt;
export const STIMULUS_MASK_HOWL = 1 << StimulusType.Howl;
export const STIMULUS_MASK_DEATH = 1 << StimulusType.Death;
export const STIMULUS_MASK_BEAM = 1 << StimulusType.Beam;
export const STIMULUS_MASK_TREMOR = 1 << StimulusType.Tremor;
export const STIMULUS_MASK_SANCTUARY = 1 << StimulusType.Sanctuary;
export const STIMULUS_MASK_ALL = 0x1ff;

export interface StimulusQueryOut {
  found: boolean;
  type: StimulusType;
  worldX: number;
  worldZ: number;
  localX: number;
  localZ: number;
  intensity: number;
  strength: number; // distance-attenuated intensity * remaining TTL fraction
  sourceId: number;
  distSq: number;
}

export function createStimulusQueryOut(): StimulusQueryOut {
  return {
    found: false,
    type: StimulusType.Gunshot,
    worldX: 0,
    worldZ: 0,
    localX: 0,
    localZ: 0,
    intensity: 0,
    strength: 0,
    sourceId: 0,
    distSq: 0,
  };
}

export class EcosystemBus {
  readonly worldX = new Float32Array(ECOSYSTEM_BUS_CAPACITY);
  readonly worldZ = new Float32Array(ECOSYSTEM_BUS_CAPACITY);
  readonly localX = new Float32Array(ECOSYSTEM_BUS_CAPACITY);
  readonly localZ = new Float32Array(ECOSYSTEM_BUS_CAPACITY);
  readonly radiusSq = new Float32Array(ECOSYSTEM_BUS_CAPACITY);
  readonly intensity = new Float32Array(ECOSYSTEM_BUS_CAPACITY);
  readonly ttl = new Float32Array(ECOSYSTEM_BUS_CAPACITY);
  readonly maxTtl = new Float32Array(ECOSYSTEM_BUS_CAPACITY);
  readonly type = new Uint8Array(ECOSYSTEM_BUS_CAPACITY);
  readonly sourceId = new Int32Array(ECOSYSTEM_BUS_CAPACITY);
  readonly active = new Uint8Array(ECOSYSTEM_BUS_CAPACITY);

  private writeCursor = 0;
  private originX = 0;
  private originZ = 0;
  activeCount = 0;

  clear(): void {
    this.active.fill(0);
    this.ttl.fill(0);
    this.writeCursor = 0;
    this.activeCount = 0;
  }

  /** Syncs the cached origin offset (called on reset / teleport). */
  setOrigin(originX: number, originZ: number): void {
    this.originX = originX;
    this.originZ = originZ;
    for (let i = 0; i < ECOSYSTEM_BUS_CAPACITY; i++) {
      if (this.active[i] === 0) continue;
      this.localX[i] = this.worldX[i] - originX;
      this.localZ[i] = this.worldZ[i] - originZ;
    }
  }

  /** Shifts all active stimulus local coordinates atomically on ±1000m floating-origin recenter. */
  shiftOrigin(shiftX: number, shiftZ: number): void {
    this.originX += shiftX;
    this.originZ += shiftZ;
    for (let i = 0; i < ECOSYSTEM_BUS_CAPACITY; i++) {
      if (this.active[i] === 0) continue;
      this.localX[i] -= shiftX;
      this.localZ[i] -= shiftZ;
    }
  }

  /** Emits a stimulus into the 16-slot ring buffer, overwriting the oldest slot when full. */
  emit(
    type: StimulusType,
    worldX: number,
    worldZ: number,
    radius: number,
    intensity: number,
    ttlSec = 1.6,
    sourceId = 0
  ): number {
    const r = Math.max(0.5, radius);
    const slot = this.writeCursor;
    this.writeCursor = (this.writeCursor + 1) % ECOSYSTEM_BUS_CAPACITY;

    const wasActive = this.active[slot] === 1;
    this.active[slot] = 1;
    this.type[slot] = type;
    this.worldX[slot] = worldX;
    this.worldZ[slot] = worldZ;
    this.localX[slot] = worldX - this.originX;
    this.localZ[slot] = worldZ - this.originZ;
    this.radiusSq[slot] = r * r;
    this.intensity[slot] = Math.max(0, intensity);
    const life = Math.max(0.05, ttlSec);
    this.ttl[slot] = life;
    this.maxTtl[slot] = life;
    this.sourceId[slot] = sourceId | 0;
    if (!wasActive) this.activeCount++;
    return slot;
  }

  /** Advances TTL timers and expires stale stimuli with zero allocations. */
  step(dt: number): void {
    if (dt <= 0) return;
    let alive = 0;
    for (let i = 0; i < ECOSYSTEM_BUS_CAPACITY; i++) {
      if (this.active[i] === 0) continue;
      const next = this.ttl[i] - dt;
      if (next <= 0) {
        this.active[i] = 0;
        this.ttl[i] = 0;
      } else {
        this.ttl[i] = next;
        alive++;
      }
    }
    this.activeCount = alive;
  }

  /**
   * Finds the strongest matching stimulus affecting `(wx, wz)` within its own broadcast radius
   * (optionally excluding `ignoreSourceId`). Zero allocations.
   */
  queryStrongest(
    wx: number,
    wz: number,
    typeMask: number,
    out: StimulusQueryOut,
    ignoreSourceId = -999999
  ): boolean {
    out.found = false;
    out.strength = 0;
    out.intensity = 0;
    out.distSq = 0;

    let bestScore = 0;
    for (let i = 0; i < ECOSYSTEM_BUS_CAPACITY; i++) {
      if (this.active[i] === 0) continue;
      const t = this.type[i] as StimulusType;
      if ((typeMask & (1 << t)) === 0) continue;
      if (this.sourceId[i] === ignoreSourceId) continue;

      const dx = wx - this.worldX[i];
      const dz = wz - this.worldZ[i];
      const d2 = dx * dx + dz * dz;
      const r2 = this.radiusSq[i];
      if (d2 > r2) continue;

      const distFactor = 1.0 - Math.sqrt(d2 / r2);
      const ttlFactor = this.ttl[i] / Math.max(0.05, this.maxTtl[i]);
      const score = this.intensity[i] * distFactor * (0.45 + 0.55 * ttlFactor);
      if (score > bestScore) {
        bestScore = score;
        out.found = true;
        out.type = t;
        out.worldX = this.worldX[i];
        out.worldZ = this.worldZ[i];
        out.localX = this.localX[i];
        out.localZ = this.localZ[i];
        out.intensity = this.intensity[i];
        out.strength = score;
        out.sourceId = this.sourceId[i];
        out.distSq = d2;
      }
    }
    return out.found;
  }

  /** Sums attenuated stimulus influence inside `(wx, wz)` for a given bitmask. */
  sumInfluence(wx: number, wz: number, typeMask: number, ignoreSourceId = -999999): number {
    let total = 0;
    for (let i = 0; i < ECOSYSTEM_BUS_CAPACITY; i++) {
      if (this.active[i] === 0) continue;
      const t = this.type[i] as StimulusType;
      if ((typeMask & (1 << t)) === 0) continue;
      if (this.sourceId[i] === ignoreSourceId) continue;

      const dx = wx - this.worldX[i];
      const dz = wz - this.worldZ[i];
      const d2 = dx * dx + dz * dz;
      const r2 = this.radiusSq[i];
      if (d2 > r2) continue;
      const distFactor = 1.0 - Math.sqrt(d2 / r2);
      const ttlFactor = this.ttl[i] / Math.max(0.05, this.maxTtl[i]);
      total += this.intensity[i] * distFactor * ttlFactor;
    }
    return total;
  }

  /** Returns true if any matching stimulus covers `(wx, wz)`. */
  hasNearby(wx: number, wz: number, typeMask: number): boolean {
    for (let i = 0; i < ECOSYSTEM_BUS_CAPACITY; i++) {
      if (this.active[i] === 0) continue;
      if ((typeMask & (1 << this.type[i])) === 0) continue;
      const dx = wx - this.worldX[i];
      const dz = wz - this.worldZ[i];
      if (dx * dx + dz * dz <= this.radiusSq[i]) return true;
    }
    return false;
  }
}
