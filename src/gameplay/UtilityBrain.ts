/**
 * Zero-Allocation Softmax Utility AI Brain (Struct-of-Arrays) for who Are (Babyl Engine).
 *
 * Core Rule:
 * - Events NEVER assign states directly. Every world event either mutates hidden continuous
 *   drives (`hunger`/`calibration`, `aggravation`, `dread`, `wound`, `fixation`) or pokes the
 *   decision clock (`applyStimulus`), and every transition emerges from temperature-scaled Softmax.
 * - Fixed-capacity 48-slot typed arrays (zero per-frame heap allocations).
 * - Deterministic per-mob temperament and Softmax rolls seeded from `worldSeed ^ mobId`.
 */

import { getWorldSeed, mix32 } from '../shared/dreamMath';

export const MAX_BRAIN_SLOTS = 48;
export const MAX_ACTIONS = 6;
export const DRIVE_DELTA_THRESHOLD = 0.28;
export const COMMITMENT_BONUS = 0.35;
export const COMMITMENT_DECAY_PER_SEC = 0.22;
export const WOUND_DECAY_PER_SEC = 0.03;
export const DEFAULT_REFLEX_DELAY_SEC = 0.10;

// Reserved unified slot partitions across active pooled entities (total <= 48)
export const BRAIN_SLOT_SKITTER_START = 0; // 0..11 (12 Salt-Skitters)
export const BRAIN_SLOT_HOUND_START = 12; // 12..14 (3 Wire-Hounds)
export const BRAIN_SLOT_APERTURE = 15; // 15 (1 Solitary Aperture)

const scratchProbs = new Float32Array(MAX_ACTIONS);

function clamp01(v: number): number {
  return v < 0.0 ? 0.0 : v > 1.0 ? 1.0 : v;
}

export function computeTemperature(aggravation: number, dread: number, volatility: number): number {
  const arousal = Math.max(aggravation, dread);
  const raw = 0.50 - 0.35 * arousal + volatility * 0.25;
  return Math.max(0.14, Math.min(0.55, raw));
}

export function sampleSoftmaxAction(
  logits: Float32Array,
  count: number,
  temperature: number,
  currentAction: number,
  commitmentBonus: number,
  rand01: number
): number {
  const invTemp = 1.0 / Math.max(0.08, temperature);
  let maxLogit = -1e9;
  for (let i = 0; i < count; i++) {
    const v = logits[i] + (i === currentAction ? commitmentBonus : 0.0);
    if (v > maxLogit) maxLogit = v;
  }
  let sum = 0.0;
  for (let i = 0; i < count; i++) {
    const v = logits[i] + (i === currentAction ? commitmentBonus : 0.0);
    const e = Math.exp((v - maxLogit) * invTemp);
    scratchProbs[i] = e;
    sum += e;
  }
  let target = rand01 * sum;
  for (let i = 0; i < count; i++) {
    target -= scratchProbs[i];
    if (target <= 0.0) return i;
  }
  return count - 1;
}

export class UtilityBrain {
  // Hidden internal drives [0.0 .. 1.0] (Aperture maps calibration -> hunger)
  readonly hunger = new Float32Array(MAX_BRAIN_SLOTS);
  readonly aggravation = new Float32Array(MAX_BRAIN_SLOTS);
  readonly dread = new Float32Array(MAX_BRAIN_SLOTS);
  readonly wound = new Float32Array(MAX_BRAIN_SLOTS);
  readonly fixation = new Float32Array(MAX_BRAIN_SLOTS);

  // Seeded individual temperament (set once on spawn from worldSeed ^ mobId)
  readonly boldness = new Float32Array(MAX_BRAIN_SLOTS); // [-0.14 .. +0.14]
  readonly volatility = new Float32Array(MAX_BRAIN_SLOTS); // [-0.12 .. +0.12]

  // Momentum & evaluation clock
  readonly commitment = new Float32Array(MAX_BRAIN_SLOTS);
  readonly decisionTimer = new Float32Array(MAX_BRAIN_SLOTS);
  readonly deltaAccum = new Float32Array(MAX_BRAIN_SLOTS);
  readonly currentAction = new Uint8Array(MAX_BRAIN_SLOTS);

  // Per-slot deterministic xorshift32 state + reusable logit scratchpad
  private readonly rngState = new Uint32Array(MAX_BRAIN_SLOTS);
  readonly logitsScratch = new Float32Array(MAX_ACTIONS);

  constructor() {
    for (let i = 0; i < MAX_BRAIN_SLOTS; i++) {
      this.rngState[i] = mix32((0x6b2f19a3 + i * 0x9e3779b9) >>> 0) || 1;
    }
  }

  private nextRand01(slotIdx: number): number {
    let x = this.rngState[slotIdx] >>> 0;
    if (x === 0) x = 0x6d2b79f5;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngState[slotIdx] = x >>> 0;
    return (x >>> 0) / 4294967296.0;
  }

  /**
   * Initializes a slot into a calm ecological baseline:
   * - aggravation=0, dread=0, wound=0, fixation=0.10..0.30, seeded hunger=0.20..0.65
   * - boldness in [-0.14, +0.14], volatility in [-0.12, +0.12]
   */
  initSlot(slotIdx: number, mobId: number, baselineAction = 0): void {
    const ws = getWorldSeed();
    const seedVal = mix32(((ws === 0 ? 0x3c6ef372 : ws) ^ Math.imul(mobId | 0, 0x27d4eb2d)) >>> 0) || 0x13579bdf;
    this.rngState[slotIdx] = seedVal;

    const rBold = this.nextRand01(slotIdx);
    const rVol = this.nextRand01(slotIdx);
    const rHunger = this.nextRand01(slotIdx);
    const rFix = this.nextRand01(slotIdx);
    const rClock = this.nextRand01(slotIdx);

    this.boldness[slotIdx] = (rBold * 2.0 - 1.0) * 0.14;
    this.volatility[slotIdx] = (rVol * 2.0 - 1.0) * 0.12;

    this.hunger[slotIdx] = 0.20 + rHunger * 0.45;
    this.aggravation[slotIdx] = 0.0;
    this.dread[slotIdx] = 0.0;
    this.wound[slotIdx] = 0.0;
    this.fixation[slotIdx] = 0.10 + rFix * 0.20;

    this.commitment[slotIdx] = 0.0;
    this.deltaAccum[slotIdx] = 0.0;
    this.currentAction[slotIdx] = baselineAction;
    this.decisionTimer[slotIdx] = 1.0 + rClock * 0.50;
  }

  /** Mutates continuous hidden drives in-place and feeds |dHunger|+|dAggr|+|dDread|+|dWound| into deltaAccum. */
  addDrives(
    slotIdx: number,
    dHunger: number,
    dAggravation: number,
    dDread: number,
    dWound: number,
    dFixation = 0.0
  ): void {
    const nextH = clamp01(this.hunger[slotIdx] + dHunger);
    const nextA = clamp01(this.aggravation[slotIdx] + dAggravation);
    const nextD = clamp01(this.dread[slotIdx] + dDread);
    const nextW = clamp01(this.wound[slotIdx] + dWound);
    const nextF = clamp01(this.fixation[slotIdx] + dFixation);

    this.deltaAccum[slotIdx] +=
      Math.abs(nextH - this.hunger[slotIdx]) +
      Math.abs(nextA - this.aggravation[slotIdx]) +
      Math.abs(nextD - this.dread[slotIdx]) +
      Math.abs(nextW - this.wound[slotIdx]);

    this.hunger[slotIdx] = nextH;
    this.aggravation[slotIdx] = nextA;
    this.dread[slotIdx] = nextD;
    this.wound[slotIdx] = nextW;
    this.fixation[slotIdx] = nextF;
  }

  /**
   * Discrete event hook (bullet hit, near-miss, ally kill, lunge miss, Bend arrival).
   * Never assigns a state directly; mutates drives and clamps decisionTimer <= reflexDelay (80-120ms flinch).
   */
  applyStimulus(
    slotIdx: number,
    dHunger: number,
    dAggravation: number,
    dDread: number,
    dWound: number,
    dFixation = 0.0,
    reflexDelay = DEFAULT_REFLEX_DELAY_SEC
  ): void {
    this.addDrives(slotIdx, dHunger, dAggravation, dDread, dWound, dFixation);
    if (this.decisionTimer[slotIdx] > reflexDelay) {
      this.decisionTimer[slotIdx] = reflexDelay;
    }
  }

  /** Advances commitment decay & decision clock; returns true if Heartbeat or Drive-Delta triggers evaluation. */
  stepShouldEvaluate(slotIdx: number, dt: number): boolean {
    this.commitment[slotIdx] = Math.max(0.0, this.commitment[slotIdx] - COMMITMENT_DECAY_PER_SEC * dt);
    this.decisionTimer[slotIdx] -= dt;
    return this.decisionTimer[slotIdx] <= 0.0 || this.deltaAccum[slotIdx] >= DRIVE_DELTA_THRESHOLD;
  }

  /** Evaluates Temperature-Scaled Softmax over `logits[0..actionCount)`, updates momentum/clock, returns chosen action. */
  evaluateSoftmax(slotIdx: number, logits: Float32Array, actionCount: number): number {
    const agg = this.aggravation[slotIdx];
    const drd = this.dread[slotIdx];
    const vol = this.volatility[slotIdx];
    const temp = computeTemperature(agg, drd, vol);
    const prevAction = this.currentAction[slotIdx];
    const rand01 = this.nextRand01(slotIdx);

    const nextAction = sampleSoftmaxAction(
      logits,
      actionCount,
      temp,
      prevAction,
      this.commitment[slotIdx],
      rand01
    );

    if (nextAction !== prevAction) {
      this.currentAction[slotIdx] = nextAction;
      this.commitment[slotIdx] = COMMITMENT_BONUS;
    }

    const arousal = Math.max(agg, drd);
    const jitter = (this.nextRand01(slotIdx) - 0.5) * 0.30;
    this.decisionTimer[slotIdx] = Math.max(0.25, 1.35 - 0.80 * arousal + jitter);
    this.deltaAccum[slotIdx] = 0.0;
    return nextAction;
  }
}
