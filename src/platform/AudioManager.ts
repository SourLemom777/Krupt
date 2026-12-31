/**
 * Mobile-first, zero-asset procedural Web Audio API soundscape for who Are (Babyl Engine).
 *
 * Architecture:
 * - Single shared 3-second white-noise & pink-noise AudioBuffers created once on unlock
 * - Master chain: MainBus -> HighPass (65Hz) -> DynamicsCompressor (-14dB, 4:1) -> MasterGain
 * - Stereo ping-pong slapback reverb (115ms / 178ms, 0.26 feedback, 1.1kHz LP) with dynamic wet send
 * - Stride-synced 4-surface footsteps (±8% pitch jitter): water, causeway, shore, dry
 * - Reactive altitude & glide pink-noise wind (2 bandpass filters + 680–1150Hz Q=4.5 glide whistle)
 * - 2-operator D-Lydian FM voices (1 : 2.756 ratio, capped at 8 concurrent transient voices)
 *   tuned to [D3, E3, A3, C#4, F#4, A4] for pickups, NPC proximity hum & StereoPanner spatial cues
 * - Phone-speaker-audible Skyward Monolith Drift drone (55Hz + 110Hz + 165Hz harmonics)
 * - Zero per-frame heap allocations; never ramps exponentially to 0 (0.0001 / setTargetAtTime)
 * - Full cleanup via onended node disconnection; safe no-op fallback when AudioContext unavailable
 */

import type { AnomalyState } from '../gameplay/AnomalyEventManager';
import type { ResourceType } from '../core/BabylTypes';
import type { StorageLike } from '../world/ResourceSystem';

export const AUDIO_STORAGE_KEY = 'whoare.phase4.audio.muted.v1';
export const AUDIO_MASTER_GAIN = 0.42;
export const MAX_TRANSIENT_VOICES = 8;
export const FM_MOD_RATIO = 2.756;

/** D-Lydian scale frequencies [D3, E3, A3, C#4, F#4, A4]. */
export const D_LYDIAN_HZ: readonly number[] = [
  146.83, // D3
  164.81, // E3
  220.0,  // A3
  277.18, // C#4
  369.99, // F#4
  440.0,  // A4
];

export type SurfaceType = 'water' | 'causeway' | 'shore' | 'dry';

export type AudioContextFactory = () => AudioContext | null;

/** Pre-allocated per-frame input struct passed from Engine.fixedStep (zero GC). */
export interface AudioFrameParams {
  anomaly: AnomalyState;
  playerY: number;
  horizSpeed: number;
  isGliding: boolean;
  inCrater: boolean;
  /** 0..1 proximity acoustic enclosure near landmarks, viaducts, and inside amphitheater craters. */
  reverbEnclosure: number;
  /** 0..1 proximity to nearest solitary landmark NPC. */
  npcProximity: number;
}

const NOISE_BUFFER_SEC = 3.0;
const MIN_EXP_GAIN = 0.0001;
const RAMP_SEC = 0.14;

/** Classifies footstep terrain surface from canonical player height & causeway flag. */
export function classifySurfaceType(worldY: number, onStoneCauseway: boolean): SurfaceType {
  if (onStoneCauseway && worldY >= -0.05 && worldY <= 1.2) {
    return 'causeway';
  }
  if (worldY <= 0.06) {
    return 'water';
  }
  if (worldY <= 0.45) {
    return 'shore';
  }
  return 'dry';
}

/** Deterministic/injectable ±8% pitch jitter factor in [0.92, 1.08]. */
export function computePitchJitter(rng: () => number = Math.random): number {
  const r = rng();
  const c = r < 0 ? 0 : r > 1 ? 1 : r;
  return 0.92 + c * 0.16;
}

/** Computes stereo pan in [-1, 1] for a canonical target relative to camera yaw. */
export function computeStereoPan(
  targetWorldX: number,
  targetWorldZ: number,
  playerWorldX: number,
  playerWorldZ: number,
  camYaw: number
): number {
  const dx = targetWorldX - playerWorldX;
  const dz = targetWorldZ - playerWorldZ;
  const len = Math.hypot(dx, dz);
  if (len < 1e-3) return 0;
  // Camera right vector matches Engine.ts: rightX = cos(camYaw), rightZ = -sin(camYaw)
  const rightX = Math.cos(camYaw);
  const rightZ = -Math.sin(camYaw);
  const pan = (dx * rightX + dz * rightZ) / len;
  return pan < -1 ? -1 : pan > 1 ? 1 : pan;
}

function defaultAudioContextFactory(): AudioContext | null {
  if (typeof window === 'undefined') return null;
  const win = window as unknown as {
    AudioContext?: typeof AudioContext;
    webkitAudioContext?: typeof AudioContext;
  };
  const Ctor = win.AudioContext || win.webkitAudioContext;
  if (!Ctor) return null;
  try {
    return new Ctor();
  } catch {
    return null;
  }
}

export class AudioManager {
  private readonly storage: StorageLike | null;
  private readonly factory: AudioContextFactory;

  private ctx: AudioContext | null = null;
  private graphBuilt = false;
  private _muted = false;
  private unlocked = false;
  private suspended = false;
  private disposed = false;

  // Master chain & ping-pong slapback reverb
  private mainBus: GainNode | null = null;
  private masterGain: GainNode | null = null;
  private reverbSend: GainNode | null = null;

  // Shared 3-second noise buffers (allocated once on unlock)
  private whiteNoiseBuf: AudioBuffer | null = null;
  private pinkNoiseBuf: AudioBuffer | null = null;

  // Continuous buses: Skyward drone (55/110/165Hz), reactive wind, glide whistle, NPC hum
  private droneOsc55: OscillatorNode | null = null;
  private droneOsc110: OscillatorNode | null = null;
  private droneOsc165: OscillatorNode | null = null;
  private droneGain: GainNode | null = null;

  private windSource: AudioBufferSourceNode | null = null;
  private windBpLow: BiquadFilterNode | null = null;
  private windBpHigh: BiquadFilterNode | null = null;
  private windGain: GainNode | null = null;
  private windWhistleBp: BiquadFilterNode | null = null;
  private windWhistleGain: GainNode | null = null;

  private npcOscA: OscillatorNode | null = null;
  private npcOscB: OscillatorNode | null = null;
  private npcGain: GainNode | null = null;

  private skimSource: AudioBufferSourceNode | null = null;
  private skimFilter: BiquadFilterNode | null = null;
  private skimGain: GainNode | null = null;
  private apLockCarrier: OscillatorNode | null = null;
  private apLockMod: OscillatorNode | null = null;
  private apLockModGain: GainNode | null = null;
  private apLockGain: GainNode | null = null;
  private apLockPanner: StereoPannerNode | null = null;

  // Transient voice cap tracker (strict <= 8 concurrent FM/one-shot voices)
  private _activeVoices = 0;

  // Cached parameter targets to avoid redundant Web Audio scheduling
  private lastDrone = -1;
  private lastWindGain = -1;
  private lastWindLowFreq = -1;
  private lastWindHighFreq = -1;
  private lastWhistleFreq = -1;
  private lastWhistleGain = -1;
  private lastReverbSend = -1;
  private lastNpcGain = -1;
  private lastSkimGain = -1;
  private lastSkimFreq = -1;
  private lastBendActive = false;
  private lastBendVariant: 'deep_glider' | 'shallow_breaker' = 'deep_glider';
  private bendLockSilence = false;

  constructor(storage?: StorageLike | null, factory?: AudioContextFactory) {
    this.factory = factory ?? defaultAudioContextFactory;
    if (storage !== undefined) {
      this.storage = storage;
    } else if (typeof window !== 'undefined') {
      try {
        this.storage = window.localStorage;
      } catch {
        this.storage = null;
      }
    } else {
      this.storage = null;
    }
    this.loadMutedPreference();
  }

  get muted(): boolean {
    return this._muted;
  }

  get isUnlocked(): boolean {
    return this.unlocked;
  }

  get activeVoices(): number {
    return this._activeVoices;
  }

  private loadMutedPreference(): void {
    if (!this.storage) return;
    try {
      const raw = this.storage.getItem(AUDIO_STORAGE_KEY);
      if (raw === '1' || raw === 'true') {
        this._muted = true;
      } else if (raw === '0' || raw === 'false') {
        this._muted = false;
      }
    } catch {
      // ignore blocked storage
    }
  }

  private saveMutedPreference(): void {
    if (!this.storage) return;
    try {
      this.storage.setItem(AUDIO_STORAGE_KEY, this._muted ? '1' : '0');
    } catch {
      // ignore quota / sandbox errors
    }
  }

  setMuted(muted: boolean): void {
    this._muted = Boolean(muted);
    this.saveMutedPreference();
    if (this.ctx && this.masterGain) {
      try {
        const now = this.ctx.currentTime;
        const target = this._muted ? MIN_EXP_GAIN : AUDIO_MASTER_GAIN;
        this.masterGain.gain.cancelScheduledValues(now);
        this.masterGain.gain.setTargetAtTime(target, now, 0.045);
      } catch {
        // ignore restricted audio errors
      }
    } else if (!this._muted && this.unlocked) {
      this.unlock();
    }
  }

  /** Unlocks cleanly on first real pointerdown / touchstart gesture (zero autoplay warnings). */
  unlock(): void {
    if (this.disposed || this._muted) return;
    if (!this.ctx) {
      const created = this.factory();
      if (!created) return; // headless/restricted fallback: silent no-op
      this.ctx = created;
    }
    this.unlocked = true;
    const ctx = this.ctx;

    const ensureGraph = () => {
      if (this.disposed || !this.ctx || this.ctx !== ctx || this.graphBuilt) return;
      if (ctx.state === 'running') {
        this.buildGraph(ctx);
        this.graphBuilt = true;
      }
    };

    if (ctx.state === 'running') {
      ensureGraph();
      return;
    }
    if (!this.suspended && ctx.state === 'suspended') {
      try {
        const p = ctx.resume();
        if (p && typeof p.then === 'function') {
          p.then(ensureGraph, () => {});
        }
      } catch {
        // ignore autoplay rejections
      }
    }
  }

  setSuspended(suspended: boolean): void {
    this.suspended = suspended;
    if (!this.ctx || !this.unlocked) return;
    try {
      if (suspended && this.ctx.state === 'running') {
        const p = this.ctx.suspend();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      } else if (!suspended && this.ctx.state === 'suspended' && !this._muted) {
        const p = this.ctx.resume();
        if (p && typeof p.then === 'function') {
          p.then(() => {
            if (!this.disposed && this.ctx && !this.graphBuilt && this.ctx.state === 'running') {
              this.buildGraph(this.ctx);
              this.graphBuilt = true;
            }
          }, () => {});
        }
      }
    } catch {
      // ignore
    }
  }

  private buildNoiseBuffers(ctx: AudioContext): void {
    const sampleRate = ctx.sampleRate || 44100;
    const len = Math.floor(sampleRate * NOISE_BUFFER_SEC);
    const white = ctx.createBuffer(1, len, sampleRate);
    const pink = ctx.createBuffer(1, len, sampleRate);
    const wData = white.getChannelData(0);
    const pData = pink.getChannelData(0);

    // Deterministic LCG + Paul Kellet 7-pole pink filter (zero external assets)
    let seed = 0x2468ace1;
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    let b3 = 0;
    let b4 = 0;
    let b5 = 0;
    let b6 = 0;
    for (let i = 0; i < len; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const w = (seed / 4294967296.0) * 2.0 - 1.0;
      wData[i] = w;

      b0 = 0.99886 * b0 + w * 0.0555179;
      b1 = 0.99332 * b1 + w * 0.0750759;
      b2 = 0.96900 * b2 + w * 0.1538520;
      b3 = 0.86650 * b3 + w * 0.3104856;
      b4 = 0.55000 * b4 + w * 0.5329522;
      b5 = -0.7616 * b5 - w * 0.0168980;
      pData[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.085;
      b6 = w * 0.115926;
    }

    this.whiteNoiseBuf = white;
    this.pinkNoiseBuf = pink;
  }

  private buildGraph(ctx: AudioContext): void {
    try {
      const now = ctx.currentTime;
      this.buildNoiseBuffers(ctx);

      // ── 1. Master Chain: HighPass(65Hz) -> Compressor(-14dB, 4:1) -> MasterGain ──
      const mainBus = ctx.createGain();
      mainBus.gain.setValueAtTime(1.0, now);

      const masterHp = ctx.createBiquadFilter();
      masterHp.type = 'highpass';
      masterHp.frequency.setValueAtTime(65.0, now);
      masterHp.Q.setValueAtTime(0.707, now);

      const comp = ctx.createDynamicsCompressor();
      comp.threshold.setValueAtTime(-14.0, now);
      comp.knee.setValueAtTime(12.0, now);
      comp.ratio.setValueAtTime(4.0, now);
      comp.attack.setValueAtTime(0.008, now);
      comp.release.setValueAtTime(0.16, now);

      const master = ctx.createGain();
      master.gain.setValueAtTime(this._muted ? MIN_EXP_GAIN : AUDIO_MASTER_GAIN, now);

      mainBus.connect(masterHp);
      masterHp.connect(comp);
      comp.connect(master);
      master.connect(ctx.destination);
      this.mainBus = mainBus;
      this.masterGain = master;

      // ── 2. Stereo Ping-Pong Slapback Reverb (115ms / 178ms, 0.26 feedback, 1.1kHz LP) ──
      const revSend = ctx.createGain();
      revSend.gain.setValueAtTime(0.08, now);

      const delayL = ctx.createDelay(0.5);
      delayL.delayTime.setValueAtTime(0.115, now);
      const delayR = ctx.createDelay(0.5);
      delayR.delayTime.setValueAtTime(0.178, now);

      const lpL = ctx.createBiquadFilter();
      lpL.type = 'lowpass';
      lpL.frequency.setValueAtTime(1100.0, now);
      const lpR = ctx.createBiquadFilter();
      lpR.type = 'lowpass';
      lpR.frequency.setValueAtTime(1100.0, now);

      const fbLR = ctx.createGain();
      fbLR.gain.setValueAtTime(0.26, now);
      const fbRL = ctx.createGain();
      fbRL.gain.setValueAtTime(0.26, now);

      const wetGain = ctx.createGain();
      wetGain.gain.setValueAtTime(0.65, now);
      wetGain.connect(masterHp);

      revSend.connect(delayL);
      delayL.connect(lpL);
      lpL.connect(fbLR);
      fbLR.connect(delayR);
      delayR.connect(lpR);
      lpR.connect(fbRL);
      fbRL.connect(delayL);

      if (typeof ctx.createStereoPanner === 'function') {
        const panL = ctx.createStereoPanner();
        const panR = ctx.createStereoPanner();
        panL.pan.setValueAtTime(-0.78, now);
        panR.pan.setValueAtTime(0.78, now);
        lpL.connect(panL);
        lpR.connect(panR);
        panL.connect(wetGain);
        panR.connect(wetGain);
      } else {
        lpL.connect(wetGain);
        lpR.connect(wetGain);
      }
      this.reverbSend = revSend;

      // ── 3. Skyward Monolith Drift Drone (55Hz + 110Hz + 165Hz phone-speaker audible) ──
      const droneLp = ctx.createBiquadFilter();
      droneLp.type = 'lowpass';
      droneLp.frequency.setValueAtTime(340.0, now);
      droneLp.Q.setValueAtTime(0.85, now);

      const droneGain = ctx.createGain();
      droneGain.gain.setValueAtTime(MIN_EXP_GAIN, now);

      const osc55 = ctx.createOscillator();
      const osc110 = ctx.createOscillator();
      const osc165 = ctx.createOscillator();
      osc55.type = 'sine';
      osc110.type = 'triangle';
      osc165.type = 'sine';
      osc55.frequency.setValueAtTime(55.0, now);
      osc110.frequency.setValueAtTime(110.2, now); // slow uncanny beating
      osc165.frequency.setValueAtTime(165.0, now);

      const trim55 = ctx.createGain();
      const trim110 = ctx.createGain();
      const trim165 = ctx.createGain();
      trim55.gain.setValueAtTime(0.45, now);
      trim110.gain.setValueAtTime(0.32, now);
      trim165.gain.setValueAtTime(0.18, now);

      osc55.connect(trim55);
      osc110.connect(trim110);
      osc165.connect(trim165);
      trim55.connect(droneLp);
      trim110.connect(droneLp);
      trim165.connect(droneLp);
      droneLp.connect(droneGain);
      droneGain.connect(mainBus);
      droneGain.connect(revSend);

      osc55.start(now);
      osc110.start(now);
      osc165.start(now);
      this.droneOsc55 = osc55;
      this.droneOsc110 = osc110;
      this.droneOsc165 = osc165;
      this.droneGain = droneGain;

      // ── 4. Reactive Altitude & Glide Wind (dual bandpass + Q=4.5 whistle) ──
      const windSrc = ctx.createBufferSource();
      windSrc.buffer = this.pinkNoiseBuf;
      windSrc.loop = true;

      const bpLow = ctx.createBiquadFilter();
      bpLow.type = 'bandpass';
      bpLow.frequency.setValueAtTime(220.0, now);
      bpLow.Q.setValueAtTime(0.95, now);

      const bpHigh = ctx.createBiquadFilter();
      bpHigh.type = 'bandpass';
      bpHigh.frequency.setValueAtTime(540.0, now);
      bpHigh.Q.setValueAtTime(1.1, now);

      const bpHighTrim = ctx.createGain();
      bpHighTrim.gain.setValueAtTime(0.55, now);

      const windGain = ctx.createGain();
      windGain.gain.setValueAtTime(0.06, now);

      const whistleBp = ctx.createBiquadFilter();
      whistleBp.type = 'bandpass';
      whistleBp.frequency.setValueAtTime(720.0, now);
      whistleBp.Q.setValueAtTime(4.5, now);

      const whistleGain = ctx.createGain();
      whistleGain.gain.setValueAtTime(MIN_EXP_GAIN, now);

      windSrc.connect(bpLow);
      windSrc.connect(bpHigh);
      windSrc.connect(whistleBp);
      bpLow.connect(windGain);
      bpHigh.connect(bpHighTrim);
      bpHighTrim.connect(windGain);
      windGain.connect(mainBus);
      whistleBp.connect(whistleGain);
      whistleGain.connect(mainBus);
      whistleGain.connect(revSend);

      windSrc.start(now);
      this.windSource = windSrc;
      this.windBpLow = bpLow;
      this.windBpHigh = bpHigh;
      this.windGain = windGain;
      this.windWhistleBp = whistleBp;
      this.windWhistleGain = whistleGain;

      // ── 5. Solitary NPC Proximity Hum (D3 + A3 soft warm fifth) ──
      const npcOscA = ctx.createOscillator();
      const npcOscB = ctx.createOscillator();
      npcOscA.type = 'sine';
      npcOscB.type = 'sine';
      npcOscA.frequency.setValueAtTime(D_LYDIAN_HZ[0], now); // D3
      npcOscB.frequency.setValueAtTime(D_LYDIAN_HZ[2], now); // A3
      const npcTrimB = ctx.createGain();
      npcTrimB.gain.setValueAtTime(0.45, now);
      const npcGain = ctx.createGain();
      npcGain.gain.setValueAtTime(MIN_EXP_GAIN, now);

      npcOscA.connect(npcGain);
      npcOscB.connect(npcTrimB);
      npcTrimB.connect(npcGain);
      npcGain.connect(mainBus);
      npcGain.connect(revSend);
      npcOscA.start(now);
      npcOscB.start(now);
      this.npcOscA = npcOscA;
      this.npcOscB = npcOscB;
      this.npcGain = npcGain;

      // ── 6. Continuous Mirror Skim / Silt Slide Hiss (gated via setSkimState) ──
      const skimSrc = ctx.createBufferSource();
      skimSrc.buffer = this.pinkNoiseBuf;
      skimSrc.loop = true;

      const skimBp = ctx.createBiquadFilter();
      skimBp.type = 'bandpass';
      skimBp.frequency.setValueAtTime(1650.0, now);
      skimBp.Q.setValueAtTime(1.3, now);

      const skimGain = ctx.createGain();
      skimGain.gain.setValueAtTime(MIN_EXP_GAIN, now);

      skimSrc.connect(skimBp);
      skimBp.connect(skimGain);
      skimGain.connect(mainBus);
      skimGain.connect(revSend);
      skimSrc.start(now);
      this.skimSource = skimSrc;
      this.skimFilter = skimBp;
      this.skimGain = skimGain;

      // ── 7. The Aperture continuous 2-op FM lock-on carrier (320 Hz -> 980 Hz) ──
      const apCarrier = ctx.createOscillator();
      apCarrier.type = 'triangle';
      apCarrier.frequency.setValueAtTime(320.0, now);

      const apMod = ctx.createOscillator();
      apMod.type = 'sine';
      apMod.frequency.setValueAtTime(160.0, now);

      const apModGain = ctx.createGain();
      apModGain.gain.setValueAtTime(120.0, now);

      const apGain = ctx.createGain();
      apGain.gain.setValueAtTime(MIN_EXP_GAIN, now);

      apMod.connect(apModGain);
      apModGain.connect(apCarrier.frequency);
      apCarrier.connect(apGain);
      if (typeof ctx.createStereoPanner === 'function') {
        const apPan = ctx.createStereoPanner();
        apPan.pan.setValueAtTime(0.0, now);
        apGain.connect(apPan);
        apPan.connect(mainBus);
        this.apLockPanner = apPan;
      } else {
        apGain.connect(mainBus);
      }
      apCarrier.start(now);
      apMod.start(now);
      this.apLockCarrier = apCarrier;
      this.apLockMod = apMod;
      this.apLockModGain = apModGain;
      this.apLockGain = apGain;
    } catch {
      // degrade gracefully to silent stub
    }
  }

  private canTriggerOneShot(): boolean {
    return (
      !this.disposed &&
      !this._muted &&
      !this.suspended &&
      this.unlocked &&
      this.graphBuilt &&
      this.ctx !== null &&
      this.mainBus !== null &&
      this._activeVoices < MAX_TRANSIENT_VOICES
    );
  }

  /**
   * Per-frame parameter modulation with ZERO heap allocations and clickless setTargetAtTime ramps.
   */
  update(params: AudioFrameParams): void {
    const ctx = this.ctx;
    if (!ctx || !this.graphBuilt || !this.unlocked || this.suspended) return;

    const now = ctx.currentTime;
    const anom = params.anomaly;
    const env = anom.envelope;

    // Dynamic slapback reverb wet send (open flats -> landmarks / viaducts / craters)
    const enc = params.reverbEnclosure < 0 ? 0 : params.reverbEnclosure > 1 ? 1 : params.reverbEnclosure;
    const revTarget = 0.06 + enc * 0.52;
    if (this.reverbSend && Math.abs(revTarget - this.lastReverbSend) > 0.008) {
      this.lastReverbSend = revTarget;
      this.reverbSend.gain.setTargetAtTime(revTarget, now, 0.16);
    }

    // Skyward Monolith Drift (55/110/165Hz) + softer bed during Still-Mirror Inversion
    const droneTarget = this.lastBendActive
      ? Math.max(MIN_EXP_GAIN, this.bendLockSilence ? 0.30 : 0.22)
      : anom.activeId === 'skyward_drift'
        ? Math.max(MIN_EXP_GAIN, env * 0.34)
        : anom.activeId === 'still_mirror'
          ? Math.max(MIN_EXP_GAIN, env * 0.12)
          : MIN_EXP_GAIN;
    if (this.droneGain && Math.abs(droneTarget - this.lastDrone) > 0.003) {
      this.lastDrone = droneTarget;
      this.droneGain.gain.setTargetAtTime(droneTarget, now, 0.18);
    }

    // Reactive altitude, velocity, glide, crater shelter & Still-Mirror wind dimming
    const altNorm = Math.max(0, Math.min(1, params.playerY / 28.0));
    const speedNorm = Math.max(0, Math.min(1, params.horizSpeed / 14.0));
    const shelterMult = params.inCrater ? 0.52 : 1.0;
    const mirrorDim = 1.0 - anom.waterCalmFactor * 0.72;
    const squallBoost = anom.activeId === 'ash_squall' ? 1.0 + env * 1.15 : 1.0;
    const glideBoost = params.isGliding ? 0.24 : 0.0;

    // During Bend BREACH_LOCK drop ambient wind smoothly to dead silence (0.0001)
    const windGainTarget = this.bendLockSilence
      ? MIN_EXP_GAIN
      : Math.max(
          MIN_EXP_GAIN,
          Math.min(0.46, (0.045 + altNorm * 0.11 + speedNorm * 0.08 + glideBoost) * shelterMult * mirrorDim * squallBoost)
        );
    const bpLowTarget = 165.0 + altNorm * 165.0 + speedNorm * 95.0 + (params.isGliding ? 110.0 : 0.0);
    const bpHighTarget = 420.0 + altNorm * 380.0 + speedNorm * 220.0 + (anom.activeId === 'ash_squall' ? env * 280.0 : 0.0);

    if (this.windGain && Math.abs(windGainTarget - this.lastWindGain) > 0.003) {
      this.lastWindGain = windGainTarget;
      this.windGain.gain.setTargetAtTime(windGainTarget, now, this.bendLockSilence ? 0.22 : 0.12);
    }
    if (this.windBpLow && Math.abs(bpLowTarget - this.lastWindLowFreq) > 2.0) {
      this.lastWindLowFreq = bpLowTarget;
      this.windBpLow.frequency.setTargetAtTime(bpLowTarget, now, 0.14);
    }
    if (this.windBpHigh && Math.abs(bpHighTarget - this.lastWindHighFreq) > 2.0) {
      this.lastWindHighFreq = bpHighTarget;
      this.windBpHigh.frequency.setTargetAtTime(bpHighTarget, now, 0.14);
    }

    // Subtle gliding whistling overtone (680–1150 Hz, Q=4.5)
    const whistleGainTarget = params.isGliding
      ? Math.max(MIN_EXP_GAIN, (0.045 + speedNorm * 0.065) * mirrorDim)
      : MIN_EXP_GAIN;
    const whistleFreqTarget = 680.0 + Math.min(1, speedNorm * 0.75 + altNorm * 0.25) * 470.0;
    if (this.windWhistleGain && Math.abs(whistleGainTarget - this.lastWhistleGain) > 0.002) {
      this.lastWhistleGain = whistleGainTarget;
      this.windWhistleGain.gain.setTargetAtTime(whistleGainTarget, now, 0.14);
    }
    if (this.windWhistleBp && Math.abs(whistleFreqTarget - this.lastWhistleFreq) > 3.0) {
      this.lastWhistleFreq = whistleFreqTarget;
      this.windWhistleBp.frequency.setTargetAtTime(whistleFreqTarget, now, 0.14);
    }

    // Solitary NPC proximity hum
    const npcTarget = Math.max(MIN_EXP_GAIN, Math.min(0.11, params.npcProximity * 0.11));
    if (this.npcGain && Math.abs(npcTarget - this.lastNpcGain) > 0.002) {
      this.lastNpcGain = npcTarget;
      this.npcGain.gain.setTargetAtTime(npcTarget, now, 0.2);
    }
  }

  /**
   * Stride-synced 4-surface procedural footstep synthesizer with ±8% pitch jitter
   * and optional Quiet Walk attenuation (`gainScale`).
   */
  playFootstep(surface: SurfaceType, speed: number, gainScale = 1.0): void {
    if (!this.canTriggerOneShot() || !this.whiteNoiseBuf || !this.pinkNoiseBuf) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;
    const jitter = computePitchJitter();
    const scale = gainScale < 0.05 ? 0.05 : gainScale > 1.5 ? 1.5 : gainScale;
    const vol = Math.max(0.03, Math.min(0.32, (0.14 + (speed / 14.0) * 0.16) * scale));

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      if (surface === 'water') {
        // High-pass splash + quick 520 -> 1350 Hz droplet chirp
        const nSrc = ctx.createBufferSource();
        nSrc.buffer = this.whiteNoiseBuf;
        const hp = ctx.createBiquadFilter();
        hp.type = 'highpass';
        hp.frequency.setValueAtTime(1400.0 * jitter, now);
        const ng = ctx.createGain();
        ng.gain.setValueAtTime(MIN_EXP_GAIN, now);
        ng.gain.linearRampToValueAtTime(vol * 0.72, now + 0.01);
        ng.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.14);

        const chirp = ctx.createOscillator();
        chirp.type = 'sine';
        chirp.frequency.setValueAtTime(520.0 * jitter, now);
        chirp.frequency.exponentialRampToValueAtTime(1350.0 * jitter, now + 0.055);
        const cg = ctx.createGain();
        cg.gain.setValueAtTime(MIN_EXP_GAIN, now);
        cg.gain.linearRampToValueAtTime(vol * 0.42, now + 0.008);
        cg.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.075);

        nSrc.connect(hp);
        hp.connect(ng);
        ng.connect(outBus);
        if (this.reverbSend) ng.connect(this.reverbSend);

        chirp.connect(cg);
        cg.connect(outBus);
        if (this.reverbSend) cg.connect(this.reverbSend);

        const offset = Math.random() * (NOISE_BUFFER_SEC - 0.35);
        nSrc.onended = () => {
          nSrc.disconnect();
          hp.disconnect();
          ng.disconnect();
          releaseVoice();
        };
        chirp.onended = () => {
          chirp.disconnect();
          cg.disconnect();
        };
        nSrc.start(now, offset, 0.16);
        chirp.start(now);
        chirp.stop(now + 0.085);
      } else if (surface === 'causeway') {
        // Hollow 310Hz / 860Hz modal clack
        const o1 = ctx.createOscillator();
        const o2 = ctx.createOscillator();
        o1.type = 'triangle';
        o2.type = 'sine';
        o1.frequency.setValueAtTime(310.0 * jitter, now);
        o2.frequency.setValueAtTime(860.0 * jitter, now);

        const g = ctx.createGain();
        g.gain.setValueAtTime(MIN_EXP_GAIN, now);
        g.gain.linearRampToValueAtTime(vol * 0.65, now + 0.005);
        g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.095);

        const g2 = ctx.createGain();
        g2.gain.setValueAtTime(0.38, now);

        o1.connect(g);
        o2.connect(g2);
        g2.connect(g);
        g.connect(outBus);
        if (this.reverbSend) g.connect(this.reverbSend);

        o1.onended = () => {
          o1.disconnect();
          o2.disconnect();
          g2.disconnect();
          g.disconnect();
          releaseVoice();
        };
        o1.start(now);
        o2.start(now);
        o1.stop(now + 0.11);
        o2.stop(now + 0.11);
      } else if (surface === 'shore') {
        // Muted damp thud
        const thud = ctx.createOscillator();
        thud.type = 'sine';
        thud.frequency.setValueAtTime(118.0 * jitter, now);
        thud.frequency.exponentialRampToValueAtTime(58.0 * jitter, now + 0.075);

        const nSrc = ctx.createBufferSource();
        nSrc.buffer = this.pinkNoiseBuf;
        const lp = ctx.createBiquadFilter();
        lp.type = 'lowpass';
        lp.frequency.setValueAtTime(420.0 * jitter, now);

        const g = ctx.createGain();
        g.gain.setValueAtTime(MIN_EXP_GAIN, now);
        g.gain.linearRampToValueAtTime(vol * 0.78, now + 0.009);
        g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.11);

        thud.connect(g);
        nSrc.connect(lp);
        lp.connect(g);
        g.connect(outBus);

        const offset = Math.random() * (NOISE_BUFFER_SEC - 0.35);
        nSrc.onended = () => {
          nSrc.disconnect();
          lp.disconnect();
          g.disconnect();
          releaseVoice();
        };
        thud.onended = () => {
          thud.disconnect();
        };
        nSrc.start(now, offset, 0.13);
        thud.start(now);
        thud.stop(now + 0.11);
      } else {
        // Dry Silt / Cliff: granular bandpass crunch
        const nSrc = ctx.createBufferSource();
        nSrc.buffer = this.pinkNoiseBuf;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.setValueAtTime(1180.0 * jitter, now);
        bp.Q.setValueAtTime(1.85, now);

        const g = ctx.createGain();
        g.gain.setValueAtTime(MIN_EXP_GAIN, now);
        g.gain.linearRampToValueAtTime(vol * 0.92, now + 0.008);
        g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.092);

        nSrc.connect(bp);
        bp.connect(g);
        g.connect(outBus);
        if (this.reverbSend) g.connect(this.reverbSend);

        const offset = Math.random() * (NOISE_BUFFER_SEC - 0.35);
        nSrc.onended = () => {
          nSrc.disconnect();
          bp.disconnect();
          g.disconnect();
          releaseVoice();
        };
        nSrc.start(now, offset, 0.105);
      }
    } catch {
      releaseVoice();
    }
  }

  /**
   * 2-operator D-Lydian FM transient voice (ratio 1 : 2.756, capped at 8 voices,
   * optional StereoPannerNode, clickless 0.0001 tail, full onended disconnect).
   */
  playFmVoice(
    carrierHz: number,
    modIndex: number,
    durationSec: number,
    gainPeak: number,
    pan = 0.0,
    delaySec = 0.0
  ): boolean {
    if (!this.canTriggerOneShot()) return false;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const start = ctx.currentTime + Math.max(0, delaySec);

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const carrier = ctx.createOscillator();
      const mod = ctx.createOscillator();
      const modGain = ctx.createGain();
      const env = ctx.createGain();

      carrier.type = 'sine';
      mod.type = 'sine';
      carrier.frequency.setValueAtTime(carrierHz, start);
      mod.frequency.setValueAtTime(carrierHz * FM_MOD_RATIO, start);

      modGain.gain.setValueAtTime(carrierHz * modIndex, start);
      modGain.gain.exponentialRampToValueAtTime(0.01, start + durationSec * 0.72);

      env.gain.setValueAtTime(MIN_EXP_GAIN, start);
      env.gain.linearRampToValueAtTime(gainPeak, start + 0.018);
      env.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, start + durationSec);

      mod.connect(modGain);
      modGain.connect(carrier.frequency);
      carrier.connect(env);

      let panner: StereoPannerNode | null = null;
      if (typeof ctx.createStereoPanner === 'function') {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), start);
        env.connect(panner);
        panner.connect(outBus);
        if (this.reverbSend) panner.connect(this.reverbSend);
      } else {
        env.connect(outBus);
        if (this.reverbSend) env.connect(this.reverbSend);
      }

      carrier.onended = () => {
        mod.disconnect();
        modGain.disconnect();
        carrier.disconnect();
        env.disconnect();
        panner?.disconnect();
        releaseVoice();
      };

      carrier.start(start);
      mod.start(start);
      carrier.stop(start + durationSec + 0.05);
      mod.stop(start + durationSec + 0.05);
      return true;
    } catch {
      releaseVoice();
      return false;
    }
  }

  /** Distinct D-Lydian FM pickup cues for Mirror Salt, Ash Resin, and Basalt Shard. */
  playPickup(type: ResourceType): void {
    if (type === 'salt') {
      this.playFmVoice(D_LYDIAN_HZ[4], 0.9, 1.4, 0.16, -0.15, 0.0);  // F#4
      this.playFmVoice(D_LYDIAN_HZ[5], 0.65, 1.7, 0.13, 0.15, 0.08); // A4
    } else if (type === 'resin') {
      this.playFmVoice(D_LYDIAN_HZ[2], 1.25, 1.5, 0.18, 0.0, 0.0);   // A3
      this.playFmVoice(D_LYDIAN_HZ[3], 0.9, 1.6, 0.14, 0.1, 0.09);   // C#4
    } else {
      this.playFmVoice(D_LYDIAN_HZ[0], 1.65, 1.9, 0.22, -0.1, 0.0);  // D3
      this.playFmVoice(D_LYDIAN_HZ[5], 1.1, 2.0, 0.13, 0.12, 0.1);   // A4
    }
  }

  /** Stereo-panned D-Lydian FM spatial pulse (Causeway Pulse / Resonance Monolith / Mirage). */
  playSpatialPulse(pan = 0.0, accentIndex = 2): void {
    const idx = Math.max(0, Math.min(D_LYDIAN_HZ.length - 1, accentIndex));
    this.playFmVoice(D_LYDIAN_HZ[idx], 1.8, 2.9, 0.20, pan, 0.0);
  }

  /** Causeway Pulse Wave harmonic bell (D-Lydian A3 -> F#4). */
  triggerCausewayBell(pan = 0.0): void {
    this.playFmVoice(D_LYDIAN_HZ[2], 2.1, 3.2, 0.20, pan, 0.0);
    this.playFmVoice(D_LYDIAN_HZ[4], 1.4, 2.4, 0.11, -pan * 0.5, 0.11);
  }

  /** Resonance Echo Mirage dissolve chime (airy D-Lydian fifth E3/A4/F#4). */
  triggerMirageChime(pan = 0.0): void {
    this.playFmVoice(D_LYDIAN_HZ[4], 0.75, 2.0, 0.17, pan * 0.7, 0.0);
    this.playFmVoice(D_LYDIAN_HZ[5], 0.55, 2.2, 0.15, -pan * 0.4, 0.09);
  }

  /** Deep resonant shimmer when Still-Mirror Inversion begins (D3 + A3). */
  triggerMirrorShimmer(): void {
    this.playFmVoice(D_LYDIAN_HZ[0], 0.45, 4.2, 0.15, -0.25, 0.0);
    this.playFmVoice(D_LYDIAN_HZ[2], 0.35, 4.6, 0.11, 0.25, 0.15);
  }

  /** Gentle harmonic cue for quest accept / completion / monolith sun shift. */
  playQuestCue(completed: boolean): void {
    if (completed) {
      this.playFmVoice(D_LYDIAN_HZ[0], 0.8, 2.0, 0.16, -0.2, 0.0);
      this.playFmVoice(D_LYDIAN_HZ[3], 0.7, 2.2, 0.14, 0.0, 0.1);
      this.playFmVoice(D_LYDIAN_HZ[4], 0.5, 2.4, 0.14, 0.2, 0.2);
    } else {
      this.playFmVoice(D_LYDIAN_HZ[1], 0.7, 1.5, 0.13, 0.0, 0.0);
    }
  }

  /** Modulates continuous Mirror Skim water / silt slide hiss (zero allocations). */
  setSkimState(active: boolean, onWater: boolean, speedNorm: number): void {
    const ctx = this.ctx;
    if (!ctx || !this.graphBuilt || !this.unlocked || this.suspended || !this.skimGain || !this.skimFilter) {
      return;
    }
    const now = ctx.currentTime;
    const spd = speedNorm < 0 ? 0 : speedNorm > 1 ? 1 : speedNorm;
    const gainTarget = active && !this._muted ? Math.max(MIN_EXP_GAIN, 0.09 + spd * 0.16) : MIN_EXP_GAIN;
    const freqTarget = onWater ? 1500.0 + spd * 420.0 : 620.0 + spd * 240.0;
    const qTarget = onWater ? 1.3 : 1.65;

    if (Math.abs(gainTarget - this.lastSkimGain) > 0.004) {
      this.lastSkimGain = gainTarget;
      this.skimGain.gain.setTargetAtTime(gainTarget, now, active ? 0.045 : 0.09);
    }
    if (Math.abs(freqTarget - this.lastSkimFreq) > 10.0) {
      this.lastSkimFreq = freqTarget;
      this.skimFilter.frequency.setTargetAtTime(freqTarget, now, 0.06);
      this.skimFilter.Q.setTargetAtTime(qTarget, now, 0.06);
    }
  }

  /** Crisp damped stone-grab thud for Auto-Mantle ledge vaults. */
  playMantleThud(): void {
    if (!this.canTriggerOneShot() || !this.pinkNoiseBuf) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;
    const jitter = computePitchJitter();

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const thud = ctx.createOscillator();
      thud.type = 'triangle';
      thud.frequency.setValueAtTime(195.0 * jitter, now);
      thud.frequency.exponentialRampToValueAtTime(92.0 * jitter, now + 0.085);

      const nSrc = ctx.createBufferSource();
      nSrc.buffer = this.pinkNoiseBuf;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(840.0 * jitter, now);
      bp.Q.setValueAtTime(1.5, now);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.22, now + 0.008);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.13);

      const ng = ctx.createGain();
      ng.gain.setValueAtTime(0.48, now);

      thud.connect(g);
      nSrc.connect(bp);
      bp.connect(ng);
      ng.connect(g);
      g.connect(outBus);
      if (this.reverbSend) g.connect(this.reverbSend);

      const offset = Math.random() * (NOISE_BUFFER_SEC - 0.35);
      nSrc.onended = () => {
        nSrc.disconnect();
        bp.disconnect();
        ng.disconnect();
        g.disconnect();
        releaseVoice();
      };
      thud.onended = () => {
        thud.disconnect();
      };
      nSrc.start(now, offset, 0.14);
      thud.start(now);
      thud.stop(now + 0.11);
    } catch {
      releaseVoice();
    }
  }

  /** Soft filtered pink-noise breath exhale when stamina bottoms out into exhaustion lockout. */
  playExhaustBreath(): void {
    if (!this.canTriggerOneShot() || !this.pinkNoiseBuf) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const nSrc = ctx.createBufferSource();
      nSrc.buffer = this.pinkNoiseBuf;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(520.0, now);
      bp.frequency.exponentialRampToValueAtTime(290.0, now + 0.62);
      bp.Q.setValueAtTime(2.1, now);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.14, now + 0.08);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.68);

      nSrc.connect(bp);
      bp.connect(g);
      g.connect(outBus);

      const offset = Math.random() * (NOISE_BUFFER_SEC - 0.9);
      nSrc.onended = () => {
        nSrc.disconnect();
        bp.disconnect();
        g.disconnect();
        releaseVoice();
      };
      nSrc.start(now, offset, 0.72);
    } catch {
      releaseVoice();
    }
  }

  /** Rapid modal ceramic/stone clack (860–1400 Hz) for scuttling Salt-Skitters. */
  playSkitterClack(pan = 0.0): void {
    if (!this.canTriggerOneShot()) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;
    const freq = 860.0 + Math.random() * 540.0;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.exponentialRampToValueAtTime(freq * 0.52, now + 0.042);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.16, now + 0.004);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.055);

      osc.connect(g);
      let panner: StereoPannerNode | null = null;
      if (typeof ctx.createStereoPanner === 'function') {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
        g.connect(panner);
        panner.connect(outBus);
        if (this.reverbSend) panner.connect(this.reverbSend);
      } else {
        g.connect(outBus);
      }

      osc.onended = () => {
        osc.disconnect();
        g.disconnect();
        panner?.disconnect();
        releaseVoice();
      };
      osc.start(now);
      osc.stop(now + 0.068);
    } catch {
      releaseVoice();
    }
  }

  /** Dry high-pass paper snap when a flock of Folded Drifters scatters overhead. */
  playDrifterPaperSnap(pan = 0.0): void {
    if (!this.canTriggerOneShot() || !this.whiteNoiseBuf) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const nSrc = ctx.createBufferSource();
      nSrc.buffer = this.whiteNoiseBuf;

      const hp = ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.setValueAtTime(2150.0, now);
      hp.Q.setValueAtTime(1.4, now);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.18, now + 0.006);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.09);

      nSrc.connect(hp);
      hp.connect(g);
      let panner: StereoPannerNode | null = null;
      if (typeof ctx.createStereoPanner === 'function') {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
        g.connect(panner);
        panner.connect(outBus);
        if (this.reverbSend) panner.connect(this.reverbSend);
      } else {
        g.connect(outBus);
      }

      const offset = Math.random() * (NOISE_BUFFER_SEC - 0.25);
      nSrc.onended = () => {
        nSrc.disconnect();
        hp.disconnect();
        g.disconnect();
        panner?.disconnect();
        releaseVoice();
      };
      nSrc.start(now, offset, 0.11);
    } catch {
      releaseVoice();
    }
  }

  /** Stereo-panned mechanical ratchet click when a Wire-Hound observes the player. */
  playHoundRatchet(pan = 0.0): void {
    if (!this.canTriggerOneShot()) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const osc = ctx.createOscillator();
      osc.type = 'square';
      osc.frequency.setValueAtTime(1840.0, now);
      osc.frequency.exponentialRampToValueAtTime(920.0, now + 0.036);

      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(1600.0, now);
      bp.Q.setValueAtTime(2.8, now);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.18, now + 0.003);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.052);

      osc.connect(bp);
      bp.connect(g);
      let panner: StereoPannerNode | null = null;
      if (typeof ctx.createStereoPanner === 'function') {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
        g.connect(panner);
        panner.connect(outBus);
        if (this.reverbSend) panner.connect(this.reverbSend);
      } else {
        g.connect(outBus);
      }
      osc.onended = () => {
        osc.disconnect();
        bp.disconnect();
        g.disconnect();
        panner?.disconnect();
        releaseVoice();
      };
      osc.start(now);
      osc.stop(now + 0.064);
    } catch {
      releaseVoice();
    }
  }

  /** Metallic iron scrape/rasp when a Wire-Hound commits to its 8m lunge. */
  playHoundLungeRasp(pan = 0.0): void {
    if (!this.canTriggerOneShot() || !this.whiteNoiseBuf) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const nSrc = ctx.createBufferSource();
      nSrc.buffer = this.whiteNoiseBuf;

      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(640.0, now);
      bp.frequency.exponentialRampToValueAtTime(1920.0, now + 0.14);
      bp.Q.setValueAtTime(3.2, now);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.22, now + 0.014);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.18);

      nSrc.connect(bp);
      bp.connect(g);
      let panner: StereoPannerNode | null = null;
      if (typeof ctx.createStereoPanner === 'function') {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
        g.connect(panner);
        panner.connect(outBus);
        if (this.reverbSend) panner.connect(this.reverbSend);
      } else {
        g.connect(outBus);
      }
      const offset = Math.random() * (NOISE_BUFFER_SEC - 0.35);
      nSrc.onended = () => {
        nSrc.disconnect();
        bp.disconnect();
        g.disconnect();
        panner?.disconnect();
        releaseVoice();
      };
      nSrc.start(now, offset, 0.21);
    } catch {
      releaseVoice();
    }
  }

  /** Distant hollow shutter click emitted rhythmically as The Aperture sweeps. */
  playApertureShutter(pan = 0.0): void {
    if (!this.canTriggerOneShot()) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(280.0, now);
      osc.frequency.exponentialRampToValueAtTime(84.0, now + 0.07);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.14, now + 0.004);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.088);

      osc.connect(g);
      let panner: StereoPannerNode | null = null;
      if (typeof ctx.createStereoPanner === 'function') {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
        g.connect(panner);
        panner.connect(outBus);
        if (this.reverbSend) panner.connect(this.reverbSend);
      } else {
        g.connect(outBus);
      }
      osc.onended = () => {
        osc.disconnect();
        g.disconnect();
        panner?.disconnect();
        releaseVoice();
      };
      osc.start(now);
      osc.stop(now + 0.1);
    } catch {
      releaseVoice();
    }
  }

  /** Continuous 2-op FM lock-on carrier sweeping 320 Hz -> 980 Hz across the 2.2s lock window. */
  setApertureLockPitch(active: boolean, progress: number, pan = 0.0): void {
    if (!this.ctx || !this.apLockCarrier || !this.apLockMod || !this.apLockModGain || !this.apLockGain) return;
    try {
      const now = this.ctx.currentTime;
      const p = Math.max(0, Math.min(1, progress));
      if (active && !this._muted && !this.suspended) {
        const carrierHz = 320.0 + p * 660.0; // 320 -> 980 Hz
        const modHz = carrierHz * 0.5;
        const modDepth = 95.0 + p * 220.0;
        this.apLockCarrier.frequency.setTargetAtTime(carrierHz, now, 0.025);
        this.apLockMod.frequency.setTargetAtTime(modHz, now, 0.025);
        this.apLockModGain.gain.setTargetAtTime(modDepth, now, 0.025);
        this.apLockGain.gain.setTargetAtTime(0.05 + p * 0.11, now, 0.028);
        if (this.apLockPanner) {
          this.apLockPanner.pan.setTargetAtTime(Math.max(-1, Math.min(1, pan)), now, 0.04);
        }
      } else {
        this.apLockGain.gain.setTargetAtTime(MIN_EXP_GAIN, now, 0.015);
      }
    } catch {
      // ignore restricted audio errors
    }
  }

  /** Aperture SEVER cue: 40ms dead silence followed by phone-speaker-audible 55/110/165 Hz boom. */
  triggerApertureSeverBoom(): void {
    this.setApertureLockPitch(false, 0, 0);
    if (!this.canTriggerOneShot()) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;
    const hitStart = now + 0.04; // 40ms dead silence before boom

    // Brief 40ms dead silence cut on master gain (never hits absolute zero)
    if (this.masterGain && !this._muted) {
      try {
        this.masterGain.gain.cancelScheduledValues(now);
        this.masterGain.gain.setValueAtTime(MIN_EXP_GAIN, now);
        this.masterGain.gain.setValueAtTime(AUDIO_MASTER_GAIN, hitStart);
      } catch {
        // ignore
      }
    }

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const boomGain = ctx.createGain();
      boomGain.gain.setValueAtTime(MIN_EXP_GAIN, hitStart);
      boomGain.gain.linearRampToValueAtTime(0.46, hitStart + 0.012);
      boomGain.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, hitStart + 0.92);

      const o55 = ctx.createOscillator();
      const o110 = ctx.createOscillator();
      const o165 = ctx.createOscillator();
      o55.type = 'sine';
      o110.type = 'triangle';
      o165.type = 'sine';
      o55.frequency.setValueAtTime(55.0, hitStart);
      o110.frequency.setValueAtTime(110.0, hitStart);
      o165.frequency.setValueAtTime(165.0, hitStart);

      const t55 = ctx.createGain();
      const t110 = ctx.createGain();
      const t165 = ctx.createGain();
      t55.gain.setValueAtTime(0.55, hitStart);
      t110.gain.setValueAtTime(0.42, hitStart);
      t165.gain.setValueAtTime(0.24, hitStart);

      o55.connect(t55); t55.connect(boomGain);
      o110.connect(t110); t110.connect(boomGain);
      o165.connect(t165); t165.connect(boomGain);
      boomGain.connect(outBus);
      if (this.reverbSend) boomGain.connect(this.reverbSend);

      o55.onended = () => {
        o55.disconnect(); o110.disconnect(); o165.disconnect();
        t55.disconnect(); t110.disconnect(); t165.disconnect();
        boomGain.disconnect();
        releaseVoice();
      };
      o55.start(hitStart);
      o110.start(hitStart);
      o165.start(hitStart);
      o55.stop(hitStart + 0.96);
      o110.stop(hitStart + 0.96);
      o165.stop(hitStart + 0.96);
    } catch {
      releaseVoice();
    }
  }

  /**
   * Shifts the existing 3-harmonic drone bed (zero new oscillators/buffers!) between
   * Deep Glider (49/98/147 Hz), Shallow Breaker (61.7/123.5/185 Hz), and default (55/110.2/165 Hz).
   * Also drops ambient wind to MIN_EXP_GAIN during BREACH_LOCK.
   */
  setBendAudioState(active: boolean, variant: 'deep_glider' | 'shallow_breaker', lockSilence: boolean): void {
    this.bendLockSilence = lockSilence;
    if (this.lastBendActive === active && this.lastBendVariant === variant) return;
    this.lastBendActive = active;
    this.lastBendVariant = variant;
    const ctx = this.ctx;
    if (!ctx || !this.droneOsc55 || !this.droneOsc110 || !this.droneOsc165) return;
    try {
      const now = ctx.currentTime;
      const f1 = !active ? 55.0 : variant === 'shallow_breaker' ? 61.7 : 49.0;
      const f2 = !active ? 110.2 : variant === 'shallow_breaker' ? 123.5 : 98.0;
      const f3 = !active ? 165.0 : variant === 'shallow_breaker' ? 185.0 : 147.0;
      this.droneOsc55.frequency.setTargetAtTime(f1, now, 0.35);
      this.droneOsc110.frequency.setTargetAtTime(f2, now, 0.35);
      this.droneOsc165.frequency.setTargetAtTime(f3, now, 0.35);
    } catch {
      // ignore restricted audio errors
    }
  }

  /** Brittle high-pass glass-stress crackle burst emitted during Bend BREACH_LOCK. */
  playBendGlassCrackle(pan = 0.0): void {
    if (!this.canTriggerOneShot() || !this.whiteNoiseBuf) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const nSrc = ctx.createBufferSource();
      nSrc.buffer = this.whiteNoiseBuf;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(2400.0 + Math.random() * 1600.0, now);
      bp.Q.setValueAtTime(3.6, now);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.20, now + 0.004);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.075);

      nSrc.connect(bp);
      bp.connect(g);
      let panner: StereoPannerNode | null = null;
      if (typeof ctx.createStereoPanner === 'function') {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
        g.connect(panner);
        panner.connect(outBus);
        if (this.reverbSend) panner.connect(this.reverbSend);
      } else {
        g.connect(outBus);
      }
      const offset = Math.random() * (NOISE_BUFFER_SEC - 0.25);
      nSrc.onended = () => {
        nSrc.disconnect();
        bp.disconnect();
        g.disconnect();
        panner?.disconnect();
        releaseVoice();
      };
      nSrc.start(now, offset, 0.09);
    } catch {
      releaseVoice();
    }
  }

  /** Bend IMPACT_CRASH detonation: filtered sub-bass + noise boom + brief tinnitus ducking. */
  triggerBendCrashBoom(isShallowBreaker: boolean): void {
    if (!this.canTriggerOneShot() || !this.pinkNoiseBuf) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const f0 = isShallowBreaker ? 61.7 : 49.0;
      const gSub = ctx.createGain();
      gSub.gain.setValueAtTime(MIN_EXP_GAIN, now);
      gSub.gain.linearRampToValueAtTime(0.55, now + 0.02);
      gSub.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 1.45);

      const o1 = ctx.createOscillator();
      const o2 = ctx.createOscillator();
      o1.type = 'sine';
      o2.type = 'triangle';
      o1.frequency.setValueAtTime(f0 * 1.6, now);
      o1.frequency.exponentialRampToValueAtTime(f0 * 0.65, now + 1.2);
      o2.frequency.setValueAtTime(f0 * 2.0, now);
      o2.frequency.exponentialRampToValueAtTime(f0, now + 0.9);

      const nSrc = ctx.createBufferSource();
      nSrc.buffer = this.pinkNoiseBuf;
      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(980.0, now);
      lp.frequency.exponentialRampToValueAtTime(140.0, now + 1.2);

      const ng = ctx.createGain();
      ng.gain.setValueAtTime(MIN_EXP_GAIN, now);
      ng.gain.linearRampToValueAtTime(0.42, now + 0.015);
      ng.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 1.35);

      o1.connect(gSub);
      o2.connect(gSub);
      gSub.connect(outBus);
      if (this.reverbSend) gSub.connect(this.reverbSend);

      nSrc.connect(lp);
      lp.connect(ng);
      ng.connect(outBus);

      // Brief duck on master gain for physical shockwave impact
      if (this.masterGain && !this._muted) {
        this.masterGain.gain.cancelScheduledValues(now);
        this.masterGain.gain.setValueAtTime(AUDIO_MASTER_GAIN * 0.52, now);
        this.masterGain.gain.setTargetAtTime(AUDIO_MASTER_GAIN, now + 0.25, 0.35);
      }

      const offset = Math.random() * (NOISE_BUFFER_SEC - 1.5);
      nSrc.onended = () => {
        o1.disconnect();
        o2.disconnect();
        gSub.disconnect();
        nSrc.disconnect();
        lp.disconnect();
        ng.disconnect();
        releaseVoice();
      };
      o1.start(now);
      o2.start(now);
      o1.stop(now + 1.48);
      o2.stop(now + 1.48);
      nSrc.start(now, offset, 1.4);
    } catch {
      releaseVoice();
    }
  }

  /** D-Lydian harmonic echo when Bend shadows a Resonance Pulse (D4-E4-F#4-G#4-A4). */
  playBendPulseEcho(pan = 0.0): void {
    if (!this.canTriggerOneShot()) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;
    const freqs = [293.66, 369.99, 415.30, 440.0]; // D4, F#4, G#4 (Lydian #4), A4

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const master = ctx.createGain();
      master.gain.setValueAtTime(MIN_EXP_GAIN, now);
      master.gain.linearRampToValueAtTime(0.14, now + 0.18);
      master.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 2.4);

      let panner: StereoPannerNode | null = null;
      if (typeof ctx.createStereoPanner === 'function') {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
        master.connect(panner);
        panner.connect(outBus);
        if (this.reverbSend) panner.connect(this.reverbSend);
      } else {
        master.connect(outBus);
      }

      const oscs: OscillatorNode[] = [];
      for (let i = 0; i < freqs.length; i++) {
        const osc = ctx.createOscillator();
        osc.type = i === 0 ? 'sine' : 'triangle';
        osc.frequency.setValueAtTime(freqs[i], now);
        osc.frequency.exponentialRampToValueAtTime(freqs[i] * 0.992, now + 2.2);
        const og = ctx.createGain();
        og.gain.setValueAtTime(i === 0 ? 0.45 : 0.22, now);
        osc.connect(og);
        og.connect(master);
        osc.start(now + i * 0.045);
        osc.stop(now + 2.45);
        oscs.push(osc);
      }
      oscs[0].onended = () => {
        master.disconnect();
        panner?.disconnect();
        releaseVoice();
      };
    } catch {
      releaseVoice();
    }
  }

  /** Low 49 Hz sub-warning rumble ahead of corrective breaches. */
  playBendWarningRumble(pan = 0.0): void {
    if (!this.canTriggerOneShot()) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const osc = ctx.createOscillator();
      const harm = ctx.createOscillator();
      osc.type = 'sine';
      harm.type = 'triangle';
      osc.frequency.setValueAtTime(49.0, now);
      osc.frequency.exponentialRampToValueAtTime(42.0, now + 1.8);
      harm.frequency.setValueAtTime(98.0, now);
      harm.frequency.exponentialRampToValueAtTime(84.0, now + 1.8);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.28, now + 0.35);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 1.9);

      osc.connect(g);
      harm.connect(g);
      let panner: StereoPannerNode | null = null;
      if (typeof ctx.createStereoPanner === 'function') {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
        g.connect(panner);
        panner.connect(outBus);
      } else {
        g.connect(outBus);
      }
      osc.onended = () => {
        osc.disconnect();
        harm.disconnect();
        g.disconnect();
        panner?.disconnect();
        releaseVoice();
      };
      osc.start(now);
      harm.start(now);
      osc.stop(now + 1.95);
      harm.stop(now + 1.95);
    } catch {
      releaseVoice();
    }
  }

  /** Resonant gravitational lens-song swell emitted during TIDAL_LENS_SONG. */
  playBendLensSong(pan = 0.0): void {
    if (!this.canTriggerOneShot()) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const o1 = ctx.createOscillator();
      const o2 = ctx.createOscillator();
      o1.type = 'sine';
      o2.type = 'sine';
      o1.frequency.setValueAtTime(146.83, now); // D3
      o1.frequency.exponentialRampToValueAtTime(185.0, now + 1.4); // F#3 swell
      o1.frequency.exponentialRampToValueAtTime(146.83, now + 3.2);
      o2.frequency.setValueAtTime(207.65, now); // G#3 Lydian shimmer
      o2.frequency.exponentialRampToValueAtTime(220.0, now + 2.8);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.20, now + 0.65);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 3.3);

      o1.connect(g);
      o2.connect(g);
      let panner: StereoPannerNode | null = null;
      if (typeof ctx.createStereoPanner === 'function') {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
        g.connect(panner);
        panner.connect(outBus);
        if (this.reverbSend) panner.connect(this.reverbSend);
      } else {
        g.connect(outBus);
      }
      o1.onended = () => {
        o1.disconnect();
        o2.disconnect();
        g.disconnect();
        panner?.disconnect();
        releaseVoice();
      };
      o1.start(now);
      o2.start(now);
      o1.stop(now + 3.35);
      o2.stop(now + 3.35);
    } catch {
      releaseVoice();
    }
  }

  /** Open-bolt M3 Grease Gun shot: sharp metallic bolt clack + punchy 180 Hz suppressed thump. */
  playGreaseGunShot(): void {
    if (!this.canTriggerOneShot() || !this.whiteNoiseBuf) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;
    const jitter = computePitchJitter();

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const thump = ctx.createOscillator();
      thump.type = 'triangle';
      thump.frequency.setValueAtTime(162.0 * jitter, now);
      thump.frequency.exponentialRampToValueAtTime(56.0 * jitter, now + 0.115);

      const tg = ctx.createGain();
      tg.gain.setValueAtTime(MIN_EXP_GAIN, now);
      tg.gain.linearRampToValueAtTime(0.34, now + 0.005);
      tg.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.125);

      const nSrc = ctx.createBufferSource();
      nSrc.buffer = this.whiteNoiseBuf;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(2150.0 * jitter, now);
      bp.Q.setValueAtTime(2.2, now);

      const ng = ctx.createGain();
      ng.gain.setValueAtTime(MIN_EXP_GAIN, now);
      ng.gain.linearRampToValueAtTime(0.26, now + 0.003);
      ng.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.062);

      thump.connect(tg);
      tg.connect(outBus);
      nSrc.connect(bp);
      bp.connect(ng);
      ng.connect(outBus);
      if (this.reverbSend) ng.connect(this.reverbSend);

      const offset = Math.random() * (NOISE_BUFFER_SEC - 0.15);
      nSrc.onended = () => {
        thump.disconnect();
        tg.disconnect();
        nSrc.disconnect();
        bp.disconnect();
        ng.disconnect();
        releaseVoice();
      };
      thump.start(now);
      thump.stop(now + 0.1);
      nSrc.start(now, offset, 0.06);
    } catch {
      releaseVoice();
    }
  }

  /** Dry metal stick-magazine slide & lock click during 1.6s Grease Gun reload. */
  playReloadStage(stage: 'eject' | 'seat'): void {
    if (!this.canTriggerOneShot()) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const osc = ctx.createOscillator();
      osc.type = 'square';
      const fStart = stage === 'eject' ? 980.0 : 1420.0;
      const fEnd = stage === 'eject' ? 420.0 : 760.0;
      osc.frequency.setValueAtTime(fStart, now);
      osc.frequency.exponentialRampToValueAtTime(fEnd, now + 0.045);

      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(stage === 'eject' ? 1150.0 : 1680.0, now);
      bp.Q.setValueAtTime(3.0, now);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.18, now + 0.004);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.062);

      osc.connect(bp);
      bp.connect(g);
      g.connect(outBus);
      osc.onended = () => {
        osc.disconnect();
        bp.disconnect();
        g.disconnect();
        releaseVoice();
      };
      osc.start(now);
      osc.stop(now + 0.072);
    } catch {
      releaseVoice();
    }
  }

  /** Slug impact cues: water plink, stone ricochet ping, or porcelain weak-point crack. */
  playProjectileImpact(kind: 'water' | 'stone' | 'body' | 'weakpoint' | 'armor', pan = 0.0): void {
    if (!this.canTriggerOneShot()) return;
    if (kind === 'weakpoint') {
      this.playFmVoice(1320.0, 2.4, 0.22, 0.24, pan, 0.0);
      this.playFmVoice(587.33, 1.4, 0.16, 0.18, pan, 0.015);
      return;
    }
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;
    const jitter = computePitchJitter();

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const osc = ctx.createOscillator();
      osc.type = kind === 'armor' || kind === 'stone' ? 'triangle' : 'sine';
      const f0 =
        kind === 'water' ? 680.0 : kind === 'armor' ? 2100.0 : kind === 'stone' ? 1480.0 : 340.0;
      const f1 =
        kind === 'water' ? 1120.0 : kind === 'armor' ? 920.0 : kind === 'stone' ? 840.0 : 140.0;
      const dur = kind === 'water' ? 0.095 : 0.065;
      osc.frequency.setValueAtTime(f0 * jitter, now);
      osc.frequency.exponentialRampToValueAtTime(f1 * jitter, now + dur);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(kind === 'water' ? 0.12 : 0.18, now + 0.004);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + dur + 0.012);

      let panner: StereoPannerNode | null = null;
      osc.connect(g);
      if (typeof ctx.createStereoPanner === 'function') {
        panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), now);
        g.connect(panner);
        panner.connect(outBus);
      } else {
        g.connect(outBus);
      }
      osc.onended = () => {
        osc.disconnect();
        g.disconnect();
        panner?.disconnect();
        releaseVoice();
      };
      osc.start(now);
      osc.stop(now + dur + 0.02);
    } catch {
      releaseVoice();
    }
  }

  /** Reverse-glass harmonic knitting chime when Porcelain Fracture heals naturally. */
  playPorcelainKnittingChime(): void {
    this.playFmVoice(D_LYDIAN_HZ[5], 0.45, 1.35, 0.14, -0.15, 0.0);
    this.playFmVoice(D_LYDIAN_HZ[4] * 2.0, 0.35, 1.65, 0.12, 0.15, 0.08);
  }

  /** Dry accelerating porcelain tick emitted during The Unraveling countdown. */
  playUnravelTick(urgency01: number): void {
    if (!this.canTriggerOneShot()) return;
    const ctx = this.ctx!;
    const outBus = this.mainBus!;
    const now = ctx.currentTime;

    this._activeVoices++;
    let released = false;
    const releaseVoice = () => {
      if (released) return;
      released = true;
      this._activeVoices = Math.max(0, this._activeVoices - 1);
    };

    try {
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      const f = 1480.0 + urgency01 * 880.0;
      osc.frequency.setValueAtTime(f, now);
      osc.frequency.exponentialRampToValueAtTime(f * 0.55, now + 0.032);

      const g = ctx.createGain();
      g.gain.setValueAtTime(MIN_EXP_GAIN, now);
      g.gain.linearRampToValueAtTime(0.16 + urgency01 * 0.08, now + 0.003);
      g.gain.exponentialRampToValueAtTime(MIN_EXP_GAIN, now + 0.04);
      osc.connect(g);
      g.connect(outBus);
      osc.onended = () => {
        osc.disconnect();
        g.disconnect();
        releaseVoice();
      };
      osc.start(now);
      osc.stop(now + 0.048);
    } catch {
      releaseVoice();
    }
  }

  dispose(): void {
    this.disposed = true;
    try {
      this.droneOsc55?.stop();
      this.droneOsc110?.stop();
      this.droneOsc165?.stop();
      this.windSource?.stop();
      this.npcOscA?.stop();
      this.npcOscB?.stop();
      this.skimSource?.stop();
      this.apLockCarrier?.stop();
      this.apLockMod?.stop();
    } catch {
      // ignore
    }
    this.droneOsc55 = null;
    this.droneOsc110 = null;
    this.droneOsc165 = null;
    this.droneGain = null;
    this.windSource = null;
    this.windBpLow = null;
    this.windBpHigh = null;
    this.windGain = null;
    this.windWhistleBp = null;
    this.windWhistleGain = null;
    this.npcOscA = null;
    this.npcOscB = null;
    this.npcGain = null;
    this.skimSource = null;
    this.skimFilter = null;
    this.skimGain = null;
    this.apLockCarrier = null;
    this.apLockMod = null;
    this.apLockModGain = null;
    this.apLockGain = null;
    this.apLockPanner = null;
    this.mainBus = null;
    this.masterGain = null;
    this.reverbSend = null;
    this.whiteNoiseBuf = null;
    this.pinkNoiseBuf = null;
    if (this.ctx) {
      try {
        const p = this.ctx.close();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      } catch {
        // ignore
      }
      this.ctx = null;
    }
    this.unlocked = false;
    this.graphBuilt = false;
    this._activeVoices = 0;
  }
}

export { RAMP_SEC as AUDIO_RAMP_SEC, MIN_EXP_GAIN as AUDIO_MIN_EXP_GAIN };
