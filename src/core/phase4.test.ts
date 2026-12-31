import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ANOMALY_DURATIONS,
  AnomalyEventManager,
  BASIN_COOLDOWN_SEC,
  BASIN_ROLL_CHANCE,
  CADENCE_MAX_SEC,
  CADENCE_MIN_SEC,
  COOLDOWN_SEC,
  FADE_IN_SEC,
  FADE_OUT_SEC,
  MIRAGE_DISSOLVE_RADIUS,
  PULSE_SPEED_MPS,
  STILL_MIRROR_SUN_DIP_RAD,
  applySunElevationDip,
  computeTailwindBoost,
  type AnomalyContext,
} from '../gameplay/AnomalyEventManager';
import {
  AUDIO_STORAGE_KEY,
  AudioManager,
  D_LYDIAN_HZ,
  FM_MOD_RATIO,
  MAX_TRANSIENT_VOICES,
  classifySurfaceType,
  computePitchJitter,
  computeStereoPan,
} from '../platform/AudioManager';
import { PlayerFSM } from '../game/PlayerFSM';
import { WandererRig } from '../scene/PlayerMesh';
import { mix32 } from '../shared/dreamMath';
import {
  ASH_FLECK_FRAGMENT_SHADER,
  ASH_FLECK_VERTEX_SHADER,
  MIRAGE_BURST_FRAGMENT_SHADER,
  MIRAGE_BURST_VERTEX_SHADER,
  SKY_SLAB_FRAGMENT_SHADER,
  SKY_SLAB_VERTEX_SHADER,
} from './shaders';

function makeCtx(overrides: Partial<AnomalyContext> = {}): AnomalyContext {
  return {
    worldX: 0,
    worldY: 0,
    worldZ: 0,
    playerFacingYaw: 0,
    onStoneCauseway: false,
    hasActiveQuestTarget: false,
    questTargetWorldX: 0,
    questTargetWorldZ: 0,
    nearestUnvisitedNpcDist: Infinity,
    nearestUnvisitedNpcWorldX: 0,
    nearestUnvisitedNpcWorldZ: 0,
    paused: false,
    inTitle: false,
    isOutdoors: true,
    ...overrides,
  };
}

function makeMemoryStorage() {
  const map = new Map<string, string>();
  return {
    getItem: (k: string) => map.get(k) ?? null,
    setItem: (k: string, v: string) => {
      map.set(k, v);
    },
    removeItem: (k: string) => {
      map.delete(k);
    },
    dump: () => map,
  };
}

test('single-slot exclusivity & lifecycle transitions (FADING_IN -> ACTIVE -> FADING_OUT -> COOLDOWN -> IDLE)', () => {
  const starts: string[] = [];
  const ends: string[] = [];
  const mgr = new AnomalyEventManager(() => 0.5, {
    onEventStart: (id) => starts.push(id),
    onEventEnd: (id) => ends.push(id),
  });
  const ctx = makeCtx({ worldY: 2.0 });
  const ground = () => 2.0;

  assert.equal(mgr.forceStart('skyward_drift', ctx, ground), true);
  assert.equal(mgr.state.phase, 'FADING_IN');
  assert.equal(mgr.forceStart('ash_squall', ctx, ground), false);

  // Advance halfway into fade-in
  mgr.update(FADE_IN_SEC * 0.5, ctx, ground);
  assert.equal(mgr.state.phase, 'FADING_IN');
  assert.ok(mgr.state.envelope > 0.3 && mgr.state.envelope < 0.7);
  assert.equal(mgr.forceStart('ash_squall', ctx, ground), false);

  // Complete fade-in -> ACTIVE
  mgr.update(FADE_IN_SEC * 0.6, ctx, ground);
  assert.equal(mgr.state.phase, 'ACTIVE');
  assert.equal(mgr.state.envelope, 1.0);
  assert.equal(mgr.forceStart('causeway_pulse', ctx, ground), false);

  // Complete active duration -> FADING_OUT
  mgr.update(ANOMALY_DURATIONS.skyward_drift, ctx, ground);
  assert.equal(mgr.state.phase, 'FADING_OUT');
  assert.equal(mgr.forceStart('still_mirror', ctx, ground), false);

  // Complete fade-out -> COOLDOWN
  mgr.update(FADE_OUT_SEC + 0.1, ctx, ground);
  assert.equal(mgr.state.phase, 'COOLDOWN');
  assert.equal(mgr.state.activeId, 'none');
  assert.equal(mgr.state.envelope, 0);
  assert.equal(mgr.forceStart('ash_squall', ctx, ground), false);

  // Complete cooldown -> IDLE
  mgr.update(COOLDOWN_SEC + 0.1, ctx, ground);
  assert.equal(mgr.state.phase, 'IDLE');
  assert.deepEqual(starts, ['skyward_drift']);
  assert.deepEqual(ends, ['skyward_drift']);
  assert.equal(mgr.forceStart('ash_squall', ctx, ground), true);
});

test('calm cadence stays strictly inside [90s, 180s] and pauses cleanly when paused/title', () => {
  const mgrMin = new AnomalyEventManager(() => 0.0);
  const mgrMax = new AnomalyEventManager(() => 0.9999);
  assert.ok(mgrMin.remainingCadenceSec >= CADENCE_MIN_SEC && mgrMin.remainingCadenceSec <= CADENCE_MAX_SEC);
  assert.ok(mgrMax.remainingCadenceSec >= CADENCE_MIN_SEC && mgrMax.remainingCadenceSec <= CADENCE_MAX_SEC);

  const before = mgrMin.remainingCadenceSec;
  mgrMin.update(50, makeCtx({ worldY: 3.0, paused: true }), () => 3.0);
  assert.equal(mgrMin.remainingCadenceSec, before, 'Paused time must not drain cadence timer');

  mgrMin.update(50, makeCtx({ worldY: 3.0, inTitle: true }), () => 3.0);
  assert.equal(mgrMin.remainingCadenceSec, before, 'Title time must not drain cadence timer');

  // Advancing 89s keeps IDLE; crossing 90s launches an eligible anomaly
  mgrMin.update(89, makeCtx({ worldY: 3.0 }), () => 3.0);
  assert.equal(mgrMin.state.phase, 'IDLE');
  mgrMin.update(2, makeCtx({ worldY: 3.0 }), () => 3.0);
  assert.equal(mgrMin.state.phase, 'FADING_IN');
  assert.notEqual(mgrMin.state.activeId, 'none');
});

test('rare immediate basin trigger fires on fresh y <= 0.3m entry with cooldown and > 0.6m hysteresis', () => {
  // Always roll < BASIN_ROLL_CHANCE
  let nextRoll = 0.05;
  const mgr = new AnomalyEventManager(() => nextRoll);
  const ground = () => 0.0;

  // Outside basin (y = 1.0) -> no basin roll
  mgr.update(1.0, makeCtx({ worldY: 1.0 }), ground);
  assert.equal(mgr.state.phase, 'IDLE');

  // Fresh entry into shallow basin (y = 0.25 <= 0.3) -> triggers still_mirror
  mgr.update(0.1, makeCtx({ worldY: 0.25 }), ground);
  assert.equal(mgr.state.activeId, 'still_mirror');
  assert.equal(mgr.remainingBasinCooldownSec, BASIN_COOLDOWN_SEC);

  // Finish still_mirror lifecycle and cooldown
  mgr.update(FADE_IN_SEC + 0.1, makeCtx({ worldY: 0.25 }), ground);
  mgr.update(ANOMALY_DURATIONS.still_mirror + 0.1, makeCtx({ worldY: 0.25 }), ground);
  mgr.update(FADE_OUT_SEC + 0.1, makeCtx({ worldY: 0.25 }), ground);
  mgr.update(COOLDOWN_SEC + 0.1, makeCtx({ worldY: 0.25 }), ground);
  assert.equal(mgr.state.phase, 'IDLE');

  // Still inside basin (didn't cross > 0.6m) -> must NOT re-roll even if cooldown expires
  mgr.update(1.0, makeCtx({ worldY: 0.45 }), ground);
  assert.equal(mgr.state.phase, 'IDLE');

  // Test missed roll (> BASIN_ROLL_CHANCE) arms cooldown
  nextRoll = Math.min(0.99, BASIN_ROLL_CHANCE + 0.4);
  const mgrMiss = new AnomalyEventManager(() => nextRoll);
  mgrMiss.update(0.1, makeCtx({ worldY: 0.1 }), ground);
  assert.equal(mgrMiss.state.phase, 'IDLE');
  assert.equal(mgrMiss.remainingBasinCooldownSec, BASIN_COOLDOWN_SEC);
});

test('Resonance Echo Mirage spawns along bearing, dissolves < 8m once, and fades if target gone', () => {
  let dissolveCount = 0;
  let lastDissolve = { x: 0, y: 0, z: 0 };
  const mgr = new AnomalyEventManager(() => 0.5, {
    onMirageDissolve: (x, y, z) => {
      dissolveCount++;
      lastDissolve = { x, y, z };
    },
  });
  const ground = () => 1.5;

  const ctx = makeCtx({
    worldX: 100,
    worldY: 1.5,
    worldZ: 0,
    hasActiveQuestTarget: true,
    questTargetWorldX: 400,
    questTargetWorldZ: 0,
  });

  assert.equal(mgr.forceStart('echo_mirage', ctx, ground), true);
  assert.equal(mgr.state.mirageActive, true);
  assert.ok(Math.abs(mgr.state.mirageWorldX - 170) < 0.01);
  assert.equal(mgr.state.mirageWorldY, 1.5);
  assert.ok(Math.abs(mgr.state.mirageWorldZ - 0) < 0.01);

  // Far approach does not dissolve
  mgr.update(1.0, { ...ctx, worldX: 170 - (MIRAGE_DISSOLVE_RADIUS + 4) }, ground);
  assert.equal(dissolveCount, 0);
  assert.equal(mgr.state.mirageActive, true);

  // Close approach (< 8m) dissolves exactly once & starts fading out
  mgr.update(0.1, { ...ctx, worldX: 170 - 3.0 }, ground);
  assert.equal(dissolveCount, 1);
  assert.equal(lastDissolve.x, 170);
  assert.equal(mgr.state.mirageActive, false);
  assert.equal(mgr.state.phase, 'FADING_OUT');

  // Subsequent ticks inside dissolve radius do not re-trigger
  mgr.update(0.5, { ...ctx, worldX: 170 }, ground);
  assert.equal(dissolveCount, 1);
});

test('Ash-Wind Squall tailwind boost returns +20% aligned, 0% crosswind/headwind, and integrates with PlayerFSM', () => {
  assert.ok(Math.abs(computeTailwindBoost(1, 0, 1, 0, 1.0) - 0.2) < 1e-6);
  assert.ok(Math.abs(computeTailwindBoost(1, 0, 1, 0, 0.5) - 0.1) < 1e-6);
  assert.equal(computeTailwindBoost(0, 1, 1, 0, 1.0), 0); // crosswind
  assert.equal(computeTailwindBoost(-1, 0, 1, 0, 1.0), 0); // headwind
  assert.equal(computeTailwindBoost(0, 0, 1, 0, 1.0), 0); // idle

  // Verify PlayerFSM glide speed rises when gliding aligned with wind
  const stepGlide = (boost: number, wishX: number) => {
    const fsm = new PlayerFSM();
    fsm.reset(0, 30, 0, Math.PI * 0.5);
    fsm.vy = -1.5;
    fsm.windDirX = 1;
    fsm.windDirZ = 0;
    fsm.glideTailwindBoost = boost;
    for (let i = 0; i < 60; i++) {
      fsm.step(1 / 60, {
        moveX: wishX,
        moveZ: 0,
        moveMag: 1,
        sprintHeld: false,
        dashPressed: false,
        jumpPressed: false,
        jumpHeld: true,
      }, []);
    }
    return Math.abs(fsm.vx);
  };

  const baseSpeed = stepGlide(0.0, 1);
  const tailwindSpeed = stepGlide(0.2, 1);
  const headwindSpeed = stepGlide(0.2, -1);
  assert.ok(tailwindSpeed > baseSpeed * 1.15, `Expected ~20% tailwind boost: base=${baseSpeed}, tail=${tailwindSpeed}`);
  assert.ok(Math.abs(headwindSpeed - baseSpeed) < 0.05, `Headwind must not boost: base=${baseSpeed}, head=${headwindSpeed}`);
});

test('canonical event positions stay invariant across ±1000m floating-origin shifts & sun dip stays above horizon', () => {
  let bellCount = 0;
  const mgr = new AnomalyEventManager(() => 0.5, {
    onCausewayBell: () => bellCount++,
  });
  const ctx = makeCtx({ worldX: 1240, worldY: 0.4, worldZ: -980, onStoneCauseway: true });
  assert.equal(mgr.forceStart('causeway_pulse', ctx, () => 0.4), true);
  assert.equal(bellCount, 1);

  mgr.update(2.0, ctx, () => 0.4);
  const beforeX = mgr.state.pulseOriginX;
  const beforeZ = mgr.state.pulseOriginZ;
  const beforeR = mgr.state.pulseRadius;
  assert.ok(Math.abs(beforeR - PULSE_SPEED_MPS * 2.0) < 1e-4);

  // Simulate ±1000m origin shifts
  mgr.shiftOrigin(1000, -1000);
  assert.equal(mgr.state.pulseOriginX, beforeX);
  assert.equal(mgr.state.pulseOriginZ, beforeZ);

  // Still-mirror sun dip stays safely above horizon
  const out = new Float32Array(3);
  applySunElevationDip([0.36, 0.34, -0.87], STILL_MIRROR_SUN_DIP_RAD, out);
  assert.ok(out[1] < 0.34 && out[1] >= 0.03);
  assert.ok(Math.abs(Math.hypot(out[0], out[1], out[2]) - 1.0) < 1e-4);
  applySunElevationDip([0.99, 0.04, 0.0], STILL_MIRROR_SUN_DIP_RAD, out);
  assert.ok(out[1] >= Math.sin(0.03) - 1e-5, 'Sun direction must never dip underground');
});

test('AudioManager gracefully handles missing AudioContext, persists mute state, and validates procedural helpers', () => {
  assert.equal(MAX_TRANSIENT_VOICES, 8);
  assert.equal(FM_MOD_RATIO, 2.756);
  assert.deepEqual(D_LYDIAN_HZ, [146.83, 164.81, 220.0, 277.18, 369.99, 440.0]);

  // 4-surface footstep classifier
  assert.equal(classifySurfaceType(0.35, true), 'causeway');
  assert.equal(classifySurfaceType(0.0, false), 'water');
  assert.equal(classifySurfaceType(0.02, false), 'water');
  assert.equal(classifySurfaceType(0.25, false), 'shore');
  assert.equal(classifySurfaceType(1.4, false), 'dry');
  assert.equal(classifySurfaceType(3.0, true), 'dry');

  // ±8% pitch jitter strictly bounded in [0.92, 1.08]
  assert.ok(Math.abs(computePitchJitter(() => 0) - 0.92) < 1e-6);
  assert.ok(Math.abs(computePitchJitter(() => 0.5) - 1.0) < 1e-6);
  assert.ok(Math.abs(computePitchJitter(() => 1) - 1.08) < 1e-6);
  assert.ok(Math.abs(computePitchJitter(() => -2) - 0.92) < 1e-6);
  assert.ok(Math.abs(computePitchJitter(() => 5) - 1.08) < 1e-6);

  // Stereo panner clamps cleanly to [-1, 1]
  assert.ok(Math.abs(computeStereoPan(10, 0, 0, 0, 0) - 1.0) < 1e-6);
  assert.ok(Math.abs(computeStereoPan(-10, 0, 0, 0, 0) - -1.0) < 1e-6);
  assert.equal(computeStereoPan(0, 0, 0, 0, 0), 0);

  const storage = makeMemoryStorage();
  const mgr = new AudioManager(storage, () => null);
  const anomMgr = new AnomalyEventManager(() => 0.5);
  assert.equal(mgr.muted, false);
  assert.equal(mgr.activeVoices, 0);
  assert.doesNotThrow(() => mgr.unlock());
  assert.doesNotThrow(() =>
    mgr.update({
      anomaly: anomMgr.state,
      playerY: 12,
      horizSpeed: 9,
      isGliding: true,
      inCrater: true,
      reverbEnclosure: 0.72,
      npcProximity: 0.5,
    })
  );
  assert.doesNotThrow(() => mgr.playFootstep('water', 6));
  assert.doesNotThrow(() => mgr.playFootstep('causeway', 8));
  assert.doesNotThrow(() => mgr.playFootstep('shore', 5));
  assert.doesNotThrow(() => mgr.playFootstep('dry', 10));
  assert.doesNotThrow(() => mgr.playPickup('salt'));
  assert.doesNotThrow(() => mgr.playPickup('resin'));
  assert.doesNotThrow(() => mgr.playPickup('shard'));
  assert.doesNotThrow(() => mgr.playSpatialPulse(0.4, 2));
  assert.doesNotThrow(() => mgr.playQuestCue(false));
  assert.doesNotThrow(() => mgr.playQuestCue(true));
  assert.doesNotThrow(() => mgr.triggerCausewayBell(-0.6));
  assert.doesNotThrow(() => mgr.triggerMirageChime(0.3));
  assert.doesNotThrow(() => mgr.triggerMirrorShimmer());
  assert.doesNotThrow(() => mgr.setSuspended(true));

  mgr.setMuted(true);
  assert.equal(mgr.muted, true);
  assert.equal(storage.getItem(AUDIO_STORAGE_KEY), '1');

  // Re-instantiating loads persisted muted state
  const reloaded = new AudioManager(storage, () => null);
  assert.equal(reloaded.muted, true);
  reloaded.setMuted(false);
  assert.equal(storage.getItem(AUDIO_STORAGE_KEY), '0');
  reloaded.dispose();
  mgr.dispose();
});

test('Phase 4 GLSL ES 3.00 shaders start cleanly and keep opaque ash flecks discard-free', () => {
  const all = [
    SKY_SLAB_VERTEX_SHADER,
    SKY_SLAB_FRAGMENT_SHADER,
    ASH_FLECK_VERTEX_SHADER,
    ASH_FLECK_FRAGMENT_SHADER,
    MIRAGE_BURST_VERTEX_SHADER,
    MIRAGE_BURST_FRAGMENT_SHADER,
  ];
  for (const src of all) {
    assert.ok(src.startsWith('#version 300 es'), 'Every shader must begin with #version 300 es');
  }
  const ashCodeNoComments = ASH_FLECK_FRAGMENT_SHADER.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
  assert.equal(/\bdiscard\b/.test(ashCodeNoComments), false, 'Ash flecks must stay strictly opaque (zero discard)');
});

test('WandererRig emits stride-synced footstep crossings only during RUN/SPRINT', () => {
  const rig = new WandererRig();
  const hits: Array<{ speed: number; isSprint: boolean }> = [];
  const cb = (speed: number, isSprint: boolean) => hits.push({ speed, isSprint });

  // IDLE / GLIDE never fire
  rig.updatePose(0.016, 'IDLE', 0, 0, 0, 0.1, cb);
  rig.updatePose(0.016, 'GLIDE', 8, -1, 10, 0.2, cb);
  assert.equal(hits.length, 0);

  // First RUN sample arms lastStepHalfCycle without firing
  rig.updatePose(0.016, 'RUN', 6, 0, 0.1, 0.3, cb);
  assert.equal(hits.length, 0);

  // Cross Math.PI * 0.5 and Math.PI * 1.5
  rig.updatePose(0.016, 'RUN', 6.5, 0, Math.PI * 0.6, 0.4, cb);
  rig.updatePose(0.016, 'SPRINT', 11.2, 0, Math.PI * 1.6, 0.5, cb);
  assert.equal(hits.length, 2);
  assert.equal(hits[0].isSprint, false);
  assert.equal(hits[1].isSprint, true);
  assert.equal(hits[1].speed, 11.2);

  // Transitioning out resets tracker so next RUN re-arms cleanly
  rig.updatePose(0.016, 'JUMP', 8, 5, Math.PI * 1.7, 0.6, cb);
  rig.updatePose(0.016, 'RUN', 6, 0, Math.PI * 2.2, 0.7, cb);
  assert.equal(hits.length, 2);
});

test('AudioManager caps concurrent FM voices at 8, creates 2 shared noise buffers once, never exp-ramps to 0, and disconnects onended', () => {
  let bufferCreates = 0;
  let disconnectCount = 0;
  const zeroExpRamps: number[] = [];
  const endedCallbacks: Array<() => void> = [];

  const makeParam = () => ({
    value: 1,
    setValueAtTime: () => {},
    setTargetAtTime: () => {},
    linearRampToValueAtTime: () => {},
    cancelScheduledValues: () => {},
    exponentialRampToValueAtTime: (val: number) => {
      if (val <= 0) zeroExpRamps.push(val);
    },
  });

  const makeNode = (trackEnded = false) => {
    const node: Record<string, unknown> = {
      type: 'sine',
      buffer: null,
      loop: false,
      frequency: makeParam(),
      Q: makeParam(),
      gain: makeParam(),
      pan: makeParam(),
      delayTime: makeParam(),
      threshold: makeParam(),
      knee: makeParam(),
      ratio: makeParam(),
      attack: makeParam(),
      release: makeParam(),
      onended: null as (() => void) | null,
      connect: () => node,
      disconnect: () => {
        disconnectCount++;
      },
      start: () => {},
      stop: () => {},
    };
    if (trackEnded) {
      endedCallbacks.push(() => {
        const fn = node.onended as (() => void) | null;
        if (fn) fn();
      });
    }
    return node;
  };

  const fakeCtx = {
    state: 'running',
    currentTime: 0,
    sampleRate: 8000,
    destination: makeNode(),
    createBuffer: (_c: number, len: number, sr: number) => {
      bufferCreates++;
      const arr = new Float32Array(len);
      return { length: len, sampleRate: sr, getChannelData: () => arr };
    },
    createGain: () => makeNode(),
    createBiquadFilter: () => makeNode(),
    createDynamicsCompressor: () => makeNode(),
    createDelay: () => makeNode(),
    createStereoPanner: () => makeNode(),
    createOscillator: () => makeNode(true),
    createBufferSource: () => makeNode(true),
    resume: () => Promise.resolve(),
    suspend: () => Promise.resolve(),
    close: () => Promise.resolve(),
  } as unknown as AudioContext;

  const mgr = new AudioManager(makeMemoryStorage(), () => fakeCtx);
  mgr.unlock();
  assert.equal(bufferCreates, 2, 'Should allocate exactly 1 white + 1 pink noise buffer once on unlock');

  // Fire 12 FM voices -> strictly capped at 8
  let started = 0;
  for (let i = 0; i < 12; i++) {
    if (mgr.playFmVoice(D_LYDIAN_HZ[i % D_LYDIAN_HZ.length], 1.0, 1.0, 0.1, 0, 0)) started++;
  }
  assert.equal(started, MAX_TRANSIENT_VOICES);
  assert.equal(mgr.activeVoices, MAX_TRANSIENT_VOICES);

  // Trigger onended callbacks -> disconnects & releases voice slots
  for (const fn of endedCallbacks) fn();
  assert.equal(mgr.activeVoices, 0);
  assert.ok(disconnectCount > 0, 'Finished one-shot nodes must disconnect on ended');
  assert.equal(zeroExpRamps.length, 0, 'Must never ramp exponentially to 0');

  // Re-triggering after release succeeds again
  assert.equal(mgr.playFmVoice(D_LYDIAN_HZ[0], 1.0, 1.0, 0.1, 0, 0), true);
  assert.equal(mgr.activeVoices, 1);

  // Repeated unlock does not rebuild noise buffers
  mgr.unlock();
  assert.equal(bufferCreates, 2);
  mgr.dispose();
});

test('AnomalyEventManager steps identically across repeated worldSeed === 0 runs', () => {
  const makeSeededRng = (seed: number) => {
    let state = mix32(seed ^ 0x9e3779b1) | 0 || 1;
    return () => {
      let x = state | 0;
      x ^= x << 13;
      x ^= x >>> 17;
      x ^= x << 5;
      state = x;
      return ((x >>> 0) & 0x0fffffff) / 0x10000000;
    };
  };

  const makeCtx = (): AnomalyContext => ({
    worldX: 0,
    worldY: 2,
    worldZ: 0,
    playerFacingYaw: 0,
    onStoneCauseway: true,
    hasActiveQuestTarget: false,
    questTargetWorldX: 0,
    questTargetWorldZ: 0,
    nearestUnvisitedNpcDist: 999,
    nearestUnvisitedNpcWorldX: 0,
    nearestUnvisitedNpcWorldZ: 0,
    paused: false,
    inTitle: false,
    isOutdoors: true,
  });

  const a = new AnomalyEventManager(makeSeededRng(0));
  const b = new AnomalyEventManager(makeSeededRng(0));
  const sampleA: string[] = [];
  const sampleB: string[] = [];
  const groundZero = () => 0;

  for (let i = 0; i < 600; i++) {
    a.update(0.5, makeCtx(), groundZero);
    b.update(0.5, makeCtx(), groundZero);
    if (i % 60 === 0) {
      sampleA.push(`${a.state.activeId}:${a.state.phase}:${a.state.envelope.toFixed(4)}`);
      sampleB.push(`${b.state.activeId}:${b.state.phase}:${b.state.envelope.toFixed(4)}`);
    }
  }
  assert.deepEqual(sampleA, sampleB);

  // Re-seeding via setRng + reset reproduces the exact same schedule
  a.setRng(makeSeededRng(0));
  a.reset();
  const sampleReplay: string[] = [];
  for (let i = 0; i < 600; i++) {
    a.update(0.5, makeCtx(), groundZero);
    if (i % 60 === 0) {
      sampleReplay.push(`${a.state.activeId}:${a.state.phase}:${a.state.envelope.toFixed(4)}`);
    }
  }
  assert.deepEqual(sampleReplay, sampleA);
});
