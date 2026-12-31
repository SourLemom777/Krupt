import assert from 'node:assert/strict';
import test from 'node:test';

import { getDreamHeight, isStoneCauseway, setWorldSeed } from '../shared/dreamMath';
import { EntityManager } from './EntityManager';
import { MAX_HOUNDS, ThreatManager, type ThreatUpdateContext } from './ThreatManager';
import {
  BRAIN_SLOT_APERTURE,
  BRAIN_SLOT_HOUND_START,
  BRAIN_SLOT_SKITTER_START,
  COMMITMENT_BONUS,
  COMMITMENT_DECAY_PER_SEC,
  DRIVE_DELTA_THRESHOLD,
  MAX_BRAIN_SLOTS,
  UtilityBrain,
  computeTemperature,
  sampleSoftmaxAction,
} from './UtilityBrain';

function findDryPoint(): { x: number; z: number; y: number } {
  for (let z = 60; z <= 640; z += 20) {
    for (let x = 60; x <= 640; x += 20) {
      const y = getDreamHeight(x, z);
      if (y > 0.6 && !isStoneCauseway(x, z)) {
        return { x, z, y };
      }
    }
  }
  return { x: 120, z: 120, y: Math.max(0.6, getDreamHeight(120, 120)) };
}

function makeCtx(x: number, z: number, overrides: Partial<ThreatUpdateContext> = {}): ThreatUpdateContext {
  return {
    worldX: x,
    worldY: Math.max(0.5, getDreamHeight(x, z)),
    worldZ: z,
    originOffsetX: 0,
    originOffsetZ: 0,
    postureHeight: 1.85,
    isQuietWalk: false,
    isDashOrSkim: false,
    noiseRadius: 12,
    ...overrides,
  };
}

test('UtilityBrain SoA pools enforce 48-slot zero-GC layout and calm Frame-1 ecological baselines', () => {
  const brain = new UtilityBrain();
  assert.equal(brain.hunger.length, MAX_BRAIN_SLOTS);
  assert.equal(brain.aggravation.length, MAX_BRAIN_SLOTS);
  assert.equal(brain.dread.length, MAX_BRAIN_SLOTS);
  assert.equal(brain.wound.length, MAX_BRAIN_SLOTS);
  assert.equal(brain.fixation.length, MAX_BRAIN_SLOTS);
  assert.equal(brain.currentAction.length, MAX_BRAIN_SLOTS);

  setWorldSeed(0);
  brain.initSlot(0, 777, 0);
  assert.equal(brain.aggravation[0], 0);
  assert.equal(brain.dread[0], 0);
  assert.equal(brain.wound[0], 0);
  assert.ok(brain.fixation[0] >= 0.10 && brain.fixation[0] <= 0.30);
  assert.ok(brain.hunger[0] >= 0.20 && brain.hunger[0] <= 0.65);
  assert.ok(brain.boldness[0] >= -0.14 && brain.boldness[0] <= 0.14);
  assert.ok(brain.volatility[0] >= -0.12 && brain.volatility[0] <= 0.12);
  assert.ok(brain.decisionTimer[0] >= 1.0 && brain.decisionTimer[0] <= 1.5);
});

test('computeTemperature stays bounded in [0.14, 0.55] and sharpens under high arousal', () => {
  const calmT = computeTemperature(0, 0, 0.12);
  const panicT = computeTemperature(0.2, 1.0, -0.12);
  assert.ok(calmT <= 0.55 && calmT >= 0.45);
  assert.ok(panicT >= 0.14 && panicT <= 0.20);
  assert.ok(panicT < calmT);
});

test('sampleSoftmaxAction respects commitment momentum and handles large negative/positive logits', () => {
  const logits = new Float32Array([1.0, 1.15, -20.0]);
  // Action 0 has +0.35 commitment bonus so total 1.35 beats 1.15 cleanly at low temp
  const chosenWithMomentum = sampleSoftmaxAction(logits, 3, 0.14, 0, COMMITMENT_BONUS, 0.10);
  assert.equal(chosenWithMomentum, 0);

  // Action 2 strongly dominant
  const logits2 = new Float32Array([-2.0, -1.0, 3.0]);
  assert.equal(sampleSoftmaxAction(logits2, 3, 0.15, 0, 0.0, 0.5), 2);
});

test('UtilityBrain triggers Softmax checks via Heartbeat, Drive-Delta >= 0.28, and 80-120ms Reflex Poke', () => {
  const brain = new UtilityBrain();

  // 1. Heartbeat check
  brain.initSlot(0, 1, 0);
  brain.decisionTimer[0] = 0.30;
  assert.equal(brain.stepShouldEvaluate(0, 0.10), false);
  assert.equal(brain.stepShouldEvaluate(0, 0.25), true);

  // 2. Drive-Delta check (deltaAccum >= 0.28 triggers immediately even with high timer)
  brain.initSlot(1, 2, 0);
  brain.decisionTimer[1] = 1.40;
  brain.addDrives(1, 0.10, 0.10, 0.12, 0); // total 0.32 >= 0.28
  assert.ok(brain.deltaAccum[1] >= DRIVE_DELTA_THRESHOLD);
  assert.equal(brain.stepShouldEvaluate(1, 0.01), true);

  // 3. Reflex poke clamps timer <= 0.10s and commitment decays at 0.22/s
  brain.initSlot(2, 3, 0);
  brain.commitment[2] = COMMITMENT_BONUS;
  brain.decisionTimer[2] = 1.35;
  brain.applyStimulus(2, 0, 0.05, 0.05, 0, 0, 0.10);
  assert.ok(brain.decisionTimer[2] <= 0.1001);
  assert.equal(brain.stepShouldEvaluate(2, 0.11), true);
  assert.ok(brain.commitment[2] < COMMITMENT_BONUS - COMMITMENT_DECAY_PER_SEC * 0.10 + 1e-4);
});

test('Soft 18m NPC Sanctuary aura smoothly feeds +0.60 dread to Wire-Hounds and suppresses close attacks', () => {
  const pt = findDryPoint();
  const brain = new UtilityBrain();
  const em = new EntityManager(brain);
  const tm = new ThreatManager(brain);
  em.reset(pt.x, pt.z, pt.x, pt.z);
  tm.reset(pt.x, pt.z, pt.x, pt.z);
  tm.aperture.active = false;

  for (let i = 0; i < MAX_HOUNDS; i++) tm.hounds[i].active = false;
  const h = tm.hounds[0];
  h.active = true;
  h.state = 'stalk';
  h.worldX = pt.x + 8.0;
  h.worldZ = pt.z;
  h.worldY = getDreamHeight(h.worldX, h.worldZ);
  h.originX = h.worldX;
  h.originZ = h.worldZ;
  brain.initSlot(BRAIN_SLOT_HOUND_START, h.mobId, 2);

  // Place NPC 4m from the hound (well inside 18m sanctuary)
  const npcs = [{ worldX: h.worldX - 4.0, worldZ: h.worldZ }];
  for (let step = 0; step < 30; step++) {
    tm.update(0.05, makeCtx(pt.x, pt.z, { npcs }), em, [], []);
  }

  assert.ok(
    brain.dread[BRAIN_SLOT_HOUND_START] >= 0.45,
    `expected NPC Sanctuary dread >= 0.45, got ${brain.dread[BRAIN_SLOT_HOUND_START]}`
  );
  assert.notEqual(h.state, 'commit', 'Wire-Hound inside NPC Sanctuary must never commit to attack');
  assert.notEqual(h.state, 'lunge');
});

test('Pass 3 combat stimulus hooks differentiate high-velocity dread, chip aggravation, gunshot flush, and ally death dread', () => {
  const pt = findDryPoint();
  const brain = new UtilityBrain();
  const em = new EntityManager(brain);
  const tm = new ThreatManager(brain);
  em.reset(pt.x, pt.z, pt.x, pt.z);
  tm.reset(pt.x, pt.z, pt.x, pt.z);

  // Keep slot 0 (skitter) close and curled for gunfire test
  const sk = em.skitters[0];
  sk.active = true;
  sk.state = 'curled';
  sk.worldX = pt.x + 6.0;
  sk.worldZ = pt.z;
  sk.worldY = getDreamHeight(sk.worldX, sk.worldZ);
  brain.initSlot(BRAIN_SLOT_SKITTER_START, sk.mobId, 0);

  // Gunfire shock panics skitters cleanly via Softmax once ticked
  em.notifyGunshotNoise(pt.x, pt.z, 32.0);
  em.update(0.10, { worldX: pt.x, worldY: pt.y, worldZ: pt.z, originOffsetX: 0, originOffsetZ: 0, noiseRadius: 0, isQuietWalk: true, playerSpeed: 0 }, [], []);
  assert.equal(sk.state, 'scuttle', 'Gunfire shock must flush curled Salt-Skitter into scuttle via Softmax');

  // Wire-Hound high-velocity vs low-velocity impact scaling
  const h0 = tm.hounds[0];
  const h1 = tm.hounds[1];
  h0.active = true; h0.state = 'stalk'; h0.worldX = pt.x + 15; h0.worldZ = pt.z;
  h1.active = true; h1.state = 'stalk'; h1.worldX = pt.x + 18; h1.worldZ = pt.z;
  brain.initSlot(BRAIN_SLOT_HOUND_START + 0, 1001, 2);
  brain.initSlot(BRAIN_SLOT_HOUND_START + 1, 1002, 2);

  // Low-velocity chip shot -> boosts aggravation more than dread
  tm.notifyProjectileImpact(0, 10.0, 0.18, false);
  const b0 = BRAIN_SLOT_HOUND_START + 0;
  assert.ok(brain.aggravation[b0] > brain.dread[b0], 'Chip hit should push aggravation over dread');
  assert.ok(brain.decisionTimer[b0] <= 0.10);

  // High-velocity impact (>= 18 m/s) -> boosts dread strongly
  tm.notifyProjectileImpact(1, 38.0, 0.35, false);
  const b1 = BRAIN_SLOT_HOUND_START + 1;
  assert.ok(brain.dread[b1] >= 0.35, `High velocity hit should spike dread, got ${brain.dread[b1]}`);
  assert.ok(brain.wound[b1] >= 0.30);

  // Neutralizing packmate 0 adds +0.40 dread to survivor 1
  const dreadBeforeDeath = brain.dread[b1];
  tm.notifyProjectileImpact(0, 38.0, 1.0, true);
  assert.equal(h0.state, 'vaporized');
  assert.ok(brain.dread[b1] >= dreadBeforeDeath + 0.35, 'Ally death must spike survivor dread +0.40');

  // Aperture lens hit spikes Aperture dread for shutter_shield Softmax shift
  tm.aperture.active = true;
  tm.aperture.state = 'lock';
  brain.initSlot(BRAIN_SLOT_APERTURE, tm.aperture.mobId, 2);
  tm.notifyApertureImpact(40.0, true);
  assert.ok(brain.dread[BRAIN_SLOT_APERTURE] >= 0.50);
  tm.update(0.10, makeCtx(pt.x, pt.z), em, [], []);
  assert.equal(tm.aperture.state, 'shutter_shield');
});
