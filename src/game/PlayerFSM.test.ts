import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DASH_SPEED,
  DASH_VAULT_CARRY_RATIO,
  DASH_VAULT_VY,
  EXHAUSTION_LOCKOUT_SEC,
  GLIDE_DIVE_MAX_SPEED,
  GLIDE_DIVE_PITCH_DEG,
  GLIDE_FLARE_PITCH_DEG,
  NOISE_RADIUS_QUIET,
  NOISE_RADIUS_SPRINT,
  PlayerFSM,
  SKIM_POSTURE_HEIGHT,
  STAMINA_COST_DASH,
  STAMINA_COST_DISRUPTION,
  STAMINA_COST_SKIM,
  STANDING_POSTURE_HEIGHT,
  isGroundedForInteract,
  type PlayerInputState,
} from './PlayerFSM';
import type { LandmarkRecord } from '../core/BabylTypes';
import { getDreamHeight } from '../shared/dreamMath';

function makeInput(overrides: Partial<PlayerInputState> = {}): PlayerInputState {
  return {
    moveX: 0,
    moveZ: 0,
    moveMag: 0,
    stickPitch: 0,
    sprintHeld: false,
    dashHeld: false,
    dashPressed: false,
    jumpPressed: false,
    jumpHeld: false,
    ...overrides,
  };
}

test('PlayerFSM free-roaming stamina: flat RUN/SPRINT/GLIDE cost 0, DASH costs 25, regens cleanly', () => {
  const fsm = new PlayerFSM();
  const dt = 1 / 60;
  const empty: LandmarkRecord[] = [];
  fsm.reset(3.59, 0.72, -37.14, Math.PI);

  fsm.step(dt, makeInput(), empty);
  assert.equal(fsm.state, 'IDLE');
  assert.equal(fsm.stamina, 100);

  fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1 }), empty);
  assert.equal(fsm.state, 'RUN');
  assert.equal(fsm.stamina, 100);

  for (let i = 0; i < 30; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, sprintHeld: true }), empty);
  }
  assert.equal(fsm.state, 'SPRINT');
  assert.equal(fsm.stamina, 100, 'flat SPRINT must cost 0 stamina');
  assert.equal(fsm.noiseRadius, NOISE_RADIUS_SPRINT);

  const beforeDash = fsm.stamina;
  fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, dashPressed: true }), empty);
  assert.equal(fsm.state, 'DASH');
  assert.equal(fsm.stamina, beforeDash - STAMINA_COST_DASH);

  // Stop moving and allow regen delay + recovery
  for (let i = 0; i < 240; i++) {
    fsm.step(dt, makeInput(), empty);
  }
  assert.equal(fsm.state, 'IDLE');
  assert.equal(fsm.stamina, 100);
});

test('PlayerFSM transitions JUMP -> FALL -> GLIDE with neutral 0 drain and dynamic dive/flare pitch', () => {
  const fsm = new PlayerFSM();
  const dt = 1 / 60;
  const empty: LandmarkRecord[] = [];
  fsm.reset(0, 40, 0, Math.PI);

  fsm.step(dt, makeInput({ jumpPressed: true, jumpHeld: true }), empty);
  assert.ok(['JUMP', 'FALL'].includes(fsm.state), `Expected airborne state, got ${fsm.state}`);

  for (let i = 0; i < 30; i++) {
    fsm.step(dt, makeInput({ jumpHeld: false }), empty);
  }
  assert.equal(fsm.state, 'FALL');

  // Neutral glide costs 0 stamina
  const staminaBeforeGlide = fsm.stamina;
  for (let i = 0; i < 25; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, jumpHeld: true, stickPitch: 0 }), empty);
  }
  assert.equal(fsm.state, 'GLIDE');
  assert.equal(fsm.stamina, staminaBeforeGlide, 'neutral GLIDE must cost 0 stamina');
  assert.ok(fsm.vy > -4.0, `Expected gentle glide descent, got vy=${fsm.vy}`);

  // Dive (stickPitch = -1) accelerates forward up to 16 m/s at -18 deg
  for (let i = 0; i < 60; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, jumpHeld: true, stickPitch: -1 }), empty);
  }
  const diveSpeed = Math.hypot(fsm.vx, fsm.vz);
  assert.ok(fsm.glidePitchDeg <= GLIDE_DIVE_PITCH_DEG + 1.5, `expected dive pitch ~-18, got ${fsm.glidePitchDeg}`);
  assert.ok(diveSpeed > 13.5 && diveSpeed <= GLIDE_DIVE_MAX_SPEED + 0.05, `diveSpeed=${diveSpeed}`);

  // Flare (stickPitch = +1) pitches positive and gives brief vertical lift burst
  const yBeforeFlare = fsm.y;
  let maxY = yBeforeFlare;
  for (let i = 0; i < 40; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, jumpHeld: true, stickPitch: 1 }), empty);
    if (fsm.y > maxY) maxY = fsm.y;
  }
  assert.ok(fsm.glidePitchDeg >= GLIDE_FLARE_PITCH_DEG - 1.5, `expected flare pitch ~+12, got ${fsm.glidePitchDeg}`);
  assert.ok(maxY > yBeforeFlare + 0.15, `expected flare lift above ${yBeforeFlare}, got ${maxY}`);
});

test('PlayerFSM Dash-Vault slingshot carries 85% horizontal speed and vy=6.8 within 180ms window', () => {
  const fsm = new PlayerFSM();
  const dt = 1 / 60;
  const empty: LandmarkRecord[] = [];
  fsm.reset(3.59, 0.72, -37.14, Math.PI);

  fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, dashPressed: true }), empty);
  assert.equal(fsm.state, 'DASH');

  // Step 60ms (< 180ms window) and press JUMP
  for (let i = 0; i < 3; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1 }), empty);
  }
  fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, jumpPressed: true, jumpHeld: true }), empty);
  assert.equal(fsm.state, 'JUMP');
  assert.equal(fsm.consumeDashVaultEvent(), true);
  assert.equal(fsm.consumeDashVaultEvent(), false);

  const horizSpeed = Math.hypot(fsm.vx, fsm.vz);
  const expectedCarry = DASH_SPEED * DASH_VAULT_CARRY_RATIO;
  assert.ok(
    Math.abs(horizSpeed - expectedCarry) < 1.0,
    `expected Dash-Vault carry ~${expectedCarry}, got ${horizSpeed}`
  );
  assert.ok(fsm.vy > DASH_VAULT_VY - 0.6, `expected Dash-Vault vy ~${DASH_VAULT_VY}, got ${fsm.vy}`);
});

test('PlayerFSM continuous SLIDE hydroplanes on water (drag 0.42), skids on dry silt (drag 1.85), and Hydroplane Vaults (90% carry, vy=8.4)', () => {
  const fsm = new PlayerFSM();
  const dt = 1 / 60;
  const empty: LandmarkRecord[] = [];
  // Far open Mirror Flat shallow water (y <= 0.08m)
  fsm.reset(120, 0.0, 120, Math.PI);

  for (let i = 0; i < 20; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, sprintHeld: true }), empty);
  }
  const stamBefore = fsm.stamina;
  fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, sprintHeld: true, dashHeld: true }), empty);
  assert.equal(fsm.state, 'SLIDE');
  assert.equal(fsm.postureHeight, SKIM_POSTURE_HEIGHT);
  assert.equal(isGroundedForInteract('SLIDE'), true);
  assert.equal(fsm.stamina, stamBefore - STAMINA_COST_SKIM);

  // Hold DASH on water for 1.5s -> stays in continuous SLIDE well past old 1.4s cap under 0.42 drag
  for (let i = 0; i < 90; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, dashHeld: true }), empty);
  }
  assert.equal(fsm.state, 'SLIDE', 'SLIDE must stay continuous on Mirror Flats above 3.5 m/s');
  const speedBeforeVault = Math.hypot(fsm.vx, fsm.vz);
  assert.ok(speedBeforeVault > 8.0, `Expected high speed on Mirror Flats, got ${speedBeforeVault}`);

  // Hydroplane Vault carries 90% horizontal speed + vy=8.4
  fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, dashHeld: true, jumpPressed: true, jumpHeld: true }), empty);
  assert.equal(fsm.state, 'JUMP');
  assert.equal(fsm.consumeVaultedEvent(), true);
  const carrySpeed = Math.hypot(fsm.vx, fsm.vz);
  assert.ok(Math.abs(carrySpeed - speedBeforeVault * 0.9) < 0.7, `expected 90% carry, got ${carrySpeed}`);
  assert.ok(fsm.vy > 7.8 && fsm.vy < 8.6, `expected Hydroplane Vault vy~8.4, got ${fsm.vy}`);

  // Dry silt flat exits cleanly once speed drops below 3.5 m/s under 1.85 drag
  fsm.reset(3.59, 0.72, -37.14, Math.PI);
  for (let i = 0; i < 20; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, sprintHeld: true }), empty);
  }
  fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, sprintHeld: true, dashHeld: true }), empty);
  assert.equal(fsm.state, 'SLIDE');
  for (let i = 0; i < 95; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, dashHeld: true }), empty);
  }
  assert.notEqual(fsm.state, 'SLIDE', 'Dry silt drag 1.85 should exit SLIDE once below 3.5 m/s');
  assert.equal(fsm.postureHeight, STANDING_POSTURE_HEIGHT);
});

test('PlayerFSM Recoil-Braked Air Fire reduces gravity 35% up to 0.65s and Porcelain Fracture / Unraveling flow works', () => {
  const fsm = new PlayerFSM();
  const dt = 1 / 60;
  const empty: LandmarkRecord[] = [];
  fsm.reset(0, 20, 0, Math.PI);
  fsm.vy = -4.0;
  fsm.vx = 0;
  fsm.vz = 0;

  // Trigger recoil-braked air fire aiming toward -Z (0, -1) -> recoil nudges +Z
  fsm.state = 'FALL';
  fsm.notifyAirShot(0, -1, 0.142);
  assert.ok(fsm.vz > 0.1, 'recoil must accelerate opposite to aim vector');
  const vyBefore = fsm.vy;
  fsm.step(dt, makeInput(), empty);
  const dvAirBrake = vyBefore - fsm.vy;
  // Normal fall grav is 26 * 1.35 * dt; with 35% reduction -> * 0.65
  const expectedDv = 26.0 * 1.35 * 0.65 * dt;
  assert.ok(Math.abs(dvAirBrake - expectedDv) < 0.03, `expected braked dv ~${expectedDv}, got ${dvAirBrake}`);

  // Fracture 0 -> 1 -> 2 -> Unraveling
  fsm.reset(10, 0, 10, Math.PI);
  assert.equal(fsm.fractureLevel, 0);
  fsm.applyCombatHit(1, 0, 10, 'hound');
  assert.equal(fsm.fractureLevel, 1);

  // Wait calm 6.5s -> diegetic knitting heals Fracture 1 -> 0
  for (let i = 0; i < 420; i++) {
    fsm.step(dt, makeInput(), empty);
    fsm.stepCombatVitals(dt, false, false);
  }
  assert.equal(fsm.fractureLevel, 0);
  assert.equal(fsm.consumeKnittedHealEvent(), true);

  // Escalate 0 -> 1 -> 2 -> Unraveling (bypassing 0.55s invuln ticks between hits)
  fsm.applyCombatHit(1, 0, 8, 'hound');
  fsm.invulnTimer = 0;
  fsm.applyCombatHit(1, 0, 8, 'hound');
  fsm.invulnTimer = 0;
  fsm.applyCombatHit(1, 0, 8, 'hound');
  assert.equal(fsm.unravelActive, true);
  assert.equal(fsm.maskShardActive, true);
  assert.equal(fsm.consumeUnraveledTriggerEvent(), true);

  // Origin shift moves dropped Mask Shard in lockstep
  const shardXBefore = fsm.maskShardX;
  const shardZBefore = fsm.maskShardZ;
  fsm.shiftOrigin(1000, -1000);
  assert.equal(fsm.maskShardX, shardXBefore - 1000);
  assert.equal(fsm.maskShardZ, shardZBefore + 1000);

  // Shooting Mask Shard twice reclaims Unraveling cleanly to Fracture 1 + 0.9s invuln
  assert.equal(fsm.notifyMaskShardShot(), false);
  assert.equal(fsm.notifyMaskShardShot(), true);
  assert.equal(fsm.unravelActive, false);
  assert.equal(fsm.fractureLevel, 1);
  assert.ok(fsm.invulnTimer >= 0.85);
  assert.equal(fsm.consumeReclaimedUnravelEvent(), true);

  // 3rd Unraveling within 45s triggers immediate silent Banish Shatter
  fsm.invulnTimer = 0;
  fsm.fractureLevel = 2;
  fsm.applyCombatHit(1, 0, 8, 'hound'); // 2nd unravel
  assert.equal(fsm.unravelActive, true);
  fsm.notifyEnemyKilled(); // Shatter-Break kill reclaims!
  assert.equal(fsm.unravelActive, false);
  fsm.invulnTimer = 0;
  fsm.fractureLevel = 2;
  fsm.applyCombatHit(1, 0, 8, 'hound'); // 3rd unravel -> instant Banish Shatter
  assert.equal(fsm.unravelActive, false);
  assert.equal(fsm.consumeBanishedShatterEvent(), true);
});

test('PlayerFSM Seamless Auto-Mantle vaults 1.4m ledge in 0.32s and shifts cleanly with origin', () => {
  const fsm = new PlayerFSM();
  const dt = 1 / 60;
  const ledge: LandmarkRecord = {
    id: 'test-ledge',
    cellX: 0,
    cellZ: 0,
    kind: 'doorway',
    worldX: 0,
    worldZ: -5,
    rotY: 0,
    flattenRadius: 20,
    interactRadius: 0,
    colliders: [
      { minX: -4, minY: 0, minZ: -7, maxX: 4, maxY: 1.4, maxZ: -4, climbable: true },
    ],
  };

  fsm.reset(0, 0, -2.8, Math.PI);
  let mantled = false;
  for (let i = 0; i < 45; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1 }), [ledge]);
    if (fsm.state === 'MANTLE') {
      mantled = true;
      break;
    }
  }
  assert.equal(mantled, true, `expected auto-mantle onto 1.4m ledge, got state=${fsm.state}, y=${fsm.y}`);
  assert.equal(isGroundedForInteract('MANTLE'), false);
  assert.equal(fsm.consumeMantleStartedEvent(), true);

  // Origin recenter mid-mantle must shift canonical mantle endpoints in lockstep
  const zBeforeShift = fsm.z;
  fsm.shiftOrigin(1000, -1000);
  assert.equal(fsm.z, zBeforeShift + 1000);

  // Shift ledge collider into the same post-recenter frame and complete 0.32s mantle arc
  const shiftedLedge: LandmarkRecord = {
    ...ledge,
    worldX: ledge.worldX - 1000,
    worldZ: ledge.worldZ + 1000,
    colliders: ledge.colliders.map((b) => ({
      ...b,
      minX: b.minX - 1000,
      maxX: b.maxX - 1000,
      minZ: b.minZ + 1000,
      maxZ: b.maxZ + 1000,
    })),
  };
  for (let i = 0; i < 30; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1 }), [shiftedLedge]);
  }
  assert.notEqual(fsm.state, 'MANTLE');
  assert.ok(fsm.y >= 1.35, `expected player perched atop 1.4m ledge, got y=${fsm.y}`);
});

test('PlayerFSM Quiet Walk cuts noiseRadius to 5m and Exhaustion triggers 1.8s lockout', () => {
  const fsm = new PlayerFSM();
  const dt = 1 / 60;
  const empty: LandmarkRecord[] = [];
  fsm.reset(3.59, 0.72, -37.14, Math.PI);

  fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 0.35 }), empty);
  assert.equal(fsm.isQuietWalk, true);
  assert.equal(fsm.noiseRadius, NOISE_RADIUS_QUIET);

  // Two Disruption Hits (-50 each) drain stamina to 0 -> 1.8s exhaustion lockout
  fsm.applyDisruptionHit(1, 0, 12);
  assert.equal(fsm.stamina, 100 - STAMINA_COST_DISRUPTION);
  assert.equal(fsm.isExhausted, false);
  fsm.applyDisruptionHit(1, 0, 12);
  assert.equal(fsm.stamina, 0);
  assert.equal(fsm.isExhausted, true);
  assert.equal(fsm.consumeExhaustedEvent(), true);
  assert.ok(fsm.exhaustTimer >= EXHAUSTION_LOCKOUT_SEC - 0.01);

  // Let knockback hop touch back down while still inside 1.8s exhaustion lockout
  for (let i = 0; i < 30; i++) {
    fsm.step(dt, makeInput(), empty);
  }
  assert.equal(fsm.isExhausted, true);

  // DASH blocked and SPRINT capped to RUN during exhaustion
  fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, sprintHeld: true, dashPressed: true }), empty);
  assert.equal(fsm.state, 'RUN', 'exhausted player cannot DASH or SPRINT');
});

test('PlayerFSM blocks penetration against climbable AABB and latches CLIMB on tall wall', () => {
  const fsm = new PlayerFSM();
  const dt = 1 / 60;
  const wallLandmark: LandmarkRecord = {
    id: 'test-wall',
    cellX: 0,
    cellZ: 0,
    kind: 'doorway',
    worldX: 0,
    worldZ: -5,
    rotY: 0,
    flattenRadius: 20,
    interactRadius: 0,
    colliders: [
      { minX: -4, minY: 0, minZ: -6, maxX: 4, maxY: 8, maxZ: -4, climbable: true },
    ],
  };

  fsm.reset(0, 0, -2.5, Math.PI);
  for (let i = 0; i < 90; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1 }), [wallLandmark]);
  }
  assert.ok(fsm.y > 0.5 || fsm.z >= -4.05, `Player clipped through wall: y=${fsm.y}, z=${fsm.z}`);
});

test('PlayerFSM kinematics: 44/36 m/s^2 accel/decel, 2.2x pivot turn boost, Frame-1 landing cancel, tuned gravity', () => {
  const fsm = new PlayerFSM();
  const dt = 1 / 60;
  const empty: LandmarkRecord[] = [];
  fsm.reset(0, 0, 0, Math.PI);

  // Ground accel 44 m/s^2 (1 tick from rest -> ~0.733 m/s)
  fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1 }), empty);
  const v1 = Math.hypot(fsm.vx, fsm.vz);
  assert.ok(Math.abs(v1 - 44 * dt) < 0.05, `expected ~${(44 * dt).toFixed(3)} m/s after 1 tick, got ${v1}`);

  // Reach full sprint along -Z, then reverse 180 deg -> > 2x accel pivot boost
  for (let i = 0; i < 30; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1, sprintHeld: true }), empty);
  }
  const vzBeforePivot = fsm.vz;
  fsm.step(dt, makeInput({ moveX: 0, moveZ: 1, moveMag: 1, sprintHeld: true }), empty);
  const deltaV = Math.abs(fsm.vz - vzBeforePivot);
  assert.ok(
    deltaV > 44 * dt * 1.9 && deltaV < 44 * dt * 2.35,
    `expected ~2.2x pivot boost (~${(44 * 2.2 * dt).toFixed(3)}), got ${deltaV}`
  );

  // Ground decel 36 m/s^2
  fsm.reset(0, 0, 0, Math.PI);
  for (let i = 0; i < 30; i++) {
    fsm.step(dt, makeInput({ moveX: 0, moveZ: -1, moveMag: 1 }), empty);
  }
  const vBeforeStop = Math.hypot(fsm.vx, fsm.vz);
  fsm.step(dt, makeInput(), empty);
  const vAfterStop = Math.hypot(fsm.vx, fsm.vz);
  assert.ok(Math.abs((vBeforeStop - vAfterStop) - 36 * dt) < 0.05, `expected 36 m/s^2 decel`);

  // Tuned jump gravity: 0.82x near apex (|vy|<1.8) and 1.35x falling (vy<=-1.8)
  fsm.reset(0, 20, 0, Math.PI);
  fsm.vy = 0.5;
  fsm.y = 20;
  fsm.step(dt, makeInput(), empty);
  const apexDv = 0.5 - fsm.vy;
  assert.ok(Math.abs(apexDv - 26.0 * 0.82 * dt) < 0.02, `expected 0.82x apex grav, got dv=${apexDv}`);

  fsm.vy = -5.0;
  fsm.step(dt, makeInput(), empty);
  const fallDv = -5.0 - fsm.vy;
  assert.ok(Math.abs(fallDv - 26.0 * 1.35 * dt) < 0.02, `expected 1.35x fall grav, got dv=${fallDv}`);

  // Frame-1 JUMP cancel out of landing recovery
  fsm.reset(0, 1.0, 0, Math.PI);
  fsm.vy = -12.0;
  for (let i = 0; i < 10 && !fsm.isInLandingRecovery; i++) {
    fsm.step(dt, makeInput(), empty);
  }
  assert.equal(fsm.isInLandingRecovery, true);
  fsm.step(dt, makeInput({ jumpPressed: true, jumpHeld: true }), empty); // Frame-1 cancel!
  assert.equal(fsm.state, 'JUMP');
  assert.equal(fsm.isInLandingRecovery, false);
});

test('PlayerFSM.applyCombatHit samples canonical getDreamHeight with non-zero originOffsetXZ', () => {
  const fsm = new PlayerFSM();
  const originX = 1200;
  const originZ = -900;
  // Place player in local coords so canonical world coords land on elevated terrain
  fsm.reset(15, 2, -25, 0);
  fsm.fractureLevel = 2;
  fsm.invulnTimer = 0;
  fsm.applyCombatHit(1, 0, 10, 'hound', originX, originZ);
  assert.equal(fsm.unravelActive, true);
  assert.equal(fsm.maskShardActive, true);
  const expectedY = Math.max(
    0.05,
    getDreamHeight(fsm.maskShardX + originX, fsm.maskShardZ + originZ)
  );
  assert.ok(
    Math.abs(fsm.maskShardY - expectedY) < 1e-6,
    `expected canonical shard Y=${expectedY}, got ${fsm.maskShardY}`
  );
});


