import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { setWorldSeed } from '../shared/dreamMath';
import { EntityManager } from './EntityManager';
import { ThreatManager } from './ThreatManager';
import { UtilityBrain } from './UtilityBrain';
import {
  AIR_DRAG_PER_SEC,
  BORE_ZERO_RAD,
  FIRE_INTERVAL_SEC,
  GRAVITY_MPS2,
  MAGAZINE_SIZE,
  MUZZLE_SPEED_MPS,
  PLAYER_VEL_INHERIT,
  PROJECTILE_POOL_SIZE,
  ProjectileSystem,
  RELOAD_DURATION_SEC,
  TRACER_INSTANCE_FLOATS,
  computeBallisticAimPitch,
} from './ProjectileSystem';

describe('ProjectileSystem — Decelerating Grease Gun Ballistics & Zero-GC Pool', () => {
  it('inherits 30% horizontal player speed and applies exp(-1.25*dt) drag + 13.5 gravity', () => {
    setWorldSeed(0);
    const brain = new UtilityBrain();
    const entities = new EntityManager(brain);
    const threats = new ThreatManager(brain);
    const proj = new ProjectileSystem();

    const playerSlideVz = 14.0;
    const fired = proj.tryFire(0, 6.0, 0, 0, 0, 0, playerSlideVz);
    assert.equal(fired, true);
    assert.equal(proj.magazine, MAGAZINE_SIZE - 1);

    const expectedVz0 = Math.cos(BORE_ZERO_RAD) * MUZZLE_SPEED_MPS + playerSlideVz * PLAYER_VEL_INHERIT;
    assert.ok(Math.abs(proj.velZ[0] - expectedVz0) < 1e-4, `Expected forward velocity inheritance ~${expectedVz0}`);

    const dt = 1 / 60;
    proj.step(
      dt,
      { originOffsetX: 0, originOffsetZ: 0, maskShardActive: false, maskShardLocalX: 0, maskShardY: 0, maskShardLocalZ: 0 },
      threats,
      entities,
      [],
      []
    );
    assert.equal(proj.activeCount, 1);
    const expectedVz1 = expectedVz0 * Math.exp(-AIR_DRAG_PER_SEC * dt);
    assert.ok(Math.abs(proj.velZ[0] - expectedVz1) < 1e-4);
    assert.ok(proj.velY[0] < Math.sin(BORE_ZERO_RAD) * MUZZLE_SPEED_MPS);
    // Verify tail elongation in instance buffer
    assert.ok(proj.instanceData[6] < -0.5, 'Moving +Z slug must have trailing tail along -Z');
    assert.ok(GRAVITY_MPS2 === 13.5);
  });

  it('wraps around the 48-slot ring buffer with zero heap growth', () => {
    setWorldSeed(0);
    const brain = new UtilityBrain();
    const entities = new EntityManager(brain);
    const threats = new ThreatManager(brain);
    const proj = new ProjectileSystem();

    for (let i = 0; i < PROJECTILE_POOL_SIZE + 12; i++) {
      proj.fireCooldown = 0;
      proj.reloading = false;
      proj.magazine = 30;
      proj.tryFire(i * 0.1, 8.0, 0, 0, 0, 0, 0);
    }
    proj.step(
      1 / 60,
      { originOffsetX: 0, originOffsetZ: 0, maskShardActive: false, maskShardLocalX: 0, maskShardY: 0, maskShardLocalZ: 0 },
      threats,
      entities,
      [],
      []
    );
    assert.equal(proj.activeCount, PROJECTILE_POOL_SIZE);
    assert.equal(proj.instanceData.length, PROJECTILE_POOL_SIZE * TRACER_INSTANCE_FLOATS);
  });

  it('detects weak-point hits on rotated Wire-Hound porcelain masks and closed vs open Aperture cores', () => {
    setWorldSeed(0);
    const brain = new UtilityBrain();
    const entities = new EntityManager(brain);
    const threats = new ThreatManager(brain);
    const proj = new ProjectileSystem();

    // Place Hound 0 facing -Z (yaw = PI), so porcelain mask (local z=+0.53) sits at worldZ = 20 - 0.53 = 19.47
    const h = threats.hounds[0];
    h.active = true;
    h.state = 'stalk';
    h.hp = 1.0;
    h.scale = 1.0;
    h.yaw = Math.PI;
    h.worldX = 0;
    h.worldY = 0;
    h.worldZ = 20.0;

    // Aim at mask center (0, 0.98, 19.47) from z=16.0 and step at 60Hz so gravity drop stays realistic
    proj.manualPitchNudgeRad = -BORE_ZERO_RAD;
    proj.tryFire(0, 0.98, 16.0, 0, 0, 0, 0);
    for (let i = 0; i < 12; i++) {
      proj.step(
        1 / 60,
        { originOffsetX: 0, originOffsetZ: 0, maskShardActive: false, maskShardLocalX: 0, maskShardY: 0, maskShardLocalZ: 0 },
        threats,
        entities,
        [],
        []
      );
    }
    const evMask = proj.popImpactEvent();
    assert.ok(evMask && evMask.kind === 'weakpoint', 'Porcelain face-plate should register as weakpoint');
    assert.ok(h.hp < 0.35, 'Weak-point shot should deal heavy mask damage');

    // Aperture shutter closed -> armor deflection; open -> weakpoint core hit
    const ap = threats.aperture;
    ap.active = true;
    ap.worldX = 0;
    ap.worldY = 0;
    ap.worldZ = 30.0;
    ap.yaw = 0;
    ap.shutterClose = 0.9;
    ap.hp = 1.0;
    proj.fireCooldown = 0;
    proj.tryFire(0, 4.6, 26.0, 0, 0, 0, 0);
    proj.step(
      0.2,
      { originOffsetX: 0, originOffsetZ: 0, maskShardActive: false, maskShardLocalX: 0, maskShardY: 0, maskShardLocalZ: 0 },
      threats,
      entities,
      [],
      []
    );
    const evArmor = proj.popImpactEvent();
    assert.ok(evArmor && evArmor.kind === 'armor');
    assert.equal(ap.hp, 1.0, 'Closed shutter must deflect slug');

    ap.shutterClose = 0.0;
    proj.fireCooldown = 0;
    proj.tryFire(0, 4.6, 26.0, 0, 0, 0, 0);
    proj.step(
      0.2,
      { originOffsetX: 0, originOffsetZ: 0, maskShardActive: false, maskShardLocalX: 0, maskShardY: 0, maskShardLocalZ: 0 },
      threats,
      entities,
      [],
      []
    );
    const evPrism = proj.popImpactEvent();
    assert.ok(evPrism && evPrism.kind === 'weakpoint');
    assert.ok(ap.hp < 1.0, 'Open Aperture core should take damage');
  });

  it('shifts in-flight slug coordinates in lockstep during ±1000m origin shifts & hits Mask Shard', () => {
    setWorldSeed(0);
    const brain = new UtilityBrain();
    const entities = new EntityManager(brain);
    const threats = new ThreatManager(brain);
    const proj = new ProjectileSystem();

    proj.manualPitchNudgeRad = -BORE_ZERO_RAD;
    proj.tryFire(1002, 1.2, 1000, 0, 0, 0, 0);
    proj.shiftOrigin(1000, 1000);
    assert.ok(Math.abs(proj.localX[0] - 2) < 1e-5);
    assert.ok(Math.abs(proj.localZ[0] - 0) < 1e-5);

    // Step across Mask Shard placed at shifted local (2, 0.9, 4)
    proj.step(
      0.16,
      { originOffsetX: 1000, originOffsetZ: 1000, maskShardActive: true, maskShardLocalX: 2, maskShardY: 0.9, maskShardLocalZ: 4 },
      threats,
      entities,
      [],
      []
    );
    const evShard = proj.popImpactEvent();
    assert.ok(evShard && evShard.kind === 'mask_shard');
  });

  it('enforces ~420 RPM cadence and 1.6s auto-reload cycle', () => {
    const proj = new ProjectileSystem();
    proj.magazine = 1;
    assert.equal(proj.tryFire(0, 2, 0, 0, 0, 0, 0), true);
    assert.equal(proj.reloading, true, 'Empty magazine should trigger auto-reload');
    assert.equal(proj.tryFire(0, 2, 0, 0, 0, 0, 0), false);
    assert.ok(FIRE_INTERVAL_SEC > 0.14 && FIRE_INTERVAL_SEC < 0.15);

    const brain = new UtilityBrain();
    const entities = new EntityManager(brain);
    const threats = new ThreatManager(brain);
    for (let t = 0; t < RELOAD_DURATION_SEC + 0.1; t += 0.1) {
      proj.step(
        0.1,
        { originOffsetX: 0, originOffsetZ: 0, maskShardActive: false, maskShardLocalX: 0, maskShardY: 0, maskShardLocalZ: 0 },
        threats,
        entities,
        [],
        []
      );
    }
    assert.equal(proj.reloading, false);
    assert.equal(proj.magazine, MAGAZINE_SIZE);
  });

  it('hits locked Wire-Hound (16m) and Aperture prism core (22m) via computeBallisticAimPitch', () => {
    setWorldSeed(0);
    const brain = new UtilityBrain();
    const entities = new EntityManager(brain);
    const threats = new ThreatManager(brain);
    const proj = new ProjectileSystem();

    assert.equal(MUZZLE_SPEED_MPS, 34.0);
    assert.equal(AIR_DRAG_PER_SEC, 1.25);
    assert.ok(Math.abs(BORE_ZERO_RAD - (6.0 * Math.PI) / 180) < 1e-6);

    // 16m Wire-Hound mask shot
    const h = threats.hounds[0];
    h.active = true;
    h.state = 'stalk';
    h.hp = 1.0;
    h.scale = 1.0;
    h.yaw = Math.PI;
    h.worldX = 0;
    h.worldY = 0;
    h.worldZ = 16.53; // mask center sits at z=16.0
    const houndPitch = computeBallisticAimPitch(16.0, 0.98 - 1.25);
    assert.equal(proj.tryFire(0, 1.25, 0, 0, houndPitch, 0, 0), true);
    for (let i = 0; i < 65; i++) {
      proj.step(
        1 / 60,
        { originOffsetX: 0, originOffsetZ: 0, maskShardActive: false, maskShardLocalX: 0, maskShardY: 0, maskShardLocalZ: 0 },
        threats,
        entities,
        [],
        []
      );
    }
    const evHound = proj.popImpactEvent();
    assert.ok(evHound && evHound.kind === 'weakpoint', `Expected 16m Wire-Hound weakpoint hit, got ${evHound?.kind}`);
    assert.ok(h.hp < 1.0);
    h.active = false;

    // 22m Aperture prism core shot (inside 34/1.25 heavy-slug envelope)
    const ap = threats.aperture;
    ap.active = true;
    ap.worldX = 0;
    ap.worldY = 0;
    ap.worldZ = 22.0;
    ap.yaw = 0;
    ap.shutterClose = 0.0;
    ap.hp = 1.0;

    proj.fireCooldown = 0;
    const pitch = computeBallisticAimPitch(22.0, 4.6 - 1.25);
    assert.equal(proj.tryFire(0, 1.25, 0, 0, pitch, 0, 0), true);
    for (let i = 0; i < 120; i++) {
      proj.step(
        1 / 60,
        { originOffsetX: 0, originOffsetZ: 0, maskShardActive: false, maskShardLocalX: 0, maskShardY: 0, maskShardLocalZ: 0 },
        threats,
        entities,
        [],
        []
      );
    }
    const ev = proj.popImpactEvent();
    assert.ok(ev && ev.kind === 'weakpoint', `Expected 22m Aperture weakpoint hit, got ${ev?.kind}`);
    assert.ok(ap.hp < 1.0);
  });

  it('visibly flattens heavy tracer trajectory inside a Bend 0.30x low-gravity lens field', () => {
    setWorldSeed(0);
    const brain = new UtilityBrain();
    const entities = new EntityManager(brain);
    const threats = new ThreatManager(brain);
    const normalProj = new ProjectileSystem();
    const lowGProj = new ProjectileSystem();

    normalProj.tryFire(0, 4.0, 0, 0, 0, 0, 0);
    lowGProj.tryFire(0, 4.0, 0, 0, 0, 0, 0);

    const lowGSampler = (_wx: number, _wy: number, _wz: number, out: Float32Array) => {
      out[0] = 0.30;
      out[1] = 0;
      out[2] = 0;
      out[3] = 0;
      return true;
    };

    for (let i = 0; i < 36; i++) {
      normalProj.step(
        1 / 60,
        { originOffsetX: 0, originOffsetZ: 0, maskShardActive: false, maskShardLocalX: 0, maskShardY: 0, maskShardLocalZ: 0 },
        threats,
        entities,
        [],
        []
      );
      lowGProj.step(
        1 / 60,
        {
          originOffsetX: 0,
          originOffsetZ: 0,
          maskShardActive: false,
          maskShardLocalX: 0,
          maskShardY: 0,
          maskShardLocalZ: 0,
          sampleGravityField: lowGSampler,
        },
        threats,
        entities,
        [],
        []
      );
    }
    assert.ok(
      lowGProj.localY[0] > normalProj.localY[0] + 1.5,
      `Expected low-G slug significantly higher than normal: lowG=${lowGProj.localY[0]}, norm=${normalProj.localY[0]}`
    );
  });
});
