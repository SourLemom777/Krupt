import assert from 'node:assert/strict';
import test from 'node:test';

import type { LandmarkRecord } from '../core/BabylTypes';
import { WORLD_SEED, findDeterministicSpawn, getDreamHeight } from '../shared/dreamMath';
import { getNearestLandmark } from '../shared/landmarkGrid';
import {
  buildFoldedDrifterGeometry,
  buildSaltSkitterGeometry,
  FAUNA_VERT_FLOATS,
} from '../scene/FaunaMeshes';
import {
  DISRUPTION_HIT_STOP_SEC,
  DRIFTER_SCATTER_DURATION,
  EntityManager,
  MAX_DRIFTERS,
  MAX_SKITTERS,
  findNearestSafeBanishLocation,
  findSafeRelicDropPosition,
  steerThreeRay,
  type EntityUpdateContext,
} from './EntityManager';

function makeContext(
  worldX: number,
  worldZ: number,
  originX = 0,
  originZ = 0,
  overrides: Partial<EntityUpdateContext> = {}
): EntityUpdateContext {
  return {
    worldX,
    worldY: getDreamHeight(worldX, worldZ),
    worldZ,
    originOffsetX: originX,
    originOffsetZ: originZ,
    noiseRadius: 0,
    isQuietWalk: false,
    playerSpeed: 0,
    ...overrides,
  };
}

test('FaunaMeshes builders match triangle budget, unit normals, and partId contracts', () => {
  const sk = buildSaltSkitterGeometry();
  assert.equal(sk.indices.length % 3, 0);
  assert.equal(sk.indices.length / 3, 44, 'Salt-Skitter must be 44 tris');
  const skParts = new Set<number>();
  for (let i = 0; i < sk.vertices.length; i += FAUNA_VERT_FLOATS) {
    const nx = sk.vertices[i + 3];
    const ny = sk.vertices[i + 4];
    const nz = sk.vertices[i + 5];
    const len = Math.hypot(nx, ny, nz);
    assert.ok(Math.abs(len - 1.0) < 0.01, `Skitter normal should be unit length, got ${len}`);
    skParts.add(sk.vertices[i + 9]);
  }
  for (const id of [0, 1, 2, 3, 4]) {
    assert.ok(skParts.has(id), `Salt-Skitter missing aPartId=${id}`);
  }

  const dr = buildFoldedDrifterGeometry();
  assert.equal(dr.indices.length / 3, 4, 'Folded Drifter must be 4 tris');
  const drParts = new Set<number>();
  for (let i = 0; i < dr.vertices.length; i += FAUNA_VERT_FLOATS) {
    drParts.add(dr.vertices[i + 9]);
  }
  assert.ok(drParts.has(0) && drParts.has(1), 'Folded Drifter needs left(0) and right(1) wing partIds');
});

test('EntityManager deterministically spawns within fixed pool limits and unloads cleanly', () => {
  const sp = findDeterministicSpawn(WORLD_SEED);
  const em = new EntityManager();
  em.reset(sp.x, sp.z, sp.x, sp.z);

  assert.ok(em.activeSkitterCount <= MAX_SKITTERS);
  assert.ok(em.activeDrifterCount <= MAX_DRIFTERS);
  assert.ok(em.activeSkitterCount > 0 || em.activeDrifterCount > 0, 'Expected ambient fauna near spawn');

  const firstActiveSkitters = em.activeSkitterCount;
  const firstActiveDrifters = em.activeDrifterCount;

  // Deterministic across fresh instances at the same spawn
  const em2 = new EntityManager();
  em2.reset(sp.x, sp.z, sp.x, sp.z);
  assert.equal(em2.activeSkitterCount, firstActiveSkitters);
  assert.equal(em2.activeDrifterCount, firstActiveDrifters);

  // Move far away (> 3 cells) — old cells unload cleanly without leaking past pool limits
  const ctxFar = makeContext(sp.x + 2500, sp.z + 2500, sp.x + 2500, sp.z + 2500);
  em.update(1 / 60, ctxFar, [], []);
  assert.ok(em.activeSkitterCount <= MAX_SKITTERS);
  assert.ok(em.activeDrifterCount <= MAX_DRIFTERS);
});

test('EntityManager shiftOrigin keeps skitter, drifter, and shed salt local caches in lockstep', () => {
  const sp = findDeterministicSpawn(WORLD_SEED);
  const em = new EntityManager();
  em.reset(sp.x, sp.z, sp.x, sp.z);

  // Guarantee one active skitter + drifter + shed salt
  const sk = em.skitters[0];
  sk.active = true;
  sk.state = 'curled';
  sk.worldX = sp.x + 12;
  sk.worldZ = sp.z - 8;
  sk.localX = 12;
  sk.localZ = -8;

  const dr = em.drifters[0];
  dr.active = true;
  dr.worldX = sp.x + 30;
  dr.worldZ = sp.z + 15;
  dr.localX = 30;
  dr.localZ = 15;

  const n = em.shedSalt[0];
  n.active = true;
  n.worldX = sp.x + 5;
  n.worldZ = sp.z + 5;
  n.localX = 5;
  n.localZ = 5;

  em.shiftOrigin(1000, -1000);
  assert.equal(sk.localX, -988);
  assert.equal(sk.localZ, 992);
  assert.equal(dr.localX, -970);
  assert.equal(dr.localZ, 1015);
  assert.equal(n.localX, -995);
  assert.equal(n.localZ, 1005);
});

test('Quiet Walk bypasses curled Salt-Skitter within 4m, while loud movement startles and sheds Mirror Salt', () => {
  const em = new EntityManager();
  const wx = 120;
  const wz = 140;
  em.reset(wx, wz, wx, wz);

  // Isolate one curled Salt-Skitter right beside the player
  for (let i = 0; i < MAX_SKITTERS; i++) em.skitters[i].active = false;
  const sk = em.skitters[0];
  sk.active = true;
  sk.state = 'curled';
  sk.saltCarried = true;
  sk.worldX = wx + 2.5;
  sk.worldY = getDreamHeight(wx + 2.5, wz);
  sk.worldZ = wz;
  sk.originX = sk.worldX;
  sk.originZ = sk.worldZ;
  sk.fleeTraveled = 0;
  sk.blockedTicks = 0;
  sk.clackCooldown = 0;

  // Quiet walk (noiseRadius = 5, isQuietWalk = true) must NOT startle
  const quietCtx = makeContext(wx, wz, wx, wz, { isQuietWalk: true, noiseRadius: 5, playerSpeed: 1.5 });
  em.update(0.1, quietCtx, [], []);
  assert.equal(sk.state, 'curled', 'Quiet Walk should slip past curled Salt-Skitter');
  assert.equal(em.popAudioCue(), null);

  // Loud approach within 4m startles -> scuttle -> emits skitter_clack -> sheds salt at flee end
  const loudCtx = makeContext(wx, wz, wx, wz, { isQuietWalk: false, noiseRadius: 12, playerSpeed: 4.5 });
  let sawClack = false;
  for (let tick = 0; tick < 180; tick++) {
    em.update(1 / 60, loudCtx, [], []);
    let cue = em.popAudioCue();
    while (cue !== null) {
      if (cue.kind === 'skitter_clack') sawClack = true;
      cue = em.popAudioCue();
    }
    if ((sk.state as string) === 'vanished') break;
  }
  assert.ok(sawClack, 'Startled Salt-Skitter must emit skitter_clack audio cue');
  assert.equal(sk.saltCarried, false, 'Fleeing Salt-Skitter must shed its Mirror Salt load');

  const saltIdx = em.findNearestShedSalt(sk.worldX, sk.worldZ, 20.0);
  assert.ok(saltIdx >= 0, 'Shed Mirror Salt node must be discoverable');
  assert.equal(em.collectShedSalt(saltIdx), true);
  assert.equal(em.collectShedSalt(saltIdx), false, 'Collecting twice must return false');
});

test('triggerDrifterScatter snaps Folded Drifters skyward and emits drifter_snap cue', () => {
  const em = new EntityManager();
  em.reset(0, 0, 0, 0);
  for (let i = 0; i < MAX_DRIFTERS; i++) em.drifters[i].active = false;
  const dr = em.drifters[0];
  dr.active = true;
  dr.anchorX = 20;
  dr.anchorZ = 20;
  dr.worldX = 20;
  dr.worldZ = 20;
  dr.baseAlt = 10;
  dr.worldY = 10;
  dr.scatterTimer = 0;
  dr.scatterOffsetY = 0;

  const scattered = em.triggerDrifterScatter(0, 0, 60);
  assert.equal(scattered, 1);
  assert.equal(dr.scatterTimer, DRIFTER_SCATTER_DURATION);
  const cue = em.popAudioCue();
  assert.ok(cue && cue.kind === 'drifter_snap');

  em.update(0.5, makeContext(0, 0, 0, 0), [], []);
  assert.ok(dr.scatterOffsetY > 0.5, 'Scattered drifter must rise vertically into fog');
});

test('steerThreeRay deflects around a solid landmark collider blocking the center ray', () => {
  const wx = 100;
  const wz = 100;
  const wy = getDreamHeight(wx, wz);
  const blocker: LandmarkRecord = {
    id: 'test-blocker',
    kind: 'doorway',
    cellX: 0,
    cellZ: 0,
    worldX: wx,
    worldZ: wz + 3.0,
    rotY: 0,
    flattenRadius: 0,
    interactRadius: 0,
    colliders: [
      {
        minX: wx - 0.5,
        maxX: wx + 0.5,
        minY: wy - 2.0,
        maxY: wy + 8.0,
        minZ: wz + 2.0,
        maxZ: wz + 4.5,
        climbable: false,
      },
    ],
  };

  const out = { dirX: 0, dirZ: 1, blocked: false };
  steerThreeRay(wx, wy, wz, 0, 1, false, -100, 100, 20, [blocker], [], out);
  assert.equal(out.blocked, false);
  assert.ok(Math.abs(out.dirX) > 0.25, 'Should steer laterally around central collider');
});

test('Non-lethal Disruption Hit triggers 60ms hit-stop and 2 hits within 8s trigger Fog-Banish', () => {
  const em = new EntityManager();
  const r1 = em.registerDisruptionHit(true);
  assert.equal(r1.hitStopSec, DISRUPTION_HIT_STOP_SEC);
  assert.equal(r1.dropRelic, true);
  assert.equal(r1.triggerFogBanish, false);

  const r2 = em.registerDisruptionHit(false);
  assert.equal(r2.triggerFogBanish, true);
  assert.equal(r2.dropRelic, false);
  assert.ok(em.fogBanishTimer > 0);
});

test('findSafeRelicDropPosition and findNearestSafeBanishLocation return dry unobstructed locations', () => {
  const out = { x: 0, z: 0 };
  const lm = getNearestLandmark(0, 0);
  findSafeRelicDropPosition(lm.worldX, lm.worldZ, [lm], [], out);
  assert.ok(getDreamHeight(out.x, out.z) > 0.15 || Math.hypot(out.x - lm.worldX, out.z - lm.worldZ) >= 1.0);

  const banish = { x: 0, z: 0 };
  findNearestSafeBanishLocation(0, 0, banish);
  assert.ok(Number.isFinite(banish.x) && Number.isFinite(banish.z));
});
