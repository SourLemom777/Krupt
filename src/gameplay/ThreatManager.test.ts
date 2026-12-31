import assert from 'node:assert/strict';
import test from 'node:test';

import type { LandmarkRecord } from '../core/BabylTypes';
import { WORLD_SEED, findNaturalEntry, getDreamHeight, isStoneCauseway } from '../shared/dreamMath';
import { FAUNA_VERT_FLOATS } from '../scene/FaunaMeshes';
import {
  buildApertureBeamQuad,
  buildApertureGeometry,
  buildWireHoundGeometry,
} from '../scene/ThreatMeshes';
import { EntityManager, MAX_DRIFTERS } from './EntityManager';
import {
  APERTURE_EYE_HEIGHT,
  APERTURE_LOCK_SEC,
  APERTURE_MACRO_CELL_SIZE,
  MAX_HOUNDS,
  ThreatManager,
  hasApertureLineOfSight,
  type ThreatUpdateContext,
} from './ThreatManager';

function makeThreatCtx(
  worldX: number,
  worldZ: number,
  originX = 0,
  originZ = 0,
  overrides: Partial<ThreatUpdateContext> = {}
): ThreatUpdateContext {
  return {
    worldX,
    worldY: getDreamHeight(worldX, worldZ),
    worldZ,
    originOffsetX: originX,
    originOffsetZ: originZ,
    postureHeight: 1.85,
    isQuietWalk: false,
    isDashOrSkim: false,
    noiseRadius: 12,
    ...overrides,
  };
}

test('ThreatMeshes stay within ~260-tri budgets with valid unit normals and partIds', () => {
  const hound = buildWireHoundGeometry();
  assert.ok(hound.triangleCount >= 180 && hound.triangleCount <= 280, `Hound tris=${hound.triangleCount}`);
  const hParts = new Set<number>();
  for (let i = 0; i < hound.vertices.length; i += FAUNA_VERT_FLOATS) {
    const len = Math.hypot(hound.vertices[i + 3], hound.vertices[i + 4], hound.vertices[i + 5]);
    assert.ok(Math.abs(len - 1.0) < 0.01);
    hParts.add(hound.vertices[i + 9]);
  }
  for (const id of [0, 1, 2, 3, 4, 5]) {
    assert.ok(hParts.has(id), `Wire-Hound missing partId=${id}`);
  }

  const ap = buildApertureGeometry();
  assert.ok(ap.triangleCount >= 180 && ap.triangleCount <= 280, `Aperture tris=${ap.triangleCount}`);
  const aParts = new Set<number>();
  for (let i = 0; i < ap.vertices.length; i += FAUNA_VERT_FLOATS) {
    aParts.add(ap.vertices[i + 9]);
  }
  for (const id of [0, 1, 2, 3]) {
    assert.ok(aParts.has(id), `Aperture missing partId=${id}`);
  }

  const beam = buildApertureBeamQuad();
  assert.equal(beam.indices.length / 3, 2);
});

test('Aperture streams deterministically by 640m macro-cell in calm WIDE_SWEEP with zero spawn gates', () => {
  const sp = findNaturalEntry(WORLD_SEED);
  const tm1 = new ThreatManager();
  tm1.reset(sp.x, sp.z, sp.x, sp.z);
  const tm2 = new ThreatManager();
  tm2.reset(sp.x + 25.0, sp.z - 18.0, sp.x, sp.z);

  assert.equal(tm1.aperture.active, true);
  assert.equal(tm1.aperture.state, 'sweep');
  assert.equal(tm1.aperture.lockProgress, 0);
  // Entering from two nearby coordinates in the same 640m macro-cell produces the exact same Aperture coordinate
  assert.equal(tm1.aperture.worldX, tm2.aperture.worldX);
  assert.equal(tm1.aperture.worldZ, tm2.aperture.worldZ);
  assert.equal(isStoneCauseway(tm1.aperture.worldX, tm1.aperture.worldZ), false);
  assert.ok(tm1.aperture.worldY >= 0.45);
  assert.ok(
    Math.abs(tm1.aperture.worldX - Math.round(sp.x / APERTURE_MACRO_CELL_SIZE) * APERTURE_MACRO_CELL_SIZE) <= 320.0
  );
});

test('ThreatManager shiftOrigin keeps hounds, Aperture, and beam endpoints in lockstep', () => {
  const tm = new ThreatManager();
  tm.reset(0, 0, 0, 0);
  const h = tm.hounds[0];
  h.active = true;
  h.state = 'stalk';
  h.localX = 20;
  h.localZ = -10;

  tm.aperture.localX = 100;
  tm.aperture.localZ = 200;
  tm.aperture.beamStartLocalX = 100;
  tm.aperture.beamStartLocalZ = 200;
  tm.aperture.beamEndLocalX = 40;
  tm.aperture.beamEndLocalZ = 160;

  tm.shiftOrigin(1000, -1000);
  assert.equal(h.localX, -980);
  assert.equal(h.localZ, 990);
  assert.equal(tm.aperture.localX, -900);
  assert.equal(tm.aperture.localZ, 1200);
  assert.equal(tm.aperture.beamEndLocalX, -960);
  assert.equal(tm.aperture.beamEndLocalZ, 1160);
});

test('Aperture 10-step CPU raymarch breaks sightline when blocked by a solid pier collider', () => {
  const sx = 0, sy = 10, sz = 0;
  const ex = 0, ey = 2, ez = 40;
  assert.equal(hasApertureLineOfSight(sx, sy, sz, ex, ey, ez, [], []), true);

  const wall: LandmarkRecord = {
    id: 'pier',
    kind: 'doorway',
    cellX: 0,
    cellZ: 0,
    worldX: 0,
    worldZ: 20,
    rotY: 0,
    flattenRadius: 0,
    interactRadius: 0,
    colliders: [
      { minX: -4, maxX: 4, minY: -5, maxY: 12, minZ: 18, maxZ: 22, climbable: false },
    ],
  };
  assert.equal(hasApertureLineOfSight(sx, sy, sz, ex, ey, ez, [wall], []), false);
});

test('Aperture LOCK -> SEVER scatters drifters, vaporizes Wire-Hound friendly-fire, and Dash downgrades Fog-Banish to Disruption Hit', () => {
  const em = new EntityManager();
  const tm = new ThreatManager();
  em.reset(0, 0, 0, 0);
  tm.reset(0, 0, 0, 0);

  // Park Aperture directly facing player at 40m unobstructed distance
  const apX = 0;
  const apZ = 40;
  const apY = Math.max(8.0, getDreamHeight(apX, apZ) + 6.0);
  tm.aperture.worldX = apX;
  tm.aperture.worldY = apY;
  tm.aperture.worldZ = apZ;
  tm.aperture.yaw = Math.PI; // facing -Z toward (0,0)
  tm.aperture.sweepAngle = Math.PI;
  tm.aperture.state = 'sweep';
  tm.aperture.lockProgress = 0;

  // Put a Folded Drifter overhead so lock-on scatters it skyward
  for (let i = 0; i < MAX_DRIFTERS; i++) em.drifters[i].active = false;
  em.drifters[0].active = true;
  em.drifters[0].worldX = 0;
  em.drifters[0].worldY = 12;
  em.drifters[0].worldZ = 5;
  em.drifters[0].anchorX = 0;
  em.drifters[0].anchorZ = 5;
  em.drifters[0].scatterTimer = 0;

  // Put a Wire-Hound straight in the line of fire for friendly-fire test!
  for (let i = 0; i < MAX_HOUNDS; i++) tm.hounds[i].active = false;
  const h = tm.hounds[0];
  h.active = true;
  h.state = 'stalk';
  h.worldX = 0;
  h.worldZ = 20;
  h.worldY = (apY + APERTURE_EYE_HEIGHT) * 0.5;
  h.originX = 0;
  h.originZ = 20;

  const ctx = makeThreatCtx(0, 0, 0, 0, { isDashOrSkim: false });
  tm.update(0.05, ctx, em, [], []);
  assert.equal(tm.aperture.state, 'lock', 'Aperture should acquire lock on exposed player');
  assert.ok(em.drifters[0].scatterTimer > 0, 'Aperture lock must scatter nearby Folded Drifters');

  // Verify head glance prefers Aperture lock
  const gOut = { found: false, worldX: 0, worldZ: 0, isApertureLock: false };
  assert.equal(tm.getHighestPriorityGlanceTarget(0, 0, gOut), true);
  assert.equal(gOut.isApertureLock, true);

  // Advance to SEVER while holding Dash -> downgrades Fog-Banish to Disruption Hit AND vaporizes hound!
  const dashCtx = makeThreatCtx(0, 0, 0, 0, { isDashOrSkim: true });
  const events: string[] = [];
  for (let i = 0; i < 60; i++) {
    tm.update(APERTURE_LOCK_SEC / 40, dashCtx, em, [], []);
    let ev = tm.popEvent();
    while (ev) {
      events.push(ev.kind);
      ev = tm.popEvent();
    }
    if (tm.aperture.state === 'reset') break;
  }
  assert.ok(events.includes('aperture_sever'));
  assert.ok(events.includes('hound_vaporized'), 'Aperture beam must vaporize Wire-Hound via friendly-fire');
  assert.ok(events.includes('disruption_hit'), 'Dashing at peak lock must downgrade Fog-Banish to Disruption Hit');
  assert.ok(!events.includes('fog_banish'));
  assert.equal(h.state, 'vaporized');
  assert.ok(tm.monoFlash > 0);
});

test('Wire-Hound pack enforces single attack token and telegraphs COMMIT before lunge', () => {
  const em = new EntityManager();
  const tm = new ThreatManager();
  let wx = 120;
  let wz = 120;
  for (let x = 80; x <= 600; x += 20) {
    if (getDreamHeight(x, 120) > 0.45 && !isStoneCauseway(x, 120)) {
      wx = x;
      wz = 120;
      break;
    }
  }
  const wy = getDreamHeight(wx, wz);
  em.reset(wx, wz, wx, wz);
  tm.reset(wx, wz, wx, wz);
  tm.aperture.active = false;

  // Manually stage 2 stalking hounds within lunge acquisition distance
  for (let i = 0; i < MAX_HOUNDS; i++) tm.hounds[i].active = false;
  for (let i = 0; i < 2; i++) {
    const h = tm.hounds[i];
    h.active = true;
    h.state = 'stalk';
    h.worldX = wx + (i === 0 ? 7 : -7);
    h.worldZ = wz;
    h.worldY = wy;
    h.originX = h.worldX;
    h.originZ = h.worldZ;
    h.hasAttackToken = false;
    h.burstActive = true;
    h.burstTraveled = 0;
  }

  for (let i = 0; i < 16; i++) {
    tm.update(0.05, makeThreatCtx(wx, wz, wx, wz), em, [], []);
    if (tm.hounds.some((h) => h.active && h.hasAttackToken)) break;
  }
  const tokenHolders = tm.hounds.filter((h) => h.active && h.hasAttackToken);
  assert.equal(tokenHolders.length, 1, 'Strictly 1 Wire-Hound may hold the attack token at a time');
  assert.equal(tokenHolders[0].state, 'commit');

  // Advance through 0.65s telegraph into lunge
  for (let i = 0; i < 20; i++) {
    tm.update(0.05, makeThreatCtx(wx, wz, wx, wz), em, [], []);
  }
  const postState = tokenHolders[0].state as string;
  assert.ok(postState === 'lunge' || postState === 'hesitate');
});

test('triggerSilentBanishVisual drives monoFlash and chalkFade smoothly to 0 with no text UI', () => {
  const em = new EntityManager();
  const tm = new ThreatManager();
  tm.reset(0, 0, 0, 0);
  tm.aperture.active = false;
  tm.triggerSilentBanishVisual();
  assert.equal(tm.monoFlash, 1);
  assert.equal(tm.chalkFade, 1);
  for (let i = 0; i < 60; i++) {
    tm.update(1 / 60, makeThreatCtx(0, 0, 0, 0), em, [], []);
  }
  assert.ok(tm.monoFlash < 0.05);
  assert.ok(tm.chalkFade < 0.05);
});
