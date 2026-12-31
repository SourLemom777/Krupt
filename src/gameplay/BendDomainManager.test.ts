import assert from 'node:assert/strict';
import test from 'node:test';
import { getDreamHeight } from '../shared/dreamMath';
import { buildBendDropletGeometry, buildBendGeometry } from '../scene/BendMesh';
import { FAUNA_VERT_FLOATS } from '../scene/FaunaMeshes';
import { TERRAIN_FRAGMENT_SHADER } from '../core/shaders';
import {
  BEND_ACTIVE_SLOTS,
  BEND_AIRBORNE_ARC_SEC,
  BEND_BREACH_LOCK_SEC,
  BEND_CELL_HALF,
  BEND_CELL_INSET,
  BEND_CELL_SIZE,
  BEND_IMPACT_CRASH_SEC,
  BEND_MAX_BREACHES_PER_SPAWN,
  BEND_MAX_DROPLETS,
  BEND_MEMORY_SLOTS,
  BEND_MIN_CENTER_DIST,
  BEND_MID_STUN_SEC,
  BEND_POST_CRASH_FADE_SEC,
  BEND_SLIPSTREAM_GRAV_MULT,
  BEND_SPINE_NODES,
  BEND_TIDAL_SONG_GRAV_MULT,
  BEND_ZENITH_SANCTUARY_RADIUS,
  BendDomainManager,
  createBendGravityMod,
  isBendCellPopulated,
  type BendDomainUniformOut,
} from './BendDomainManager';
import { EcosystemBus, StimulusType } from './EcosystemBus';
import { EntityManager } from './EntityManager';
import { ThreatManager } from './ThreatManager';

test('BendMesh geometry stays within ~750-tri budget, covers partIds 0..3, spans ~55m', () => {
  const geo = buildBendGeometry();
  assert.ok(geo.triangleCount >= 600 && geo.triangleCount <= 880, `unexpected tris=${geo.triangleCount}`);
  assert.equal(geo.vertices.length, geo.vertexCount * FAUNA_VERT_FLOATS);
  assert.equal(geo.indices.length, geo.triangleCount * 3);

  let minZ = Infinity;
  let maxZ = -Infinity;
  const parts = new Set<number>();
  for (let i = 0; i < geo.vertexCount; i++) {
    const o = i * FAUNA_VERT_FLOATS;
    const z = geo.vertices[o + 2];
    const partId = Math.round(geo.vertices[o + 9]);
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
    parts.add(partId);
    for (let k = 0; k < 10; k++) {
      assert.ok(Number.isFinite(geo.vertices[o + k]), `non-finite float at ${o + k}`);
    }
  }
  assert.ok(maxZ - minZ >= 50 && maxZ - minZ <= 72, `unexpected length=${maxZ - minZ}`);
  assert.deepEqual([...parts].sort(), [0, 1, 2, 3]);

  const drop = buildBendDropletGeometry();
  assert.equal(drop.indices.length / 3, 8);
});

test('isBendCellPopulated rolls all cells uniformly at 35%-45% deterministic occupancy', () => {
  assert.equal(isBendCellPopulated(0, 0), isBendCellPopulated(0, 0));

  let count = 0;
  let total = 0;
  for (let cz = -10; cz < 10; cz++) {
    for (let cx = -10; cx < 10; cx++) {
      total++;
      if (isBendCellPopulated(cx, cz)) count++;
    }
  }
  const frac = count / total;
  assert.ok(frac >= 0.34 && frac <= 0.48, `occupancy out of range: ${frac}`);
});

test('multi-Bend patrol enforces 200m cell inset and >= 400m pairwise separation', () => {
  const mgr = new BendDomainManager();
  mgr.reset(0, 0, 0, 0);

  // Force both active slots into adjacent cells near the shared border facing each other
  const s0 = mgr.slots[0];
  const s1 = mgr.slots[1];
  s0.active = true;
  s0.cellX = 0; s0.cellZ = 0;
  s0.worldX = 430; s0.worldZ = 0;
  s0.headingYaw = Math.PI * 0.5;
  s1.active = true;
  s1.cellX = 1; s1.cellZ = 0;
  s1.worldX = BEND_CELL_SIZE - 430; s1.worldZ = 0;
  s1.headingYaw = -Math.PI * 0.5;

  const maxOff = BEND_CELL_HALF - BEND_CELL_INSET;
  for (let step = 0; step < 300; step++) {
    mgr.update(0.1, {
      worldX: 5000, // keep player far so neither initiates a breach during steering check
      worldY: 2,
      worldZ: 5000,
      originOffsetX: 0,
      originOffsetZ: 0,
      localGroundY: 0,
      isSprinting: false,
    });
    for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
      const s = mgr.slots[i];
      if (!s.active) continue;
      assert.ok(Math.abs(s.worldX - s.cellX * BEND_CELL_SIZE) <= maxOff + 0.01);
      assert.ok(Math.abs(s.worldZ - s.cellZ * BEND_CELL_SIZE) <= maxOff + 0.01);
    }
    if (s0.active && s1.active) {
      const dist = Math.hypot(s0.worldX - s1.worldX, s0.worldZ - s1.worldZ);
      assert.ok(dist >= BEND_MIN_CENTER_DIST - 1.0, `Bends approached too close: ${dist}`);
    }
  }
});

test('global single Breach Token forces neighboring Bend to defer (-28m dive & dim)', () => {
  const mgr = new BendDomainManager();
  mgr.reset(0, 0, 0, 0);
  const s0 = mgr.slots[0];
  const s1 = mgr.slots[1];
  s0.active = true; s0.phase = 'submerged_idle';
  s1.active = true; s1.phase = 'submerged_idle';

  assert.equal(mgr.startBreachLock(0), true);
  assert.equal(mgr.breachTokenSlot, 0);
  assert.equal(mgr.isAnyBreachLockActive(), true);
  // Second Bend must be blocked from starting a simultaneous breach
  assert.equal(mgr.startBreachLock(1), false);

  for (let i = 0; i < 20; i++) {
    mgr.update(0.1, {
      worldX: s0.worldX,
      worldY: 2,
      worldZ: s0.worldZ,
      originOffsetX: 0,
      originOffsetZ: 0,
      localGroundY: 0,
      isSprinting: false,
    });
  }
  assert.ok(s1.currentDepthOffset < -20.0, `neighbor did not dive: ${s1.currentDepthOffset}`);
  assert.ok(s1.domainAlpha < 0.65, `neighbor glass did not dim: ${s1.domainAlpha}`);
});

test('full 5-phase breach loop, droplets packing, and max 2 breaches per spawn', () => {
  const mgr = new BendDomainManager();
  mgr.reset(0, 0, 0, 0);
  const s = mgr.slots[0];
  s.active = true;
  s.phase = 'submerged_idle';
  s.breachCount = 0;

  assert.equal(mgr.startBreachLock(0), true);
  const seenPhases = new Set<string>([s.phase]);
  let maxArcY = -Infinity;
  let sawDroplets = false;

  const totalSteps = Math.ceil((BEND_BREACH_LOCK_SEC + BEND_AIRBORNE_ARC_SEC + BEND_IMPACT_CRASH_SEC + BEND_POST_CRASH_FADE_SEC + 1.0) / 0.05);
  for (let i = 0; i < totalSteps; i++) {
    mgr.update(0.05, {
      worldX: s.worldX,
      worldY: 1,
      worldZ: s.worldZ,
      originOffsetX: 0,
      originOffsetZ: 0,
      localGroundY: 0,
      isSprinting: false,
    });
    seenPhases.add(s.phase);
    if ((s.phase as string) === 'airborne_arc') {
      maxArcY = Math.max(maxArcY, s.worldY - s.crashGroundY);
      if (mgr.activeDropletCount > 0) sawDroplets = true;
    }
  }
  assert.ok(seenPhases.has('breach_lock'));
  assert.ok(seenPhases.has('airborne_arc'));
  assert.ok(seenPhases.has('impact_crash'));
  assert.ok(seenPhases.has('post_crash_roll'));
  assert.ok(maxArcY >= 30.0 && maxArcY <= 46.0, `unexpected parabolic arc peak=${maxArcY}`);
  assert.equal(sawDroplets, true);
  assert.ok(mgr.dropletInstanceData.length === BEND_MAX_DROPLETS * 4);

  // Max 2 breaches per spawn enforced
  s.active = true;
  s.phase = 'submerged_idle';
  s.breachCount = BEND_MAX_BREACHES_PER_SPAWN;
  assert.equal(mgr.startBreachLock(0), false);
});

test('3 concentric crash hazard zones & >=16m altitude exemption', () => {
  const runCase = (dist: number, altAboveGround: number) => {
    const mgr = new BendDomainManager();
    mgr.reset(0, 0, 0, 0);
    const s = mgr.slots[0];
    s.active = true;
    s.phase = 'airborne_arc';
    s.phaseTimer = 0.01;
    s.crashWorldX = 1280;
    s.crashWorldZ = 0;
    s.crashGroundY = getDreamHeight(1280, 0);
    s.hazardEvaluated = false;

    mgr.update(0.05, {
      worldX: 1280 + dist,
      worldY: s.crashGroundY + altAboveGround,
      worldZ: 0,
      originOffsetX: 0,
      originOffsetZ: 0,
      localGroundY: s.crashGroundY,
      isSprinting: false,
    });

    const events: string[] = [];
    let e = mgr.popEvent();
    while (e) {
      events.push(e.kind);
      e = mgr.popEvent();
    }
    return { events, stun: mgr.playerStunTimer };
  };

  assert.ok(runCase(8, 1.0).events.includes('core_crush'));
  const mid = runCase(22, 1.0);
  assert.ok(mid.events.includes('mid_shockwave'));
  assert.equal(mid.stun, BEND_MID_STUN_SEC);
  assert.ok(runCase(45, 1.0).events.includes('outer_wake'));

  // >= 16m airborne players evade all ground shockwaves
  const high = runCase(5, 17.0);
  assert.equal(high.events.includes('core_crush'), false);
  assert.equal(high.events.includes('mid_shockwave'), false);
  assert.equal(high.events.includes('outer_wake'), false);
});

test('shiftOrigin updates local coords in lockstep and getPrimaryDomainUniform reports closest <=240m', () => {
  const mgr = new BendDomainManager();
  mgr.reset(0, 0, 0, 0);
  const s = mgr.slots[0];
  s.active = true;
  s.worldX = 1280;
  s.worldZ = 0;
  s.domainRadius = 110;
  s.domainAlpha = 1.0;
  s.localX = 1280;
  s.localZ = 0;

  mgr.shiftOrigin(1000, -500);
  assert.equal(s.localX, 280);
  assert.equal(s.localZ, 500);

  const out: BendDomainUniformOut = {
    active: false, slotIndex: -1, localX: 0, localZ: 0,
    radius: 0, alpha: 0, fractureProgress: 0, isBreachLock: false, variant: 'deep_glider',
  };
  assert.equal(mgr.getPrimaryDomainUniform(1280 + 180, 0, 1000, 0, out), true);
  assert.equal(out.slotIndex, 0);
  assert.equal(out.localX, 280);
  assert.equal(mgr.getPrimaryDomainUniform(1280 + 500, 0, 1000, 0, out), false);
});

test('Ecosystem overrides: Salt-Skitters & Wire-Hounds flee, Core Crush vaporizes hounds, Aperture shuts', () => {
  const em = new EntityManager();
  em.reset(500, 500, 0, 0);
  const tm = new ThreatManager();
  tm.reset(0, 0, 0, 0);

  // Force one curled Salt-Skitter and one active Wire-Hound right inside a Bend domain
  const sk = em.skitters[0];
  sk.active = true; sk.state = 'curled'; sk.worldX = 500; sk.worldZ = 500; sk.worldY = 0.2;
  em.update(
    0.05,
    { worldX: 502, worldY: 1, worldZ: 502, originOffsetX: 0, originOffsetZ: 0, noiseRadius: 0, isQuietWalk: true, playerSpeed: 0, bendActive: true, bendWorldX: 500, bendWorldZ: 500, bendRadius: 110 },
    [],
    []
  );
  assert.equal(sk.state, 'scuttle');

  const h = tm.hounds[0];
  h.active = true; h.state = 'stalk'; h.worldX = 505; h.worldZ = 500; h.worldY = 2;
  tm.aperture.active = true;
  tm.aperture.worldX = 520; tm.aperture.worldZ = 500;
  tm.aperture.state = 'lock'; tm.aperture.lockProgress = 0.8; tm.aperture.shutterClose = 0;

  tm.update(
    0.1,
    { worldX: 500, worldY: 2, worldZ: 500, originOffsetX: 0, originOffsetZ: 0, postureHeight: 1.85, isQuietWalk: false, isDashOrSkim: false, noiseRadius: 10, bendActive: true, bendWorldX: 500, bendWorldZ: 500, bendRadius: 110 },
    em,
    [],
    []
  );
  const hState = h.state as string;
  const apState = tm.aperture.state as string;
  assert.ok(hState === 'retreat' || hState === 'dormant', `expected Softmax flee/break aggro, got ${hState}`);
  assert.ok(
    apState === 'shutter_shield' || apState === 'sweep' || apState === 'reset',
    `expected Aperture shutter close, got ${apState}`
  );
  assert.ok(tm.aperture.shutterClose > 0);

  // Core Crush vaporizes hounds and skitters within 14m
  h.state = 'stalk';
  h.worldX = 506; h.worldZ = 500;
  assert.equal(tm.vaporizeHoundsInRadius(500, 500, 14), 1);
  assert.equal(h.state, 'vaporized');

  sk.active = true; sk.state = 'curled'; sk.saltCarried = true; sk.worldX = 509; sk.worldZ = 500;
  const skFar = em.skitters[1];
  skFar.active = true; skFar.state = 'curled'; skFar.saltCarried = true; skFar.worldX = 520; skFar.worldZ = 500;
  assert.equal(em.vaporizeSkittersInRadius(500, 500, 14), 1);
  assert.equal(sk.state, 'vanished');
  assert.equal(sk.saltCarried, false);
  assert.equal(skFar.state, 'curled');
});

test('shiftOrigin shifts Bend local coordinates while preserving canonical crash & droplet world coords', () => {
  const mgr = new BendDomainManager();
  mgr.reset(0, 0, 0, 0);
  const s = mgr.slots[0];
  s.active = true;
  s.worldX = 1200;
  s.worldZ = -800;
  s.localX = 1200;
  s.localZ = -800;
  s.crashWorldX = 1210;
  s.crashWorldZ = -790;

  const d = mgr.droplets[0];
  d.active = true;
  d.worldX = 1205;
  d.worldZ = -795;

  mgr.shiftOrigin(1000, -1000);
  assert.equal(s.localX, 200);
  assert.equal(s.localZ, 200);
  assert.equal(s.crashWorldX, 1210);
  assert.equal(s.crashWorldZ, -790);
  assert.equal(d.worldX, 1205);
  assert.equal(d.worldZ, -795);
});

test('8-node articulated spine maintains spacing and shifts in lockstep with ±1000m origin shift', () => {
  const mgr = new BendDomainManager();
  mgr.reset(0, 0, 0, 0);
  const sel = mgr.callOrSpawnBend(100, 100, 0, 0, 0);
  const s = mgr.slots[sel.index];
  assert.equal(s.spineLocal.length, BEND_SPINE_NODES * 4);
  const beforeX0 = s.spineLocal[0];
  const beforeZ0 = s.spineLocal[2];

  mgr.shiftOrigin(1000, -1000);
  assert.ok(Math.abs(s.spineLocal[0] - (beforeX0 - 1000)) < 1e-3);
  assert.ok(Math.abs(s.spineLocal[2] - (beforeZ0 + 1000)) < 1e-3);

  // Adjacent node spacing tracks ~7.8m * scale
  const dx = s.spineLocal[4] - s.spineLocal[0];
  const dy = s.spineLocal[5] - s.spineLocal[1];
  const dz = s.spineLocal[6] - s.spineLocal[2];
  const segLen = Math.hypot(dx, dy, dz);
  assert.ok(segLen > 5.5 && segLen < 10.5, `unexpected spine spacing=${segLen}`);
});

test('16-slot LRU episodic cell memory evicts least-recently-used Void Cell', () => {
  const mgr = new BendDomainManager();
  mgr.reset(0, 0, 0, 0);
  mgr.memoryTable.forEach((m) => { m.valid = false; m.lastUsedTick = 0; });
  mgr.memoryEvictionCount = 0;

  for (let i = 0; i < BEND_MEMORY_SLOTS; i++) {
    const m = mgr.touchCellMemory(i, 0);
    m.trust = i / 20;
  }
  assert.equal(mgr.getActiveMemoryCount(), BEND_MEMORY_SLOTS);
  assert.equal(mgr.memoryEvictionCount, 0);

  // Touch cell 0 so cell 1 becomes LRU
  mgr.touchCellMemory(0, 0);
  mgr.touchCellMemory(99, 0);
  assert.equal(mgr.memoryEvictionCount, 1);
  assert.ok(mgr.getCellMemory(0, 0) !== null);
  assert.equal(mgr.getCellMemory(1, 0), null);
  assert.ok(mgr.getCellMemory(99, 0) !== null);
});

test('SKY_ARC_GLIDE slipstream, 5 whale x gravity behaviors, and EcosystemBus pulse echo work via sampleBendGravityField', () => {
  const mgr = new BendDomainManager();
  const bus = new EcosystemBus();
  const mod = createBendGravityMod();
  mgr.reset(0, 0, 0, 0);

  // SKY_ARC_GLIDE: claims token, enables 18m slipstream (0.35x gravity + tailwind) & barrel roll
  assert.equal(mgr.triggerDebugBehavior('SKY_ARC_GLIDE', 80, 0, 0, 0, 0), true);
  const s = mgr.slots[0];
  assert.equal(s.behavior, 'SKY_ARC_GLIDE');
  assert.equal(mgr.breachTokenSlot, 0);
  assert.ok(s.rollTimer > 0);
  assert.equal(mgr.isInsideSlipstream(s.spineWorld[0], s.spineWorld[1], s.spineWorld[2]), true);
  assert.equal(mgr.sampleBendGravityField(s.spineWorld[0], s.spineWorld[1], s.spineWorld[2], mod), true);
  assert.ok(Math.abs(mod[0] - BEND_SLIPSTREAM_GRAV_MULT) < 1e-4);

  // ZENITH_LOGGING: 65m stillness sanctuary
  assert.equal(mgr.triggerDebugBehavior('ZENITH_LOGGING', 80, 0, 0, 0, 0), true);
  assert.equal(mgr.isInsideZenithSanctuary(80 + BEND_ZENITH_SANCTUARY_RADIUS - 2, 0), true);
  assert.equal(mgr.isInsideZenithSanctuary(80 + BEND_ZENITH_SANCTUARY_RADIUS + 20, 0), false);

  // FLUKE_INVERSION: upward levitation impulse for hounds
  assert.equal(mgr.triggerDebugBehavior('FLUKE_INVERSION', 80, 0, 0, 0, 0), true);
  assert.equal(mgr.sampleBendGravityField(85, 2, 0, mod), true);
  assert.ok(mod[2] > 6.0, `expected strong upward lift in FLUKE_INVERSION, got ${mod[2]}`);

  // ROCHE_CORRAL: orbital swirl + upward lift
  assert.equal(mgr.triggerDebugBehavior('ROCHE_CORRAL', 80, 0, 0, 0, 0), true);
  assert.equal(mgr.sampleBendGravityField(95, 2, 0, mod), true);
  assert.ok(Math.hypot(mod[1], mod[3]) > 2.0 && mod[2] > 2.0);

  // TIDAL_LENS_SONG: 90m / 0.30x gravity pulse
  assert.equal(mgr.triggerDebugBehavior('TIDAL_LENS_SONG', 80, 0, 0, 0, 0), true);
  assert.equal(mgr.sampleBendGravityField(80, 4, 0, mod), true);
  assert.ok(Math.abs(mod[0] - BEND_TIDAL_SONG_GRAV_MULT) < 1e-4);

  // GRAVITY_SPYHOP: vertical rise + upward droplets
  assert.equal(mgr.triggerDebugBehavior('GRAVITY_SPYHOP', 80, 0, 0, 0, 0), true);
  assert.equal(s.behavior, 'GRAVITY_SPYHOP');
  assert.ok(s.pitch < -0.9);

  // EcosystemBus pulse echo transitions SERENE_ROAM -> CURIOUS_SHADOW & emits pulse_echo
  s.behavior = 'SERENE_ROAM';
  s.phase = 'submerged_idle';
  s.pulseEchoCooldown = 0;
  bus.emit(StimulusType.Pulse, s.worldX, s.worldZ, 120, 0.9, 2.0, 2);
  mgr.update(0.1, {
    worldX: s.worldX + 20,
    worldY: 2,
    worldZ: s.worldZ,
    originOffsetX: 0,
    originOffsetZ: 0,
    localGroundY: 0,
    isSprinting: false,
    bus,
  });
  let sawPulseEcho = false;
  let ev = mgr.popEvent();
  while (ev) {
    if (ev.kind === 'pulse_echo') sawPulseEcho = true;
    ev = mgr.popEvent();
  }
  assert.equal(sawPulseEcho, true);
  assert.equal(s.behavior, 'CURIOUS_SHADOW');
});

test('Hard engine invariants: default TERRAIN_FRAGMENT_SHADER contains zero discard statements', () => {
  assert.equal(/\bdiscard\b/.test(TERRAIN_FRAGMENT_SHADER), false);
});
