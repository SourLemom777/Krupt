import test from 'node:test';
import assert from 'node:assert/strict';
import { selectCallOrSpawnSlot } from '../core/DebugState';
import { EntityManager, MAX_SKITTERS } from './EntityManager';
import { ThreatManager, MAX_HOUNDS } from './ThreatManager';
import { BendDomainManager, BEND_ACTIVE_SLOTS } from './BendDomainManager';
import { UtilityBrain, BRAIN_SLOT_HOUND_START } from './UtilityBrain';

test('selectCallOrSpawnSlot relocates distant active mob, spawns into free slot, and recycles furthest when full', () => {
  const active = [false, false, false];
  const xs = [0, 0, 0];
  const zs = [0, 0, 0];
  const out = { index: -1, kind: 'spawn' as 'relocate' | 'spawn' | 'recycle' };

  // 1. Empty pool -> spawn into slot 0
  selectCallOrSpawnSlot(
    3,
    0,
    0,
    false,
    30,
    (i) => active[i],
    (i) => xs[i],
    (i) => zs[i],
    out
  );
  assert.equal(out.kind, 'spawn');
  assert.equal(out.index, 0);

  // 2. Active mob 100m away -> relocate instead of spawning extra
  active[0] = true;
  xs[0] = 100;
  zs[0] = 0;
  selectCallOrSpawnSlot(
    3,
    0,
    0,
    false,
    30,
    (i) => active[i],
    (i) => xs[i],
    (i) => zs[i],
    out
  );
  assert.equal(out.kind, 'relocate');
  assert.equal(out.index, 0);

  // 3. Active mob within 30m -> spawn into free slot 1
  xs[0] = 12;
  selectCallOrSpawnSlot(
    3,
    0,
    0,
    false,
    30,
    (i) => active[i],
    (i) => xs[i],
    (i) => zs[i],
    out
  );
  assert.equal(out.kind, 'spawn');
  assert.equal(out.index, 1);

  // 4. Full pool all within 30m (or forceExtra) -> recycle furthest active slot
  active[0] = true; xs[0] = 5; zs[0] = 0;
  active[1] = true; xs[1] = 22; zs[1] = 0;
  active[2] = true; xs[2] = 10; zs[2] = 0;
  selectCallOrSpawnSlot(
    3,
    0,
    0,
    true,
    30,
    (i) => active[i],
    (i) => xs[i],
    (i) => zs[i],
    out
  );
  assert.equal(out.kind, 'recycle');
  assert.equal(out.index, 1);
});

test('ThreatManager.callOrSpawnHound spawns calm baseline, relocates distant hound, recycles when full, and clears summoned', () => {
  const brain = new UtilityBrain();
  const tm = new ThreatManager(brain);

  // Start with empty pool (no reset)
  const r1 = tm.callOrSpawnHound(50, 50, 0, 0, 0);
  assert.equal(r1.kind, 'spawn');
  assert.equal(tm.hounds[r1.index].active, true);
  assert.equal(tm.hounds[r1.index].state, 'dormant');
  assert.equal(tm.houndSummoned[r1.index], 1);
  assert.equal(brain.aggravation[BRAIN_SLOT_HOUND_START + r1.index], 0);

  // Distant call relocates the existing hound instead of spawning another
  const r2 = tm.callOrSpawnHound(200, 50, 0, 0, 0);
  assert.equal(r2.kind, 'relocate');
  assert.equal(r2.index, r1.index);
  assert.equal(tm.hounds[r2.index].worldX, 200);

  // Fill all MAX_HOUNDS with forceExtra, then verify next forceExtra recycles furthest cleanly
  for (let i = 0; i < MAX_HOUNDS; i++) {
    tm.callOrSpawnHound(200 + i * 2, 50, 0, 0, 0, true);
  }
  const rFull = tm.callOrSpawnHound(200, 50, 0, 0, 0, true);
  assert.equal(rFull.kind, 'recycle');
  assert.equal(tm.hounds[rFull.index].active, true);

  // Poke aggro modifies drive organically (not hardcoded attack state)
  const poked = tm.pokeNearestThreatAggro(200, 50);
  assert.equal(poked, 'hound');
  assert.ok(brain.aggravation[BRAIN_SLOT_HOUND_START + rFull.index] > 0.5);

  const cleared = tm.clearSummoned(0, 0);
  assert.equal(cleared, MAX_HOUNDS);
  for (let i = 0; i < MAX_HOUNDS; i++) {
    assert.equal(tm.hounds[i].active, false);
    assert.equal(tm.houndSummoned[i], 0);
  }
});

test('EntityManager summoned skitter survives far cell unload and clears cleanly', () => {
  const em = new EntityManager();
  const res = em.callOrSpawnSkitter(0, 0, 0, 0, true);
  assert.equal(em.skitterSummoned[res.index], 1);
  assert.equal(em.skitters[res.index].active, true);

  // Trigger cell sync far away (2000m) — summoned slot must stay active
  em.update(
    0.016,
    {
      worldX: 2000,
      worldY: 1,
      worldZ: 2000,
      originOffsetX: 0,
      originOffsetZ: 0,
      noiseRadius: 0,
      isQuietWalk: true,
      playerSpeed: 0,
    },
    [],
    []
  );
  assert.equal(em.skitters[res.index].active, true);

  // Fill remaining slots cleanly via forceExtra
  for (let i = 0; i < MAX_SKITTERS; i++) {
    em.callOrSpawnSkitter(i, 0, 0, 0, true);
  }
  const recycled = em.callOrSpawnSkitter(0, 0, 0, 0, true);
  assert.equal(recycled.kind, 'recycle');

  assert.ok(em.clearSummoned(0, 0) > 0);
  assert.equal(em.skitters[res.index].active, false);
});

test('BendDomainManager.callOrSpawnBend and triggerDebugBreach preserve slot across far updates', () => {
  const bm = new BendDomainManager();
  const res = bm.callOrSpawnBend(25, 25, 0, 0, 0);
  assert.equal(res.kind, 'spawn');
  assert.equal(bm.slotSummoned[res.index], 1);
  assert.equal(bm.slots[res.index].phase, 'submerged_idle');

  const breached = bm.triggerDebugBreach(25, 25, 0, 0, 0);
  assert.equal(breached, true);
  assert.equal(bm.slots[res.index].phase, 'breach_lock');
  assert.equal(bm.breachTokenSlot, res.index);

  // Far update must not evict summoned Bend
  bm.update(0.016, {
    worldX: 5000,
    worldY: 1,
    worldZ: 5000,
    originOffsetX: 0,
    originOffsetZ: 0,
    localGroundY: 1,
    isSprinting: false,
  });
  assert.equal(bm.slots[res.index].active, true);

  // Clear summoned releases breach token and frees slot
  assert.equal(bm.clearSummoned(), 1);
  assert.equal(bm.breachTokenSlot, -1);
  for (let i = 0; i < BEND_ACTIVE_SLOTS; i++) {
    assert.equal(bm.slotSummoned[i], 0);
  }
});
