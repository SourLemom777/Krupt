import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CHUNK_SIZE,
  findCraterRelicSite,
  getDreamHeight,
  isAmphitheaterZone,
  isStoneCauseway,
} from '../shared/dreamMath';
import { getLandmarkForCell } from '../shared/landmarkGrid';
import { buildChunkFoliage, INSTANCE_STRIDE_FLOATS } from '../shared/poissonScatter';
import { filterNonEmptyTransferables } from '../shared/transferUtils';
import { isGroundedForInteract } from '../game/PlayerFSM';
import {
  NPC_INTERACT_RADIUS,
  NPC_MIN_AABB_CLEARANCE,
  NPC_TRACK_RADIUS,
  NpcManager,
  buildNpcForLandmark,
  isPointOutsideAABBs,
} from '../scene/NpcManager';
import { RelicRenderer } from '../renderer/RelicRenderer';
import {
  ResourceSystem,
  makeResourceNodeId,
  type StorageLike,
} from './ResourceSystem';
import { QuestManager, buildQuestForNpc } from './QuestManager';

function createMemoryStorage(): StorageLike & { data: Map<string, string>; setCount: number } {
  const data = new Map<string, string>();
  const store = {
    data,
    setCount: 0,
    getItem(key: string) {
      return data.has(key) ? data.get(key)! : null;
    },
    setItem(key: string, value: string) {
      store.setCount++;
      data.set(key, value);
    },
  };
  return store;
}

test('filterNonEmptyTransferables excludes empty and duplicate ArrayBuffers', () => {
  const empty = new ArrayBuffer(0);
  const a = new ArrayBuffer(28);
  const b = new ArrayBuffer(56);
  const filtered = filterNonEmptyTransferables([empty, a, a, b, empty]);
  assert.equal(filtered.length, 2);
  assert.equal(filtered[0], a);
  assert.equal(filtered[1], b);
});

test('buildChunkFoliage enforces Stage 3 biome predicates for salt, resin, and shards', () => {
  const sampleChunks: Array<[number, number]> = [
    [0, 0],
    [1, -1],
    [2, 1],
    [-2, 0],
    [3, 2],
    [0, -3],
    [4, -2],
    [-3, 3],
  ];
  let totalSalt = 0;
  let totalResin = 0;
  let totalShard = 0;

  for (const [cx, cz] of sampleChunks) {
    const fol = buildChunkFoliage(cx, cz, CHUNK_SIZE);
    const ox = cx * CHUNK_SIZE;
    const oz = cz * CHUNK_SIZE;

    assert.equal(fol.saltNodes.length, fol.saltCount * INSTANCE_STRIDE_FLOATS);
    assert.equal(fol.resinNodes.length, fol.resinCount * INSTANCE_STRIDE_FLOATS);
    assert.equal(fol.shardNodes.length, fol.shardCount * INSTANCE_STRIDE_FLOATS);

    totalSalt += fol.saltCount;
    totalResin += fol.resinCount;
    totalShard += fol.shardCount;

    for (let i = 0; i < fol.saltCount; i++) {
      const off = i * INSTANCE_STRIDE_FLOATS;
      const wx = ox + fol.saltNodes[off];
      const wz = oz + fol.saltNodes[off + 2];
      const y = getDreamHeight(wx, wz);
      assert.ok(y >= 0.05 && y <= 0.42, `Salt height out of band: ${y}`);
      assert.equal(isStoneCauseway(wx, wz), false, `Salt spawned on stone causeway at (${wx}, ${wz})`);
    }

    for (let i = 0; i < fol.resinCount; i++) {
      const off = i * INSTANCE_STRIDE_FLOATS;
      const wx = ox + fol.resinNodes[off];
      const wz = oz + fol.resinNodes[off + 2];
      const y = getDreamHeight(wx, wz);
      assert.ok(y > 0.45 && y <= 22.0, `Resin height out of band: ${y}`);
      assert.ok(!(y <= 1.05 && isStoneCauseway(wx, wz)), `Resin spawned on exposed causeway at (${wx}, ${wz})`);
    }

    for (let i = 0; i < fol.shardCount; i++) {
      const off = i * INSTANCE_STRIDE_FLOATS;
      const wx = ox + fol.shardNodes[off];
      const wz = oz + fol.shardNodes[off + 2];
      const y = getDreamHeight(wx, wz);
      assert.ok(y >= -3.4, `Shard too deep: ${y}`);
      assert.ok(
        y > 8.0 || isAmphitheaterZone(wx, wz),
        `Shard outside plateau/crater biome at (${wx}, ${wz}), y=${y}`
      );
    }
  }

  assert.ok(totalSalt > 0, 'Expected Mirror Salt nodes across sampled chunks');
  assert.ok(totalResin > 0, 'Expected Ash Resin nodes across sampled chunks');
  assert.ok(totalShard > 0, 'Expected Basalt Shard nodes across sampled chunks');
});

test('ResourceSystem manages deterministic IDs, pre-zeroing, debounced saves, and throwing storage', () => {
  const store = createMemoryStorage();
  const sys = new ResourceSystem(store, 5000);

  assert.equal(makeResourceNodeId(2, -3, 'salt', 7), '2_-3_salt_7');
  assert.equal(sys.hasCollectedAny, false);

  assert.equal(sys.collectNode(0, 0, 'salt', 1), true);
  assert.equal(sys.collectNode(0, 0, 'salt', 1), false); // duplicate ignored
  assert.equal(sys.collectNode(0, 0, 'resin', 0), true);
  assert.equal(sys.collectNode(1, 0, 'shard', 3), true);
  assert.equal(sys.hasCollectedAny, true);
  assert.deepEqual(sys.getInventorySnapshot(), { salt: 1, resin: 1, shards: 1 });

  // Debounced save should not write immediately before flush
  assert.equal(store.setCount, 0);
  sys.flushSave();
  assert.equal(store.setCount, 1);

  // Pre-zeroing only zeroes matching IDs in incoming chunk buffer
  const buf = new Float32Array(3 * INSTANCE_STRIDE_FLOATS);
  buf[0 * INSTANCE_STRIDE_FLOATS + 3] = 1.2;
  buf[1 * INSTANCE_STRIDE_FLOATS + 3] = 1.3;
  buf[2 * INSTANCE_STRIDE_FLOATS + 3] = 1.4;
  const zeroed = sys.preZeroCollectedBuffer(0, 0, 'salt', buf, 3);
  assert.equal(zeroed, 1);
  assert.ok(Math.abs(buf[0 * INSTANCE_STRIDE_FLOATS + 3] - 1.2) < 1e-5);
  assert.equal(buf[1 * INSTANCE_STRIDE_FLOATS + 3], 0.0);
  assert.ok(Math.abs(buf[2 * INSTANCE_STRIDE_FLOATS + 3] - 1.4) < 1e-5);

  // Reload restores exact counts and collected set
  const reloaded = new ResourceSystem(store, 5000);
  assert.equal(reloaded.hasCollectedAny, true);
  assert.deepEqual(reloaded.getInventorySnapshot(), { salt: 1, resin: 1, shards: 1 });
  assert.equal(reloaded.isCollected(0, 0, 'salt', 1), true);
  assert.equal(reloaded.isCollected(0, 0, 'salt', 0), false);
  reloaded.dispose();

  // Throwing storage never throws out of ResourceSystem
  const brokenStorage: StorageLike = {
    getItem() {
      throw new Error('Blocked');
    },
    setItem() {
      throw new Error('QuotaExceeded');
    },
  };
  const safe = new ResourceSystem(brokenStorage, 100);
  assert.equal(safe.collectNode(0, 0, 'salt', 4), true);
  safe.flushSave();
  safe.dispose();
});

test('NpcManager guarantees >= 1.5m AABB clearance, terrain snap, planar yaw tracking, and interact radius', () => {
  for (let cx = -2; cx <= 2; cx++) {
    for (let cz = -2; cz <= 2; cz++) {
      const lm = getLandmarkForCell(cx, cz);
      const npc = buildNpcForLandmark(lm);
      assert.equal(npc.id, `${cx}_${cz}`);
      assert.equal(
        isPointOutsideAABBs(npc.worldX, npc.worldZ, lm.colliders, NPC_MIN_AABB_CLEARANCE),
        true,
        `NPC inside landmark AABB clearance for cell (${cx}, ${cz})`
      );
      const expectedY = getDreamHeight(npc.worldX, npc.worldZ);
      assert.ok(Math.abs(npc.worldY - expectedY) < 1e-4, `NPC not snapped to terrain: ${npc.worldY} vs ${expectedY}`);
    }
  }

  const lm = getLandmarkForCell(0, 0);
  const mgr = new NpcManager();
  mgr.syncWithLandmarks([lm]);
  const npc = mgr.activeNpcs[0];
  assert.ok(npc);

  // Within track radius (10m north/east) -> rotates smoothly toward atan2(dx, dz)
  const px = npc.worldX + 2.0;
  const pz = npc.worldZ + 2.0;
  assert.ok(Math.hypot(px - npc.worldX, pz - npc.worldZ) <= NPC_INTERACT_RADIUS);
  const targetYaw = Math.atan2(px - npc.worldX, pz - npc.worldZ);
  for (let i = 0; i < 40; i++) mgr.update(0.05, px, pz);
  assert.ok(Math.abs(npc.yaw - targetYaw) < 0.05, `Yaw ${npc.yaw} did not converge to ${targetYaw}`);
  assert.equal(mgr.nearestNpc?.id, npc.id);

  // Outside track radius -> nearestNpc cleared, yaw relaxes toward baseYaw
  mgr.update(0.1, npc.worldX + NPC_TRACK_RADIUS + 10, npc.worldZ);
  assert.equal(mgr.nearestNpc, null);
});

test('isGroundedForInteract rejects airborne states and allows grounded states', () => {
  assert.equal(isGroundedForInteract('JUMP'), false);
  assert.equal(isGroundedForInteract('FALL'), false);
  assert.equal(isGroundedForInteract('GLIDE'), false);

  assert.equal(isGroundedForInteract('IDLE'), true);
  assert.equal(isGroundedForInteract('RUN'), true);
  assert.equal(isGroundedForInteract('SPRINT'), true);
  assert.equal(isGroundedForInteract('DASH'), true);
  assert.equal(isGroundedForInteract('CLIMB'), true);
});

test('QuestManager completes Gather, Delivery, and Retrieval loops with persistence and rewards', () => {
  // Find one deterministic NPC for each quest kind
  let gatherNpc = null;
  let deliveryNpc = null;
  let retrievalNpc = null;

  for (let cx = -5; cx <= 5; cx++) {
    for (let cz = -5; cz <= 5; cz++) {
      const npc = buildNpcForLandmark(getLandmarkForCell(cx, cz));
      const q = buildQuestForNpc(npc);
      if (q.kind === 'gather' && !gatherNpc) gatherNpc = npc;
      if (q.kind === 'delivery' && !deliveryNpc) deliveryNpc = npc;
      if (q.kind === 'retrieval' && !retrievalNpc) retrievalNpc = npc;
    }
  }
  assert.ok(gatherNpc && deliveryNpc && retrievalNpc, 'Expected all 3 quest kinds across landmark grid');

  const store = createMemoryStorage();
  const qm = new QuestManager(store, 5000);
  const inv = { salt: 0, resin: 0, shards: 0 };

  // 1. Gather lifecycle
  assert.equal(qm.getNpcPromptLabel(gatherNpc, inv), 'Accept');
  const acceptGather = qm.interactWithNpc(gatherNpc, inv);
  assert.equal(acceptGather.action, 'accepted');
  assert.ok(qm.activeQuest?.kind === 'gather' && qm.activeQuest.targetResource);
  const resType = qm.activeQuest.targetResource;
  const need = qm.activeQuest.targetCount ?? 1;
  if (resType === 'salt') inv.salt += need;
  else if (resType === 'resin') inv.resin += need;
  else inv.shards += need;
  qm.onInventoryUpdated(inv);
  assert.equal(qm.activeQuest.status, 'ready_to_turn_in');
  assert.equal(qm.getNpcPromptLabel(gatherNpc, inv), 'Deliver');
  const finishGather = qm.interactWithNpc(gatherNpc, inv);
  assert.equal(finishGather.action, 'completed');
  assert.equal(qm.activeQuest, null);
  assert.equal(qm.completedQuestIds.size, 1);

  // 2. Delivery lifecycle
  const acceptDelivery = qm.interactWithNpc(deliveryNpc, inv);
  assert.equal(acceptDelivery.action, 'accepted');
  assert.equal(qm.isCarryingRelic, true);
  const deliveryQuest = qm.activeQuest as import('../core/BabylTypes').QuestRecord | null;
  assert.ok(deliveryQuest?.targetLandmarkId && deliveryQuest.targetWorldPos);
  // Target landmark NPC receives the Relic (id format: "lm:cx,cz")
  const targetParts = deliveryQuest.targetLandmarkId.slice(3).split(',');
  const tcx = Number(targetParts[0]);
  const tcz = Number(targetParts[1]);
  const targetNpc = buildNpcForLandmark(getLandmarkForCell(tcx, tcz));
  assert.equal(qm.getNpcPromptLabel(targetNpc, inv), 'Deliver');
  const finishDelivery = qm.interactWithNpc(targetNpc, inv);
  assert.equal(finishDelivery.action, 'completed');
  assert.equal(qm.isCarryingRelic, false);
  assert.equal(qm.rewards.beaconsLit, true);

  // 3. Retrieval lifecycle
  const acceptRet = qm.interactWithNpc(retrievalNpc, inv);
  assert.equal(acceptRet.action, 'accepted');
  const lostPos = qm.getLostRelicCanonicalPos();
  assert.ok(lostPos);
  assert.equal(qm.isCarryingRelic, false);
  assert.ok(qm.retrieveLostRelic());
  assert.equal(qm.isCarryingRelic, true);
  assert.equal(qm.getLostRelicCanonicalPos(), null);
  const finishRet = qm.interactWithNpc(retrievalNpc, inv);
  assert.equal(finishRet.action, 'completed');
  assert.equal(qm.isCarryingRelic, false);
  assert.ok(qm.rewards.fogLiftLevel >= 1);
  assert.ok(qm.getFogDensityMultiplier() < 1.0);
  assert.equal(qm.completedQuestIds.size, 3);

  // Flush and reload
  qm.flushSave();
  const reloaded = new QuestManager(store, 5000);
  assert.equal(reloaded.completedQuestIds.size, 3);
  assert.equal(reloaded.rewards.beaconsLit, true);
  assert.ok(reloaded.rewards.fogLiftLevel >= 1);
  reloaded.dispose();
});

test('RelicRenderer.shiftOrigin offsets carried interpolation state cleanly on recenter', () => {
  const renderer = new RelicRenderer(0, 0);
  renderer.updateCarried(0.016, 1005, 1.0, -995, 0, 0);
  const beforeX = renderer.curX;
  const beforeZ = renderer.curZ;
  renderer.shiftOrigin(1000, -1000);
  assert.ok(Math.abs(renderer.curX - (beforeX - 1000)) < 1e-6);
  assert.ok(Math.abs(renderer.curZ - (beforeZ - -1000)) < 1e-6);
});

test('findCraterRelicSite returns deterministic canonical coordinates within search ring', () => {
  const a = findCraterRelicSite(0, 0, 280, 680, 17);
  const b = findCraterRelicSite(0, 0, 280, 680, 17);
  assert.deepEqual(a, b);
  const dist = Math.hypot(a.worldX, a.worldZ);
  assert.ok(dist >= 200 && dist <= 750, `Unexpected crater relic distance: ${dist}`);
});
