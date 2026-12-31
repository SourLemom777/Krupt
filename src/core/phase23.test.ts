import test from 'node:test';
import assert from 'node:assert/strict';
import {
  STRUCTURE_LANDMARK_PAD,
  getStructureForCell,
  isInsideStructureFootprint,
} from '../shared/structureGrid';
import { WORLD_SEED, findNaturalEntry } from '../shared/dreamMath';
import { getNearestLandmark } from '../shared/landmarkGrid';
import {
  STRUCTURE_KINDS,
  STRUCTURE_MAX_TRIANGLES,
  STRUCTURE_STRIDE_FLOATS,
  buildStructureGeometry,
} from '../scene/StructureSystem';
import {
  PROP_MAX_TRIANGLES,
  PROP_VERTEX_STRIDE_FLOATS,
  buildPropGeometry,
  type PropKind,
} from '../scene/PropMeshes';
import {
  INSTANCE_STRIDE_FLOATS,
  buildChunkFoliage,
  unpackInstanceScale,
} from '../shared/poissonScatter';
import { filterNonEmptyTransferables } from '../shared/transferUtils';
import { STEP_UP_HEIGHT, resolvePlayerCollision, type CollisionQueryResult } from '../game/Collision';
import { MAX_SMOOTH_STEP_HEIGHT } from '../game/PlayerFSM';

test('structureGrid is deterministic across 20x20 cells, respects landmark pad clearances, and avoids axis mirroring', () => {
  const kindsSeen = new Set<string>();
  let total = 0;

  for (let scz = -10; scz < 10; scz++) {
    for (let scx = -10; scx < 10; scx++) {
      const a = getStructureForCell(scx, scz);
      const b = getStructureForCell(scx, scz);
      assert.deepEqual(a, b, `non-deterministic structure at (${scx}, ${scz})`);
      if (!a) continue;

      total++;
      kindsSeen.add(a.kind);

      const lm = getNearestLandmark(a.worldX, a.worldZ);
      const lmDist = Math.hypot(a.worldX - lm.worldX, a.worldZ - lm.worldZ);
      assert.ok(
        lmDist >= lm.flattenRadius + STRUCTURE_LANDMARK_PAD,
        `structure ${a.id} overlaps landmark flatten + pad: ${lmDist.toFixed(2)}m`
      );

      // Footprint query matches generated center cleanly
      assert.equal(isInsideStructureFootprint(a.worldX, a.worldZ, 0.0), true);

      // Threshold stair treads must step smoothly without jumping or latching CLIMB
      if (a.kind === 'threshold') {
        const treads = a.colliders.filter((c) => !c.climbable);
        assert.equal(treads.length, 5, 'Sunken Threshold must expose 5 walkable treads');
        const tops = treads.map((t) => t.maxY).sort((x, y) => x - y);
        for (let i = 1; i < tops.length; i++) {
          const rise = tops[i] - tops[i - 1];
          assert.ok(rise > 0.1 && rise < STEP_UP_HEIGHT, `tread rise out of bounds: ${rise}`);
          assert.ok(rise < MAX_SMOOTH_STEP_HEIGHT, `tread rise exceeds visual smooth window: ${rise}`);
        }
      }
    }
  }

  assert.ok(total > 10, `expected populated meso structures across 20x20 sweep, got ${total}`);
  assert.ok(kindsSeen.size >= 2, `expected multiple structure archetypes, got ${Array.from(kindsSeen)}`);

  // Zero negative-axis mirroring check
  const pos = getStructureForCell(3, 5);
  const neg = getStructureForCell(-3, -5);
  if (pos && neg) {
    assert.ok(
      Math.abs(Math.abs(pos.worldX) - Math.abs(neg.worldX)) > 1e-2 ||
        Math.abs(Math.abs(pos.worldZ) - Math.abs(neg.worldZ)) > 1e-2
    );
  }
});

test('all 4 structure prefabs stay strictly < 400 tris with finite unit normals and valid indices', () => {
  for (const kind of STRUCTURE_KINDS) {
    const geo = buildStructureGeometry(kind);
    assert.ok(geo.triangleCount > 12, `${kind} too sparse`);
    assert.ok(
      geo.triangleCount < STRUCTURE_MAX_TRIANGLES,
      `${kind} exceeded tri cap: ${geo.triangleCount}`
    );
    assert.equal(geo.vertices.length, geo.vertexCount * STRUCTURE_STRIDE_FLOATS);
    assert.equal(geo.indices.length, geo.triangleCount * 3);
    for (let i = 0; i < geo.vertexCount; i++) {
      const o = i * STRUCTURE_STRIDE_FLOATS;
      const len = Math.hypot(geo.vertices[o + 3], geo.vertices[o + 4], geo.vertices[o + 5]);
      assert.ok(Math.abs(len - 1.0) < 0.01, `${kind} non-unit normal len=${len}`);
      for (let c = 6; c <= 8; c++) {
        assert.ok(geo.vertices[o + c] >= 0 && geo.vertices[o + c] <= 1);
      }
    }
  }
});

test('resolvePlayerCollision enforces solid structure AABBs cleanly at deep canonical coordinates', () => {
  const out: CollisionQueryResult = {
    groundY: 0,
    groundNormalY: 1,
    grounded: true,
    onWall: false,
    wallNormalX: 0,
    wallNormalZ: 0,
    wallTopY: 0,
    hitCeiling: false,
  };
  const body = {
    worldX: 1200,
    worldZ: -1200,
    colliders: [
      {
        minX: 1198.5,
        minY: -0.6,
        minZ: -1201.5,
        maxX: 1201.5,
        maxY: 10.0,
        maxZ: -1198.5,
        climbable: true,
      },
    ],
  };
  const player = { x: 1198.7, y: 1.0, z: -1200, vy: 0 };
  resolvePlayerCollision(player, [], 1, 0, out, [body]);
  assert.ok(player.x <= 1198.1 + 1e-4, `expected horizontal pushout outside pier, got ${player.x}`);
  assert.equal(out.onWall, true, 'pushing into climbable structure pier should latch wall');
});

test('all 4 Phase 3 prop prefabs stay strictly < 60 tris with valid normals and indices', () => {
  const kinds: PropKind[] = ['cairn', 'pole', 'poly', 'slab'];
  for (const kind of kinds) {
    const geo = buildPropGeometry(kind);
    assert.ok(geo.triangleCount > 8);
    assert.ok(geo.triangleCount < PROP_MAX_TRIANGLES, `${kind} exceeded 60-tri cap: ${geo.triangleCount}`);
    assert.equal(geo.vertices.length, geo.vertexCount * PROP_VERTEX_STRIDE_FLOATS);
    assert.equal(geo.indices.length, geo.triangleCount * 3);
    for (let i = 0; i < geo.vertexCount; i++) {
      const o = i * PROP_VERTEX_STRIDE_FLOATS;
      const len = Math.hypot(geo.vertices[o + 3], geo.vertices[o + 4], geo.vertices[o + 5]);
      assert.ok(Math.abs(len - 1.0) < 0.01, `${kind} non-unit normal len=${len}`);
    }
  }
});

test('buildChunkFoliage enforces sparse prop caps, 16B vec4 packing, footprint clearance, and zero empty transfers', () => {
  const spawn = findNaturalEntry(WORLD_SEED);
  const baseCx = Math.round(spawn.x / 160);
  const baseCz = Math.round(spawn.z / 160);

  for (let dz = -2; dz <= 2; dz++) {
    for (let dx = -2; dx <= 2; dx++) {
      const cx = baseCx + dx;
      const cz = baseCz + dz;
      const f = buildChunkFoliage(cx, cz, 160);

      assert.ok(f.cairnCount <= 6, `cairn cap exceeded: ${f.cairnCount}`);
      assert.ok(f.poleCount <= 8, `pole cap exceeded: ${f.poleCount}`);
      assert.ok(f.polyCount <= 10, `poly cap exceeded: ${f.polyCount}`);
      assert.ok(f.slabCount <= 8, `slab cap exceeded: ${f.slabCount}`);

      const groups = [
        { buf: f.cairnNodes, count: f.cairnCount },
        { buf: f.poleNodes, count: f.poleCount },
        { buf: f.polyNodes, count: f.polyCount },
        { buf: f.slabNodes, count: f.slabCount },
      ];
      for (const g of groups) {
        assert.equal(g.buf.length, g.count * INSTANCE_STRIDE_FLOATS);
        for (let i = 0; i < g.count; i++) {
          const o = i * INSTANCE_STRIDE_FLOATS;
          const wx = cx * 160 + g.buf[o];
          const wz = cz * 160 + g.buf[o + 2];
          assert.ok(unpackInstanceScale(g.buf[o + 3]) > 0.5);
          assert.equal(
            isInsideStructureFootprint(wx, wz, 3.0),
            false,
            `prop overlapped Phase 2 structure footprint at (${wx.toFixed(1)}, ${wz.toFixed(1)})`
          );
        }
      }

      const tx = filterNonEmptyTransferables([
        f.cairnNodes.buffer,
        f.poleNodes.buffer,
        f.polyNodes.buffer,
        f.slabNodes.buffer,
      ]);
      for (const ab of tx) {
        assert.ok(ab.byteLength > 0, 'empty buffer leaked into transferables');
      }
    }
  }
});
