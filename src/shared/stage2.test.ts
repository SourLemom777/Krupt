import assert from 'node:assert/strict';
import test from 'node:test';
import {
  LANDMARK_CELL_SIZE,
  getLandmarkForCell,
  getNearbyLandmarks,
  getNearestLandmark,
} from './landmarkGrid';
import {
  INSTANCE_STRIDE_FLOATS,
  buildChunkFoliage,
  sampleBridsonPoisson2D,
} from './poissonScatter';
import { createSunUniformBuffers, evaluateSunCurve } from './sunCurve';
import { CHUNK_SIZE, getDreamHeight } from './dreamMath';

test('landmarkGrid is deterministic, bounded inside 1500m cells, and supplies AABBs', () => {
  const a = getLandmarkForCell(0, 0);
  const b = getLandmarkForCell(0, 0);
  assert.deepEqual(a, b);
  assert.ok(a.colliders.length >= 3);
  assert.ok(Math.abs(a.worldX) <= 460, `Cell (0,0) X ${a.worldX} outside uniform cell bounds`);
  assert.ok(Math.abs(a.worldZ) <= 460, `Cell (0,0) Z ${a.worldZ} outside uniform cell bounds`);

  const c = getLandmarkForCell(2, -1);
  assert.ok(Math.abs(c.worldX - 2 * LANDMARK_CELL_SIZE) <= 460);
  assert.ok(Math.abs(c.worldZ - -1 * LANDMARK_CELL_SIZE) <= 460);

  const nearby = getNearbyLandmarks(0, 0);
  assert.equal(nearby.length, 9);
  const nearest = getNearestLandmark(0, 0);
  assert.equal(nearest.id, a.id);
});

test('sampleBridsonPoisson2D respects minimum distance constraint', () => {
  let seed = 42;
  const rng = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const minDist = 6.0;
  const pts = sampleBridsonPoisson2D(60, minDist, 100, rng, 16);
  const count = pts.length / 2;
  assert.ok(count > 10);
  for (let i = 0; i < count; i++) {
    for (let j = i + 1; j < count; j++) {
      const d = Math.hypot(pts[i * 2] - pts[j * 2], pts[i * 2 + 1] - pts[j * 2 + 1]);
      assert.ok(d >= minDist - 1e-4, `Violation ${d} < ${minDist}`);
    }
  }
});

test('buildChunkFoliage seats reeds cleanly on terrain with valid stride', () => {
  const fol = buildChunkFoliage(0, 0, CHUNK_SIZE);
  assert.equal(fol.reeds.length, fol.reedCount * INSTANCE_STRIDE_FLOATS);
  for (let v = 0; v < 4; v++) {
    assert.equal(fol.treeVariants[v].length, fol.treeVariantCounts[v] * INSTANCE_STRIDE_FLOATS);
  }
  assert.equal(fol.stalks.length, fol.stalkCount * INSTANCE_STRIDE_FLOATS);

  for (let i = 0; i < fol.reedCount; i++) {
    const off = i * INSTANCE_STRIDE_FLOATS;
    const wx = fol.reeds[off];
    const ly = fol.reeds[off + 1];
    const wz = fol.reeds[off + 2];
    const expectedY = getDreamHeight(wx, wz);
    assert.ok(Math.abs(ly - expectedY) < 1e-4, `Reed floating: ${ly} vs ${expectedY}`);
  }

  // Check tree archetypes sum and water-avoidance height clamp across a ridge chunk
  const ridgeFol = buildChunkFoliage(3, 2, CHUNK_SIZE);
  const sumVariants =
    ridgeFol.treeVariantCounts[0] +
    ridgeFol.treeVariantCounts[1] +
    ridgeFol.treeVariantCounts[2] +
    ridgeFol.treeVariantCounts[3];
  assert.ok(sumVariants > 0, 'Expected fractal trees across ridge chunk');
  for (let v = 0; v < 4; v++) {
    assert.equal(ridgeFol.treeVariants[v].length, ridgeFol.treeVariantCounts[v] * INSTANCE_STRIDE_FLOATS);
    for (let i = 0; i < ridgeFol.treeVariantCounts[v]; i++) {
      const off = i * INSTANCE_STRIDE_FLOATS;
      const wx = 3 * CHUNK_SIZE + ridgeFol.treeVariants[v][off];
      const wz = 2 * CHUNK_SIZE + ridgeFol.treeVariants[v][off + 2];
      assert.ok(getDreamHeight(wx, wz) > 0.35, `Tree spawned too low at (${wx}, ${wz})`);
    }
  }
});

test('evaluateSunCurve couples all 3 stops smoothly with unit sunDir', () => {
  const buf = createSunUniformBuffers();
  evaluateSunCurve(0.0, buf);
  assert.equal(buf.label, 'Chalk Haze');
  const len0 = Math.hypot(buf.sunDir[0], buf.sunDir[1], buf.sunDir[2]);
  assert.ok(Math.abs(len0 - 1.0) < 1e-4);

  evaluateSunCurve(0.5, buf);
  assert.equal(buf.label, 'Ash-Amber');
  const fogMid = buf.fogColor[0];

  evaluateSunCurve(1.0, buf);
  assert.equal(buf.label, 'Petrol Dusk');
  assert.ok(buf.fogColor[0] < fogMid, 'Petrol Dusk horizon should be darker than Ash-Amber');
});
