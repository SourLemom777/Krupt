import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CHUNK_SEGMENTS,
  CHUNK_SIZE,
  FLOATING_ORIGIN_THRESHOLD,
  SKIRT_DEPTH,
  WORLD_SEED,
  computeFloatingOriginShift,
  findDeterministicSpawn,
  findNaturalEntry,
  formatWorldSeed,
  getDreamHeight,
  getWorldSeed,
  mintRandomWorldSeed,
  setWorldSeed,
  writeDreamNormal,
  writeSmoothedClimbNormal,
} from './dreamMath';
import { buildChunkGeometry } from './chunkGeometry';
import { getLandmarkForCell, getNearbyLandmarks } from './landmarkGrid';
import { getStructureForCell } from './structureGrid';
import { buildChunkFoliage } from './poissonScatter';

test('getDreamHeight is deterministic and finite across origin and negative coords', () => {
  const o1 = getDreamHeight(0, 0);
  const o2 = getDreamHeight(0, 0);
  assert.equal(o1, o2);
  assert.ok(Number.isFinite(o1));
  const a = getDreamHeight(284.5, -512.25);
  const b = getDreamHeight(284.5, -512.25);
  assert.equal(a, b);
  assert.ok(Number.isFinite(a));
});

test('findNaturalEntry (and findDeterministicSpawn alias) is read-only and satisfies height, slope, clearance, and AABB rules', () => {
  const sampleBeforeH = getDreamHeight(120, -80);
  const sampleBeforeStruct = getStructureForCell(0, 0);

  const s1 = findNaturalEntry(WORLD_SEED);
  const s2 = findDeterministicSpawn(WORLD_SEED);
  assert.deepEqual(s1, s2);
  assert.equal(s1.usedFallback, false);
  assert.ok(s1.y >= 0.0 && s1.y <= 6.0, `Expected height in [0.0, 6.0], got ${s1.y}`);
  assert.ok(Math.abs(s1.y - getDreamHeight(s1.x, s1.z)) < 1e-6);
  assert.ok(s1.maxSlope < 0.52, `Expected slope < 30deg (<0.52), got ${s1.maxSlope}`);
  assert.ok(Number.isFinite(s1.facingYaw));

  // Verify read-only guarantee: probing entry must not alter terrain or structures
  assert.equal(getDreamHeight(120, -80), sampleBeforeH);
  assert.deepEqual(getStructureForCell(0, 0), sampleBeforeStruct);

  for (const lm of getNearbyLandmarks(s1.x, s1.z)) {
    for (const c of lm.colliders) {
      const inside =
        s1.x >= c.minX - 2.0 + 1e-4 &&
        s1.x <= c.maxX + 2.0 - 1e-4 &&
        s1.z >= c.minZ - 2.0 + 1e-4 &&
        s1.z <= c.maxZ + 2.0 - 1e-4;
      assert.equal(inside, false, `Entry landed within 2m landmark collider margin ${lm.id}`);
    }
  }

  // Optional entity/structure separation blocker pushes entry cleanly out without modifying world
  const blocked = findNaturalEntry(WORLD_SEED, {
    isBlocked: (x, _y, z) => Math.hypot(x - s1.x, z - s1.z) < 4.0,
  });
  assert.ok(Math.hypot(blocked.x - s1.x, blocked.z - s1.z) >= 4.0);
});

test('getDreamHeight flattens terrain footprint beneath hashed 1500m landmarks', () => {
  const lm = getLandmarkForCell(0, 0);
  assert.equal(getDreamHeight(lm.worldX, lm.worldZ), 0.0);
  const lmFar = getLandmarkForCell(1, -1);
  assert.equal(getDreamHeight(lmFar.worldX, lmFar.worldZ), 0.0);
});

test('writeDreamNormal and writeSmoothedClimbNormal produce finite unit vectors', () => {
  const n = new Float32Array(3);
  writeDreamNormal(212, -188, n, 0);
  const len = Math.hypot(n[0], n[1], n[2]);
  assert.ok(Math.abs(len - 1.0) < 1e-4, `Expected unit normal, got ${len}`);
  assert.ok(n[1] > 0);

  const sn = new Float32Array(3);
  writeSmoothedClimbNormal(212, -188, sn, 0, 0.5);
  const slen = Math.hypot(sn[0], sn[1], sn[2]);
  assert.ok(Math.abs(slen - 1.0) < 1e-4, `Expected unit smoothed normal, got ${slen}`);
});

test('computeFloatingOriginShift triggers strictly past threshold', () => {
  assert.deepEqual(computeFloatingOriginShift(500, 500, FLOATING_ORIGIN_THRESHOLD), {
    shifted: false,
    shiftX: 0,
    shiftZ: 0,
  });
  const s = computeFloatingOriginShift(1200, -400, FLOATING_ORIGIN_THRESHOLD);
  assert.equal(s.shifted, true);
  assert.equal(s.shiftX, 1200);
  assert.equal(s.shiftZ, -400);
});

test('buildChunkGeometry outputs interleaved 24-byte pos+normal verts with perimeter skirts under 65,535 cap', () => {
  const geo = buildChunkGeometry(0, 0, CHUNK_SIZE, CHUNK_SEGMENTS);
  const gridVerts = (CHUNK_SEGMENTS + 1) * (CHUNK_SEGMENTS + 1);
  const skirtVerts = 4 * (CHUNK_SEGMENTS + 1);
  assert.equal(geo.vertexCount, gridVerts + skirtVerts);
  assert.ok(geo.vertexCount < 65535);
  // 6 floats (24 bytes) per vertex: [px, py, pz, nx, ny, nz]
  assert.equal(geo.vertices.length, geo.vertexCount * 6);
  // Analytical vertex normals are unit length with positive Y
  for (let i = 0; i < gridVerts; i += 64) {
    const off = i * 6;
    const len = Math.hypot(geo.vertices[off + 3], geo.vertices[off + 4], geo.vertices[off + 5]);
    assert.ok(Math.abs(len - 1.0) < 1e-3, `Expected unit normal, got ${len}`);
    assert.ok(geo.vertices[off + 4] > 0);
  }
  // Skirt vertices extend downward by SKIRT_DEPTH below chunk perimeter border height
  const side = CHUNK_SEGMENTS + 1;
  let minBorderY = Infinity;
  for (let i = 0; i < side; i++) {
    minBorderY = Math.min(minBorderY, geo.vertices[i * 6 + 1]); // North
    minBorderY = Math.min(minBorderY, geo.vertices[((side - 1) * side + i) * 6 + 1]); // South
    minBorderY = Math.min(minBorderY, geo.vertices[(i * side) * 6 + 1]); // West
    minBorderY = Math.min(minBorderY, geo.vertices[(i * side + side - 1) * 6 + 1]); // East
  }
  let minSkirtY = Infinity;
  for (let i = gridVerts; i < geo.vertexCount; i++) {
    const y = geo.vertices[i * 6 + 1];
    if (y < minSkirtY) minSkirtY = y;
  }
  assert.ok(
    Math.abs(minSkirtY - (minBorderY - SKIRT_DEPTH)) < 1e-3,
    `Expected skirt ${minBorderY - SKIRT_DEPTH}, got ${minSkirtY}`
  );
  assert.ok(geo.minY <= minSkirtY + 1e-3);
  assert.equal(geo.indices instanceof Uint16Array, true);
  assert.equal(geo.indexCount % 3, 0);
});

test('setWorldSeed preserves seed=0 parity, varies terrain/landmarks/spawns, and reproduces identically', () => {
  const prevSeed = getWorldSeed();
  try {
    setWorldSeed(0);
    assert.equal(getWorldSeed(), 0);
    const baseSpawn = findDeterministicSpawn();
    const baseLm = getLandmarkForCell(0, 0);
    const baseSample = getDreamHeight(284.5, -512.25);
    const baseStruct = getStructureForCell(2, -1);

    setWorldSeed(0x12345678);
    assert.equal(getWorldSeed(), 0x12345678);
    const sA = findDeterministicSpawn();
    const lmA = getLandmarkForCell(0, 0);
    const hA = getDreamHeight(284.5, -512.25);
    const folA = buildChunkFoliage(0, 0, CHUNK_SIZE);
    assert.equal(getDreamHeight(lmA.worldX, lmA.worldZ), 0.0);
    assert.ok(Math.hypot(sA.x - baseSpawn.x, sA.z - baseSpawn.z) > 1.0);
    assert.ok(Math.hypot(lmA.worldX - baseLm.worldX, lmA.worldZ - baseLm.worldZ) > 1.0);

    setWorldSeed(0x9abcdef1);
    const sB = findDeterministicSpawn();
    const lmB = getLandmarkForCell(0, 0);
    const folB = buildChunkFoliage(0, 0, CHUNK_SIZE);
    assert.equal(getDreamHeight(lmB.worldX, lmB.worldZ), 0.0);
    assert.ok(Math.hypot(sB.x - sA.x, sB.z - sA.z) > 1.0);
    assert.ok(
      folA.reedCount !== folB.reedCount ||
        folA.saltCount !== folB.saltCount ||
        folA.resinCount !== folB.resinCount ||
        folA.shardCount !== folB.shardCount ||
        folA.reeds[0] !== folB.reeds[0]
    );

    // Restoring seed A reproduces bit-for-bit identical spawn, landmark, height, and foliage
    setWorldSeed(0x12345678);
    assert.deepEqual(findDeterministicSpawn(), sA);
    assert.deepEqual(getLandmarkForCell(0, 0), lmA);
    assert.equal(getDreamHeight(284.5, -512.25), hA);
    assert.deepEqual(buildChunkFoliage(0, 0, CHUNK_SIZE).reeds, folA.reeds);

    // Restoring seed 0 matches original baseline exactly
    setWorldSeed(0);
    assert.deepEqual(findDeterministicSpawn(), baseSpawn);
    assert.deepEqual(getLandmarkForCell(0, 0), baseLm);
    assert.equal(getDreamHeight(284.5, -512.25), baseSample);
    assert.deepEqual(getStructureForCell(2, -1), baseStruct);

    const minted = mintRandomWorldSeed();
    assert.ok(minted > 0 && minted <= 0xffffffff);
    assert.equal(formatWorldSeed(0x00ab12cd), '00AB12CD');
  } finally {
    setWorldSeed(prevSeed);
  }
});
