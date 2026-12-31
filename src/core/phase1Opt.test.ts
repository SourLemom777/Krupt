import assert from 'node:assert/strict';
import test from 'node:test';
import { buildChunkGeometry, TERRAIN_VERTEX_STRIDE_FLOATS } from '../shared/chunkGeometry';
import { CHUNK_SEGMENTS, CHUNK_SIZE, SKIRT_DEPTH, getDreamHeight, writeDreamNormal } from '../shared/dreamMath';
import {
  INSTANCE_STRIDE_BYTES,
  INSTANCE_STRIDE_FLOATS,
  packInstanceScaleYaw,
  unpackInstanceScale,
  unpackInstanceYaw,
} from '../shared/poissonScatter';
import { BoundedBufferPool } from './bufferPool';

const TAU = Math.PI * 2.0;

test('16-byte vec4 instance packing round-trips scale/yaw safely without carry overflow', () => {
  assert.equal(INSTANCE_STRIDE_FLOATS, 4);
  assert.equal(INSTANCE_STRIDE_BYTES, 16);

  // Zero / negative scale collapses cleanly for harvest hiding
  assert.equal(packInstanceScaleYaw(0, 1.2), 0.0);
  assert.equal(packInstanceScaleYaw(-0.5, 2.0), 0.0);
  assert.equal(unpackInstanceScale(0.0), 0.0);
  assert.equal(unpackInstanceYaw(0.0), 0.0);

  const testCases: ReadonlyArray<[number, number]> = [
    [0.25, 0.0],
    [1.0, Math.PI * 0.5],
    [1.37, Math.PI],
    [2.5, TAU - 1e-6],
    [1.0, TAU],
    [0.85, -0.01],
    [3.12, TAU * 2.25],
  ];

  for (const [scale, yaw] of testCases) {
    const packed = packInstanceScaleYaw(scale, yaw);
    const unpackedScale = unpackInstanceScale(packed);
    const unpackedYaw = unpackInstanceYaw(packed);

    // Scale quantized to 1/256 increments with zero yaw overflow
    const expectedQuantScale = Math.floor(scale * 256.0) / 256.0;
    assert.ok(
      Math.abs(unpackedScale - expectedQuantScale) < 1e-6,
      `Scale overflow/mismatch for (${scale}, ${yaw}): got ${unpackedScale}, expected ${expectedQuantScale}`
    );
    assert.ok(unpackedYaw >= 0.0 && unpackedYaw < TAU, `Yaw out of range: ${unpackedYaw}`);
  }
});

test('buildChunkGeometry collapses dead-flat Mirror Flat chunks to 8 verts / 10 tris with skirts', () => {
  let foundFlat = false;
  let flatGeo: ReturnType<typeof buildChunkGeometry> | null = null;

  for (let cz = -12; cz <= 12 && !foundFlat; cz++) {
    for (let cx = -12; cx <= 12 && !foundFlat; cx++) {
      const g = buildChunkGeometry(cx, cz, CHUNK_SIZE, CHUNK_SEGMENTS);
      if (g.vertexCount === 8) {
        foundFlat = true;
        flatGeo = g;
      }
    }
  }

  assert.equal(foundFlat, true, 'Expected at least one flat Mirror Flat chunk in 25x25 scan');
  assert.ok(flatGeo);
  assert.equal(flatGeo.vertexCount, 8);
  assert.equal(flatGeo.indexCount, 30); // 2 surface tris + 8 skirt tris = 10 tris * 3
  assert.equal(flatGeo.minY, -SKIRT_DEPTH);
  assert.equal(flatGeo.maxY, 0);

  // Verify all top vertices have y=0, upward normal (0,1,0), and bottom verts sit at -SKIRT_DEPTH
  for (let i = 0; i < 4; i++) {
    const off = i * TERRAIN_VERTEX_STRIDE_FLOATS;
    assert.equal(flatGeo.vertices[off + 1], 0);
    assert.equal(flatGeo.vertices[off + 3], 0);
    assert.equal(flatGeo.vertices[off + 4], 1);
    assert.equal(flatGeo.vertices[off + 5], 0);
  }
  for (let i = 4; i < 8; i++) {
    const off = i * TERRAIN_VERTEX_STRIDE_FLOATS;
    assert.equal(flatGeo.vertices[off + 1], -SKIRT_DEPTH);
  }
});

test('grid-cached chunk normals match analytical normals closely on sloped terrain', () => {
  // Find a sloped chunk near spawn or ridges
  const geo = buildChunkGeometry(3, 2, CHUNK_SIZE, CHUNK_SEGMENTS);
  assert.ok(geo.vertexCount > 8, 'Expected chunk (3,2) to have non-flat terrain');

  const step = CHUNK_SIZE / CHUNK_SEGMENTS;
  const half = CHUNK_SIZE * 0.5;
  const analytical = new Float32Array(3);
  let checked = 0;
  let minDot = 1.0;

  for (let iz = 2; iz < CHUNK_SEGMENTS - 2; iz += 8) {
    for (let ix = 2; ix < CHUNK_SEGMENTS - 2; ix += 8) {
      const vIdx = iz * (CHUNK_SEGMENTS + 1) + ix;
      const off = vIdx * TERRAIN_VERTEX_STRIDE_FLOATS;
      const wx = 3 * CHUNK_SIZE + (-half + ix * step);
      const wz = 2 * CHUNK_SIZE + (-half + iz * step);

      const nx = geo.vertices[off + 3];
      const ny = geo.vertices[off + 4];
      const nz = geo.vertices[off + 5];
      const nLen = Math.hypot(nx, ny, nz);
      assert.ok(Math.abs(nLen - 1.0) < 1e-4, `Non-unit normal length: ${nLen}`);

      // Analytical normal with matching step span for apples-to-apples comparison
      writeDreamNormal(wx, wz, analytical, 0, step);
      const dot = nx * analytical[0] + ny * analytical[1] + nz * analytical[2];
      if (dot < minDot) minDot = dot;
      assert.ok(
        Math.abs(geo.vertices[off + 1] - getDreamHeight(wx, wz)) < 1e-5,
        'Vertex height mismatch vs getDreamHeight'
      );
      checked++;
    }
  }

  assert.ok(checked > 20);
  assert.ok(minDot > 0.99, `Expected cached normal parity (minDot > 0.99), got ${minDot}`);
});

test('BoundedBufferPool recycles handles, deletes on overflow, and clears on context loss', () => {
  const pool = new BoundedBufferPool<string>(2);
  const deleted: string[] = [];
  const onDel = (h: string) => deleted.push(h);

  assert.equal(pool.acquire(), null);
  assert.equal(pool.release('a', onDel), true);
  assert.equal(pool.release('b', onDel), true);
  assert.equal(pool.size, 2);

  // Overflow invokes delete callback immediately
  assert.equal(pool.release('c', onDel), false);
  assert.deepEqual(deleted, ['c']);
  assert.equal(pool.size, 2);

  // LIFO reuse
  assert.equal(pool.acquire(), 'b');
  assert.equal(pool.size, 1);

  // disposeAll deletes remaining handles
  pool.disposeAll(onDel);
  assert.deepEqual(deleted, ['c', 'a']);
  assert.equal(pool.size, 0);

  // resetWithoutDelete drops references without calling delete
  pool.release('x', onDel);
  pool.resetWithoutDelete();
  assert.equal(pool.size, 0);
  assert.deepEqual(deleted, ['c', 'a']);
});
