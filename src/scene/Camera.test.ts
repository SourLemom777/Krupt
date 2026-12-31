import test from 'node:test';
import assert from 'node:assert/strict';
import { FreeCamController, FrustumCamera } from './Camera';
import { createMat4, multiplyMat4, setLookAt, setPerspective } from '../core/math';

function makeCameraMatrix(): Float32Array {
  const proj = createMat4();
  const view = createMat4();
  const vp = createMat4();
  setPerspective(proj, (60 * Math.PI) / 180, 16 / 9, 0.5, 500);
  setLookAt(view, 0, 2, 0, 0, 2, -100, 0, 1, 0);
  multiplyMat4(vp, proj, view);
  return vp;
}

test('FrustumCamera accepts visible AABBs ahead of the camera', () => {
  const cam = new FrustumCamera();
  cam.extractFrustumPlanes(makeCameraMatrix());
  // Monolith-like box centered at (0, 10, -200)
  assert.equal(cam.isAABBInFrustum(-15, 0, -210, 15, 25, -190), true);
  // Box partially overlapping the near plane edge
  assert.equal(cam.isAABBInFrustum(-2, 0, -5, 2, 4, 2), true);
});

test('FrustumCamera culls AABBs behind the camera or outside side/far planes', () => {
  const cam = new FrustumCamera();
  cam.extractFrustumPlanes(makeCameraMatrix());

  // Behind camera (+Z)
  assert.equal(cam.isAABBInFrustum(-10, 0, 20, 10, 10, 40), false);
  // Far off to the left
  assert.equal(cam.isAABBInFrustum(-300, 0, -20, -250, 10, -10), false);
  // Far off to the right
  assert.equal(cam.isAABBInFrustum(250, 0, -20, 300, 10, -10), false);
  // Beyond far plane (500m)
  assert.equal(cam.isAABBInFrustum(-10, 0, -700, 10, 10, -600), false);
});

test('FreeCamController enters FREE without snapping or NaN, flies underground, shifts origin, and exits cleanly', () => {
  const free = new FreeCamController();
  assert.equal(free.mode, 'FOLLOW');

  // Enter looking from (10, 6, 20) toward (10, 4, 0) -> pure -Z, slight pitch down
  free.enterFree(10, 6, 20, 10, 4, 0);
  assert.equal(free.mode, 'FREE');
  assert.ok(Number.isFinite(free.yaw) && Number.isFinite(free.pitch));
  assert.ok(Math.abs(free.yaw) < 1e-4, `expected yaw ~0, got ${free.yaw}`);
  assert.ok(free.pitch < 0, `expected negative pitch looking downward, got ${free.pitch}`);

  // Look target should align with entry direction
  const lookOut = { x: 0, y: 0, z: 0 };
  free.getLookTarget(20, lookOut);
  assert.ok(Math.abs(lookOut.x - 10) < 0.05);
  assert.ok(Math.abs(lookOut.z - 0) < 0.25);

  // Fly straight down underground (no terrain clamping)
  free.step(1.0, 0, 0, -1, 14, false);
  assert.ok(free.posY < 0, `expected underground flight y < 0, got ${free.posY}`);

  // Shift origin by +1000m X and -1000m Z
  const beforeX = free.posX;
  const beforeZ = free.posZ;
  free.shiftOrigin(1000, -1000);
  assert.equal(free.posX, beforeX - 1000);
  assert.equal(free.posZ, beforeZ + 1000);

  // NaN guard on enterFree
  free.enterFree(Number.NaN, Number.NaN, Number.NaN, Number.NaN, Number.NaN, Number.NaN);
  assert.ok(Number.isFinite(free.posX) && Number.isFinite(free.posY) && Number.isFinite(free.posZ));
  assert.ok(Number.isFinite(free.yaw) && Number.isFinite(free.pitch));

  // Restore FOLLOW
  free.exitFree();
  assert.equal(free.mode, 'FOLLOW');
  const px = free.posX;
  free.step(1.0, 1, -1, 1, 112, true);
  assert.equal(free.posX, px, 'FOLLOW mode must ignore freeCam.step');
});

