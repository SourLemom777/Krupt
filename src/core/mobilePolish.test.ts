import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AdaptiveDprGuard,
  COOL_RECOVERY_FRAMES,
  DPR_STEPS,
  FRAME_WINDOW_SIZE,
  THERMAL_DOWN_THRESHOLD_MS,
  THERMAL_UP_THRESHOLD_MS,
} from './thermalGuard';
import { PLANAR_SKIP_HEIGHT_Y, shouldSkipPlanarPass } from '../renderer/PlanarPass';
import {
  BASE_FOV_DEG,
  DASH_VAULT_FOV_PUNCH_DEG,
  DASH_VAULT_FOV_PUNCH_SEC,
  GLIDE_FOV_BOOST_DEG,
  SKIM_FOV_BOOST_DEG,
  SPRINT_FOV_BOOST_DEG,
  getTargetFovDeg,
} from '../scene/Camera';
import {
  COYOTE_TIME_SEC,
  LEDGE_SMOOTH_WINDOW_SEC,
  MAX_SMOOTH_STEP_HEIGHT,
  PlayerFSM,
} from '../game/PlayerFSM';
import {
  AUTO_SPRINT_HOLD_SEC,
  AUTO_SPRINT_RADIUS,
  InputManager,
  isInLeftJoystickZone,
} from '../platform/InputManager';
import type { LandmarkRecord } from './BabylTypes';

test('AdaptiveDprGuard starts at 1.25 and stays steady under 18ms', () => {
  const guard = new AdaptiveDprGuard();
  assert.equal(guard.dprCap, DPR_STEPS[0]);
  assert.equal(guard.dprCap, 1.25);

  let changed = false;
  for (let i = 0; i < FRAME_WINDOW_SIZE * 2; i++) {
    if (guard.recordFrame(16.0)) changed = true;
  }
  assert.equal(changed, false);
  assert.equal(guard.dprCap, 1.25);
});

test('AdaptiveDprGuard steps down 1.25 -> 1.0 -> 0.85 when avg exceeds 18ms and respects cooldown', () => {
  const guard = new AdaptiveDprGuard();
  const hotFrame = THERMAL_DOWN_THRESHOLD_MS + 2.5;

  // Fill window -> first step down to 1.0
  let stepCount = 0;
  for (let i = 0; i < FRAME_WINDOW_SIZE; i++) {
    if (guard.recordFrame(hotFrame)) stepCount++;
  }
  assert.equal(stepCount, 1);
  assert.equal(guard.dprCap, 1.0);

  // During 60-frame cooldown, DPR must not drop further
  for (let i = 0; i < 60; i++) {
    assert.equal(guard.recordFrame(hotFrame), false);
  }
  assert.equal(guard.dprCap, 1.0);

  // Next frame after cooldown drops to 0.85
  assert.equal(guard.recordFrame(hotFrame), true);
  assert.equal(guard.dprCap, 0.85);

  // Never steps below 0.85
  for (let i = 0; i < 200; i++) {
    assert.equal(guard.recordFrame(hotFrame), false);
  }
  assert.equal(guard.dprCap, 0.85);
});

test('AdaptiveDprGuard recovers back up when cool after hysteresis window', () => {
  const guard = new AdaptiveDprGuard();
  const hotFrame = THERMAL_DOWN_THRESHOLD_MS + 4.0;
  const coolFrame = THERMAL_UP_THRESHOLD_MS - 2.5;

  // Force down to 0.85
  for (let i = 0; i < FRAME_WINDOW_SIZE + 65; i++) {
    guard.recordFrame(hotFrame);
  }
  assert.equal(guard.dprCap, 0.85);

  // Wait for cooldown + flush rolling window with cool frames
  let recoveredToOne = false;
  for (let i = 0; i < 60 + FRAME_WINDOW_SIZE + COOL_RECOVERY_FRAMES + 10; i++) {
    if (guard.recordFrame(coolFrame)) {
      recoveredToOne = true;
      break;
    }
  }
  assert.equal(recoveredToOne, true);
  assert.equal(guard.dprCap, 1.0);

  // Second recovery back to 1.25 after cooldown + cool streak
  let recoveredToMax = false;
  for (let i = 0; i < 60 + COOL_RECOVERY_FRAMES + 10; i++) {
    if (guard.recordFrame(coolFrame)) {
      recoveredToMax = true;
      break;
    }
  }
  assert.equal(recoveredToMax, true);
  assert.equal(guard.dprCap, 1.25);

  // Reset restores cleanly
  guard.recordFrame(hotFrame);
  guard.reset();
  assert.equal(guard.dprCap, 1.25);
});

test('shouldSkipPlanarPass skips only when above y=12m and pitched above horizon', () => {
  assert.equal(PLANAR_SKIP_HEIGHT_Y, 12.0);
  assert.equal(shouldSkipPlanarPass(12.5, -0.05), true);
  assert.equal(shouldSkipPlanarPass(25.0, -0.3), true);
  assert.equal(shouldSkipPlanarPass(12.0, -0.2), false);
  assert.equal(shouldSkipPlanarPass(0.72, -0.2), false);
  assert.equal(shouldSkipPlanarPass(15.0, 0.0), false);
  assert.equal(shouldSkipPlanarPass(15.0, 0.25), false);
});

test('getTargetFovDeg locks base 56 deg with +3 Sprint/Dash, +3.5 Skim, +1 Mantle, +4 Glide and punch constants', () => {
  assert.equal(BASE_FOV_DEG, 56.0);
  assert.equal(SPRINT_FOV_BOOST_DEG, 3.0);
  assert.equal(SKIM_FOV_BOOST_DEG, 3.5);
  assert.equal(GLIDE_FOV_BOOST_DEG, 4.0);
  assert.equal(DASH_VAULT_FOV_PUNCH_DEG, -2.5);
  assert.equal(DASH_VAULT_FOV_PUNCH_SEC, 0.04);

  assert.equal(getTargetFovDeg('IDLE'), 56.0);
  assert.equal(getTargetFovDeg('RUN'), 56.0);
  assert.equal(getTargetFovDeg('JUMP'), 56.0);
  assert.equal(getTargetFovDeg('FALL'), 56.0);
  assert.equal(getTargetFovDeg('CLIMB'), 56.0);
  assert.equal(getTargetFovDeg('MANTLE'), 57.0);
  assert.equal(getTargetFovDeg('SPRINT'), 59.0);
  assert.equal(getTargetFovDeg('DASH'), 59.0);
  assert.equal(getTargetFovDeg('SKIM'), 59.5);
  assert.equal(getTargetFovDeg('GLIDE'), 60.0);
});

test('PlayerFSM enforces 120ms coyote time and 90ms visualY smoothing on < 0.85m steps', () => {
  assert.equal(COYOTE_TIME_SEC, 0.12);
  assert.equal(LEDGE_SMOOTH_WINDOW_SEC, 0.09);
  assert.equal(MAX_SMOOTH_STEP_HEIGHT, 0.85);

  const player = new PlayerFSM();
  const emptyLandmarks: LandmarkRecord[] = [];
  const idleInput = {
    moveX: 0,
    moveZ: 0,
    moveMag: 0,
    sprintHeld: false,
    dashPressed: false,
    jumpPressed: false,
    jumpHeld: false,
  };

  // Spawn on the deterministic flat stone causeway
  player.reset(3.59, 0.72, -37.14, Math.PI);
  // Seed visualY 0.5m lower to simulate stepping up a gentle causeway lip (< 0.85m)
  player.visualY = 0.22;

  player.step(0.016, idleInput, emptyLandmarks);
  const afterOneTick = player.visualY;
  assert.ok(afterOneTick > 0.22, 'visualY should move upward toward ground');
  assert.ok(afterOneTick < player.y, 'visualY should smooth instead of teleporting in one tick');

  // After ~90ms total, visualY should be nearly settled
  for (let i = 0; i < 5; i++) {
    player.step(0.016, idleInput, emptyLandmarks);
  }
  assert.ok(Math.abs(player.y - player.visualY) < 0.05, `expected visualY near y (${player.y}), got ${player.visualY}`);

  // Large vertical delta (>= 0.85m) snaps immediately
  player.visualY = player.y - 1.2;
  player.step(0.016, idleInput, emptyLandmarks);
  assert.equal(player.visualY, player.y);

  // consumeVaultedEvent returns true exactly once
  player.justVaulted = true;
  assert.equal(player.consumeVaultedEvent(), true);
  assert.equal(player.consumeVaultedEvent(), false);
});

test('InputManager left 40% joystick zone and 0.25s auto-sprint at >= 85% radius', () => {
  assert.equal(isInLeftJoystickZone(0, 390), true);
  assert.equal(isInLeftJoystickZone(156, 390), true); // exactly 40%
  assert.equal(isInLeftJoystickZone(157, 390), false);
  assert.equal(isInLeftJoystickZone(576, 1440), true);
  assert.equal(isInLeftJoystickZone(577, 1440), false);

  const input = new InputManager();
  assert.equal(AUTO_SPRINT_RADIUS, 0.85);
  assert.equal(AUTO_SPRINT_HOLD_SEC, 0.25);

  // Below 85% radius never triggers auto-sprint
  input.setVirtualJoystick(0, -0.82);
  input.updateVirtualAutoSprint(0.5);
  assert.equal(input.autoSprintActive, false);
  assert.equal(input.sprintHeld, false);

  // At >= 85% radius, requires 0.25s hold
  input.setVirtualJoystick(0, -0.9);
  input.updateVirtualAutoSprint(0.15);
  assert.equal(input.autoSprintActive, false);
  input.updateVirtualAutoSprint(0.12);
  assert.equal(input.autoSprintActive, true);
  assert.equal(input.sprintHeld, true);

  // Pulling below 0.8 cancels immediately
  input.setVirtualJoystick(0, -0.5);
  assert.equal(input.autoSprintActive, false);
  assert.equal(input.sprintHeld, false);

  // clearAll resets auto-sprint
  input.setVirtualJoystick(0, -0.95);
  input.updateVirtualAutoSprint(0.3);
  assert.equal(input.autoSprintActive, true);
  input.clearAll();
  assert.equal(input.autoSprintActive, false);
});
