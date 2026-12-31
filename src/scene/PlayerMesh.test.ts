import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DORMANT_RELIC_SOCKET_LOCAL,
  ENABLE_COMBAT_STANCE,
  HEAD_GLANCE_MAX_RAD,
  LANDING_DROP_MAX,
  TURN_BANK_MAX_RAD,
  WANDERER_BONE_COUNT,
  WANDERER_MAX_TRIANGLES,
  WANDERER_SCARF_QUADS,
  WANDERER_STRIDE_FLOATS,
  WandererBone,
  WandererRig,
  buildWandererGeometry,
  computeCombatAimSplit,
  hexToLinearRgb,
} from './PlayerMesh';
import type { PlayerState } from '../core/BabylTypes';

test('buildWandererGeometry stays under 2200 tris, ~1.9m stature, valid attributes and all 12 bones', () => {
  const geo = buildWandererGeometry();
  assert.ok(geo.triangleCount > 200, 'mesh should have substantial sculpted detail');
  assert.ok(
    geo.triangleCount < WANDERER_MAX_TRIANGLES,
    `triangleCount (${geo.triangleCount}) must be < ${WANDERER_MAX_TRIANGLES}`
  );
  assert.ok(geo.vertexCount < 65535);
  assert.equal(geo.vertices.length, geo.vertexCount * WANDERER_STRIDE_FLOATS);
  assert.equal(geo.indices.length, geo.triangleCount * 3);

  let minY = Infinity;
  let maxY = -Infinity;
  let hasScarfTip = false;
  let hasMantleWing = false;
  let scarfVertCount = 0;
  let gunVertCount = 0;
  const boneSeen = new Set<number>();

  for (let i = 0; i < geo.vertexCount; i++) {
    const o = i * WANDERER_STRIDE_FLOATS;
    const px = geo.vertices[o];
    const py = geo.vertices[o + 1];
    const pz = geo.vertices[o + 2];
    const nx = geo.vertices[o + 3];
    const ny = geo.vertices[o + 4];
    const nz = geo.vertices[o + 5];
    const cr = geo.vertices[o + 6];
    const cg = geo.vertices[o + 7];
    const cb = geo.vertices[o + 8];
    const boneIdx = geo.vertices[o + 9];
    const clothW = geo.vertices[o + 10];

    assert.ok(Number.isFinite(px) && Number.isFinite(py) && Number.isFinite(pz));
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;

    const nLen = Math.hypot(nx, ny, nz);
    assert.ok(Math.abs(nLen - 1.0) < 0.01, `non-unit normal len=${nLen} at vert ${i}`);

    assert.ok(cr >= 0 && cr <= 1 && cg >= 0 && cg <= 1 && cb >= 0 && cb <= 1);
    assert.ok(Number.isInteger(boneIdx) && boneIdx >= 0 && boneIdx < WANDERER_BONE_COUNT);
    boneSeen.add(boneIdx);

    if (clothW > 1.5) {
      gunVertCount++;
      assert.equal(boneIdx, WandererBone.RightForearm);
    } else if (clothW > 0.001) {
      scarfVertCount++;
      assert.equal(boneIdx, WandererBone.Torso);
      if (clothW >= 0.99) hasScarfTip = true;
    } else if (clothW < -0.001) {
      assert.equal(boneIdx, WandererBone.MantleWingSpread);
      if (clothW <= -0.95) hasMantleWing = true;
    }
  }

  // Balanced ~1.9m stature with boot soles anchored at y = 0.0
  assert.ok(Math.abs(minY - 0.0) < 0.01, `expected soles at y=0, got ${minY}`);
  assert.ok(maxY >= 1.85 && maxY <= 1.96, `expected ~1.90m height, got ${maxY}`);
  assert.equal(boneSeen.size, WANDERER_BONE_COUNT, 'all 12 bones must be bound to geometry');
  assert.ok(hasScarfTip, 'trailing scarf must reach clothWeight ~1.0 at tip');
  assert.ok(hasMantleWing, 'mantle wing must reach clothWeight ~-1.0 at outer tip');
  assert.ok(scarfVertCount >= WANDERER_SCARF_QUADS * 6, '14 double-sided scarf quads expected');
  assert.ok(gunVertCount > 30 && gunVertCount / 3 < 220, `Grease Gun tris (${gunVertCount / 3}) must be < 220`);
});

test('hexToLinearRgb maps #DCD8D0 rim highlight to expected linear albedo', () => {
  const rim = hexToLinearRgb('#DCD8D0');
  assert.ok(Math.abs(rim[0] - 0.715) < 0.02);
  assert.ok(Math.abs(rim[1] - 0.684) < 0.02);
  assert.ok(Math.abs(rim[2] - 0.627) < 0.02);

  const mask = hexToLinearRgb('#E2DDD2');
  const hood = hexToLinearRgb('#1E2229');
  assert.ok(mask[0] > hood[0] * 10, 'porcelain mask must strongly contrast charcoal hood');
});

test('WandererRig produces finite 12-bone transforms across all 8 states and opens mantle on GLIDE', () => {
  const rig = new WandererRig();
  assert.equal(rig.boneMatrices.length, WANDERER_BONE_COUNT * 16);

  // Rest-pose dormant right-shoulder socket matches exact literal (+0.35, +1.45, -0.25)
  assert.ok(Math.abs(rig.dormantSocketRigPos[0] - DORMANT_RELIC_SOCKET_LOCAL[0]) < 1e-4);
  assert.ok(Math.abs(rig.dormantSocketRigPos[1] - DORMANT_RELIC_SOCKET_LOCAL[1]) < 1e-4);
  assert.ok(Math.abs(rig.dormantSocketRigPos[2] - DORMANT_RELIC_SOCKET_LOCAL[2]) < 1e-4);

  const states: PlayerState[] = ['IDLE', 'RUN', 'SPRINT', 'DASH', 'SKIM', 'SLIDE', 'MANTLE', 'JUMP', 'FALL', 'GLIDE', 'CLIMB'];
  let t = 0;
  for (const st of states) {
    for (let k = 0; k < 24; k++) {
      t += 0.016;
      const speed = st === 'DASH' ? 22 : st === 'SPRINT' ? 13.5 : st === 'RUN' ? 8 : st === 'GLIDE' ? 12 : 0;
      const vy = st === 'JUMP' ? 8 : st === 'FALL' ? -6 : st === 'GLIDE' ? -2.5 : st === 'CLIMB' ? 4.5 : 0;
      rig.updatePose(0.016, st, speed, vy, t * 8.0, t);
    }
    for (let i = 0; i < rig.boneMatrices.length; i++) {
      assert.ok(Number.isFinite(rig.boneMatrices[i]), `non-finite matrix entry at ${i} in state ${st}`);
    }
    if (st === 'GLIDE') {
      assert.ok(rig.wingSpread > 0.9, `expected mantle delta wing spread > 0.9 in GLIDE, got ${rig.wingSpread}`);
    }
  }

  // Returning to IDLE smoothly folds wings back down
  for (let k = 0; k < 45; k++) {
    t += 0.016;
    rig.updatePose(0.016, 'IDLE', 0, 0, 0, t);
  }
  assert.ok(rig.wingSpread < 0.08, `expected mantle folded in IDLE, got ${rig.wingSpread}`);

  // Dormant socket stays finite and tracks Torso forward pitch during DASH
  rig.reset();
  for (let k = 0; k < 20; k++) {
    rig.updatePose(0.016, 'DASH', 24, 0, 0, k * 0.016);
  }
  assert.ok(Number.isFinite(rig.dormantSocketRigPos[0]));
  assert.ok(Number.isFinite(rig.dormantSocketRigPos[1]));
  assert.ok(Number.isFinite(rig.dormantSocketRigPos[2]));
  assert.ok(
    Math.abs(rig.dormantSocketRigPos[2] - DORMANT_RELIC_SOCKET_LOCAL[2]) > 0.05,
    'dormant shoulder socket should follow torso pitch during DASH lunge'
  );
});

test('WandererRig abducts arms outward, keeps DASH boots grounded, and drapes scarf naturally', () => {
  const geo = buildWandererGeometry();
  const rig = new WandererRig();

  const xform = (mats: Float32Array, bone: number, x: number, y: number, z: number) => {
    const o = bone * 16;
    return [
      mats[o + 0] * x + mats[o + 4] * y + mats[o + 8] * z + mats[o + 12],
      mats[o + 1] * x + mats[o + 5] * y + mats[o + 9] * z + mats[o + 13],
      mats[o + 2] * x + mats[o + 6] * y + mats[o + 10] * z + mats[o + 14],
    ];
  };

  // Rest-pose scarf hangs downward cleanly behind the mantle ridge (never a 1.5m horizontal rod)
  let scarfMinZ = Infinity;
  let scarfMaxZ = -Infinity;
  let scarfTipY = Infinity;
  for (let i = 0; i < geo.vertexCount; i++) {
    const o = i * WANDERER_STRIDE_FLOATS;
    const cw = geo.vertices[o + 10];
    if (cw > 0.001 && cw < 1.25) {
      scarfMinZ = Math.min(scarfMinZ, geo.vertices[o + 2]);
      scarfMaxZ = Math.max(scarfMaxZ, geo.vertices[o + 2]);
      if (cw >= 0.99) scarfTipY = Math.min(scarfTipY, geo.vertices[o + 1]);
    }
  }
  assert.ok(scarfMaxZ <= -0.17, `scarf must clear back collar, maxZ=${scarfMaxZ}`);
  assert.ok(scarfMinZ >= -0.50, `rest scarf must drape down instead of sticking far back, minZ=${scarfMinZ}`);
  assert.ok(scarfTipY <= 0.65, `rest scarf tip should hang below waist, got y=${scarfTipY}`);

  // Verify outward arm abduction across states (left = +X, right = -X)
  for (const st of ['IDLE', 'JUMP', 'FALL', 'GLIDE', 'DASH'] as const) {
    rig.reset();
    for (let k = 0; k < 45; k++) {
      const sp = st === 'DASH' ? 24 : st === 'GLIDE' ? 12.6 : 0;
      const vy = st === 'JUMP' ? 10 : st === 'FALL' ? -8 : st === 'GLIDE' ? -2.5 : 0;
      rig.updatePose(0.016, st, sp, vy, 0, k * 0.016);
    }
    const m = rig.boneMatrices;
    const elbowL = xform(m, WandererBone.LeftUpperArm, 0.225, 1.12, 0.01);
    const elbowR = xform(m, WandererBone.RightUpperArm, -0.225, 1.12, 0.01);
    const handL = xform(m, WandererBone.LeftForearm, 0.234, 0.84, 0);
    const handR = xform(m, WandererBone.RightForearm, -0.234, 0.84, 0);

    assert.ok(elbowL[0] > 0.20, `${st}: Left elbow must stay outward (+X), got ${elbowL[0]}`);
    assert.ok(elbowR[0] < -0.20, `${st}: Right elbow must stay outward (-X), got ${elbowR[0]}`);
    assert.ok(handL[0] > 0.22, `${st}: Left hand must stay outward (+X), got ${handL[0]}`);
    assert.ok(handR[0] < -0.22, `${st}: Right hand must stay outward (-X), got ${handR[0]}`);

    if (st === 'GLIDE') {
      assert.ok(handL[0] > 0.55 && handR[0] < -0.55, `GLIDE arms should spread wide, got L=${handL[0]} R=${handR[0]}`);
      let maxScarfY = -Infinity;
      for (let i = 0; i < geo.vertexCount; i++) {
        const o = i * WANDERER_STRIDE_FLOATS;
        const cw = geo.vertices[o + 10];
        if (cw > 0.99 && cw < 1.25) {
          const p = xform(m, WandererBone.Torso, geo.vertices[o], geo.vertices[o + 1], geo.vertices[o + 2]);
          maxScarfY = Math.max(maxScarfY, p[1]);
        }
      }
      assert.ok(maxScarfY < 1.80, `GLIDE pre-cloth scarf tip should stay below hood top, got ${maxScarfY}`);
    }

    if (st === 'DASH') {
      let minBootY = Infinity;
      for (let i = 0; i < geo.vertexCount; i++) {
        const o = i * WANDERER_STRIDE_FLOATS;
        const b = geo.vertices[o + 9];
        if (b !== WandererBone.LeftShin && b !== WandererBone.RightShin) continue;
        const p = xform(m, b, geo.vertices[o], geo.vertices[o + 1], geo.vertices[o + 2]);
        minBootY = Math.min(minBootY, p[1]);
      }
      assert.ok(minBootY >= -0.025, `DASH boots must not sink deeply below ground, got ${minBootY}`);
    }
  }
});

test('WandererRig split-body physicality: landing spring, banking clamp, 2-foot slope, head glance, active COMBAT_AIM', () => {
  const rig = new WandererRig();
  assert.equal(ENABLE_COMBAT_STANCE, true, 'combat stance is unvaulted for Plan 6');

  // Landing compression spring peaks <= LANDING_DROP_MAX and settles back near 0
  rig.triggerLandingImpulse(12.0);
  let peakDrop = 0;
  for (let i = 0; i < 45; i++) {
    rig.updatePose(0.016, 'IDLE', 0, 0, 0, i * 0.016);
    if (rig.landingDrop > peakDrop) peakDrop = rig.landingDrop;
  }
  assert.ok(peakDrop > 0.12 && peakDrop <= LANDING_DROP_MAX, `unexpected peakDrop=${peakDrop}`);
  assert.ok(rig.landingDrop < 0.04, `spring should settle cleanly, got ${rig.landingDrop}`);

  // Centripetal turn banking clamps strictly to ±0.28 rad
  for (let i = 0; i < 45; i++) {
    rig.updatePose(0.016, 'SPRINT', 13.8, 0, i * 0.2, i * 0.016, undefined, { turnRate: 9.0 });
  }
  assert.ok(rig.bankRoll > 0.20 && rig.bankRoll <= TURN_BANK_MAX_RAD + 1e-4, `bankRoll=${rig.bankRoll}`);

  // Environmental head glance clamps strictly to ±35°
  rig.updatePose(0.016, 'IDLE', 0, 0, 0, 1.0, undefined, { headGlanceYaw: Math.PI * 0.9 });
  assert.ok(Math.abs(rig.appliedHeadGlanceYaw - HEAD_GLANCE_MAX_RAD) < 1e-4);

  // 2-foot slope alignment lowers pelvis without producing NaNs
  rig.reset();
  for (let i = 0; i < 30; i++) {
    rig.updatePose(0.016, 'IDLE', 0, 0, 0, i * 0.016, undefined, {
      footHeightL: 0.30,
      footHeightR: -0.10,
      groundY: 0.10,
      upperBodyMode: 'CARRY_RELIC',
    });
  }
  assert.ok(rig.boneMatrices[13] < -0.1, 'Pelvis Y translation should drop on uneven slope');
  for (let i = 0; i < rig.boneMatrices.length; i++) {
    assert.ok(Number.isFinite(rig.boneMatrices[i]));
  }

  // Dormant COMBAT_AIM pure split helper: 25% pelvis counter-twist / 75% torso twist + ±155° hysteresis
  const mid = computeCombatAimSplit(0.8, 1);
  assert.ok(Math.abs(mid.pelvisYaw - -0.2) < 1e-4);
  assert.ok(Math.abs(mid.torsoYaw - 0.6) < 1e-4);
  assert.equal(mid.flipSide, 1);

  const flip = computeCombatAimSplit((170 * Math.PI) / 180, 1);
  assert.equal(flip.flipSide, -1, 'exceeding +155° must flip shoulder side');

  // Active COMBAT_AIM aims Grease Gun muzzle forward (+Z) and stays finite during reload
  rig.reset();
  for (let k = 0; k < 30; k++) {
    rig.updatePose(0.016, 'RUN', 8.0, 0, k * 0.15, k * 0.016, undefined, {
      upperBodyMode: 'COMBAT_AIM',
      aimYaw: 0.4,
      moveYaw: 0.0,
      aimPitch: 0.15,
      recoilKick: 0.5,
      isReloading: k > 15,
      reloadProgress: (k - 15) / 15,
    });
  }
  assert.ok(rig.muzzleRigPos[2] > 0.25, `COMBAT_AIM muzzle should project forward (+Z), got z=${rig.muzzleRigPos[2]}`);
  assert.ok(Number.isFinite(rig.muzzleRigPos[0]) && Number.isFinite(rig.muzzleRigPos[1]));
});

test('WandererRig camera-follow head/spine split, back-orbit falloff, stride lock, and 2-axis bone 11 inertia', () => {
  const rig = new WandererRig();

  // Idle camera-follow within ±1.05 rad yaw and [-0.55, +0.65] rad pitch
  for (let i = 0; i < 60; i++) {
    rig.updatePose(1 / 60, 'IDLE', 0, 0, 0, i / 60, undefined, {
      moveYaw: 0,
      camYaw: 0.9,
      camPitch: 0.9, // clamped to +0.65
    });
  }
  assert.ok(Math.abs(rig.camFollowYaw - 0.9) < 0.03, `camFollowYaw=${rig.camFollowYaw}`);
  assert.ok(Math.abs(rig.camFollowPitch - 0.65) < 0.03, `camFollowPitch clamped=${rig.camFollowPitch}`);

  // Orbit behind front face (|relYaw| > 2.05 rad) -> smoothstep relaxes head back toward 0 (no owl-neck snap)
  for (let i = 0; i < 80; i++) {
    rig.updatePose(1 / 60, 'IDLE', 0, 0, 0, i / 60, undefined, {
      moveYaw: 0,
      camYaw: 2.5,
      camPitch: 0.4,
    });
  }
  assert.ok(Math.abs(rig.camFollowYaw) < 0.05, `front orbit must relax head yaw, got ${rig.camFollowYaw}`);
  assert.ok(Math.abs(rig.camFollowPitch) < 0.05, `front orbit must relax head pitch, got ${rig.camFollowPitch}`);

  // Accel pitch lean & 2-axis mantle roll stay finite and react to lateral accel
  rig.reset();
  for (let i = 0; i < 40; i++) {
    rig.updatePose(1 / 60, 'SPRINT', 13.8, 0, i * 0.25, i / 60, undefined, {
      moveYaw: 0,
      camYaw: 0.5,
      accelForward: 35,
      accelRight: 28,
      turnRate: 1.5,
    });
  }
  assert.ok(rig.accelLean > 0.12, `expected forward accel lean, got ${rig.accelLean}`);
  assert.ok(Math.abs(rig.bankRoll) > 0.12 && Math.abs(rig.bankRoll) <= TURN_BANK_MAX_RAD + 1e-4);
  for (let i = 0; i < rig.boneMatrices.length; i++) {
    assert.ok(Number.isFinite(rig.boneMatrices[i]));
  }
});

