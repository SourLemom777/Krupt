/**
 * Articulated low-poly Wanderer Silhouette (< 2,200 triangles) rendered in 1 single draw call.
 *
 * 12-bone hierarchical GPU rig (uBones[12], pre-allocated Float32Array(12 * 16)):
 *   0: Pelvis
 *   1: Torso (hosts dormant right-shoulder relic socket [+0.35, +1.45, -0.25])
 *   2: Head (hood #1E2229 + featureless porcelain-chalk oval mask #E2DDD2)
 *   3: LeftUpperArm     4: RightUpperArm
 *   5: LeftForearm      6: RightForearm
 *   7: LeftThigh        8: RightThigh
 *   9: LeftShin        10: RightShin
 *  11: MantleWingSpread (drives symmetric delta-wing unfolding during GLIDE)
 *
 * Interleaved vertex layout (stride = 11 floats = 44 bytes):
 *   loc 0: aPosition    (vec3,  offset  0) — character rest-space (+Z forward, +Y up, soles y = 0)
 *   loc 1: aNormal      (vec3,  offset 12) — crisp faceted outward normals
 *   loc 2: aColor       (vec3,  offset 24) — linear RGB material color baked from sRGB hex
 *   loc 3: aBoneIndex   (float, offset 36) — integer bone index 0..11
 *   loc 4: aClothWeight (float, offset 40) — 0 rigid | >0 trailing scarf (0..1) | <0 mantle wing (-1..0)
 *
 * Zero per-frame heap allocations. Pure geometry builder & pose solver decoupled from WebGL
 * so unit tests run directly inside Node.
 */

import type { DisposableResource, PlayerState } from '../core/BabylTypes';
import { createMat4, damp, multiplyMat4, setIdentity } from '../core/math';

export const WANDERER_BONE_COUNT = 12;
export const WANDERER_STRIDE_FLOATS = 11;
export const WANDERER_STRIDE_BYTES = WANDERER_STRIDE_FLOATS * 4;
export const WANDERER_MAX_TRIANGLES = 2200;
export const WANDERER_SCARF_QUADS = 14;

/** Exact bone index enum matching uBones[12] in PLAYER_VERTEX_SHADER. */
export const enum WandererBone {
  Pelvis = 0,
  Torso = 1,
  Head = 2,
  LeftUpperArm = 3,
  RightUpperArm = 4,
  LeftForearm = 5,
  RightForearm = 6,
  LeftThigh = 7,
  RightThigh = 8,
  LeftShin = 9,
  RightShin = 10,
  MantleWingSpread = 11,
}

/** Dormant right-shoulder relic socket offset in torso rest space (ready for Stage 3B). */
export const DORMANT_RELIC_SOCKET_LOCAL: readonly [number, number, number] = [0.35, 1.45, -0.25];

/** Split-body upper-body overlay mode (combat stance active in Plan 6). */
export type UpperBodyMode = 'LOCOMOTION' | 'CARRY_RELIC' | 'COMBAT_AIM';
export const ENABLE_COMBAT_STANCE = true;

/** Maximum environmental head glance offset (±35° in radians). */
export const HEAD_GLANCE_MAX_RAD = (35 * Math.PI) / 180;
/** Maximum lateral foot height delta handled by analytical 2-foot slope alignment. */
export const FOOT_SLOPE_MAX_DELTA = 0.45;
/** Landing compression spring tuning (critically damped: c ≈ 2 * sqrt(k) = 27.57). */
export const LANDING_SPRING_STIFFNESS = 190.0;
export const LANDING_SPRING_DAMPING = 27.5;
export const LANDING_DROP_MAX = 0.32;
/** Centripetal turn banking clamp (±16° in radians). */
export const TURN_BANK_MAX_RAD = (16 * Math.PI) / 180;
/** Shoulder-flip hysteresis threshold (±155°) for dormant COMBAT_AIM. */
export const COMBAT_FLIP_THRESHOLD_RAD = (155 * Math.PI) / 180;

/** Camera-following head & spine tuning (zero owl-neck snapping on front orbit). */
export const CAM_FOLLOW_YAW_MAX_RAD = 1.05;
export const CAM_FOLLOW_PITCH_MIN_RAD = -0.55;
export const CAM_FOLLOW_PITCH_MAX_RAD = 0.65;
export const CAM_FOLLOW_BACK_START_RAD = 1.35;
export const CAM_FOLLOW_BACK_END_RAD = 2.05;
export const CAM_FOLLOW_DAMP_RATE = 12.0;

/** Locked stride length (meters per half-cycle step -> preserves exact AudioManager step triggers). */
export const STRIDE_LEN_METERS = 2.75;
/** Calm 0.25 Hz idle breathing angular frequency (2π * 0.25 = π/2 rad/s). */
export const IDLE_BREATH_OMEGA = Math.PI * 0.5;
/** Acceleration forward/brake pitch lean clamps (radians). */
export const ACCEL_LEAN_MAX_FORWARD = 0.24;
export const ACCEL_LEAN_MAX_BRAKE = -0.2;

/** Pure smoothstep interpolation clamped to [0, 1]. */
export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/** Advances stridePhase strictly from horizSpeed / strideLen (half-cycle = PI). */
export function advanceStridePhase(currentPhase: number, horizSpeed: number, dt: number): number {
  if (horizSpeed < 0.15 || dt <= 0) return currentPhase;
  return currentPhase + (horizSpeed / STRIDE_LEN_METERS) * Math.PI * dt;
}

/** Zero-allocation optional per-frame pose extras (caller reuses a single struct). */
export interface WandererPoseExtras {
  upperBodyMode?: UpperBodyMode;
  /** World-space aim yaw (used only when COMBAT_AIM is explicitly enabled). */
  aimYaw?: number;
  /** World-space travel facing yaw. */
  moveYaw?: number;
  /** Active camera forward world yaw (atan2(fwdX, fwdZ)) for head/spine follow. */
  camYaw?: number;
  /** Active camera forward pitch in radians (+ looking down, - looking up). */
  camPitch?: number;
  /** Angular turn rate (rad/s) for centripetal banking. */
  turnRate?: number;
  /** Character-local forward acceleration (m/s^2, + accel, - brake) for lean & cloth lag. */
  accelForward?: number;
  /** Character-local lateral acceleration (m/s^2) for 2-axis mantle/scarf inertia. */
  accelRight?: number;
  /** Glide pitch angle in degrees (-18 dive .. +12 flare). */
  glidePitchDeg?: number;
  /** Exhaustion lockout active (droops scarf/mantle & head slightly). */
  exhausted?: boolean;
  /** Quiet walk active (gentle low-profile stride & eligible for 2-foot slope alignment). */
  quietWalk?: boolean;
  /** World height under left foot (used in IDLE & quiet walk). */
  footHeightL?: number;
  /** World height under right foot (used in IDLE & quiet walk). */
  footHeightR?: number;
  /** World ground height at player center. */
  groundY?: number;
  /** Relative yaw toward highest-priority stimulus within 30m (clamped to ±35°). */
  headGlanceYaw?: number;
  /** Manual/camera weapon elevation pitch in radians (+ aims upward). */
  aimPitch?: number;
  /** Recoil spring kick (0..1) applied to firing shoulder & wrist. */
  recoilKick?: number;
  /** True while player is manually reloading stick magazine (1.6s cycle). */
  isReloading?: boolean;
  /** Normalized 0..1 reload animation progress. */
  reloadProgress?: number;
  /** True during The Unraveling knee-crawl stance (0.55x walk). */
  isKneeCrawl?: boolean;
}

/** Pure angle wrap into [-PI, PI]. */
export function wrapAnglePi(rad: number): number {
  let a = rad % (Math.PI * 2);
  if (a > Math.PI) a -= Math.PI * 2;
  if (a < -Math.PI) a += Math.PI * 2;
  return a;
}

/** Pure split-body combat twist helper: 25% pelvis counter-twist / 75% torso twist with ±155° hysteresis. */
export function computeCombatAimSplit(
  deltaYaw: number,
  prevFlipSide: 1 | -1
): { pelvisYaw: number; torsoYaw: number; flipSide: 1 | -1 } {
  const wrapped = wrapAnglePi(deltaYaw);
  let flipSide: 1 | -1 = prevFlipSide;
  if (wrapped > COMBAT_FLIP_THRESHOLD_RAD) {
    flipSide = -1;
  } else if (wrapped < -COMBAT_FLIP_THRESHOLD_RAD) {
    flipSide = 1;
  } else if (Math.abs(wrapped) < COMBAT_FLIP_THRESHOLD_RAD * 0.65) {
    flipSide = 1;
  }
  const adjusted = flipSide === -1 ? wrapAnglePi(wrapped + Math.PI) : wrapped;
  return {
    pelvisYaw: -adjusted * 0.25,
    torsoYaw: adjusted * 0.75,
    flipSide,
  };
}

/** Palette hex -> linear RGB conversion (matches engine's RGBA16F linear + ACES pipeline). */
function srgbChannelToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function hexToLinearRgb(hex: string): [number, number, number] {
  const clean = hex.startsWith('#') ? hex.slice(1) : hex;
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return [srgbChannelToLinear(r), srgbChannelToLinear(g), srgbChannelToLinear(b)];
}

export const WANDERER_PALETTE = {
  mask: hexToLinearRgb('#E2DDD2'),
  hood: hexToLinearRgb('#1E2229'),
  tunic: hexToLinearRgb('#1A1E24'),
  mantle: hexToLinearRgb('#5A5650'),
  mantleShade: hexToLinearRgb('#48443F'),
  rustHem: hexToLinearRgb('#8C3B2B'),
  limbs: hexToLinearRgb('#252930'),
  boots: hexToLinearRgb('#191C21'),
  scarf: hexToLinearRgb('#CFC9BE'),
} as const;

type Vec3 = readonly [number, number, number];

// Hierarchical rest-pose pivots (~1.90m balanced traveler stature, soles at y = 0.0)
const BONE_PARENT: readonly number[] = [
  -1, // 0 Pelvis
  0,  // 1 Torso
  1,  // 2 Head
  1,  // 3 LeftUpperArm
  1,  // 4 RightUpperArm
  3,  // 5 LeftForearm
  4,  // 6 RightForearm
  0,  // 7 LeftThigh
  0,  // 8 RightThigh
  7,  // 9 LeftShin
  8,  // 10 RightShin
  1,  // 11 MantleWingSpread
];

const BONE_PIVOT: readonly Vec3[] = [
  [0.0, 0.94, 0.0],     // 0 Pelvis
  [0.0, 1.00, 0.0],     // 1 Torso
  [0.0, 1.54, 0.0],     // 2 Head
  [0.205, 1.40, 0.0],   // 3 LeftUpperArm (+X)
  [-0.205, 1.40, 0.0],  // 4 RightUpperArm (-X)
  [0.225, 1.12, 0.01],  // 5 LeftForearm
  [-0.225, 1.12, 0.01], // 6 RightForearm
  [0.108, 0.90, 0.0],   // 7 LeftThigh
  [-0.108, 0.90, 0.0],  // 8 RightThigh
  [0.108, 0.48, 0.01],  // 9 LeftShin
  [-0.108, 0.48, 0.01], // 10 RightShin
  [0.0, 1.48, -0.02],   // 11 MantleWingSpread (collar ridge hinge)
];

export interface WandererGeometryData {
  vertices: Float32Array;
  indices: Uint16Array;
  vertexCount: number;
  triangleCount: number;
}

class WandererMeshBuilder {
  private readonly verts: number[] = [];
  private readonly idx: number[] = [];

  private pushVert(
    px: number,
    py: number,
    pz: number,
    nx: number,
    ny: number,
    nz: number,
    color: Vec3,
    boneIndex: number,
    clothWeight: number
  ): number {
    const id = this.verts.length / WANDERER_STRIDE_FLOATS;
    const len = Math.hypot(nx, ny, nz) || 1.0;
    this.verts.push(
      px,
      py,
      pz,
      nx / len,
      ny / len,
      nz / len,
      color[0],
      color[1],
      color[2],
      boneIndex,
      clothWeight
    );
    return id;
  }

  private pushTriFlat(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    color: Vec3,
    boneIndex: number,
    clothWeightA = 0,
    clothWeightB = clothWeightA,
    clothWeightC = clothWeightA
  ): void {
    const ux = b[0] - a[0];
    const uy = b[1] - a[1];
    const uz = b[2] - a[2];
    const vx = c[0] - a[0];
    const vy = c[1] - a[1];
    const vz = c[2] - a[2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    const i0 = this.pushVert(a[0], a[1], a[2], nx, ny, nz, color, boneIndex, clothWeightA);
    const i1 = this.pushVert(b[0], b[1], b[2], nx, ny, nz, color, boneIndex, clothWeightB);
    const i2 = this.pushVert(c[0], c[1], c[2], nx, ny, nz, color, boneIndex, clothWeightC);
    this.idx.push(i0, i1, i2);
  }

  private pushQuadFlat(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
    color: Vec3,
    boneIndex: number,
    wa = 0,
    wb = wa,
    wc = wa,
    wd = wa
  ): void {
    this.pushTriFlat(a, b, c, color, boneIndex, wa, wb, wc);
    this.pushTriFlat(a, c, d, color, boneIndex, wa, wc, wd);
  }

  /** Thick double-sided faceted quad (keeps hardware gl.BACK culling enabled). */
  private pushDoubleQuad(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
    colorFront: Vec3,
    colorBack: Vec3,
    boneIndex: number,
    wa: number,
    wb: number,
    wc: number,
    wd: number,
    thickness = 0.008
  ): void {
    const ux = b[0] - a[0];
    const uy = b[1] - a[1];
    const uz = b[2] - a[2];
    const vx = c[0] - a[0];
    const vy = c[1] - a[1];
    const vz = c[2] - a[2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1.0;
    nx = (nx / len) * (thickness * 0.5);
    ny = (ny / len) * (thickness * 0.5);
    nz = (nz / len) * (thickness * 0.5);

    const af: Vec3 = [a[0] + nx, a[1] + ny, a[2] + nz];
    const bf: Vec3 = [b[0] + nx, b[1] + ny, b[2] + nz];
    const cf: Vec3 = [c[0] + nx, c[1] + ny, c[2] + nz];
    const df: Vec3 = [d[0] + nx, d[1] + ny, d[2] + nz];
    this.pushQuadFlat(af, bf, cf, df, colorFront, boneIndex, wa, wb, wc, wd);

    const ab: Vec3 = [a[0] - nx, a[1] - ny, a[2] - nz];
    const bb: Vec3 = [b[0] - nx, b[1] - ny, b[2] - nz];
    const cb: Vec3 = [c[0] - nx, c[1] - ny, c[2] - nz];
    const db: Vec3 = [d[0] - nx, d[1] - ny, d[2] - nz];
    this.pushQuadFlat(ab, db, cb, bb, colorBack, boneIndex, wa, wd, wc, wb);
  }

  /** Faceted tapered vertical prism (outward CCW winding). */
  addTaperedTube(
    rings: ReadonlyArray<{
      y: number;
      rx: number;
      rz: number;
      cx?: number;
      cz?: number;
      color?: Vec3;
      clothWeight?: number;
    }>,
    segs: number,
    defaultColor: Vec3,
    boneIndex: number,
    capBottom = true,
    capTop = true
  ): void {
    const ringPts: Vec3[][] = [];
    for (let ri = 0; ri < rings.length; ri++) {
      const r = rings[ri];
      const cx = r.cx ?? 0;
      const cz = r.cz ?? 0;
      const pts: Vec3[] = [];
      for (let si = 0; si < segs; si++) {
        const th = (si / segs) * Math.PI * 2.0;
        pts.push([cx + Math.sin(th) * r.rx, r.y, cz + Math.cos(th) * r.rz]);
      }
      ringPts.push(pts);
    }

    for (let ri = 0; ri < rings.length - 1; ri++) {
      const col = rings[ri].color ?? defaultColor;
      const w0 = rings[ri].clothWeight ?? 0;
      const w1 = rings[ri + 1].clothWeight ?? 0;
      const r0 = ringPts[ri];
      const r1 = ringPts[ri + 1];
      for (let si = 0; si < segs; si++) {
        const sn = (si + 1) % segs;
        this.pushQuadFlat(r0[si], r0[sn], r1[sn], r1[si], col, boneIndex, w0, w0, w1, w1);
      }
    }

    if (capBottom && rings.length > 0) {
      const r0 = rings[0];
      const c: Vec3 = [r0.cx ?? 0, r0.y, r0.cz ?? 0];
      const pts = ringPts[0];
      const col = r0.color ?? defaultColor;
      const w = r0.clothWeight ?? 0;
      for (let si = 0; si < segs; si++) {
        const sn = (si + 1) % segs;
        this.pushTriFlat(c, pts[sn], pts[si], col, boneIndex, w);
      }
    }

    if (capTop && rings.length > 0) {
      const rt = rings[rings.length - 1];
      const c: Vec3 = [rt.cx ?? 0, rt.y, rt.cz ?? 0];
      const pts = ringPts[ringPts.length - 1];
      const col = rt.color ?? defaultColor;
      const w = rt.clothWeight ?? 0;
      for (let si = 0; si < segs; si++) {
        const sn = (si + 1) % segs;
        this.pushTriFlat(c, pts[si], pts[sn], col, boneIndex, w);
      }
    }
  }

  addBox(
    cx: number,
    cy: number,
    cz: number,
    sx: number,
    sy: number,
    sz: number,
    color: Vec3,
    boneIndex: number,
    clothWeight = 0
  ): void {
    const hx = sx * 0.5;
    const hy = sy * 0.5;
    const hz = sz * 0.5;
    const p000: Vec3 = [cx - hx, cy - hy, cz - hz];
    const p100: Vec3 = [cx + hx, cy - hy, cz - hz];
    const p101: Vec3 = [cx + hx, cy - hy, cz + hz];
    const p001: Vec3 = [cx - hx, cy - hy, cz + hz];
    const p010: Vec3 = [cx - hx, cy + hy, cz - hz];
    const p110: Vec3 = [cx + hx, cy + hy, cz - hz];
    const p111: Vec3 = [cx + hx, cy + hy, cz + hz];
    const p011: Vec3 = [cx - hx, cy + hy, cz + hz];

    // Outward CCW faces
    this.pushQuadFlat(p001, p101, p111, p011, color, boneIndex, clothWeight); // +Z front
    this.pushQuadFlat(p100, p000, p010, p110, color, boneIndex, clothWeight); // -Z back
    this.pushQuadFlat(p101, p100, p110, p111, color, boneIndex, clothWeight); // +X left
    this.pushQuadFlat(p000, p001, p011, p010, color, boneIndex, clothWeight); // -X right
    this.pushQuadFlat(p011, p111, p110, p010, color, boneIndex, clothWeight); // +Y top
    this.pushQuadFlat(p000, p100, p101, p001, color, boneIndex, clothWeight); // -Y bottom
  }

  /** Split geometric poncho/mantle draped cleanly over shoulders (bone 11, negative aClothWeight). */
  addMantleWingPanel(side: 1 | -1): void {
    // 4 wraparound columns (chest front -> shoulder ridge -> outer drape -> rear edge)
    // x 4 vertical rows (collar -> upper drape -> lower mantle -> oxidized-rust hem accent)
    const ys = [1.485, 1.32, 1.05, 0.97];
    const grid: Vec3[][] = [
      // Row 0: fitted collar wrapping neck & top of shoulders
      [
        [side * 0.045, ys[0], 0.145],
        [side * 0.175, ys[0] - 0.02, 0.095],
        [side * 0.235, ys[0] - 0.045, -0.035],
        [side * 0.155, ys[0] - 0.025, -0.155],
      ],
      // Row 1: broad sculpted shoulder mantle covering upper arms completely
      [
        [side * 0.065, ys[1], 0.195],
        [side * 0.245, ys[1] - 0.025, 0.13],
        [side * 0.305, ys[1] - 0.04, -0.04],
        [side * 0.235, ys[1] - 0.02, -0.195],
      ],
      // Row 2: tapered traveler poncho drape above rust hem
      [
        [side * 0.11, ys[2] + 0.02, 0.215],
        [side * 0.305, ys[2], 0.14],
        [side * 0.39, ys[2] - 0.025, -0.055],
        [side * 0.315, ys[2] - 0.015, -0.24],
      ],
      // Row 3: oxidized-rust hem strip (#8C3B2B)
      [
        [side * 0.12, ys[3] + 0.025, 0.222],
        [side * 0.33, ys[3], 0.145],
        [side * 0.425, ys[3] - 0.03, -0.062],
        [side * 0.34, ys[3] - 0.02, -0.26],
      ],
    ];

    // Normalize negative cloth weights: -0.05 near collar -> -1.0 at outer wing/hem tip
    const weightOf = (colIdx: number, rowIdx: number): number => {
      const span = colIdx === 2 ? 1.0 : colIdx === 1 || colIdx === 3 ? 0.65 : 0.28;
      const drop = rowIdx / 3;
      const mag = Math.min(1.0, Math.max(0.06, span * 0.62 + drop * 0.38));
      return -mag;
    };

    for (let r = 0; r < 3; r++) {
      const isHem = r === 2;
      const colOuter = isHem ? WANDERER_PALETTE.rustHem : WANDERER_PALETTE.mantle;
      const colInner = isHem ? WANDERER_PALETTE.rustHem : WANDERER_PALETTE.mantleShade;
      for (let c = 0; c < 3; c++) {
        const p00 = grid[r][c];
        const p01 = grid[r][c + 1];
        const p11 = grid[r + 1][c + 1];
        const p10 = grid[r + 1][c];
        const w00 = weightOf(c, r);
        const w01 = weightOf(c + 1, r);
        const w11 = weightOf(c + 1, r + 1);
        const w10 = weightOf(c, r + 1);
        if (side === 1) {
          this.pushDoubleQuad(p00, p10, p11, p01, colOuter, colInner, WandererBone.MantleWingSpread, w00, w10, w11, w01, 0.014);
        } else {
          this.pushDoubleQuad(p00, p01, p11, p10, colOuter, colInner, WandererBone.MantleWingSpread, w00, w01, w11, w10, 0.014);
        }
      }
    }

    // Center-back cowl drape connecting left & right halves seamlessly at spine (x = 0)
    const spine: Vec3[] = [
      [0.0, ys[0] - 0.015, -0.16],
      [0.0, ys[1] - 0.01, -0.205],
      [0.0, ys[2] - 0.005, -0.255],
      [0.0, ys[3] - 0.01, -0.275],
    ];
    for (let r = 0; r < 3; r++) {
      const isHem = r === 2;
      const colOuter = isHem ? WANDERER_PALETTE.rustHem : WANDERER_PALETTE.mantle;
      const colInner = isHem ? WANDERER_PALETTE.rustHem : WANDERER_PALETTE.mantleShade;
      const ws0 = -Math.max(0.05, (r / 3) * 0.42);
      const ws1 = -Math.max(0.05, ((r + 1) / 3) * 0.42);
      const we0 = weightOf(3, r);
      const we1 = weightOf(3, r + 1);
      const e0 = grid[r][3];
      const e1 = grid[r + 1][3];
      if (side === 1) {
        this.pushDoubleQuad(e0, e1, spine[r + 1], spine[r], colOuter, colInner, WandererBone.MantleWingSpread, we0, we1, ws1, ws0, 0.012);
      } else {
        this.pushDoubleQuad(spine[r], spine[r + 1], e1, e0, colOuter, colInner, WandererBone.MantleWingSpread, ws0, ws1, we1, we0, 0.012);
      }
    }
  }

  /** Sculpted oval porcelain-chalk mask (#E2DDD2) proudly framed inside the dark hood opening. */
  addOvalMask(): void {
    const cx = 0.0;
    const cy = 1.665;
    const cz = 0.118;
    const rx = 0.098;
    const ry = 0.136;
    const rz = 0.068;
    const segs = 14;

    const ringInner: Vec3[] = [];
    const ringOuter: Vec3[] = [];
    for (let i = 0; i < segs; i++) {
      const th = (i / segs) * Math.PI * 2.0;
      const sx = Math.sin(th);
      const cyOff = Math.cos(th);
      // Gracefully tapered lower chin for serene featureless mask silhouette
      const chinTaper = cyOff < 0 ? 1.0 + cyOff * 0.22 : 1.0;
      ringOuter.push([cx + sx * rx * chinTaper, cy + cyOff * ry, cz]);
      ringInner.push([cx + sx * rx * 0.58 * chinTaper, cy + cyOff * ry * 0.58, cz + rz * 0.72]);
    }
    const center: Vec3 = [cx, cy + 0.01, cz + rz];

    for (let i = 0; i < segs; i++) {
      const n = (i + 1) % segs;
      this.pushQuadFlat(
        ringOuter[i],
        ringInner[i],
        ringInner[n],
        ringOuter[n],
        WANDERER_PALETTE.mask,
        WandererBone.Head
      );
      this.pushTriFlat(
        center,
        ringInner[n],
        ringInner[i],
        WANDERER_PALETTE.mask,
        WandererBone.Head
      );
    }
  }

  /** Dark charcoal pointed traveler hood (#1E2229) open at front to frame the oval mask. */
  addHood(): void {
    // Open horseshoe hood shell wrapping top, sides, and back (never covers front porcelain mask!)
    const rings: ReadonlyArray<{ y: number; rx: number; rz: number; cz: number; openHalf: number }> = [
      { y: 1.48, rx: 0.165, rz: 0.155, cz: -0.025, openHalf: 0.62 },
      { y: 1.58, rx: 0.155, rz: 0.175, cz: -0.032, openHalf: 0.76 },
      { y: 1.71, rx: 0.152, rz: 0.188, cz: -0.038, openHalf: 0.74 },
      { y: 1.82, rx: 0.125, rz: 0.165, cz: -0.055, openHalf: 0.36 },
      { y: 1.89, rx: 0.058, rz: 0.095, cz: -0.12, openHalf: 0.0 },
    ];
    const segs = 12;
    for (let ri = 0; ri < rings.length - 1; ri++) {
      const r0 = rings[ri];
      const r1 = rings[ri + 1];
      for (let si = 0; si < segs; si++) {
        const th0 = (si / segs) * Math.PI * 2.0;
        const th1 = ((si + 1) / segs) * Math.PI * 2.0;
        // Center angle around 0 (+Z front); skip front arc so the oval mask sits unobstructed inside the recess
        const wrapDist = (th: number): number => {
          const d = Math.atan2(Math.sin(th), Math.cos(th));
          return Math.abs(d);
        };
        const open = Math.max(r0.openHalf, r1.openHalf);
        if (open > 0.01 && wrapDist(th0) < open && wrapDist(th1) < open) {
          continue;
        }
        const a: Vec3 = [Math.sin(th0) * r0.rx, r0.y, r0.cz + Math.cos(th0) * r0.rz];
        const b: Vec3 = [Math.sin(th1) * r0.rx, r0.y, r0.cz + Math.cos(th1) * r0.rz];
        const c: Vec3 = [Math.sin(th1) * r1.rx, r1.y, r1.cz + Math.cos(th1) * r1.rz];
        const d: Vec3 = [Math.sin(th0) * r1.rx, r1.y, r1.cz + Math.cos(th0) * r1.rz];
        this.pushDoubleQuad(a, b, c, d, WANDERER_PALETTE.hood, WANDERER_PALETTE.boots, WandererBone.Head, 0, 0, 0, 0, 0.016);
      }
    }

    // Smooth dark recessed inner face plate behind the porcelain mask (zero hollow see-through gap)
    this.addTaperedTube(
      [
        { y: 1.50, rx: 0.11, rz: 0.095, cz: 0.015 },
        { y: 1.66, rx: 0.118, rz: 0.105, cz: 0.01 },
        { y: 1.80, rx: 0.105, rz: 0.095, cz: -0.01 },
      ],
      10,
      WANDERER_PALETTE.boots,
      WandererBone.Head,
      true,
      true
    );

    // Tapered hooded visor arch framing the brow cleanly
    this.addTaperedTube(
      [
        { y: 1.795, rx: 0.132, rz: 0.118, cz: 0.05 },
        { y: 1.855, rx: 0.102, rz: 0.125, cz: -0.01 },
        { y: 1.905, rx: 0.036, rz: 0.068, cz: -0.145 },
      ],
      8,
      WANDERER_PALETTE.hood,
      WandererBone.Head,
      true,
      true
    );
  }

  /** Exactly 14-quad segmented trailing scarf (#CFC9BE) anchored at collar back (bone 1). */
  addTrailingScarf(): void {
    const startY = 1.485;
    const startZ = -0.185;
    const totalDrop = 0.98;
    for (let i = 0; i < WANDERER_SCARF_QUADS; i++) {
      const t0 = i / WANDERER_SCARF_QUADS;
      const t1 = (i + 1) / WANDERER_SCARF_QUADS;
      const hw0 = 0.088 * (1.0 - t0 * 0.30);
      const hw1 = 0.088 * (1.0 - t1 * 0.30);
      // Natural downward drape clearing the back mantle ridge (z = -0.16 at collar -> -0.275 at hem)
      const y0 = startY - t0 * totalDrop;
      const y1 = startY - t1 * totalDrop;
      const z0 = startZ - Math.pow(t0, 0.72) * 0.21;
      const z1 = startZ - Math.pow(t1, 0.72) * 0.21;
      const notch = i === WANDERER_SCARF_QUADS - 1 ? 0.028 : 0.0;

      const pL0: Vec3 = [hw0, y0, z0];
      const pR0: Vec3 = [-hw0, y0, z0];
      const pR1: Vec3 = [-hw1, y1 - notch, z1];
      const pL1: Vec3 = [hw1, y1 - notch, z1];

      // Positive aClothWeight ramps 0.0 at collar -> 1.0 at fluttering tip
      this.pushDoubleQuad(
        pL0,
        pR0,
        pR1,
        pL1,
        WANDERER_PALETTE.scarf,
        WANDERER_PALETTE.scarf,
        WandererBone.Torso,
        t0,
        t0,
        t1,
        t1,
        0.009
      );
    }

    // Scarf collar wrap tucked around neck (rigid, weight 0)
    this.addTaperedTube(
      [
        { y: 1.455, rx: 0.158, rz: 0.152, cz: -0.005 },
        { y: 1.525, rx: 0.152, rz: 0.146, cz: -0.005 },
      ],
      10,
      WANDERER_PALETTE.scarf,
      WandererBone.Torso,
      false,
      true
    );
  }

  /**
   * Stamped-steel M3 Grease Gun (< 220 tris) weighted 100% to bone 6 (RightForearm)
   * with sentinel aClothWeight = 2.0 toggled via uGunScale (0 -> 1) in vertex shader.
   * Rest orientation extends along -Y from right hand (-0.234, 0.84, 0.02) so when
   * RightUpperArm + RightForearm pitch forward (-PI/2), barrel aims +Z and stick mag hangs -Y.
   */
  addGreaseGun(): void {
    const gunBone = WandererBone.RightForearm;
    const gunWeight = 2.0;
    const gx = -0.234;
    const gy = 0.84;
    const gz = 0.02;

    // 1. Stamped-steel tubular receiver & shroud (6-seg tapered tube -> 48 tris)
    this.addTaperedTube(
      [
        { y: gy - 0.16, rx: 0.028, rz: 0.032, cx: gx, cz: gz, color: WANDERER_PALETTE.limbs, clothWeight: gunWeight },
        { y: gy + 0.04, rx: 0.030, rz: 0.034, cx: gx, cz: gz, color: WANDERER_PALETTE.limbs, clothWeight: gunWeight },
        { y: gy + 0.10, rx: 0.026, rz: 0.028, cx: gx, cz: gz, color: WANDERER_PALETTE.limbs, clothWeight: gunWeight },
      ],
      6,
      WANDERER_PALETTE.limbs,
      gunBone,
      true,
      true
    );

    // 2. Narrow cylindrical barrel + oxidized-rust (#8C3B2B) barrel collar (36 tris)
    this.addTaperedTube(
      [
        { y: gy - 0.36, rx: 0.012, rz: 0.012, cx: gx, cz: gz, color: WANDERER_PALETTE.limbs, clothWeight: gunWeight },
        { y: gy - 0.21, rx: 0.014, rz: 0.014, cx: gx, cz: gz, color: WANDERER_PALETTE.rustHem, clothWeight: gunWeight },
        { y: gy - 0.16, rx: 0.022, rz: 0.022, cx: gx, cz: gz, color: WANDERER_PALETTE.rustHem, clothWeight: gunWeight },
      ],
      6,
      WANDERER_PALETTE.rustHem,
      gunBone,
      true,
      false
    );

    // 3. Stamped pistol grip (-Z in rest -> points down-back when aimed) (12 tris)
    this.addBox(gx, gy + 0.02, gz - 0.055, 0.028, 0.068, 0.088, WANDERER_PALETTE.boots, gunBone, gunWeight);

    // 4. Vertical 30-round stick magazine (-Z in rest -> points straight down when aimed) (12 tris)
    this.addBox(gx, gy - 0.085, gz - 0.105, 0.024, 0.036, 0.18, WANDERER_PALETTE.limbs, gunBone, gunWeight);

    // 5. Collapsible wire stock rails extending behind receiver (+Y in rest -> -Z rear when aimed) (24 tris)
    this.addBox(gx - 0.026, gy + 0.16, gz - 0.01, 0.009, 0.14, 0.012, WANDERER_PALETTE.scarf, gunBone, gunWeight);
    this.addBox(gx + 0.026, gy + 0.16, gz - 0.01, 0.009, 0.14, 0.012, WANDERER_PALETTE.scarf, gunBone, gunWeight);
  }

  build(): WandererGeometryData {
    const vertexCount = this.verts.length / WANDERER_STRIDE_FLOATS;
    const triangleCount = this.idx.length / 3;
    if (vertexCount >= 65535) {
      throw new Error(`WandererMesh exceeded Uint16Array vertex cap: ${vertexCount}`);
    }
    if (triangleCount >= WANDERER_MAX_TRIANGLES) {
      throw new Error(`WandererMesh exceeded ${WANDERER_MAX_TRIANGLES} tri budget: ${triangleCount}`);
    }
    return {
      vertices: new Float32Array(this.verts),
      indices: new Uint16Array(this.idx),
      vertexCount,
      triangleCount,
    };
  }
}

/** Pure builder producing the unified single-draw Wanderer geometry buffer. */
export function buildWandererGeometry(): WandererGeometryData {
  const b = new WandererMeshBuilder();

  // ── 0. Pelvis & tapered tunic skirt (reaches down past hip joints to hide seams) ──
  b.addTaperedTube(
    [
      { y: 0.72, rx: 0.23, rz: 0.185 },
      { y: 0.88, rx: 0.195, rz: 0.15 },
      { y: 1.02, rx: 0.185, rz: 0.135 },
    ],
    10,
    WANDERER_PALETTE.tunic,
    WandererBone.Pelvis,
    true,
    true
  );

  // ── 1. Torso core tunic (#1A1E24) ──
  b.addTaperedTube(
    [
      { y: 0.96, rx: 0.175, rz: 0.13 },
      { y: 1.18, rx: 0.195, rz: 0.14 },
      { y: 1.42, rx: 0.225, rz: 0.15 },
      { y: 1.49, rx: 0.15, rz: 0.125 },
    ],
    10,
    WANDERER_PALETTE.tunic,
    WandererBone.Torso,
    true,
    true
  );

  // ── 2. Head: dark charcoal hood + featureless porcelain oval mask ──
  b.addHood();
  b.addOvalMask();

  // ── 3 & 4. Upper Arms (tucked smoothly under the sculpted mantle shoulders) ──
  for (const side of [1, -1] as const) {
    const bone = side === 1 ? WandererBone.LeftUpperArm : WandererBone.RightUpperArm;
    const x = side * 0.21;
    b.addTaperedTube(
      [
        { y: 1.10, rx: 0.052, rz: 0.054, cx: x + side * 0.01 },
        { y: 1.26, rx: 0.058, rz: 0.06, cx: x },
        { y: 1.41, rx: 0.064, rz: 0.066, cx: x - side * 0.01 },
      ],
      8,
      WANDERER_PALETTE.limbs,
      bone,
      true,
      true
    );
  }

  // ── 5 & 6. Forearms + gloved cuffs/hands ──
  for (const side of [1, -1] as const) {
    const bone = side === 1 ? WandererBone.LeftForearm : WandererBone.RightForearm;
    const x = side * 0.228;
    b.addTaperedTube(
      [
        { y: 0.84, rx: 0.034, rz: 0.038, cx: x + side * 0.006, color: WANDERER_PALETTE.boots },
        { y: 0.94, rx: 0.044, rz: 0.046, cx: x + side * 0.003, color: WANDERER_PALETTE.limbs },
        { y: 1.12, rx: 0.052, rz: 0.054, cx: x, color: WANDERER_PALETTE.limbs },
      ],
      8,
      WANDERER_PALETTE.limbs,
      bone,
      true,
      true
    );
  }

  // ── 7 & 8. Thighs ──
  for (const side of [1, -1] as const) {
    const bone = side === 1 ? WandererBone.LeftThigh : WandererBone.RightThigh;
    const x = side * 0.108;
    b.addTaperedTube(
      [
        { y: 0.46, rx: 0.066, rz: 0.07, cx: x },
        { y: 0.68, rx: 0.08, rz: 0.084, cx: x },
        { y: 0.93, rx: 0.088, rz: 0.092, cx: x },
      ],
      8,
      WANDERER_PALETTE.limbs,
      bone,
      true,
      true
    );
  }

  // ── 9 & 10. Shins + grounded faceted boots (soles strictly y = 0.00) ──
  for (const side of [1, -1] as const) {
    const bone = side === 1 ? WandererBone.LeftShin : WandererBone.RightShin;
    const x = side * 0.108;
    b.addTaperedTube(
      [
        { y: 0.08, rx: 0.052, rz: 0.056, cx: x, color: WANDERER_PALETTE.boots },
        { y: 0.28, rx: 0.058, rz: 0.062, cx: x, color: WANDERER_PALETTE.limbs },
        { y: 0.50, rx: 0.066, rz: 0.07, cx: x, color: WANDERER_PALETTE.limbs },
      ],
      8,
      WANDERER_PALETTE.limbs,
      bone,
      true,
      true
    );
    // Crisp flat-soled traveler boot reaching y = 0.00 with forward toe cap (+Z)
    b.addBox(x, 0.052, 0.042, 0.098, 0.104, 0.21, WANDERER_PALETTE.boots, bone);
  }

  // ── 11. Split ash-taupe poncho/mantle with oxidized-rust hem (delta wings on GLIDE) ──
  b.addMantleWingPanel(1);
  b.addMantleWingPanel(-1);

  // ── 14-quad trailing scarf anchored at collar back (bone 1) ──
  b.addTrailingScarf();

  // ── Stamped-steel Grease Gun baked on RightForearm (bone 6, toggled by uGunScale) ──
  b.addGreaseGun();

  return b.build();
}

/* ──────────────────────────────────────────────────────────────────────────
 * Zero-Allocation Hierarchical 12-Bone Procedural Pose Solver
 * ────────────────────────────────────────────────────────────────────────── */

function setTranslationMat4(out: Float32Array, x: number, y: number, z: number): void {
  setIdentity(out);
  out[12] = x;
  out[13] = y;
  out[14] = z;
}

/** Builds T(tx, ty, tz) * Ry(ry) * Rx(rx) * Rz(rz) directly into out (zero GC). */
function setLocalBoneTransform(
  out: Float32Array,
  tx: number,
  ty: number,
  tz: number,
  rx: number,
  ry: number,
  rz: number
): void {
  const cx = Math.cos(rx);
  const sx = Math.sin(rx);
  const cy = Math.cos(ry);
  const sy = Math.sin(ry);
  const cz = Math.cos(rz);
  const sz = Math.sin(rz);

  // R = Ry * Rx * Rz (column-major)
  out[0] = cy * cz + sy * sx * sz;
  out[1] = cx * sz;
  out[2] = -sy * cz + cy * sx * sz;
  out[3] = 0;

  out[4] = -cy * sz + sy * sx * cz;
  out[5] = cx * cz;
  out[6] = sy * sz + cy * sx * cz;
  out[7] = 0;

  out[8] = sy * cx;
  out[9] = -sx;
  out[10] = cy * cx;
  out[11] = 0;

  out[12] = tx;
  out[13] = ty;
  out[14] = tz;
  out[15] = 1;
}

function transformPointMat4(m: Float32Array, x: number, y: number, z: number, out: Float32Array): void {
  out[0] = m[0] * x + m[4] * y + m[8] * z + m[12];
  out[1] = m[1] * x + m[5] * y + m[9] * z + m[13];
  out[2] = m[2] * x + m[6] * y + m[10] * z + m[14];
}

export interface WandererPoseState {
  pelvisY: number;
  pelvisPitch: number;
  pelvisYaw: number;
  pelvisRoll: number;
  torsoPitch: number;
  torsoYaw: number;
  torsoRoll: number;
  headPitch: number;
  headYaw: number;
  armLPitch: number;
  armLRoll: number;
  armRPitch: number;
  armRRoll: number;
  foreLPitch: number;
  foreRPitch: number;
  thighLPitch: number;
  thighLRoll: number;
  thighRPitch: number;
  thighRRoll: number;
  shinLPitch: number;
  shinRPitch: number;
  wingSpread: number;
  mantleLift: number;
  mantleRoll: number;
}

function createZeroPose(): WandererPoseState {
  return {
    pelvisY: 0,
    pelvisPitch: 0,
    pelvisYaw: 0,
    pelvisRoll: 0,
    torsoPitch: 0,
    torsoYaw: 0,
    torsoRoll: 0,
    headPitch: 0,
    headYaw: 0,
    armLPitch: 0,
    armLRoll: 0,
    armRPitch: 0,
    armRRoll: 0,
    foreLPitch: 0,
    foreRPitch: 0,
    thighLPitch: 0,
    thighLRoll: 0,
    thighRPitch: 0,
    thighRRoll: 0,
    shinLPitch: 0,
    shinRPitch: 0,
    wingSpread: 0,
    mantleLift: 0,
    mantleRoll: 0,
  };
}

export class WandererRig {
  /** Pre-allocated 12 * 16 float uniform array uploaded directly to `uBones[12]`. */
  readonly boneMatrices = new Float32Array(WANDERER_BONE_COUNT * 16);
  /** Symmetric mantle wing unfold factor (0 draped -> 1 wide delta-wing glide). */
  wingSpread = 0.0;
  /** Current landing compression drop in meters (exposed for diagnostics/tests). */
  landingDrop = 0.0;
  /** Current centripetal banking roll in radians. */
  bankRoll = 0.0;
  /** Current environmental head glance yaw in radians (clamped to ±35°). */
  appliedHeadGlanceYaw = 0.0;
  /** Smoothed camera-follow yaw split across Torso/Head (radians). */
  camFollowYaw = 0.0;
  /** Smoothed camera-follow pitch applied to Head (radians). */
  camFollowPitch = 0.0;
  /** Current acceleration forward/brake pitch lean (radians). */
  accelLean = 0.0;

  /** Pre-allocated dormant right-shoulder socket position in character-local space. */
  readonly dormantSocketRigPos = new Float32Array(3);
  /** Pre-allocated right-hand Grease Gun muzzle tip in character-local space. */
  readonly muzzleRigPos = new Float32Array(3);

  private readonly cur: WandererPoseState = createZeroPose();
  private readonly tgt: WandererPoseState = createZeroPose();

  // Pre-allocated scratch matrices (zero GC per frame)
  private readonly worldMats: Float32Array[] = [];
  private readonly localMat = createMat4();
  private readonly invBindMat = createMat4();
  private readonly skinMat = createMat4();
  private climbPhase = 0;
  private lastStepHalfCycle = -1;
  private landingVel = 0;
  private aimFlipSide: 1 | -1 = 1;

  constructor() {
    for (let i = 0; i < WANDERER_BONE_COUNT; i++) {
      this.worldMats.push(createMat4());
    }
    this.composeSkinMatrices();
  }

  /** Triggers the critically damped landing compression spring scaled by impact speed. */
  triggerLandingImpulse(impactVy: number): void {
    const absVy = Math.abs(impactVy);
    if (absVy < 1.5) return;
    const dropTarget = Math.min(LANDING_DROP_MAX, absVy * 0.032);
    // For k=190, c=27.5 (exact critical damping), peak displacement occurs at v0 ≈ ω*e*dropTarget ≈ 37.5*dropTarget
    this.landingVel = Math.max(this.landingVel, dropTarget * 37.5);
  }

  /** Resets smoothed pose immediately to neutral breathing stance. */
  reset(): void {
    Object.assign(this.cur, createZeroPose());
    Object.assign(this.tgt, createZeroPose());
    this.wingSpread = 0;
    this.landingDrop = 0;
    this.landingVel = 0;
    this.bankRoll = 0;
    this.appliedHeadGlanceYaw = 0;
    this.camFollowYaw = 0;
    this.camFollowPitch = 0;
    this.accelLean = 0;
    this.aimFlipSide = 1;
    this.climbPhase = 0;
    this.lastStepHalfCycle = -1;
    this.composeSkinMatrices();
  }

  /**
   * Computes smooth hierarchical bone transforms from PlayerFSM locomotion state
   * using two decoupled passes (LowerBody + UpperBodyOverlay). Zero heap allocations.
   */
  updatePose(
    dt: number,
    state: PlayerState,
    horizSpeed: number,
    vy: number,
    walkPhase: number,
    elapsedTime: number,
    onFootstep?: (speed: number, isSprint: boolean) => void,
    extras?: WandererPoseExtras
  ): void {
    // Integrate critically damped landing compression spring (substepped for stability)
    const steps = dt > 0.025 ? 2 : 1;
    const sdt = dt / steps;
    for (let s = 0; s < steps; s++) {
      const acc = -LANDING_SPRING_STIFFNESS * this.landingDrop - LANDING_SPRING_DAMPING * this.landingVel;
      this.landingVel += acc * sdt;
      this.landingDrop += this.landingVel * sdt;
      if (this.landingDrop < 0) {
        this.landingDrop = 0;
        if (this.landingVel < 0) this.landingVel = 0;
      } else if (this.landingDrop > LANDING_DROP_MAX) {
        this.landingDrop = LANDING_DROP_MAX;
        if (this.landingVel > 0) this.landingVel = 0;
      }
    }

    const turnRate = extras?.turnRate ?? 0;
    const bankTarget =
      state === 'RUN' || state === 'SPRINT' || state === 'GLIDE'
        ? Math.max(-TURN_BANK_MAX_RAD, Math.min(TURN_BANK_MAX_RAD, turnRate * 0.14))
        : 0;
    this.bankRoll = damp(this.bankRoll, bankTarget, 10.5, dt);

    // Acceleration forward/brake pitch lean (smoothed)
    const rawAccelFwd = extras?.accelForward ?? 0;
    const leanTarget =
      state === 'RUN' || state === 'SPRINT' || state === 'DASH'
        ? Math.max(ACCEL_LEAN_MAX_BRAKE, Math.min(ACCEL_LEAN_MAX_FORWARD, rawAccelFwd * 0.006))
        : 0;
    this.accelLean = damp(this.accelLean, leanTarget, 11.0, dt);

    // Camera-following head & spine with back-orbit smoothstep falloff (1.35..2.05 rad)
    const camK = 1 - Math.exp(-CAM_FOLLOW_DAMP_RATE * dt);
    if (extras?.camYaw !== undefined || extras?.camPitch !== undefined) {
      const bodyYaw = extras.moveYaw ?? 0;
      const relYaw = extras.camYaw !== undefined ? wrapAnglePi(extras.camYaw - bodyYaw) : 0;
      const followWeight = 1.0 - smoothstep(CAM_FOLLOW_BACK_START_RAD, CAM_FOLLOW_BACK_END_RAD, Math.abs(relYaw));
      const targetYaw = Math.max(-CAM_FOLLOW_YAW_MAX_RAD, Math.min(CAM_FOLLOW_YAW_MAX_RAD, relYaw)) * followWeight;
      const targetPitch =
        Math.max(CAM_FOLLOW_PITCH_MIN_RAD, Math.min(CAM_FOLLOW_PITCH_MAX_RAD, extras.camPitch ?? 0)) * followWeight;
      this.camFollowYaw += (targetYaw - this.camFollowYaw) * camK;
      this.camFollowPitch += (targetPitch - this.camFollowPitch) * camK;
    } else {
      this.camFollowYaw += (0 - this.camFollowYaw) * camK;
      this.camFollowPitch += (0 - this.camFollowPitch) * camK;
    }

    // 1. Lower-Body Pass (bones 0, 7-10): locomotion, slope alignment, banking, landing spring
    this.updateLowerBodyPass(dt, state, horizSpeed, vy, walkPhase, elapsedTime, onFootstep, extras);

    // 2. Upper-Body Overlay Pass (bones 1-6, 11): mode-switched (LOCOMOTION | CARRY_RELIC | dormant COMBAT_AIM)
    this.updateUpperBodyOverlayPass(dt, state, horizSpeed, vy, walkPhase, elapsedTime, extras);

    // Asymmetric damping: fast attack on JUMP/DASH/SLIDE/SKIM/MANTLE/combat/landing, softer settle to IDLE
    const fastAttack =
      state === 'DASH' ||
      state === 'JUMP' ||
      state === 'SLIDE' ||
      state === 'SKIM' ||
      state === 'MANTLE' ||
      extras?.upperBodyMode === 'COMBAT_AIM' ||
      this.landingDrop > 0.02;
    const rate = fastAttack ? 18.0 : state === 'IDLE' ? 7.5 : 12.5;
    const trackRate = Math.max(rate, CAM_FOLLOW_DAMP_RATE);
    const t = this.tgt;
    const c = this.cur;
    c.pelvisY = damp(c.pelvisY, t.pelvisY, rate, dt);
    c.pelvisPitch = damp(c.pelvisPitch, t.pelvisPitch, rate, dt);
    c.pelvisYaw = damp(c.pelvisYaw, t.pelvisYaw, rate, dt);
    c.pelvisRoll = damp(c.pelvisRoll, t.pelvisRoll, rate, dt);
    c.torsoPitch = damp(c.torsoPitch, t.torsoPitch, rate, dt);
    c.torsoYaw = damp(c.torsoYaw, t.torsoYaw, trackRate, dt);
    c.torsoRoll = damp(c.torsoRoll, t.torsoRoll, rate, dt);
    c.headPitch = damp(c.headPitch, t.headPitch, trackRate, dt);
    c.headYaw = damp(c.headYaw, t.headYaw, trackRate, dt);
    c.armLPitch = damp(c.armLPitch, t.armLPitch, rate, dt);
    c.armLRoll = damp(c.armLRoll, t.armLRoll, rate, dt);
    c.armRPitch = damp(c.armRPitch, t.armRPitch, rate, dt);
    c.armRRoll = damp(c.armRRoll, t.armRRoll, rate, dt);
    c.foreLPitch = damp(c.foreLPitch, t.foreLPitch, rate, dt);
    c.foreRPitch = damp(c.foreRPitch, t.foreRPitch, rate, dt);
    c.thighLPitch = damp(c.thighLPitch, t.thighLPitch, rate, dt);
    c.thighLRoll = damp(c.thighLRoll, t.thighLRoll, rate, dt);
    c.thighRPitch = damp(c.thighRPitch, t.thighRPitch, rate, dt);
    c.thighRRoll = damp(c.thighRRoll, t.thighRRoll, rate, dt);
    c.shinLPitch = damp(c.shinLPitch, t.shinLPitch, rate, dt);
    c.shinRPitch = damp(c.shinRPitch, t.shinRPitch, rate, dt);
    c.wingSpread = damp(c.wingSpread, t.wingSpread, state === 'GLIDE' ? 9.5 : 7.0, dt);
    c.mantleLift = damp(c.mantleLift, t.mantleLift, 10.0, dt);
    c.mantleRoll = damp(c.mantleRoll, t.mantleRoll, 9.5, dt);

    this.wingSpread = c.wingSpread;
    this.composeSkinMatrices();
  }

  /** Pass 1 — Lower Body (Pelvis, Thighs, Shins): pure travel direction, terrain slope & weight. */
  private updateLowerBodyPass(
    dt: number,
    state: PlayerState,
    horizSpeed: number,
    vy: number,
    walkPhase: number,
    elapsedTime: number,
    onFootstep?: (speed: number, isSprint: boolean) => void,
    extras?: WandererPoseExtras
  ): void {
    const t = this.tgt;
    t.pelvisY = 0;
    t.pelvisPitch = 0;
    t.pelvisYaw = 0;
    t.pelvisRoll = this.bankRoll;
    t.thighLPitch = 0;
    t.thighLRoll = 0;
    t.thighRPitch = 0;
    t.thighRRoll = 0;
    t.shinLPitch = 0;
    t.shinRPitch = 0;

    if (state === 'RUN' || state === 'SPRINT') {
      const halfCycle = Math.floor((walkPhase + Math.PI * 0.5) / Math.PI);
      if (this.lastStepHalfCycle !== -1 && halfCycle !== this.lastStepHalfCycle) {
        onFootstep?.(horizSpeed, state === 'SPRINT');
      }
      this.lastStepHalfCycle = halfCycle;

      const sprintBlend = state === 'SPRINT' ? 1.0 : 0.0;
      const quietBlend = extras?.quietWalk ? 0.62 : 1.0;
      const stride = Math.sin(walkPhase);
      const strideOpp = Math.sin(walkPhase + Math.PI);
      const liftL = Math.max(0, Math.cos(walkPhase));
      const liftR = Math.max(0, Math.cos(walkPhase + Math.PI));
      const amp = (0.56 + sprintBlend * 0.34) * quietBlend;

      t.pelvisY = Math.abs(stride) * (0.045 + sprintBlend * 0.035) * quietBlend - (extras?.quietWalk ? 0.05 : 0.02);
      t.pelvisPitch = 0.08 + sprintBlend * 0.14 + (extras?.quietWalk ? 0.06 : 0.0) + this.accelLean * 0.45;
      t.pelvisRoll = stride * (0.045 + sprintBlend * 0.03) * quietBlend + this.bankRoll;

      t.thighLPitch = -stride * amp;
      t.thighRPitch = -strideOpp * amp;
      t.shinLPitch = liftL * (0.68 + sprintBlend * 0.36) * quietBlend + 0.08;
      t.shinRPitch = liftR * (0.68 + sprintBlend * 0.36) * quietBlend + 0.08;
    } else if (state === 'DASH') {
      this.lastStepHalfCycle = -1;
      t.pelvisY = -0.025;
      t.pelvisPitch = 0.30;
      t.thighLPitch = -0.78;
      t.shinLPitch = 0.56;
      t.thighRPitch = 0.54;
      t.shinRPitch = 0.40;
    } else if (extras?.isKneeCrawl) {
      this.lastStepHalfCycle = -1;
      const crawlCycle = walkPhase * 1.4;
      t.pelvisY = -0.44 + Math.abs(Math.sin(crawlCycle)) * 0.03;
      t.pelvisPitch = 0.28;
      t.thighLPitch = -1.12 - Math.sin(crawlCycle) * 0.22;
      t.shinLPitch = 1.42;
      t.thighRPitch = -1.12 + Math.sin(crawlCycle) * 0.22;
      t.shinRPitch = 1.42;
    } else if (state === 'SLIDE' || state === 'SKIM') {
      this.lastStepHalfCycle = -1;
      // Low 0.9m silhouette slide across water or steep silt
      t.pelvisY = -0.42;
      t.pelvisPitch = 0.24;
      t.thighLPitch = -1.02;
      t.shinLPitch = 0.52;
      t.thighRPitch = -0.35;
      t.shinRPitch = 1.18;
      t.thighLRoll = 0.08;
      t.thighRRoll = -0.14;
    } else if (state === 'MANTLE') {
      this.lastStepHalfCycle = -1;
      // Dynamic crest vault drive
      t.pelvisY = 0.12;
      t.pelvisPitch = 0.38;
      t.thighLPitch = -0.96;
      t.shinLPitch = 1.05;
      t.thighRPitch = 0.24;
      t.shinRPitch = 0.62;
    } else if (state === 'JUMP') {
      this.lastStepHalfCycle = -1;
      const rise = Math.max(0, Math.min(1, vy / 10.5));
      t.pelvisY = 0.05;
      t.thighLPitch = -0.68 * (0.65 + 0.35 * rise);
      t.shinLPitch = 0.92;
      t.thighRPitch = 0.24;
      t.shinRPitch = 0.48;
    } else if (state === 'FALL') {
      this.lastStepHalfCycle = -1;
      t.pelvisY = 0.04;
      t.thighLPitch = -0.28 + Math.sin(elapsedTime * 7.0) * 0.06;
      t.shinLPitch = 0.42;
      t.thighRPitch = 0.18 - Math.sin(elapsedTime * 7.0) * 0.06;
      t.shinRPitch = 0.56;
    } else if (state === 'GLIDE') {
      this.lastStepHalfCycle = -1;
      const pitchDeg = extras?.glidePitchDeg ?? 0;
      const pitchRad = (pitchDeg * Math.PI) / 180;
      t.pelvisY = 0.08;
      t.pelvisPitch = 0.46 - pitchRad * 0.55;
      t.pelvisRoll = this.bankRoll;
      t.thighLPitch = 0.28 - pitchRad * 0.22;
      t.shinLPitch = 0.32;
      t.thighRPitch = 0.38 - pitchRad * 0.22;
      t.shinRPitch = 0.24;
    } else if (state === 'CLIMB') {
      this.lastStepHalfCycle = -1;
      const moveAmt = Math.abs(vy) > 0.2 ? 1.0 : 0.15;
      this.climbPhase += dt * (2.6 + moveAmt * 5.2);
      const cp = Math.sin(this.climbPhase);
      const cpOpp = Math.sin(this.climbPhase + Math.PI);
      t.pelvisY = 0.02 + Math.abs(cp) * 0.04;
      t.thighLPitch = -0.58 - cpOpp * 0.36 * moveAmt;
      t.thighRPitch = -0.58 - cp * 0.36 * moveAmt;
      t.shinLPitch = 0.72 + Math.max(0, cpOpp) * 0.28;
      t.shinRPitch = 0.72 + Math.max(0, cp) * 0.28;
    } else {
      this.lastStepHalfCycle = -1;
      // Subtle 0.25 Hz idle breathing lift on Pelvis
      t.pelvisY = Math.sin(elapsedTime * IDLE_BREATH_OMEGA) * 0.009;
    }

    // Analytical 2-foot slope alignment during IDLE & slow quiet WALK (<= 0.45m delta)
    if (
      (state === 'IDLE' || (state === 'RUN' && extras?.quietWalk)) &&
      extras?.footHeightL !== undefined &&
      extras?.footHeightR !== undefined &&
      extras?.groundY !== undefined
    ) {
      const hL = extras.footHeightL;
      const hR = extras.footHeightR;
      const minH = Math.min(hL, hR);
      const delta = Math.min(FOOT_SLOPE_MAX_DELTA, Math.abs(hL - hR));
      const pelvisDrop = Math.max(-FOOT_SLOPE_MAX_DELTA, Math.min(0, minH - extras.groundY));
      t.pelvisY += pelvisDrop;
      if (delta > 0.015) {
        const flexRatio = delta / FOOT_SLOPE_MAX_DELTA;
        if (hL > hR) {
          t.thighLPitch -= flexRatio * 0.62;
          t.shinLPitch += flexRatio * 0.85;
        } else {
          t.thighRPitch -= flexRatio * 0.62;
          t.shinRPitch += flexRatio * 0.85;
        }
      }
    }

    // Apply landing compression spring on Pelvis + outward knee flex
    if (this.landingDrop > 0.001) {
      const d = this.landingDrop;
      t.pelvisY -= d;
      t.thighLPitch -= d * 1.45;
      t.thighRPitch -= d * 1.45;
      t.shinLPitch += d * 2.15;
      t.shinRPitch += d * 2.15;
      t.thighLRoll += d * 0.42;
      t.thighRRoll -= d * 0.42;
    }
  }

  /** Pass 2 — Upper Body Overlay (Torso, Head, Arms, Forearms, Mantle/Scarf). */
  private updateUpperBodyOverlayPass(
    _dt: number,
    state: PlayerState,
    horizSpeed: number,
    vy: number,
    walkPhase: number,
    elapsedTime: number,
    extras?: WandererPoseExtras
  ): void {
    const t = this.tgt;
    const breath = Math.sin(elapsedTime * IDLE_BREATH_OMEGA); // 0.25 Hz idle breathing
    const sway = Math.sin(elapsedTime * (IDLE_BREATH_OMEGA * 0.5));
    const exhausted = Boolean(extras?.exhausted);

    // Baseline neutral
    t.torsoPitch = 0.03 + breath * 0.022;
    t.torsoYaw = sway * 0.025;
    t.torsoRoll = this.bankRoll * 0.65;
    t.headPitch = -0.02 - breath * 0.015;
    t.headYaw = -sway * 0.028;
    t.armLPitch = 0.08 + breath * 0.026;
    t.armLRoll = 0.08 + breath * 0.012;
    t.armRPitch = 0.08 + breath * 0.026;
    t.armRRoll = -0.08 - breath * 0.012;
    t.foreLPitch = -0.18;
    t.foreRPitch = -0.18;
    t.wingSpread = 0.0;
    t.mantleLift = 0.02 * breath;
    t.mantleRoll = 0.0;

    if (state === 'RUN' || state === 'SPRINT') {
      const sprintBlend = state === 'SPRINT' ? 1.0 : 0.0;
      const quietBlend = extras?.quietWalk ? 0.55 : 1.0;
      const stride = Math.sin(walkPhase);
      const strideOpp = Math.sin(walkPhase + Math.PI);

      t.torsoPitch = 0.14 + sprintBlend * 0.22 + (extras?.quietWalk ? 0.08 : 0.0) + this.accelLean;
      t.torsoYaw = -stride * (0.14 + sprintBlend * 0.08) * quietBlend;
      t.torsoRoll = this.bankRoll * 0.72;
      t.headPitch = -(0.16 + sprintBlend * 0.20) - this.accelLean * 0.35;
      t.headYaw = stride * 0.08 * quietBlend;
      t.armLPitch = stride * (0.58 + sprintBlend * 0.32) * quietBlend;
      t.armRPitch = strideOpp * (0.58 + sprintBlend * 0.32) * quietBlend;
      t.armLRoll = 0.14;
      t.armRRoll = -0.14;
      t.foreLPitch = -(0.45 + sprintBlend * 0.42 + Math.max(0, -stride) * 0.25) * (extras?.quietWalk ? 0.75 : 1.0);
      t.foreRPitch = -(0.45 + sprintBlend * 0.42 + Math.max(0, -strideOpp) * 0.25) * (extras?.quietWalk ? 0.75 : 1.0);
      t.mantleLift = (0.08 + sprintBlend * 0.14) * quietBlend;
    } else if (state === 'DASH') {
      t.torsoPitch = 0.44;
      t.headPitch = -0.50;
      t.armLPitch = 0.90;
      t.armRPitch = 0.80;
      t.armLRoll = 0.24;
      t.armRRoll = -0.24;
      t.foreLPitch = -0.35;
      t.foreRPitch = -0.35;
      t.mantleLift = 0.26;
      t.wingSpread = 0.12;
    } else if (state === 'SLIDE' || state === 'SKIM') {
      t.torsoPitch = 0.38;
      t.torsoYaw = -0.12;
      t.headPitch = -0.44;
      t.armLPitch = -0.52;
      t.armRPitch = 0.72;
      t.armLRoll = 0.34;
      t.armRRoll = -0.26;
      t.foreLPitch = -0.42;
      t.foreRPitch = -0.28;
      t.mantleLift = 0.34;
      t.wingSpread = 0.28;
    } else if (state === 'MANTLE') {
      t.torsoPitch = 0.52;
      t.headPitch = -0.42;
      t.armLPitch = -1.05;
      t.armRPitch = -1.05;
      t.armLRoll = 0.26;
      t.armRRoll = -0.26;
      t.foreLPitch = -0.32;
      t.foreRPitch = -0.32;
      t.mantleLift = 0.22;
      t.wingSpread = 0.10;
    } else if (state === 'JUMP') {
      const rise = Math.max(0, Math.min(1, vy / 10.5));
      t.torsoPitch = 0.08 - rise * 0.12;
      t.headPitch = -0.08;
      t.armLPitch = -0.38;
      t.armRPitch = 0.26;
      t.armLRoll = 0.36;
      t.armRRoll = -0.36;
      t.foreLPitch = -0.52;
      t.foreRPitch = -0.38;
      t.mantleLift = 0.18;
    } else if (state === 'FALL') {
      const fallFactor = Math.max(0, Math.min(1, -vy / 12.0));
      t.torsoPitch = -0.06 + fallFactor * 0.14;
      t.headPitch = 0.12;
      t.armLPitch = -0.62;
      t.armRPitch = -0.58;
      t.armLRoll = 0.58 + fallFactor * 0.18;
      t.armRRoll = -(0.58 + fallFactor * 0.18);
      t.foreLPitch = -0.28;
      t.foreRPitch = -0.28;
      t.mantleLift = 0.32;
      t.wingSpread = 0.16;
    } else if (state === 'GLIDE') {
      const bank = Math.sin(elapsedTime * 1.6) * 0.04;
      const pitchDeg = extras?.glidePitchDeg ?? 0;
      const pitchRad = (pitchDeg * Math.PI) / 180;
      t.torsoPitch = 0.42 - pitchRad * 0.65;
      t.torsoRoll = bank + this.bankRoll * 0.85;
      t.headPitch = -0.68 + pitchRad * 0.45;
      t.armLPitch = -0.08 - pitchRad * 0.25;
      t.armRPitch = -0.08 - pitchRad * 0.25;
      t.armLRoll = 1.28;
      t.armRRoll = -1.28;
      t.foreLPitch = -0.10;
      t.foreRPitch = -0.10;
      t.wingSpread = 1.0;
      t.mantleLift = 0.0;
    } else if (state === 'CLIMB') {
      const cp = Math.sin(this.climbPhase);
      const cpOpp = Math.sin(this.climbPhase + Math.PI);
      const moveAmt = Math.abs(vy) > 0.2 ? 1.0 : 0.15;
      t.torsoPitch = 0.08;
      t.torsoYaw = cp * 0.16;
      t.headPitch = -0.34;
      t.armLPitch = -1.28 - cp * 0.42 * moveAmt;
      t.armRPitch = -1.28 - cpOpp * 0.42 * moveAmt;
      t.armLRoll = 0.24;
      t.armRRoll = -0.24;
      t.foreLPitch = -(0.52 + Math.max(0, -cp) * 0.45);
      t.foreRPitch = -(0.52 + Math.max(0, -cpOpp) * 0.45);
      t.mantleLift = 0.04;
    } else if (horizSpeed > 0.4) {
      t.torsoPitch += Math.min(0.1, horizSpeed * 0.02);
    }

    // Subtle posture weight during landing compression
    if (this.landingDrop > 0.001) {
      t.torsoPitch += this.landingDrop * 0.72;
      t.headPitch -= this.landingDrop * 0.28;
    }

    // Reactive 2-axis inertia on the mantle/scarf (bone 11: pitch lag + lateral roll swing)
    const accelFwd = extras?.accelForward ?? 0;
    const accelRight = extras?.accelRight ?? 0;
    const turnRate = extras?.turnRate ?? 0;
    if (state !== 'GLIDE') {
      const pitchLag = Math.max(-0.22, Math.min(0.28, accelFwd * 0.008 - vy * 0.022));
      t.mantleLift += pitchLag;
    }
    t.mantleRoll = Math.max(-0.34, Math.min(0.34, -accelRight * 0.012 - turnRate * 0.085 + sway * 0.025));

    // Exhaustion scarf/mantle droop & heavier head
    if (exhausted) {
      t.mantleLift = -0.22;
      t.headPitch += 0.22;
      t.torsoPitch += 0.08;
    }

    // Environmental head glance bias (±35° max)
    const rawGlance = extras?.headGlanceYaw ?? 0;
    const clampedGlance = Math.max(-HEAD_GLANCE_MAX_RAD, Math.min(HEAD_GLANCE_MAX_RAD, rawGlance));
    this.appliedHeadGlanceYaw = clampedGlance;
    t.headYaw += clampedGlance;

    // Mode-specific Upper-Body Overlay
    const mode: UpperBodyMode = extras?.upperBodyMode ?? 'LOCOMOTION';
    if (mode === 'CARRY_RELIC') {
      // Subtle counter-tilt toward right-shoulder floating relic socket (+0.35, +1.45, -0.25)
      t.torsoRoll += 0.085;
      t.torsoPitch += 0.035;
      t.armLRoll = Math.max(t.armLRoll, 0.20);
      t.armLPitch -= 0.14;
      t.foreLPitch = Math.min(t.foreLPitch, -0.45);
    }

    if (mode === 'COMBAT_AIM' && ENABLE_COMBAT_STANCE) {
      const aimYaw = extras?.aimYaw ?? 0;
      const moveYaw = extras?.moveYaw ?? 0;
      const split = computeCombatAimSplit(aimYaw - moveYaw, this.aimFlipSide);
      this.aimFlipSide = split.flipSide;
      const elev = Math.max(-0.55, Math.min(0.65, extras?.aimPitch ?? 0));
      const recoil = Math.max(0, Math.min(1, extras?.recoilKick ?? 0));
      const totalArmPitch = -Math.PI * 0.5 - elev - recoil * 0.14;

      // 25% Pelvis counter-twist, full upper-body alignment toward aim direction
      this.tgt.pelvisYaw = split.pelvisYaw;
      t.torsoYaw = split.torsoYaw - split.pelvisYaw * 2.0;
      t.torsoPitch = Math.max(0.06, t.torsoPitch * 0.55 + recoil * 0.05);

      // Head tracks directly down the sights
      t.headYaw = 0;
      t.headPitch = -elev * 0.65 - 0.08;

      // Right arm drives Grease Gun barrel straight downrange + 90ms recoil kickback
      t.armRPitch = totalArmPitch * 0.74;
      t.armRRoll = -0.04;
      t.foreRPitch = totalArmPitch * 0.26;

      // Left arm braces stick magazine or drops/re-seats smoothly across 1.6s reload
      if (extras?.isReloading) {
        const rp = Math.max(0, Math.min(1, extras.reloadProgress ?? 0));
        const pullWave = Math.sin(rp * Math.PI);
        t.armLPitch = -0.58 + pullWave * 0.42;
        t.armLRoll = 0.06 + pullWave * 0.16;
        t.foreLPitch = -0.92 + pullWave * 0.55;
      } else {
        t.armLPitch = totalArmPitch * 0.64;
        t.armLRoll = -0.34;
        t.foreLPitch = -0.54;
      }

      if (recoil > 0.05) {
        t.mantleLift += recoil * 0.16;
      }
    } else {
      // Split camera-following yaw across Torso (bone 1) & Head (bone 2) + pitch on Head
      const idleOrWalk = state === 'IDLE' || (state === 'RUN' && Boolean(extras?.quietWalk));
      const torsoShare = idleOrWalk ? 0.3 : 0.15;
      const headShare = idleOrWalk ? 0.7 : 0.85;
      t.torsoYaw += this.camFollowYaw * torsoShare;
      t.headYaw += this.camFollowYaw * headShare;
      t.headPitch += this.camFollowPitch;
    }
  }

  private composeSkinMatrices(): void {
    const c = this.cur;

    for (let i = 0; i < WANDERER_BONE_COUNT; i++) {
      const parent = BONE_PARENT[i];
      const piv = BONE_PIVOT[i];
      const ox = parent >= 0 ? piv[0] - BONE_PIVOT[parent][0] : piv[0];
      const oy = parent >= 0 ? piv[1] - BONE_PIVOT[parent][1] : piv[1];
      const oz = parent >= 0 ? piv[2] - BONE_PIVOT[parent][2] : piv[2];

      let rx = 0;
      let ry = 0;
      let rz = 0;
      let ty = oy;

      switch (i) {
        case WandererBone.Pelvis:
          ty += c.pelvisY;
          rx = c.pelvisPitch;
          ry = c.pelvisYaw;
          rz = c.pelvisRoll;
          break;
        case WandererBone.Torso:
          rx = c.torsoPitch;
          ry = c.torsoYaw;
          rz = c.torsoRoll;
          break;
        case WandererBone.Head:
          rx = c.headPitch;
          ry = c.headYaw;
          break;
        case WandererBone.LeftUpperArm:
          rx = c.armLPitch;
          rz = c.armLRoll;
          break;
        case WandererBone.RightUpperArm:
          rx = c.armRPitch;
          rz = c.armRRoll;
          break;
        case WandererBone.LeftForearm:
          rx = c.foreLPitch;
          break;
        case WandererBone.RightForearm:
          rx = c.foreRPitch;
          break;
        case WandererBone.LeftThigh:
          rx = c.thighLPitch;
          rz = c.thighLRoll;
          break;
        case WandererBone.RightThigh:
          rx = c.thighRPitch;
          rz = c.thighRRoll;
          break;
        case WandererBone.LeftShin:
          rx = c.shinLPitch;
          break;
        case WandererBone.RightShin:
          rx = c.shinRPitch;
          break;
        case WandererBone.MantleWingSpread:
          rx = c.mantleLift;
          rz = c.mantleRoll;
          break;
      }

      setLocalBoneTransform(this.localMat, ox, ty, oz, rx, ry, rz);

      if (parent >= 0) {
        multiplyMat4(this.worldMats[i], this.worldMats[parent], this.localMat);
      } else {
        this.worldMats[i].set(this.localMat);
      }

      setTranslationMat4(this.invBindMat, -piv[0], -piv[1], -piv[2]);
      multiplyMat4(this.skinMat, this.worldMats[i], this.invBindMat);
      this.boneMatrices.set(this.skinMat, i * 16);
    }

    // Update dormant right-shoulder socket transformed strictly by Torso skin matrix
    const torsoSkin = this.boneMatrices.subarray(WandererBone.Torso * 16, (WandererBone.Torso + 1) * 16);
    transformPointMat4(
      torsoSkin,
      DORMANT_RELIC_SOCKET_LOCAL[0],
      DORMANT_RELIC_SOCKET_LOCAL[1],
      DORMANT_RELIC_SOCKET_LOCAL[2],
      this.dormantSocketRigPos
    );

    // Update exact RightForearm Grease Gun muzzle tip (-0.234, 0.84 - 0.36 = 0.48, 0.02)
    const foreRSkin = this.boneMatrices.subarray(WandererBone.RightForearm * 16, (WandererBone.RightForearm + 1) * 16);
    transformPointMat4(foreRSkin, -0.234, 0.48, 0.02, this.muzzleRigPos);
  }
}

export class PlayerMesh implements DisposableResource {
  readonly rig = new WandererRig();
  readonly triangleCount: number;
  private vao: WebGLVertexArrayObject | null = null;
  private vbo: WebGLBuffer | null = null;
  private ibo: WebGLBuffer | null = null;
  private indexCount = 0;

  constructor(gl: WebGL2RenderingContext) {
    const geo = buildWandererGeometry();
    this.triangleCount = geo.triangleCount;
    this.indexCount = geo.indices.length;

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    const ibo = gl.createBuffer();
    if (!vao || !vbo || !ibo) {
      if (vao) gl.deleteVertexArray(vao);
      if (vbo) gl.deleteBuffer(vbo);
      if (ibo) gl.deleteBuffer(ibo);
      throw new Error('Failed to create Wanderer GPU buffers.');
    }

    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, geo.vertices, gl.STATIC_DRAW);

    // loc 0: aPosition (vec3)
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, WANDERER_STRIDE_BYTES, 0);
    // loc 1: aNormal (vec3)
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, WANDERER_STRIDE_BYTES, 12);
    // loc 2: aColor (vec3)
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, WANDERER_STRIDE_BYTES, 24);
    // loc 3: aBoneIndex (float)
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 1, gl.FLOAT, false, WANDERER_STRIDE_BYTES, 36);
    // loc 4: aClothWeight (float)
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 1, gl.FLOAT, false, WANDERER_STRIDE_BYTES, 40);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geo.indices, gl.STATIC_DRAW);

    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    this.vao = vao;
    this.vbo = vbo;
    this.ibo = ibo;
  }

  /** Renders the entire articulated Wanderer Silhouette in 1 single indexed draw call. */
  draw(
    gl: WebGL2RenderingContext,
    bindVao: (vao: WebGLVertexArrayObject | null) => void
  ): void {
    if (!this.vao || this.indexCount === 0) return;
    bindVao(this.vao);
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_SHORT, 0);
  }

  dispose(gl: WebGL2RenderingContext): void {
    if (this.vao) {
      gl.deleteVertexArray(this.vao);
      this.vao = null;
    }
    if (this.vbo) {
      gl.deleteBuffer(this.vbo);
      this.vbo = null;
    }
    if (this.ibo) {
      gl.deleteBuffer(this.ibo);
      this.ibo = null;
    }
    this.indexCount = 0;
  }
}
