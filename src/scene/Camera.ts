/**
 * Zero-allocation 6-plane Gribb-Hartmann frustum extractor & AABB culling camera
 * (Spec §3 RenderQueue/Frustum Culling & §4 scene/Camera.ts).
 */

import type { PlayerState } from '../core/BabylTypes';

export const BASE_FOV_DEG = 56.0;
export const SPRINT_FOV_BOOST_DEG = 3.0;
export const SKIM_FOV_BOOST_DEG = 3.5;
export const GLIDE_FOV_BOOST_DEG = 4.0;
export const DASH_VAULT_FOV_PUNCH_DEG = -2.5;
export const DASH_VAULT_FOV_PUNCH_SEC = 0.04;
export const CAMERA_LOCK_MAX_DIST = 55.0;
export const CAMERA_LOCK_LOS_BREAK_SEC = 2.5;

/** Returns target vertical FOV for monumental framing on 6-inch mobile screens. */
export function getTargetFovDeg(state: PlayerState): number {
  if (state === 'GLIDE') return BASE_FOV_DEG + GLIDE_FOV_BOOST_DEG;
  if (state === 'SKIM' || state === 'SLIDE') return BASE_FOV_DEG + SKIM_FOV_BOOST_DEG;
  if (state === 'SPRINT' || state === 'DASH') return BASE_FOV_DEG + SPRINT_FOV_BOOST_DEG;
  if (state === 'MANTLE') return BASE_FOV_DEG + 1.0;
  return BASE_FOV_DEG;
}

export class FrustumCamera {
  // 6 normalized planes packed as [nx, ny, nz, d] * 6 = 24 floats
  // Order: left, right, bottom, top, near, far
  private readonly planes = new Float32Array(24);

  /**
   * Extracts and normalizes 6 frustum planes from a column-major view-projection
   * matrix. Zero heap allocations.
   */
  extractFrustumPlanes(m: Float32Array): void {
    const p = this.planes;

    // Row 0: m[0], m[4], m[8], m[12]
    // Row 1: m[1], m[5], m[9], m[13]
    // Row 2: m[2], m[6], m[10], m[14]
    // Row 3: m[3], m[7], m[11], m[15]

    // Left: row3 + row0
    p[0] = m[3] + m[0];
    p[1] = m[7] + m[4];
    p[2] = m[11] + m[8];
    p[3] = m[15] + m[12];

    // Right: row3 - row0
    p[4] = m[3] - m[0];
    p[5] = m[7] - m[4];
    p[6] = m[11] - m[8];
    p[7] = m[15] - m[12];

    // Bottom: row3 + row1
    p[8] = m[3] + m[1];
    p[9] = m[7] + m[5];
    p[10] = m[11] + m[9];
    p[11] = m[15] + m[13];

    // Top: row3 - row1
    p[12] = m[3] - m[1];
    p[13] = m[7] - m[5];
    p[14] = m[11] - m[9];
    p[15] = m[15] - m[13];

    // Near: row3 + row2
    p[16] = m[3] + m[2];
    p[17] = m[7] + m[6];
    p[18] = m[11] + m[10];
    p[19] = m[15] + m[14];

    // Far: row3 - row2
    p[20] = m[3] - m[2];
    p[21] = m[7] - m[6];
    p[22] = m[11] - m[10];
    p[23] = m[15] - m[14];

    // Normalize each plane so distance tests are exact
    for (let i = 0; i < 6; i++) {
      const o = i * 4;
      const len = Math.hypot(p[o], p[o + 1], p[o + 2]);
      if (len > 1e-6) {
        const inv = 1.0 / len;
        p[o] *= inv;
        p[o + 1] *= inv;
        p[o + 2] *= inv;
        p[o + 3] *= inv;
      }
    }
  }

  /**
   * Tests an axis-aligned bounding box against the 6 extracted frustum planes.
   * Uses the positive-vertex (p-vertex) test with zero heap allocations.
   */
  isAABBInFrustum(
    minX: number,
    minY: number,
    minZ: number,
    maxX: number,
    maxY: number,
    maxZ: number
  ): boolean {
    const p = this.planes;
    for (let i = 0; i < 6; i++) {
      const o = i * 4;
      const nx = p[o];
      const ny = p[o + 1];
      const nz = p[o + 2];
      const d = p[o + 3];

      const px = nx >= 0 ? maxX : minX;
      const py = ny >= 0 ? maxY : minY;
      const pz = nz >= 0 ? maxZ : minZ;

      if (nx * px + ny * py + nz * pz + d < 0) {
        return false;
      }
    }
    return true;
  }
}

export type CameraMode = 'FOLLOW' | 'FREE';

const FREE_CAM_PITCH_LIMIT = 1.48; // ~85 deg

/**
 * Zero-allocation Creative/Debug Floating Camera controller.
 * - Matches Engine yaw convention: horizontal forward = (-sin(yaw), -cos(yaw)).
 * - Positive pitch looks upward: vertical forward = sin(pitch).
 * - Deliberately applies zero terrain ground clamping so the camera can fly
 *   underground or beneath Bend's glass domain.
 */
export class FreeCamController {
  mode: CameraMode = 'FOLLOW';
  posX = 0;
  posY = 4;
  posZ = 0;
  yaw = 0;
  pitch = 0;

  /**
   * Transitions to FREE mode initialized seamlessly from the current active
   * camera position and look target (no visual snap, NaN-guarded).
   */
  enterFree(
    camPosX: number,
    camPosY: number,
    camPosZ: number,
    camLookX: number,
    camLookY: number,
    camLookZ: number
  ): void {
    this.posX = Number.isFinite(camPosX) ? camPosX : 0;
    this.posY = Number.isFinite(camPosY) ? camPosY : 4;
    this.posZ = Number.isFinite(camPosZ) ? camPosZ : 0;

    const dx = Number.isFinite(camLookX) ? camLookX - this.posX : 0;
    const dy = Number.isFinite(camLookY) ? camLookY - this.posY : 0;
    const dz = Number.isFinite(camLookZ) ? camLookZ - this.posZ : -1;
    const horiz = Math.hypot(dx, dz);

    if (horiz > 1e-5) {
      this.yaw = Math.atan2(-dx, -dz);
      this.pitch = Math.max(
        -FREE_CAM_PITCH_LIMIT,
        Math.min(FREE_CAM_PITCH_LIMIT, Math.atan2(dy, horiz))
      );
    } else if (Math.abs(dy) > 1e-5) {
      this.pitch = dy >= 0 ? FREE_CAM_PITCH_LIMIT : -FREE_CAM_PITCH_LIMIT;
    }

    this.mode = 'FREE';
  }

  /** Returns to FOLLOW mode without modifying stored player/follow state. */
  exitFree(): void {
    this.mode = 'FOLLOW';
  }

  /** Adjusts yaw/pitch from pointer drag deltas (zero allocations). */
  applyLookDelta(dx: number, dy: number, sensitivity = 0.0052): void {
    if (this.mode !== 'FREE') return;
    if (!Number.isFinite(dx) || !Number.isFinite(dy)) return;
    this.yaw -= dx * sensitivity;
    const nextPitch = this.pitch - dy * sensitivity;
    this.pitch = Math.max(-FREE_CAM_PITCH_LIMIT, Math.min(FREE_CAM_PITCH_LIMIT, nextPitch));
  }

  /** Keeps local Free Cam position in lockstep with ±1000m floating-origin shifts. */
  shiftOrigin(shiftX: number, shiftZ: number): void {
    if (!Number.isFinite(shiftX) || !Number.isFinite(shiftZ)) return;
    this.posX -= shiftX;
    this.posZ -= shiftZ;
  }

  /**
   * Advances free-fly position along active camera basis:
   * - `moveX`: +1 right, -1 left
   * - `moveY`: -1 forward (W / stick up), +1 back (S / stick down)
   * - `vertical`: +1 ascend (Space/E/UP), -1 descend (Ctrl/Q/DOWN)
   */
  step(
    dt: number,
    moveX: number,
    moveY: number,
    vertical: number,
    speedMps: number,
    boost: boolean
  ): void {
    if (this.mode !== 'FREE' || !(dt > 0) || !Number.isFinite(dt)) return;
    const mx = Number.isFinite(moveX) ? moveX : 0;
    const my = Number.isFinite(moveY) ? moveY : 0;
    const mv = Number.isFinite(vertical) ? vertical : 0;
    if (mx === 0 && my === 0 && mv === 0) return;

    const sinY = Math.sin(this.yaw);
    const cosY = Math.cos(this.yaw);
    const sinP = Math.sin(this.pitch);
    const cosP = Math.cos(this.pitch);

    // Camera-aligned forward (includes pitch so flying toward look target feels natural)
    const fwdX = -sinY * cosP;
    const fwdY = sinP;
    const fwdZ = -cosY * cosP;
    // Camera horizontal right
    const rightX = cosY;
    const rightZ = -sinY;

    const fwdAmt = -my; // W / stick up gives moveY = -1
    let vx = fwdX * fwdAmt + rightX * mx;
    let vy = fwdY * fwdAmt + mv;
    let vz = fwdZ * fwdAmt + rightZ * mx;

    const len = Math.hypot(vx, vy, vz);
    if (len > 1) {
      const inv = 1 / len;
      vx *= inv;
      vy *= inv;
      vz *= inv;
    }

    const effSpeed = speedMps * (boost ? 2.5 : 1.0);
    this.posX += vx * effSpeed * dt;
    this.posY += vy * effSpeed * dt;
    this.posZ += vz * effSpeed * dt;
  }

  /** Writes the forward look target point at `dist` meters ahead of the Free Cam. */
  getLookTarget(dist: number, out: { x: number; y: number; z: number }): void {
    const sinY = Math.sin(this.yaw);
    const cosY = Math.cos(this.yaw);
    const sinP = Math.sin(this.pitch);
    const cosP = Math.cos(this.pitch);
    out.x = this.posX - sinY * cosP * dist;
    out.y = this.posY + sinP * dist;
    out.z = this.posZ - cosY * cosP * dist;
  }

  /** Writes the normalized horizontal forward direction on XZ. */
  getForwardXZ(out: { x: number; z: number }): void {
    out.x = -Math.sin(this.yaw);
    out.z = -Math.cos(this.yaw);
  }
}

