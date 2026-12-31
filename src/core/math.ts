/**
 * Zero-allocation 4x4 matrix & vector math helpers for raw WebGL 2.
 * All functions write directly into pre-allocated Float32Array outputs.
 */

export function createMat4(): Float32Array {
  const m = new Float32Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

export function setIdentity(out: Float32Array): void {
  out.fill(0);
  out[0] = 1;
  out[5] = 1;
  out[10] = 1;
  out[15] = 1;
}

export function setPerspective(
  out: Float32Array,
  fovYRad: number,
  aspect: number,
  near: number,
  far: number
): void {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);

  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
}

export function setLookAt(
  out: Float32Array,
  eyeX: number,
  eyeY: number,
  eyeZ: number,
  targetX: number,
  targetY: number,
  targetZ: number,
  upX = 0,
  upY = 1,
  upZ = 0
): void {
  let zx = eyeX - targetX;
  let zy = eyeY - targetY;
  let zz = eyeZ - targetZ;
  let len = Math.hypot(zx, zy, zz);
  if (len < 1e-6) {
    zz = 1;
    len = 1;
  }
  zx /= len;
  zy /= len;
  zz /= len;

  let xx = upY * zz - upZ * zy;
  let xy = upZ * zx - upX * zz;
  let xz = upX * zy - upY * zx;
  len = Math.hypot(xx, xy, xz);
  if (len < 1e-6) {
    xx = 1;
    xy = 0;
    xz = 0;
  } else {
    xx /= len;
    xy /= len;
    xz /= len;
  }

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  out[0] = xx;
  out[1] = yx;
  out[2] = zx;
  out[3] = 0;
  out[4] = xy;
  out[5] = yy;
  out[6] = zy;
  out[7] = 0;
  out[8] = xz;
  out[9] = yz;
  out[10] = zz;
  out[11] = 0;
  out[12] = -(xx * eyeX + xy * eyeY + xz * eyeZ);
  out[13] = -(yx * eyeX + yy * eyeY + yz * eyeZ);
  out[14] = -(zx * eyeX + zy * eyeY + zz * eyeZ);
  out[15] = 1;
}

export function multiplyMat4(out: Float32Array, a: Float32Array, b: Float32Array): void {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

  for (let i = 0; i < 4; i++) {
    const col = i * 4;
    const b0 = b[col];
    const b1 = b[col + 1];
    const b2 = b[col + 2];
    const b3 = b[col + 3];
    out[col] = b0 * a00 + b1 * a10 + b2 * a20 + b3 * a30;
    out[col + 1] = b0 * a01 + b1 * a11 + b2 * a21 + b3 * a31;
    out[col + 2] = b0 * a02 + b1 * a12 + b2 * a22 + b3 * a32;
    out[col + 3] = b0 * a03 + b1 * a13 + b2 * a23 + b3 * a33;
  }
}

export function setTranslationScaleRotY(
  out: Float32Array,
  tx: number,
  ty: number,
  tz: number,
  rotY: number,
  sx: number,
  sy: number,
  sz: number,
  tiltX = 0
): void {
  const cy = Math.cos(rotY);
  const syr = Math.sin(rotY);
  const cx = Math.cos(tiltX);
  const sxr = Math.sin(tiltX);

  // R = Ry * Rx, then scale local axes
  out[0] = cy * sx;
  out[1] = 0;
  out[2] = -syr * sx;
  out[3] = 0;

  out[4] = syr * sxr * sy;
  out[5] = cx * sy;
  out[6] = cy * sxr * sy;
  out[7] = 0;

  out[8] = syr * cx * sz;
  out[9] = -sxr * sz;
  out[10] = cy * cx * sz;
  out[11] = 0;

  out[12] = tx;
  out[13] = ty;
  out[14] = tz;
  out[15] = 1;
}

export function setTranslation(out: Float32Array, tx: number, ty: number, tz: number): void {
  out[0] = 1; out[1] = 0; out[2] = 0; out[3] = 0;
  out[4] = 0; out[5] = 1; out[6] = 0; out[7] = 0;
  out[8] = 0; out[9] = 0; out[10] = 1; out[11] = 0;
  out[12] = tx; out[13] = ty; out[14] = tz; out[15] = 1;
}

export function damp(current: number, target: number, lambda: number, dt: number): number {
  return current + (target - current) * (1 - Math.exp(-lambda * dt));
}
