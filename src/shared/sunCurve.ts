/**
 * Coupled 3-stop desaturated sun-elevation palette curve (Stage 2 Blueprint §2 Trap #4).
 * Single normalized `sunPhase` in [0, 1] interpolates sun direction, sun irradiance,
 * petrol-slate ambient fill, horizon fog, sky zenith/horizon, and reed SSS tint together.
 *
 * Stop 0 (0.0): Chalk Haze   (#DCD8D0 concrete / #9AA1A6 fog / #14171D shadow)
 * Stop 1 (0.5): Ash-Amber    (warm muted dusk wash, low raking amber-chalk sun)
 * Stop 2 (1.0): Petrol Dusk  (cold bruised petrol-slate sky, low ember horizon)
 */

export interface SunPaletteStop {
  label: 'Chalk Haze' | 'Ash-Amber' | 'Petrol Dusk';
  phase: number;
  sunDir: [number, number, number];
  sunColor: [number, number, number];
  sunIntensity: number;
  ambientColor: [number, number, number];
  fogColor: [number, number, number];
  fogDensity: number;
  skyHorizon: [number, number, number];
  skyMid: [number, number, number];
  skyZenith: [number, number, number];
  sssColor: [number, number, number];
  waterTint: [number, number, number];
  exposure: number;
}

export const SUN_STOPS: readonly SunPaletteStop[] = [
  {
    label: 'Chalk Haze',
    phase: 0.0,
    sunDir: [0.36, 0.34, -0.87],
    sunColor: [0.96, 0.94, 0.9], // warm chalk #DCD8D0 feel in linear
    sunIntensity: 1.95,
    ambientColor: [0.055, 0.068, 0.09], // cold bruised petrol-slate #14171D fill
    fogColor: [0.37, 0.4, 0.425], // dusty mineral mist #9AA1A6 (linear)
    fogDensity: 0.0029,
    skyHorizon: [0.46, 0.48, 0.5],
    skyMid: [0.27, 0.3, 0.33],
    skyZenith: [0.11, 0.135, 0.165],
    sssColor: [0.76, 0.71, 0.56], // bleached reed straw warm glow
    waterTint: [0.18, 0.21, 0.24],
    exposure: 1.0,
  },
  {
    label: 'Ash-Amber',
    phase: 0.5,
    sunDir: [0.58, 0.17, -0.79],
    sunColor: [1.0, 0.72, 0.48], // desaturated ochre-amber
    sunIntensity: 2.0,
    ambientColor: [0.045, 0.048, 0.062],
    fogColor: [0.28, 0.24, 0.22],
    fogDensity: 0.0033,
    skyHorizon: [0.44, 0.31, 0.24],
    skyMid: [0.16, 0.15, 0.18],
    skyZenith: [0.048, 0.058, 0.09],
    sssColor: [0.98, 0.6, 0.34],
    waterTint: [0.14, 0.125, 0.13],
    exposure: 0.98,
  },
  {
    label: 'Petrol Dusk',
    phase: 1.0,
    sunDir: [0.72, 0.08, -0.69],
    sunColor: [0.85, 0.42, 0.29], // oxidized rust-ember dusk sun
    sunIntensity: 1.15,
    ambientColor: [0.016, 0.026, 0.042], // deep bruised petrol-slate
    fogColor: [0.042, 0.062, 0.088],
    fogDensity: 0.0039,
    skyHorizon: [0.11, 0.095, 0.115],
    skyMid: [0.032, 0.052, 0.082],
    skyZenith: [0.008, 0.016, 0.03],
    sssColor: [0.84, 0.36, 0.24], // oxidized rust backlight glow
    waterTint: [0.018, 0.032, 0.048],
    exposure: 0.94,
  },
];

export interface SunUniformBuffers {
  sunDir: Float32Array;
  sunColor: Float32Array;
  ambientColor: Float32Array;
  fogColor: Float32Array;
  skyHorizon: Float32Array;
  skyMid: Float32Array;
  skyZenith: Float32Array;
  sssColor: Float32Array;
  waterTint: Float32Array;
  sunIntensity: number;
  fogDensity: number;
  exposure: number;
  label: 'Chalk Haze' | 'Ash-Amber' | 'Petrol Dusk';
}

export function createSunUniformBuffers(): SunUniformBuffers {
  return {
    sunDir: new Float32Array(3),
    sunColor: new Float32Array(3),
    ambientColor: new Float32Array(3),
    fogColor: new Float32Array(3),
    skyHorizon: new Float32Array(3),
    skyMid: new Float32Array(3),
    skyZenith: new Float32Array(3),
    sssColor: new Float32Array(3),
    waterTint: new Float32Array(3),
    sunIntensity: 1.95,
    fogDensity: 0.0029,
    exposure: 1.0,
    label: 'Chalk Haze',
  };
}

function lerpVec3(
  out: Float32Array,
  a: readonly [number, number, number],
  b: readonly [number, number, number],
  t: number
): void {
  out[0] = a[0] + (b[0] - a[0]) * t;
  out[1] = a[1] + (b[1] - a[1]) * t;
  out[2] = a[2] + (b[2] - a[2]) * t;
}

/**
 * Evaluates the 3-stop coupled palette curve into pre-allocated Float32Array buffers.
 * Zero heap allocations — safe to call every frame.
 */
export function evaluateSunCurve(phaseRaw: number, out: SunUniformBuffers): void {
  const phase = phaseRaw < 0 ? 0 : phaseRaw > 1 ? 1 : phaseRaw;
  const s0 = phase < 0.5 ? SUN_STOPS[0] : SUN_STOPS[1];
  const s1 = phase < 0.5 ? SUN_STOPS[1] : SUN_STOPS[2];
  const localT = phase < 0.5 ? phase * 2.0 : (phase - 0.5) * 2.0;
  // Smooth ease for natural twilight transitions
  const t = localT * localT * (3.0 - 2.0 * localT);

  lerpVec3(out.sunDir, s0.sunDir, s1.sunDir, t);
  const len = Math.hypot(out.sunDir[0], out.sunDir[1], out.sunDir[2]) || 1.0;
  out.sunDir[0] /= len;
  out.sunDir[1] /= len;
  out.sunDir[2] /= len;

  lerpVec3(out.sunColor, s0.sunColor, s1.sunColor, t);
  lerpVec3(out.ambientColor, s0.ambientColor, s1.ambientColor, t);
  lerpVec3(out.fogColor, s0.fogColor, s1.fogColor, t);
  lerpVec3(out.skyHorizon, s0.skyHorizon, s1.skyHorizon, t);
  lerpVec3(out.skyMid, s0.skyMid, s1.skyMid, t);
  lerpVec3(out.skyZenith, s0.skyZenith, s1.skyZenith, t);
  lerpVec3(out.sssColor, s0.sssColor, s1.sssColor, t);
  lerpVec3(out.waterTint, s0.waterTint, s1.waterTint, t);

  out.sunIntensity = s0.sunIntensity + (s1.sunIntensity - s0.sunIntensity) * t;
  out.fogDensity = s0.fogDensity + (s1.fogDensity - s0.fogDensity) * t;
  out.exposure = s0.exposure + (s1.exposure - s0.exposure) * t;

  if (phase < 0.25) {
    out.label = 'Chalk Haze';
  } else if (phase < 0.75) {
    out.label = 'Ash-Amber';
  } else {
    out.label = 'Petrol Dusk';
  }
}
