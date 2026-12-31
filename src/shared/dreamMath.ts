/**
 * Pure, deterministic procedural dreamspace heightfield math for who Are — Stage 2.
 * Shared identically between the main thread (player snapping, climbing, camera ground
 * clearance) and chunk.worker.ts (atomic terrain + perimeter skirts + Bridson foliage).
 *
 * Tuning:
 * - Vast serene ~75% dead-flat Mirror Flats (y = 0.0) separating isolated dramatic ridges
 * - Non-stacking height composition (Math.max capped at 27m)
 * - Anti-aliased terrace bevels & Voronoi wall widths suited to 2.5m vertex spacing
 * - Full-avalanche Math.imul 2D integer hash (zero axis mirroring, zero far-distance drift)
 * - Ridged stone causeways, stepped amphitheater craters, and directional strata stretching
 * - Uniform origin-agnostic terrain + flattened landmark pads + deterministic safe spawn
 *
 * ZERO allocations per call — safe inside hot loops and workers.
 */

import type { FloatingOriginResult } from '../core/BabylTypes';
import {
  DOORWAY_HEIGHT_METERS,
  DOORWAY_WIDTH_METERS,
  getLandmarkFlattenFactor,
  getNearbyLandmarks,
  getNearestLandmark,
} from './landmarkGrid';

export { DOORWAY_HEIGHT_METERS, DOORWAY_WIDTH_METERS };
export type { FloatingOriginResult };

export const CHUNK_SIZE = 160; // meters per chunk edge (5x5 = 800m streamed vista)
export const CHUNK_SEGMENTS = 64; // 65x65 + skirts = 4,485 verts (< 65,535 Uint16 cap)
export const CHUNK_GRID_RADIUS = 2; // 5x5 concentric grid around player (-2..+2)
export const SKIRT_DEPTH = 16.0; // downward vertical perimeter skirt seals chunk borders
export const FLOATING_ORIGIN_THRESHOLD = 1000; // shift origin when |player| > 1000m
export const MIRROR_FLAT_WATER_Y = 0.0; // planar reflection surface elevation

export const TERRACE_STEP_HEIGHT = 2.8;
export const MAX_TERRAIN_HEIGHT = 27.0;
export const WORLD_SEED = 0x4729137d;
export const WORLD_SEED_STORAGE_KEY = 'whoare.world.seed.v1';
const WORLD_SEED_INT = WORLD_SEED;

/** Deterministic 32-bit avalanche mixer (returns unsigned uint32). */
export function mix32(v: number): number {
  let h = v | 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}

let currentWorldSeed = 0;
let worldSeedHashInt = WORLD_SEED_INT;
let seedOffsetX = 0.0;
let seedOffsetZ = 0.0;

/**
 * Sets the active deterministic world seed (uint32).
 * When `seed === 0`, keeps offsets at (0, 0) and exact original hash constants
 * so existing unit tests remain 100% bit-for-bit deterministic.
 */
export function setWorldSeed(seed: number): number {
  const normalized = Number.isFinite(seed) ? (seed >>> 0) : 0;
  currentWorldSeed = normalized;
  if (normalized === 0) {
    worldSeedHashInt = WORLD_SEED_INT;
    seedOffsetX = 0.0;
    seedOffsetZ = 0.0;
  } else {
    worldSeedHashInt = (WORLD_SEED_INT ^ mix32(normalized)) | 0;
    // Bounded integer offsets in [-16384, +16384] derived purely from mix32
    seedOffsetX = (mix32(normalized ^ 0x9e3779b9) % 32769) - 16384;
    seedOffsetZ = (mix32(normalized ^ 0x85ebca6b) % 32769) - 16384;
  }
  return currentWorldSeed;
}

export function getWorldSeed(): number {
  return currentWorldSeed;
}

/** Formats a uint32 world seed as an 8-character uppercase hex ID. */
export function formatWorldSeed(seed: number): string {
  return (seed >>> 0).toString(16).toUpperCase().padStart(8, '0');
}

/** Generates a fresh non-zero uint32 world seed. */
export function mintRandomWorldSeed(): number {
  let candidate = 0;
  if (typeof globalThis.crypto !== 'undefined' && typeof globalThis.crypto.getRandomValues === 'function') {
    const buf = new Uint32Array(1);
    globalThis.crypto.getRandomValues(buf);
    candidate = buf[0] >>> 0;
  } else {
    candidate = (mix32((Date.now() | 0) ^ Math.imul((Math.random() * 0x7fffffff) | 0, 0x9e3779b1))) >>> 0;
  }
  return candidate === 0 ? 1 : candidate;
}

function parseSeedParam(raw: string | null): number | null {
  if (raw === null) return null;
  const trimmed = raw.trim().toLowerCase();
  if (!trimmed) return null;
  if (trimmed === 'random') return mintRandomWorldSeed();
  if (/^0x[0-9a-f]+$/.test(trimmed)) {
    const val = Number.parseInt(trimmed.slice(2), 16);
    return Number.isFinite(val) ? (val >>> 0) : null;
  }
  if (/^\d+$/.test(trimmed)) {
    const val = Number.parseInt(trimmed, 10);
    return Number.isFinite(val) ? (val >>> 0) : null;
  }
  return null;
}

/**
 * Resolves boot world seed in priority order:
 *   1. URL `?seed=<number|0xhex|random>`
 *   2. localStorage (`whoare.world.seed.v1`)
 *   3. Fresh non-zero uint32 seed (persisted to localStorage)
 */
export function resolveBootWorldSeed(): number {
  let storage: Storage | null = null;
  if (typeof window !== 'undefined') {
    try {
      storage = window.localStorage;
    } catch {
      storage = null;
    }
  }

  let urlSeed: number | null = null;
  if (typeof window !== 'undefined') {
    try {
      const params = new URLSearchParams(window.location.search);
      urlSeed = parseSeedParam(params.get('seed'));
    } catch {
      urlSeed = null;
    }
  }

  if (urlSeed !== null) {
    try {
      storage?.setItem(WORLD_SEED_STORAGE_KEY, String(urlSeed >>> 0));
    } catch {
      // Ignore restricted storage errors
    }
    return urlSeed >>> 0;
  }

  try {
    const saved = storage?.getItem(WORLD_SEED_STORAGE_KEY) ?? null;
    const parsedSaved = parseSeedParam(saved);
    if (parsedSaved !== null) {
      return parsedSaved >>> 0;
    }
  } catch {
    // Ignore restricted storage errors
  }

  const minted = mintRandomWorldSeed();
  try {
    storage?.setItem(WORLD_SEED_STORAGE_KEY, String(minted));
  } catch {
    // Ignore restricted storage errors
  }
  return minted;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/**
 * Full-avalanche 32-bit integer 2D hash returning [0, 1).
 * Uses Math.imul mixing with independent channel seeds — handles negative (ix, iz)
 * cleanly with zero axis mirroring and zero far-distance precision degradation.
 */
function intHash2D(ix: number, iz: number, salt: number): number {
  let h = (Math.imul(ix | 0, 0x27d4eb2d) ^ Math.imul(iz | 0, 0x165667b1) ^ Math.imul(salt | 0, 0x85ebca6b) ^ worldSeedHashInt) | 0;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296.0;
}

/** Smooth value noise in [0, 1]. */
function valueNoise(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;

  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);

  const a = intHash2D(ix, iz, 1);
  const b = intHash2D(ix + 1, iz, 1);
  const c = intHash2D(ix, iz + 1, 1);
  const d = intHash2D(ix + 1, iz + 1, 1);

  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

/** 3-octave fractional Brownian motion in [0, 1]. */
export function fbm3(x: number, z: number): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let i = 0; i < 3; i++) {
    sum += valueNoise(x * freq, z * freq) * amp;
    norm += amp;
    freq *= 2.07;
    amp *= 0.48;
  }
  return sum / norm;
}

/** Smooth gradient-like 2D simplex noise in [-1, 1] for low-frequency ridged causeways. */
const F2 = 0.5 * (Math.sqrt(3.0) - 1.0);
const G2 = (3.0 - Math.sqrt(3.0)) / 6.0;

function gradDot2(ix: number, iz: number, dx: number, dz: number): number {
  const h = intHash2D(ix, iz, 59) * Math.PI * 2.0;
  return Math.cos(h) * dx + Math.sin(h) * dz;
}

function simplex2D(x: number, z: number): number {
  const s = (x + z) * F2;
  const i = Math.floor(x + s);
  const j = Math.floor(z + s);
  const t = (i + j) * G2;
  const x0 = x - (i - t);
  const z0 = z - (j - t);

  const i1 = x0 > z0 ? 1 : 0;
  const j1 = x0 > z0 ? 0 : 1;

  const x1 = x0 - i1 + G2;
  const z1 = z0 - j1 + G2;
  const x2 = x0 - 1.0 + 2.0 * G2;
  const z2 = z0 - 1.0 + 2.0 * G2;

  let n0 = 0.0;
  let t0 = 0.5 - x0 * x0 - z0 * z0;
  if (t0 > 0.0) {
    t0 *= t0;
    n0 = t0 * t0 * gradDot2(i, j, x0, z0);
  }

  let n1 = 0.0;
  let t1 = 0.5 - x1 * x1 - z1 * z1;
  if (t1 > 0.0) {
    t1 *= t1;
    n1 = t1 * t1 * gradDot2(i + i1, j + j1, x1, z1);
  }

  let n2 = 0.0;
  let t2 = 0.5 - x2 * x2 - z2 * z2;
  if (t2 > 0.0) {
    t2 *= t2;
    n2 = t2 * t2 * gradDot2(i + 1, j + 1, x2, z2);
  }

  return 70.0 * (n0 + n1 + n2);
}

// Pre-allocated scratch output for zero-allocation Voronoi queries
const voronoiScratch = { f1: 8.0, f2: 8.0, cx: 0, cz: 0 };

/** Voronoi F1, F2, and winning cell ID for monolith walls and amphitheater craters. */
function voronoiCellData(x: number, z: number): typeof voronoiScratch {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;

  let f1 = 8.0;
  let f2 = 8.0;
  let bestCx = ix;
  let bestCz = iz;

  for (let oz = -1; oz <= 1; oz++) {
    for (let ox = -1; ox <= 1; ox++) {
      const cx = ix + ox;
      const cz = iz + oz;
      const rx = ox + 0.15 + 0.7 * intHash2D(cx, cz, 17) - fx;
      const rz = oz + 0.15 + 0.7 * intHash2D(cx, cz, 31) - fz;
      const d = Math.hypot(rx, rz);
      if (d < f1) {
        f2 = f1;
        f1 = d;
        bestCx = cx;
        bestCz = cz;
      } else if (d < f2) {
        f2 = d;
      }
    }
  }

  voronoiScratch.f1 = f1;
  voronoiScratch.f2 = f2;
  voronoiScratch.cx = bestCx;
  voronoiScratch.cz = bestCz;
  return voronoiScratch;
}

/** Brutalist stepped plateau quantizer widened for clean 2.5m mesh anti-aliasing. */
function quantizeWithBevel(h: number, stepHeight: number, bevelWidth: number): number {
  const scaled = h / stepHeight;
  const base = Math.floor(scaled);
  const f = scaled - base;
  const bevel = smoothstep(0.5 - bevelWidth, 0.5 + bevelWidth, f);
  return (base + bevel) * stepHeight;
}

/** Polynomial smooth maximum (soft floor easing) for seamless ridge/terrace/plain blends without lifting y=0 Mirror Flats. */
function smax(a: number, b: number, k: number): number {
  const minV = Math.min(a, b);
  if (minV <= 0.0) return Math.max(a, b);
  const kk = Math.min(k, minV * 2.0);
  if (kk <= 0.0001) return Math.max(a, b);
  const h = Math.max(kk - Math.abs(a - b), 0.0) / kk;
  return Math.max(a, b) + h * h * kk * 0.25;
}

/**
 * Primary deterministic height function for the entire dreamspace.
 * Keeps ~75% of the world eerily dead-flat Mirror Flats (y = 0.0), with
 * isolated brutalist terraced islands and non-stacking monolith ridges capped at 27m.
 */
export function getDreamHeight(x: number, z: number): number {
  // Flatten strictly inside every hashed 1500m landmark footprint (canonical unshifted coords)
  const landmarkMask = getLandmarkFlattenFactor(x, z);
  if (landmarkMask <= 0.0001) {
    return 0.0;
  }

  // Apply bounded world-seed offset strictly to continuous terrain/noise sampling
  const sx = x + seedOffsetX;
  const sz = z + seedOffsetZ;

  // 1. Subtle macro domain warping (halved spatial feel)
  const warpX = (fbm3(sx * 0.0018 + 11.4, sz * 0.0018 - 4.7) - 0.5) * 32.0;
  const warpZ = (fbm3(sx * 0.0018 - 19.2, sz * 0.0018 + 8.3) - 0.5) * 32.0;
  const wx = sx + warpX;
  const wz = sz + warpZ;

  // 2. Vast negative-space masks (halved macro frequencies, tuned to ~75% global dead-flat Mirror Flats)
  const regionNoise = fbm3(wx * 0.0018 + 14.7, wz * 0.0018 + 9.3);
  const negativeSpaceMask = smoothstep(0.615, 0.725, regionNoise);

  const ridgeRegionNoise = fbm3(wx * 0.0013 - 6.2, wz * 0.0013 + 21.8);
  const ridgeRegionMask = smoothstep(0.645, 0.745, ridgeRegionNoise);

  // 2b. Ridged stone causeways cutting across Mirror Flats (|simplex| < threshold)
  const causewayWarp = (fbm3(sx * 0.0009 + 7.1, sz * 0.0009 - 3.3) - 0.5) * 0.12;
  const causewayRaw = Math.abs(simplex2D(sx * 0.00115 + 4.2 + causewayWarp, sz * 0.00115 - 6.8));
  const causewayMask = 1.0 - smoothstep(0.016, 0.036, causewayRaw);
  const causewayH = causewayMask * 0.72;

  // 2c. Occasional concentric stepped amphitheater craters around Voronoi cell centers
  const craterCell = voronoiCellData(wx * 0.0034 + 3.7, wz * 0.0034 - 5.1);
  let craterH = 0.0;
  const craterChance = intHash2D(craterCell.cx, craterCell.cz, 71);
  if (craterChance > 0.79 && craterCell.f1 < 0.44) {
    // Low raised outer rim sloping down into concentric stepped circular amphitheater tiers
    const t = craterCell.f1 / 0.44; // 0 = center, 1 = outer rim skirt
    const rim = smoothstep(0.56, 0.78, t) * (1.0 - smoothstep(0.84, 1.0, t));
    const bowl = (1.0 - smoothstep(0.08, 0.62, t)) * -2.6;
    const rawCrater = rim * 3.8 + bowl;
    craterH = quantizeWithBevel(rawCrater, 0.95, 0.18);
  }

  if (
    negativeSpaceMask <= 0.0001 &&
    ridgeRegionMask <= 0.0001 &&
    causewayH <= 0.0001 &&
    Math.abs(craterH) <= 0.0001
  ) {
    return 0.0;
  }

  // 3. Brutalist quantized plateaus attenuated smoothly on steep macro-slopes (> 0.65)
  let terracedH = 0.0;
  if (negativeSpaceMask > 0.0001) {
    const rawPlateau = fbm3(wx * 0.0068 * 0.65 + 5.7, wz * 0.0068 * 1.6 + 2.3);
    const dxMacro = fbm3((wx + 4.0) * 0.0068 * 0.65 + 5.7, wz * 0.0068 * 1.6 + 2.3) - rawPlateau;
    const dzMacro = fbm3(wx * 0.0068 * 0.65 + 5.7, (wz + 4.0) * 0.0068 * 1.6 + 2.3) - rawPlateau;
    const macroSlope = Math.hypot(dxMacro, dzMacro) * 7.5;
    const steepBlend = smoothstep(0.65, 1.15, macroSlope);
    const unsteppedH = Math.pow(clamp01(rawPlateau * 1.15 - 0.16), 1.25) * 24.0;
    const steppedH = quantizeWithBevel(unsteppedH, TERRACE_STEP_HEIGHT, 0.22);
    terracedH = (steppedH + (unsteppedH - steppedH) * steepBlend) * negativeSpaceMask;
  }

  // 4. Isolated widened Voronoi monolith ridges & restrained sunken seams (-3.8m)
  let wallHeight = 0.0;
  let trenchDepth = 0.0;
  if (ridgeRegionMask > 0.0001) {
    const wallCell = voronoiCellData(wx * 0.0052 - 9.4, wz * 0.0052 + 12.1);
    const trenchField = wallCell.f2 - wallCell.f1;
    const monolithWallProfile = 1.0 - smoothstep(0.0, 0.165, trenchField);
    const trenchBand =
      smoothstep(0.165, 0.21, trenchField) * (1.0 - smoothstep(0.24, 0.30, trenchField));

    wallHeight = monolithWallProfile * 26.5 * ridgeRegionMask;
    // Keep trenches strictly tied to interior ridge bases so Mirror Flats never tear
    const trenchGate = smoothstep(0.22, 0.55, ridgeRegionMask);
    trenchDepth = -trenchBand * 3.8 * trenchGate;
  }

  // Soft-max non-stacking composition capped cleanly at MAX_TERRAIN_HEIGHT (27m)
  const baseBlend = smax(terracedH, wallHeight, 0.9);
  const featureBlend = smax(causewayH, craterH, 0.35);
  const positiveH = Math.min(MAX_TERRAIN_HEIGHT, smax(baseBlend, featureBlend, 0.45));
  const negativeH = Math.min(trenchDepth, craterH < 0.0 ? craterH : 0.0);
  const combinedH = positiveH > 0.01 ? positiveH : negativeH;

  return combinedH * landmarkMask;
}

export interface SpawnPoint {
  x: number;
  y: number;
  z: number;
  facingYaw: number;
  nearestLandmarkDist: number;
  maxSlope: number;
  usedFallback: boolean;
}

export interface NaturalEntryOptions {
  /** Optional world-coordinate blocker check (structure AABBs >= 2.0m, live entity separation >= 3.0m). */
  isBlocked?: (x: number, y: number, z: number) => boolean;
}

/**
 * Read-only natural player entry solver (physical footing only — never mutates or suppresses the world).
 * Starting from (0, 0) when seed === 0 (or a seed-hashed coordinate on non-zero seeds), spirals outward
 * until finding walkable terrain (h >= 0.0, slope < 30 deg), >= 2.0m clearance from all landmark/structure
 * AABBs, and any caller-supplied entity separation check.
 */
export function findNaturalEntry(seed?: number, options?: NaturalEntryOptions): SpawnPoint {
  const step = 15.0;
  const maxRadius = 600.0;
  const b = step / (Math.PI * 2.0);
  const effectiveSeed =
    seed !== undefined ? (seed >>> 0) : (currentWorldSeed !== 0 ? currentWorldSeed : WORLD_SEED);
  const angleHash = effectiveSeed === WORLD_SEED ? effectiveSeed : mix32(effectiveSeed);
  const startAngle = (angleHash / 4294967296.0) * Math.PI * 2.0;

  // Non-zero seeds start probing from a seed-hashed entry region; seed === 0 stays anchored at (0, 0)
  let originX = 0.0;
  let originZ = 0.0;
  if (effectiveSeed !== 0) {
    const rNorm = (mix32((effectiveSeed ^ 0x41c64e6d) >>> 0) >>> 0) / 4294967296.0;
    const aNorm = (mix32((effectiveSeed ^ 0x9e3779b9) >>> 0) >>> 0) / 4294967296.0;
    const r0 = rNorm * 160.0;
    const a0 = aNorm * Math.PI * 2.0;
    originX = Math.cos(a0) * r0;
    originZ = Math.sin(a0) * r0;
  }

  // Max slope gradient tan(30 deg) ~= 0.577 => over 1.5m delta step, max dz/dx rise < 0.86m (strictly < 30 deg)
  const MAX_SLOPE_STEP_1_5M = 0.52;
  const LANDMARK_AABB_CLEARANCE = 2.0;
  const isBlocked = options?.isBlocked;

  let firstValid: SpawnPoint | null = null;
  let fallbackX = originX;
  let fallbackZ = originZ;
  let fallbackY = Math.max(0.0, getDreamHeight(originX, originZ));
  let fallbackSlope = Infinity;

  let theta = 0.0;
  const nearby: ReturnType<typeof getNearbyLandmarks> = [];

  while (true) {
    const r = b * theta;
    if (r > maxRadius) break;

    const ang = theta + startAngle;
    const x = originX + Math.cos(ang) * r;
    const z = originZ + Math.sin(ang) * r;
    const h = getDreamHeight(x, z);

    const maxSlope = Math.max(
      Math.abs(getDreamHeight(x + 1.5, z) - h),
      Math.abs(getDreamHeight(x - 1.5, z) - h),
      Math.abs(getDreamHeight(x, z + 1.5) - h),
      Math.abs(getDreamHeight(x, z - 1.5) - h)
    );

    if (h >= 0.0 && maxSlope < fallbackSlope) {
      fallbackSlope = maxSlope;
      fallbackX = x;
      fallbackZ = z;
      fallbackY = h;
    }

    if (h >= 0.0 && h <= 6.0 && maxSlope < MAX_SLOPE_STEP_1_5M) {
      let clear = true;

      // Reject points inside or within 2.0m of any nearby landmark AABB collider
      getNearbyLandmarks(x, z, nearby);
      for (let i = 0; i < nearby.length && clear; i++) {
        const cols = nearby[i].colliders;
        for (let j = 0; j < cols.length; j++) {
          const c = cols[j];
          if (
            x >= c.minX - LANDMARK_AABB_CLEARANCE &&
            x <= c.maxX + LANDMARK_AABB_CLEARANCE &&
            z >= c.minZ - LANDMARK_AABB_CLEARANCE &&
            z <= c.maxZ + LANDMARK_AABB_CLEARANCE
          ) {
            clear = false;
            break;
          }
        }
      }

      if (clear && isBlocked && isBlocked(x, h, z)) {
        clear = false;
      }

      if (clear) {
        const nearest = getNearestLandmark(x, z);
        const dx = nearest.worldX - x;
        const dz = nearest.worldZ - z;
        const dist = Math.hypot(dx, dz);
        const candidate: SpawnPoint = {
          x,
          y: h,
          z,
          facingYaw: Math.atan2(dx, dz),
          nearestLandmarkDist: dist,
          maxSlope,
          usedFallback: false,
        };

        // Prefer dry solid footing (h >= 0.05) and gentle local contour first
        if (h >= 0.05 && maxSlope < 0.35) {
          return candidate;
        }
        if (!firstValid) {
          firstValid = candidate;
        }
      }
    }

    const dTheta = r < step ? 0.8 : Math.min(0.8, step / r);
    theta += dTheta;
  }

  if (firstValid) {
    return firstValid;
  }

  const nearestFallback = getNearestLandmark(fallbackX, fallbackZ);
  const fdx = nearestFallback.worldX - fallbackX;
  const fdz = nearestFallback.worldZ - fallbackZ;
  return {
    x: fallbackX,
    y: fallbackY,
    z: fallbackZ,
    facingYaw: Math.atan2(fdx, fdz),
    nearestLandmarkDist: Math.hypot(fdx, fdz),
    maxSlope: fallbackSlope,
    usedFallback: true,
  };
}

/** Backward-compatible alias pointing to read-only `findNaturalEntry`. */
export const findDeterministicSpawn = findNaturalEntry;

/** Returns true on ridged stone causeways so trees keep architectural paths clear. */
export function isStoneCauseway(x: number, z: number): boolean {
  const sx = x + seedOffsetX;
  const sz = z + seedOffsetZ;
  const causewayWarp = (fbm3(sx * 0.0009 + 7.1, sz * 0.0009 - 3.3) - 0.5) * 0.12;
  const causewayRaw = Math.abs(simplex2D(sx * 0.00115 + 4.2 + causewayWarp, sz * 0.00115 - 6.8));
  return causewayRaw < 0.044;
}

/**
 * Returns true inside a concentric stepped amphitheater crater rim or bowl.
 * Uses the exact same domain warp + Voronoi crater predicate as getDreamHeight().
 */
export function isAmphitheaterZone(x: number, z: number): boolean {
  const sx = x + seedOffsetX;
  const sz = z + seedOffsetZ;
  const warpX = (fbm3(sx * 0.0018 + 11.4, sz * 0.0018 - 4.7) - 0.5) * 32.0;
  const warpZ = (fbm3(sx * 0.0018 - 19.2, sz * 0.0018 + 8.3) - 0.5) * 32.0;
  const wx = sx + warpX;
  const wz = sz + warpZ;
  const craterCell = voronoiCellData(wx * 0.0034 + 3.7, wz * 0.0034 - 5.1);
  const craterChance = intHash2D(craterCell.cx, craterCell.cz, 71);
  return craterChance > 0.79 && craterCell.f1 < 0.44;
}

/**
 * Deterministic Voronoi amphitheater crater site search around (originX, originZ)
 * for Stage 3B Retrieval quests. Prefers a site within [minDist, maxDist] meters
 * on solid flat-ish ground outside landmark flatten pads.
 */
export function findCraterRelicSite(
  originX: number,
  originZ: number,
  minDist = 280.0,
  maxDist = 680.0,
  seedOffset = 0
): { worldX: number; worldZ: number } {
  const seedBase = currentWorldSeed === 0 ? WORLD_SEED : mix32(currentWorldSeed);
  const startAngle = (((seedBase + Math.imul(seedOffset | 0, 2654435761)) >>> 0) / 4294967296.0) * Math.PI * 2.0;
  let fallbackX = originX + Math.cos(startAngle) * 360.0;
  let fallbackZ = originZ + Math.sin(startAngle) * 360.0;
  let bestFallbackScore = Infinity;

  // Sweep radial rings to discover a real stepped amphitheater crater site
  for (let r = minDist; r <= maxDist; r += 38.0) {
    const steps = 16;
    for (let i = 0; i < steps; i++) {
      const ang = startAngle + (i / steps) * Math.PI * 2.0;
      const wx = originX + Math.cos(ang) * r;
      const wz = originZ + Math.sin(ang) * r;
      if (getLandmarkFlattenFactor(wx, wz) < 0.85) continue;
      if (isAmphitheaterZone(wx, wz)) {
        return { worldX: wx, worldZ: wz };
      }
      const h = getDreamHeight(wx, wz);
      const score = Math.abs(h - 1.5);
      if (h >= 0.0 && h <= 16.0 && score < bestFallbackScore) {
        bestFallbackScore = score;
        fallbackX = wx;
        fallbackZ = wz;
      }
    }
  }
  return { worldX: fallbackX, worldZ: fallbackZ };
}

/** Deterministic shallow Mirror Flat basin predicate (used by foliage scatter & water rendering). */
export function isMirrorFlatBasin(x: number, z: number): boolean {
  const h = getDreamHeight(x, z);
  if (Math.abs(h) > 0.08) return false;
  const poolNoise = fbm3((x + seedOffsetX) * 0.006 + 17.3, (z + seedOffsetZ) * 0.006 - 9.1);
  return poolNoise > 0.36;
}

/** Deterministic unit surface normal via central differences (zero allocations). */
export function writeDreamNormal(
  x: number,
  z: number,
  out: Float32Array,
  offset: number,
  eps = 0.65
): void {
  const hL = getDreamHeight(x - eps, z);
  const hR = getDreamHeight(x + eps, z);
  const hD = getDreamHeight(x, z - eps);
  const hU = getDreamHeight(x, z + eps);

  const nx = hL - hR;
  const ny = 2.0 * eps;
  const nz = hD - hU;

  const invLen = 1.0 / (Math.hypot(nx, ny, nz) || 1.0);
  out[offset] = nx * invLen;
  out[offset + 1] = ny * invLen;
  out[offset + 2] = nz * invLen;
}

/**
 * Smoothed terrain climb normal averaged over a 0.5m sample radius
 * (Stage 2 Blueprint Trap #1 & Glitch Hitlist — prevents violent jitter on quantized cliffs).
 */
export function writeSmoothedClimbNormal(
  x: number,
  z: number,
  out: Float32Array,
  offset: number,
  radius = 0.5
): void {
  let sx = 0;
  let sy = 0;
  let sz = 0;
  const eps = 0.38;

  const ox = [0, radius, -radius, 0, 0];
  const oz = [0, 0, 0, radius, -radius];
  for (let i = 0; i < 5; i++) {
    const px = x + ox[i];
    const pz = z + oz[i];
    const nx = getDreamHeight(px - eps, pz) - getDreamHeight(px + eps, pz);
    const ny = 2.0 * eps;
    const nz = getDreamHeight(px, pz - eps) - getDreamHeight(px, pz + eps);
    const inv = 1.0 / (Math.hypot(nx, ny, nz) || 1.0);
    sx += nx * inv;
    sy += ny * inv;
    sz += nz * inv;
  }

  const invLen = 1.0 / (Math.hypot(sx, sy, sz) || 1.0);
  out[offset] = sx * invLen;
  out[offset + 1] = sy * invLen;
  out[offset + 2] = sz * invLen;
}

/** Floating-origin shift calculation triggered strictly when distance > 1000m. */
export function computeFloatingOriginShift(
  localX: number,
  localZ: number,
  threshold = FLOATING_ORIGIN_THRESHOLD
): FloatingOriginResult {
  const dist = Math.hypot(localX, localZ);
  if (dist > threshold) {
    return {
      shifted: true,
      shiftX: localX,
      shiftZ: localZ,
    };
  }
  return {
    shifted: false,
    shiftX: 0,
    shiftZ: 0,
  };
}
