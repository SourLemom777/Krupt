/**
 * Babyl Engine — Stage 2 (World, Desaturated Atmosphere, Foliage & Kinetic Traversal)
 *
 * Raw WebGL 2, pure GLSL ES 3.00 (#version 300 es), zero external 3D libs.
 * Pipeline:
 *   1. Quarter-res (0.25x) PlanarPass reflecting sky + nearby brutalist landmarks across y = 0.0
 *   2. Main Linear Pass (R11F_G11F_B10F primary with RGBA16F -> sRGB fallback cascade)
 *      - Sky dome (coupled 3-stop sun elevation palette)
 *      - Faceted quantized terrain + lichen sage moss (position-only VBO, dFdx/dFdy normals)
 *      - Instanced opaque reeds, fractal skeleton trees & doorway fossilized stalks (zero discard)
 *      - Procedural 1500m grid landmarks (40ft doorways & Resonance Monoliths) + player capsule + glide wings
 *      - Mirror Flats water plane sampling 0.25x planar reflection with Fresnel & flow ripples
 *   3. Post ACES filmic tonemapping + sRGB gamma pass (when HDR FBO active)
 */

import {
  FLOATING_ORIGIN_THRESHOLD,
  MIRROR_FLAT_WATER_Y,
  TERRACE_STEP_HEIGHT,
  WORLD_SEED_STORAGE_KEY,
  computeFloatingOriginShift,
  findNaturalEntry,
  formatWorldSeed,
  getDreamHeight,
  isAmphitheaterZone,
  isStoneCauseway,
  mintRandomWorldSeed,
  mix32,
  resolveBootWorldSeed,
  setWorldSeed,
  type SpawnPoint,
} from '../shared/dreamMath';
import {
  getNearbyLandmarks,
  getNearestLandmark,
} from '../shared/landmarkGrid';
import { getNearbyStructures } from '../shared/structureGrid';
import { createSunUniformBuffers, evaluateSunCurve } from '../shared/sunCurve';
import {
  FOLIAGE_FRAGMENT_SHADER,
  FOLIAGE_VERTEX_SHADER,
  MOTE_FRAGMENT_SHADER,
  MOTE_VERTEX_SHADER,
  NPC_FRAGMENT_SHADER,
  NPC_VERTEX_SHADER,
  PLAYER_FRAGMENT_SHADER,
  PLAYER_VERTEX_SHADER,
  POST_FRAGMENT_SHADER,
  POST_VERTEX_SHADER,
  PROP_FRAGMENT_SHADER,
  PROP_VERTEX_SHADER,
  RESOURCE_FRAGMENT_SHADER,
  RESOURCE_VERTEX_SHADER,
  SKY_FRAGMENT_SHADER,
  SKY_VERTEX_SHADER,
  SOLID_FRAGMENT_SHADER,
  SOLID_VERTEX_SHADER,
  STRUCTURE_FRAGMENT_SHADER,
  STRUCTURE_VERTEX_SHADER,
  TERRAIN_DOMAIN_FRAGMENT_SHADER,
  TERRAIN_FRAGMENT_SHADER,
  TERRAIN_GLASS_FRAGMENT_SHADER,
  TERRAIN_VERTEX_SHADER,
  WATER_FRAGMENT_SHADER,
  WATER_VERTEX_SHADER,
  createProgram,
} from './shaders';
import {
  createMat4,
  damp,
  multiplyMat4,
  setLookAt,
  setPerspective,
  setTranslationScaleRotY,
} from './math';
import {
  ChunkManager,
  type FoliageLayerSet,
  type NearestResourceHit,
} from '../scene/ChunkManager';
import {
  FrustumCamera,
  FreeCamController,
  BASE_FOV_DEG,
  CAMERA_LOCK_LOS_BREAK_SEC,
  CAMERA_LOCK_MAX_DIST,
  DASH_VAULT_FOV_PUNCH_DEG,
  DASH_VAULT_FOV_PUNCH_SEC,
  getTargetFovDeg,
} from '../scene/Camera';
import {
  FREE_CAM_SPEEDS,
  createDebugState,
  getMobCallDistance,
  type DebugMobType,
  type FreeCamSpeedTier,
} from './DebugState';
import {
  createDoorwayMeshes,
  createResonanceMonolithMeshes,
} from '../scene/ProceduralMeshes';
import {
  ENABLE_COMBAT_STANCE,
  PlayerMesh,
  advanceStridePhase,
  wrapAnglePi,
  type WandererPoseExtras,
} from '../scene/PlayerMesh';
import {
  createAshResinTemplate,
  createBasaltShardTemplate,
  createFossilStalkTemplate,
  createMirrorSaltTemplate,
  createReedClumpTemplate,
  createResourceMoteTemplate,
  createSkeletonTreeArchetypes,
  createWaterPlaneMesh,
  uploadFoliageTemplate,
  type SharedFoliageGpu,
  type WaterPlaneGpu,
} from '../scene/FoliageMeshes';
import { createSolitaryNpcMeshes, type NpcPartGpu } from '../scene/NpcMesh';
import { NpcManager } from '../scene/NpcManager';
import { StructureSystem } from '../scene/StructureSystem';
import { createPropGpuTemplate, type PropKind } from '../scene/PropMeshes';
import { PlanarPass, shouldSkipPlanarPass } from '../renderer/PlanarPass';
import { RelicRenderer } from '../renderer/RelicRenderer';
import { AnomalyRenderer } from '../renderer/AnomalyRenderer';
import { FaunaRenderer } from '../renderer/FaunaRenderer';
import { ThreatRenderer } from '../renderer/ThreatRenderer';
import { BendRenderer } from '../renderer/BendRenderer';
import { TracerRenderer } from '../renderer/TracerRenderer';
import { UtilityBrain } from '../gameplay/UtilityBrain';
import {
  EntityManager,
  DRIFTER_SCATTER_RADIUS,
  findNearestSafeBanishLocation,
  findSafeRelicDropPosition,
  type EntityUpdateContext,
  type Vec2Out,
} from '../gameplay/EntityManager';
import {
  ThreatManager,
  hasApertureLineOfSight,
  type GlanceTargetOut,
  type ThreatUpdateContext,
} from '../gameplay/ThreatManager';
import {
  BORE_ZERO_RAD,
  MAGAZINE_SIZE,
  ProjectileSystem,
  computeBallisticAimPitch,
  type ProjectileStepContext,
} from '../gameplay/ProjectileSystem';
import {
  BendDomainManager,
  createBendGravityMod,
  type BendDebugBehavior,
  type BendDomainUniformOut,
  type BendPlayerContext,
} from '../gameplay/BendDomainManager';
import { EcosystemBus, StimulusType } from '../gameplay/EcosystemBus';
import { AnomalyEventManager, applySunElevationDip, type AnomalyContext } from '../gameplay/AnomalyEventManager';
import {
  AudioManager,
  classifySurfaceType,
  computeStereoPan,
  type AudioFrameParams,
} from '../platform/AudioManager';
import { GLState, checkGlError } from './GLState';
import { ResourceRegistry } from './ResourceRegistry';
import { AdaptiveDprGuard } from './thermalGuard';
import { triggerMicroHaptic } from '../platform/haptics';
import {
  DASH_SPEED,
  PlayerFSM,
  SKIM_WATER_MAX_Y,
  isGroundedForInteract,
  type PlayerInputState,
} from '../game/PlayerFSM';
import { InputManager } from '../platform/InputManager';
import { ResourceSystem, getResourceDisplayName } from '../world/ResourceSystem';
import { QuestManager, RELIC_RETRIEVE_RADIUS } from '../world/QuestManager';
import type {
  CombatHudFrame,
  EngineCallbacks,
  GameMode,
  GpuMesh,
  LandmarkRecord,
  ResourceType,
  StaminaProjection,
  StructureRecord,
  WorldPromptState,
} from './BabylTypes';

export type { EngineCallbacks, EngineHudSnapshot, GameMode } from './BabylTypes';

const FIXED_DT = 1 / 60;
const MAX_FRAME_DT = 0.05;

// Static desaturated foliage linear albedos
const REED_ALBEDO = new Float32Array([0.36, 0.32, 0.24]); // Bleached Reed Straw #9E9682 (linear)
const TREE_ALBEDOS: ReadonlyArray<Float32Array> = [
  new Float32Array([0.027, 0.022, 0.020]), // #2E2927 charred bark
  new Float32Array([0.044, 0.036, 0.032]), // #3B3532 dark weathered timber
  new Float32Array([0.067, 0.055, 0.048]), // #49423E ash-umber bark
  new Float32Array([0.093, 0.076, 0.068]), // #564E4A dry driftwood bark
];
const STALK_ALBEDO = new Float32Array([0.52, 0.49, 0.44]); // Oversized fossilized doorway stalk

// Stage 3 biome resource linear visuals
const RESOURCE_VISUALS: Readonly<
  Record<
    ResourceType,
    {
      albedo: Float32Array;
      emissive: Float32Array;
      emissiveStrength: number;
      moteColor: Float32Array;
    }
  >
> = {
  salt: {
    albedo: new Float32Array([0.76, 0.75, 0.72]),
    emissive: new Float32Array([0.86, 0.89, 0.92]),
    emissiveStrength: 0.28,
    moteColor: new Float32Array([0.90, 0.92, 0.94]),
  },
  resin: {
    albedo: new Float32Array([0.66, 0.56, 0.42]),
    emissive: new Float32Array([0.90, 0.72, 0.46]),
    emissiveStrength: 0.24,
    moteColor: new Float32Array([0.94, 0.82, 0.62]),
  },
  shard: {
    albedo: new Float32Array([0.16, 0.19, 0.24]),
    emissive: new Float32Array([0.68, 0.76, 0.86]),
    emissiveStrength: 0.42,
    moteColor: new Float32Array([0.78, 0.86, 0.94]),
  },
};
const RESOURCE_COLLECT_RADIUS = 2.4;
const RESOURCE_TYPES: ReadonlyArray<ResourceType> = ['salt', 'resin', 'shard'];

function invertMat4(out: Float32Array, m: Float32Array): boolean {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return false;
  det = 1.0 / det;

  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return true;
}

function detectSoftwareGl(gl: WebGL2RenderingContext): boolean {
  try {
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (ext) {
      const renderer = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || '');
      return /SwiftShader|llvmpipe|Software|Subzero/i.test(renderer);
    }
  } catch {
    // ignore
  }
  return false;
}

/** Builds a small crisp faceted porcelain Mask Shard mesh (<= 16 tris) for Unraveling drop. */
function createMaskShardMesh(gl: WebGL2RenderingContext): GpuMesh {
  const verts = [
    // Diamond shard tilted slightly: [px, py, pz]
    [0.0, 0.44, 0.0],
    [0.19, 0.16, 0.07],
    [0.0, 0.02, 0.14],
    [-0.19, 0.16, 0.07],
    [0.0, 0.16, -0.14],
  ];
  const tris: ReadonlyArray<[number, number, number]> = [
    [0, 1, 2],
    [0, 2, 3],
    [0, 3, 4],
    [0, 4, 1],
    [1, 4, 2],
    [3, 2, 4],
  ];
  const packed = new Float32Array(tris.length * 3 * 6);
  const idx = new Uint16Array(tris.length * 3);
  for (let i = 0; i < tris.length; i++) {
    const [a, b, c] = tris[i];
    const pa = verts[a], pb = verts[b], pc = verts[c];
    const ux = pb[0] - pa[0], uy = pb[1] - pa[1], uz = pb[2] - pa[2];
    const vx = pc[0] - pa[0], vy = pc[1] - pa[1], vz = pc[2] - pa[2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1.0;
    nx /= len; ny /= len; nz /= len;
    const pts = [pa, pb, pc];
    for (let k = 0; k < 3; k++) {
      const vi = i * 3 + k;
      const o = vi * 6;
      packed[o] = pts[k][0];
      packed[o + 1] = pts[k][1];
      packed[o + 2] = pts[k][2];
      packed[o + 3] = nx;
      packed[o + 4] = ny;
      packed[o + 5] = nz;
      idx[vi] = vi;
    }
  }
  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  const ibo = gl.createBuffer();
  if (!vao || !vbo || !ibo) {
    if (vao) gl.deleteVertexArray(vao);
    if (vbo) gl.deleteBuffer(vbo);
    if (ibo) gl.deleteBuffer(ibo);
    throw new Error('Failed to create Mask Shard buffers.');
  }
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, packed, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  return {
    vao,
    vbo,
    ibo,
    indexCount: idx.length,
    albedo: [0.76, 0.72, 0.65],
    edgeHighlight: 0.45,
    emissive: 0.42,
    castReflection: false,
    dispose(ctx: WebGL2RenderingContext) {
      ctx.deleteVertexArray(vao);
      ctx.deleteBuffer(vbo);
      ctx.deleteBuffer(ibo);
    },
  };
}

export class BabylEngine {
  private readonly canvas: HTMLCanvasElement;
  private readonly callbacks: EngineCallbacks;
  private gl: WebGL2RenderingContext | null = null;
  private isSoftwareGl = false;
  private hdrSupported = false;

  // Main HDR FBO (R11F_G11F_B10F 32bpp with RGBA16F 64bpp fallback)
  private hdrFbo: WebGLFramebuffer | null = null;
  private hdrColorTex: WebGLTexture | null = null;
  private hdrDepthRb: WebGLRenderbuffer | null = null;

  // Shared std140 FrameGlobals UBO (binding = 0, 36 floats = 144 bytes)
  private frameGlobalsUbo: WebGLBuffer | null = null;
  private readonly frameGlobalsData = new Float32Array(36);

  // Shader programs & cached uniform locations
  private skyProgram: WebGLProgram | null = null;
  private skyVao: WebGLVertexArrayObject | null = null;
  private skyLoc: Record<string, WebGLUniformLocation | null> | null = null;

  private terrainProgram: WebGLProgram | null = null;
  private tLoc: Record<string, WebGLUniformLocation | null> | null = null;
  private terrainDomainProgram: WebGLProgram | null = null;
  private tdLoc: Record<string, WebGLUniformLocation | null> | null = null;
  private terrainGlassProgram: WebGLProgram | null = null;
  private tgLoc: Record<string, WebGLUniformLocation | null> | null = null;

  private solidProgram: WebGLProgram | null = null;
  private sLoc: Record<string, WebGLUniformLocation | null> | null = null;

  private waterProgram: WebGLProgram | null = null;
  private wLoc: Record<string, WebGLUniformLocation | null> | null = null;

  private foliageProgram: WebGLProgram | null = null;
  private fLoc: Record<string, WebGLUniformLocation | null> | null = null;

  private postProgram: WebGLProgram | null = null;
  private postLoc: Record<string, WebGLUniformLocation | null> | null = null;

  private resourceProgram: WebGLProgram | null = null;
  private rLoc: Record<string, WebGLUniformLocation | null> | null = null;

  private moteProgram: WebGLProgram | null = null;
  private mLoc: Record<string, WebGLUniformLocation | null> | null = null;

  private npcProgram: WebGLProgram | null = null;
  private nLoc: Record<string, WebGLUniformLocation | null> | null = null;

  private playerProgram: WebGLProgram | null = null;
  private pLoc: Record<string, WebGLUniformLocation | null> | null = null;

  private structureProgram: WebGLProgram | null = null;
  private stLoc: Record<string, WebGLUniformLocation | null> | null = null;

  private propProgram: WebGLProgram | null = null;
  private prLoc: Record<string, WebGLUniformLocation | null> | null = null;

  // Subsystems
  private readonly chunkManager: ChunkManager;
  private readonly glState = new GLState();
  private readonly registry = new ResourceRegistry();
  private readonly frustum = new FrustumCamera();
  private readonly player = new PlayerFSM();
  private readonly input = new InputManager();
  private readonly resourceSystem = new ResourceSystem();
  private readonly npcManager = new NpcManager();
  private readonly questManager = new QuestManager();
  private readonly structureSystem = new StructureSystem();
  private readonly relicRenderer: RelicRenderer;
  private readonly anomalyRenderer = new AnomalyRenderer();
  private readonly faunaRenderer = new FaunaRenderer();
  private readonly threatRenderer = new ThreatRenderer();
  private readonly bendRenderer = new BendRenderer();
  private readonly tracerRenderer = new TracerRenderer();
  private readonly projectiles = new ProjectileSystem();
  private readonly utilityBrain = new UtilityBrain();
  private readonly entityManager = new EntityManager(this.utilityBrain);
  private readonly threatManager = new ThreatManager(this.utilityBrain);
  private readonly bendManager = new BendDomainManager();
  private readonly ecosystemBus = new EcosystemBus();
  private readonly gravModScratch = createBendGravityMod();
  private readonly sampleGravityField = (
    wx: number,
    wy: number,
    wz: number,
    outMod: Float32Array
  ): boolean => this.bendManager.sampleBendGravityField(wx, wy, wz, outMod);
  private readonly isInZenithSanctuary = (wx: number, wz: number): boolean =>
    this.bendManager.isInsideZenithSanctuary(wx, wz);
  private readonly bendDomainOut: BendDomainUniformOut = {
    active: false,
    slotIndex: -1,
    localX: 0,
    localZ: 0,
    radius: 0,
    alpha: 0,
    fractureProgress: 0,
    isBreachLock: false,
    variant: 'deep_glider',
  };
  private readonly bendCtx: BendPlayerContext = {
    worldX: 0,
    worldY: 0,
    worldZ: 0,
    originOffsetX: 0,
    originOffsetZ: 0,
    localGroundY: 0,
    isSprinting: false,
    bus: undefined,
  };
  private nearShedSaltIdx = -1;
  private readonly entityCtx: EntityUpdateContext = {
    worldX: 0,
    worldY: 0,
    worldZ: 0,
    originOffsetX: 0,
    originOffsetZ: 0,
    noiseRadius: 0,
    isQuietWalk: true,
    playerSpeed: 0,
  };
  private readonly threatCtx: ThreatUpdateContext = {
    worldX: 0,
    worldY: 0,
    worldZ: 0,
    originOffsetX: 0,
    originOffsetZ: 0,
    postureHeight: 1.85,
    isQuietWalk: true,
    isDashOrSkim: false,
    noiseRadius: 0,
  };
  private readonly safePosScratch: Vec2Out = { x: 0, z: 0 };
  private readonly glanceScratch: GlanceTargetOut = { found: false, worldX: 0, worldZ: 0, isApertureLock: false };
  private readonly audio = new AudioManager();
  private readonly anomalyManager: AnomalyEventManager;
  private anomalyRngState = 1;
  private readonly nextAnomalyRand = (): number => {
    let x = this.anomalyRngState | 0;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.anomalyRngState = x;
    return ((x >>> 0) & 0x0fffffff) / 0x10000000;
  };
  private onCausewayNow = false;
  private audioParams: AudioFrameParams | null = null;
  private planarPass: PlanarPass | null = null;
  private planarFogDensity = 0;
  private planarOutLinear = 0;
  private readonly renderPlanarCallback = (mirrorVP: Float32Array, mirrorInvVP: Float32Array): void => {
    const gl = this.gl;
    if (!gl) return;
    const clipY = MIRROR_FLAT_WATER_Y - 0.05;
    this.uploadFrameGlobals(gl, mirrorVP, this.planarFogDensity);
    this.drawLandmarks(gl, clipY, 0.55, this.planarOutLinear, true);
    this.drawStructures(gl, clipY, 0.55, this.planarOutLinear, true);
    this.drawPlayer(gl, clipY, 0.55, this.planarOutLinear);
    this.bendRenderer.drawReflectionPass(
      gl,
      this.glState,
      this.bendManager,
      this.sunBuf.sunColor,
      this.sunBuf.ambientColor,
      this.planarOutLinear,
      this.unravelVisualFactor,
      clipY
    );
    // Sky-last Early-Z inside planar reflection pass
    this.drawSkyPass(gl, mirrorInvVP, this.planarOutLinear);
  };
  private readonly visitedNpcIds = new Set<string>();
  private readonly effectiveSunDir = new Float32Array(3);
  private readonly mirageZeroVel = new Float32Array(3);
  private readonly anomalyCtx: AnomalyContext = {
    worldX: 0,
    worldY: 0,
    worldZ: 0,
    playerFacingYaw: Math.PI,
    onStoneCauseway: false,
    hasActiveQuestTarget: false,
    questTargetWorldX: 0,
    questTargetWorldZ: 0,
    nearestUnvisitedNpcDist: Infinity,
    nearestUnvisitedNpcWorldX: 0,
    nearestUnvisitedNpcWorldZ: 0,
    paused: false,
    inTitle: true,
    isOutdoors: true,
  };

  // Procedural meshes
  private doorwayMeshes: GpuMesh[] = [];
  private resonanceMeshes: GpuMesh[] = [];
  private playerMesh: PlayerMesh | null = null;
  private npcMeshes: NpcPartGpu[] = [];
  private foliageTemplates: FoliageLayerSet | null = null;
  private waterMesh: WaterPlaneGpu | null = null;
  private maskShardMesh: GpuMesh | null = null;

  // Lifecycle & state
  private mode: GameMode = 'title';
  private rafId: number | null = null;
  private lastTimestamp = 0;
  private accumulator = 0;
  private elapsedTime = 0;
  private contextLost = false;
  private destroyed = false;
  private tabHidden = false;

  // Floating origin offset (world = local + originOffset)
  private originOffsetX = 0;
  private originOffsetZ = 0;
  private originShifts = 0;

  // Coupled 3-stop sun elevation state (0.0 Chalk Haze -> 0.5 Ash-Amber -> 1.0 Petrol Dusk)
  private sunPhase = 0.0;
  private targetSunPhase = 0.0;
  private readonly sunBuf = createSunUniformBuffers();

  // Cached nearby 3x3 cell landmarks & probe scratch (zero per-frame allocations)
  private readonly nearbyLandmarks: LandmarkRecord[] = [];
  private readonly entryStructScratch: StructureRecord[] = [];
  private worldSeed: number;
  private spawnX: number;
  private spawnY: number;
  private spawnZ: number;
  private spawnFacingYaw = Math.PI;
  private nearInteractable = false;
  private worldPrompt: WorldPromptState | null = null;
  private subtitleText: string | null = null;
  private subtitleTimer = 0;
  private readonly nearestResourceHit: NearestResourceHit = {
    found: false,
    chunkKey: 0,
    cx: 0,
    cz: 0,
    type: 'salt',
    idx: -1,
    dist: Infinity,
    worldX: 0,
    worldY: 0,
    worldZ: 0,
  };
  private nearLostRelic = false;

  // Animation & camera
  private walkPhase = 0;
  private camYaw = 0;
  private camPitch = 0.2;
  private camDistance = 9.4;
  private targetCamDistance = 9.4;
  private camPosX = 0;
  private camPosY = 4.0;
  private camPosZ = 9.4;
  private camLookX = 0;
  private camLookY = 2.0;
  private camLookZ = -20;

  // Creative / Debug mode (off by default — preserves worldSeed === 0 parity)
  readonly debugState = createDebugState();
  readonly freeCam = new FreeCamController();
  private readonly freeCamLookScratch = { x: 0, y: 0, z: 0 };
  private readonly freeCamFwdScratch = { x: 0, z: -1 };

  // Zero-alloc scratch buffers
  private readonly projMat = createMat4();
  private readonly viewMat = createMat4();
  private readonly viewProjMat = createMat4();
  private readonly invViewProjMat = createMat4();
  private readonly modelMat = createMat4();
  private readonly originOffsetVec = new Float32Array(3);
  private readonly camPosVec = new Float32Array(3);
  private readonly playerLocalVec = new Float32Array(3);
  private readonly playerVelLocalVec = new Float32Array(3);
  private readonly waterCenterVec = new Float32Array(3);
  private readonly moveRawAxes = { x: 0, y: 0 };
  private prevFacingYaw = Math.PI;
  private prevPlayerVx = 0;
  private prevPlayerVz = 0;
  private camLeadX = 0;
  private camLeadZ = 0;
  private camTraumaX = 0;
  private camTraumaY = 0;
  private camTraumaZ = 0;
  private camFovPunchTimer = 0;
  private camThreatPullback = 0;
  private camThreatBiasTimer = 0;
  private readonly rigPoseExtras: WandererPoseExtras = {
    upperBodyMode: 'LOCOMOTION',
    aimYaw: 0,
    moveYaw: Math.PI,
    camYaw: 0,
    camPitch: 0,
    turnRate: 0,
    accelForward: 0,
    accelRight: 0,
    glidePitchDeg: 0,
    exhausted: false,
    quietWalk: false,
    footHeightL: 0,
    footHeightR: 0,
    groundY: 0,
    headGlanceYaw: 0,
    aimPitch: 0,
    recoilKick: 0,
    isReloading: false,
    reloadProgress: 0,
    isKneeCrawl: false,
  };
  private readonly playerInput: PlayerInputState = {
    moveX: 0,
    moveZ: 0,
    moveMag: 0,
    stickPitch: 0,
    sprintHeld: false,
    dashHeld: false,
    dashPressed: false,
    jumpPressed: false,
    jumpHeld: false,
  };
  private readonly staminaProj: StaminaProjection = {
    visible: false,
    screenX: 0,
    screenY: 0,
    ratio: 1,
    state: 'IDLE',
    critical: false,
  };
  private readonly projStepCtx: ProjectileStepContext = {
    originOffsetX: 0,
    originOffsetZ: 0,
    maskShardActive: false,
    maskShardLocalX: 0,
    maskShardY: 0,
    maskShardLocalZ: 0,
  };
  private readonly combatHudFrame: CombatHudFrame = {
    combatActive: false,
    stanceBlend: 0,
    reticleVisible: false,
    reticleX: 0,
    reticleY: 0,
    reticleWeakPoint: false,
    reticleHitFlash: 0,
    lockVisible: false,
    lockX: 0,
    lockY: 0,
    lockDistance: 0,
    lockTargetKind: 'none',
    magazine: MAGAZINE_SIZE,
    magazineSize: MAGAZINE_SIZE,
    reserve: 999,
    reloading: false,
    reloadProgress: 0,
    pitchNudgeDeg: 0,
    fractureLevel: 0,
    unravelActive: false,
    unravelProgress: 0,
    unravelSecondsLeft: 0,
    maskShardVisible: false,
    maskShardX: 0,
    maskShardY: 0,
    maskShardHits: 0,
  };
  private readonly screenProjScratch = {
    visible: false,
    screenX: 0,
    screenY: 0,
    ndcX: 0,
  };

  // Unified Combat Stance, Camera-Only Lock & Unraveling visual state
  private combatStanceActive = false;
  private stanceBlend = 0.0;
  private holsterIdleTimer = 0.0;
  private leftThumbFireMirror = false;
  private lockedTargetKind: 'none' | 'hound' | 'aperture' | 'skitter' = 'none';
  private lockedTargetIndex = -1;
  private lockLosLostTimer = 0.0;
  private unravelVisualFactor = 0.0;
  private unravelTickTimer = 0.0;
  private reticleHitFlash = 0.0;
  private reticleWeakPointActive = false;
  private currentAimYaw = Math.PI;
  private currentAimBasePitch = 0.0;
  private muzzleLocalX = 0;
  private muzzleLocalY = 1.25;
  private muzzleLocalZ = 0;

  // Throttled HUD, thermal adaptive DPR, dynamic FOV & 30/60 FPS render pacing
  private hudTimer = 0;
  private fpsFrames = 0;
  private fpsTimer = 0;
  private currentFps = 60;
  private targetFps: 30 | 60 = 60;
  private lastRenderTimestamp = 0;
  private readonly dprGuard = new AdaptiveDprGuard();
  private currentFovDeg = BASE_FOV_DEG;
  private lastAppliedFovDeg = -1;
  private lastAppliedAspect = -1;
  private resizeObserver: ResizeObserver | null = null;
  private width = 1280;
  private height = 720;
  private cssWidth = 1280;
  private cssHeight = 720;

  constructor(canvas: HTMLCanvasElement, callbacks: EngineCallbacks) {
    this.canvas = canvas;
    this.callbacks = callbacks;
    evaluateSunCurve(this.sunPhase, this.sunBuf);

    // Resolve & apply deterministic boot seed (URL ?seed -> localStorage -> fresh uint32)
    this.worldSeed = resolveBootWorldSeed();
    setWorldSeed(this.worldSeed);

    // Solve read-only natural entry point and initialize streamed cells around it
    const spawn = this.solveNaturalEntryPoint();
    this.spawnX = spawn.x;
    this.spawnY = spawn.y;
    this.spawnZ = spawn.z;
    this.spawnFacingYaw = spawn.facingYaw;
    this.originOffsetX = spawn.x;
    this.originOffsetZ = spawn.z;
    // Camera sits directly behind player facing nearest landmark across open expanse
    this.camYaw = this.spawnFacingYaw + Math.PI;
    this.player.reset(0, spawn.y, 0, this.spawnFacingYaw);
    getNearbyLandmarks(spawn.x, spawn.z, this.nearbyLandmarks);
    this.structureSystem.update(null, spawn.x, spawn.z, spawn.x, spawn.z);
    this.npcManager.syncWithLandmarks(this.nearbyLandmarks);
    this.relicRenderer = new RelicRenderer(spawn.x, spawn.z);
    this.entityManager.reset(spawn.x, spawn.z, spawn.x, spawn.z, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    this.threatManager.reset(spawn.x, spawn.z, spawn.x, spawn.z, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    this.ecosystemBus.clear();
    this.ecosystemBus.setOrigin(spawn.x, spawn.z);
    this.bendManager.reset(spawn.x, spawn.z, spawn.x, spawn.z);

    // Guarantee >= 3.0m physical separation from already-placed cell entities without mutating mobs
    const adjusted = this.ensureEntityClearEntry(spawn);
    if (adjusted.x !== this.spawnX || adjusted.z !== this.spawnZ) {
      this.spawnX = adjusted.x;
      this.spawnY = adjusted.y;
      this.spawnZ = adjusted.z;
      this.spawnFacingYaw = adjusted.facingYaw;
      this.originOffsetX = adjusted.x;
      this.originOffsetZ = adjusted.z;
      this.camYaw = this.spawnFacingYaw + Math.PI;
      this.player.reset(0, adjusted.y, 0, this.spawnFacingYaw);
      this.entityManager.packInstanceBuffers(adjusted.x, adjusted.z);
      this.threatManager.packInstanceBuffers(adjusted.x, adjusted.z);
      this.bendManager.shiftOrigin(adjusted.x - spawn.x, adjusted.z - spawn.z);
    }
    this.anomalyRngState = mix32(this.worldSeed ^ 0x9e3779b1) | 0 || 1;
    this.anomalyManager = new AnomalyEventManager(this.nextAnomalyRand, {
      onEventStart: (id) => {
        if (id === 'still_mirror') {
          this.audio.triggerMirrorShimmer();
        }
      },
      onMirageDissolve: (wx, wy, wz) => {
        this.player.stamina = 100;
        const pan = computeStereoPan(
          wx,
          wz,
          this.player.x + this.originOffsetX,
          this.player.z + this.originOffsetZ,
          this.camYaw
        );
        this.audio.triggerMirageChime(pan);
        this.anomalyRenderer.triggerMirageBurst(wx, wy, wz);
        triggerMicroHaptic(12);
      },
      onCausewayBell: () => {
        const st = this.anomalyManager?.state;
        const pan = st
          ? computeStereoPan(
              st.pulseOriginX,
              st.pulseOriginZ,
              this.player.x + this.originOffsetX,
              this.player.z + this.originOffsetZ,
              this.camYaw
            )
          : 0.0;
        this.audio.triggerCausewayBell(pan);
      },
    });
    this.audioParams = {
      anomaly: this.anomalyManager.state,
      playerY: 0,
      horizSpeed: 0,
      isGliding: false,
      inCrater: false,
      reverbEnclosure: 0,
      npcProximity: 0,
    };

    this.chunkManager = new ChunkManager(undefined);
    this.chunkManager.setSeed(this.worldSeed);

    this.initWebGL();
    this.bindEvents();
    this.updateCanvasSize();
    this.pushHudSnapshot();
    this.startLoop();
  }

  private initWebGL(): void {
    // Check float FBO availability before creating context options cleanly
    const gl = this.canvas.getContext('webgl2', {
      alpha: false,
      antialias: false, // Disabled when post-FX / RGBA16F FBO active (Spec §1)
      depth: true,
      stencil: false, // Saves mobile TBDR tile bandwidth (Spec §1)
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    if (!gl) {
      throw new Error('WebGL 2 is unavailable in this browser or device.');
    }
    this.gl = gl;
    this.isSoftwareGl = detectSoftwareGl(gl);
    this.hdrSupported = Boolean(gl.getExtension('EXT_color_buffer_float'));
    this.glState.attach(gl);
    this.registry.clear();

    // 0. Create shared std140 FrameGlobals UBO (binding = 0, 144 bytes)
    const ubo = gl.createBuffer();
    if (ubo) {
      gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
      gl.bufferData(gl.UNIFORM_BUFFER, this.frameGlobalsData.byteLength, gl.DYNAMIC_DRAW);
      gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, ubo);
      gl.bindBuffer(gl.UNIFORM_BUFFER, null);
      this.frameGlobalsUbo = ubo;
      this.registry.trackBuffer(ubo);
    }

    const bindFrameGlobals = (prog: WebGLProgram) => {
      const idx = gl.getUniformBlockIndex(prog, 'FrameGlobals');
      if (idx !== gl.INVALID_INDEX) {
        gl.uniformBlockBinding(prog, idx, 0);
      }
    };

    // 1. Compile all GLSL ES 3.00 shaders, bind FrameGlobals UBO & cache uniform locations
    this.skyProgram = createProgram(gl, SKY_VERTEX_SHADER, SKY_FRAGMENT_SHADER);
    this.registry.trackProgram(this.skyProgram);
    bindFrameGlobals(this.skyProgram);
    this.skyVao = gl.createVertexArray();
    if (this.skyVao) this.registry.trackVao(this.skyVao);
    this.skyLoc = {
      uInvViewProj: gl.getUniformLocation(this.skyProgram, 'uInvViewProj'),
      uSunColor: gl.getUniformLocation(this.skyProgram, 'uSunColor'),
      uSkyHorizon: gl.getUniformLocation(this.skyProgram, 'uSkyHorizon'),
      uSkyMid: gl.getUniformLocation(this.skyProgram, 'uSkyMid'),
      uSkyZenith: gl.getUniformLocation(this.skyProgram, 'uSkyZenith'),
      uUnravelFactor: gl.getUniformLocation(this.skyProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.skyProgram, 'uOutputLinear'),
    };

    this.terrainProgram = createProgram(gl, TERRAIN_VERTEX_SHADER, TERRAIN_FRAGMENT_SHADER);
    this.registry.trackProgram(this.terrainProgram);
    bindFrameGlobals(this.terrainProgram);
    this.tLoc = {
      uChunkLocalOrigin: gl.getUniformLocation(this.terrainProgram, 'uChunkLocalOrigin'),
      uSunColor: gl.getUniformLocation(this.terrainProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.terrainProgram, 'uAmbientColor'),
      uPulseOriginXZ: gl.getUniformLocation(this.terrainProgram, 'uPulseOriginXZ'),
      uPulseRadius: gl.getUniformLocation(this.terrainProgram, 'uPulseRadius'),
      uPulseStrength: gl.getUniformLocation(this.terrainProgram, 'uPulseStrength'),
      uUnravelFactor: gl.getUniformLocation(this.terrainProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.terrainProgram, 'uOutputLinear'),
    };

    // Dedicated Bend domain sibling terrain programs (keeps default TERRAIN_FRAGMENT_SHADER ZERO discard)
    this.terrainDomainProgram = createProgram(gl, TERRAIN_VERTEX_SHADER, TERRAIN_DOMAIN_FRAGMENT_SHADER);
    this.registry.trackProgram(this.terrainDomainProgram);
    bindFrameGlobals(this.terrainDomainProgram);
    this.tdLoc = {
      uChunkLocalOrigin: gl.getUniformLocation(this.terrainDomainProgram, 'uChunkLocalOrigin'),
      uSunColor: gl.getUniformLocation(this.terrainDomainProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.terrainDomainProgram, 'uAmbientColor'),
      uPulseOriginXZ: gl.getUniformLocation(this.terrainDomainProgram, 'uPulseOriginXZ'),
      uPulseRadius: gl.getUniformLocation(this.terrainDomainProgram, 'uPulseRadius'),
      uPulseStrength: gl.getUniformLocation(this.terrainDomainProgram, 'uPulseStrength'),
      uBendDomain: gl.getUniformLocation(this.terrainDomainProgram, 'uBendDomain'),
      uUnravelFactor: gl.getUniformLocation(this.terrainDomainProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.terrainDomainProgram, 'uOutputLinear'),
    };

    this.terrainGlassProgram = createProgram(gl, TERRAIN_VERTEX_SHADER, TERRAIN_GLASS_FRAGMENT_SHADER);
    this.registry.trackProgram(this.terrainGlassProgram);
    bindFrameGlobals(this.terrainGlassProgram);
    this.tgLoc = {
      uChunkLocalOrigin: gl.getUniformLocation(this.terrainGlassProgram, 'uChunkLocalOrigin'),
      uSunColor: gl.getUniformLocation(this.terrainGlassProgram, 'uSunColor'),
      uBendDomain: gl.getUniformLocation(this.terrainGlassProgram, 'uBendDomain'),
      uFractureProg: gl.getUniformLocation(this.terrainGlassProgram, 'uFractureProg'),
      uReflectionTex: gl.getUniformLocation(this.terrainGlassProgram, 'uReflectionTex'),
      uHasReflection: gl.getUniformLocation(this.terrainGlassProgram, 'uHasReflection'),
      uViewportSize: gl.getUniformLocation(this.terrainGlassProgram, 'uViewportSize'),
      uUnravelFactor: gl.getUniformLocation(this.terrainGlassProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.terrainGlassProgram, 'uOutputLinear'),
    };

    this.solidProgram = createProgram(gl, SOLID_VERTEX_SHADER, SOLID_FRAGMENT_SHADER);
    this.registry.trackProgram(this.solidProgram);
    bindFrameGlobals(this.solidProgram);
    this.sLoc = {
      uModel: gl.getUniformLocation(this.solidProgram, 'uModel'),
      uFogStrength: gl.getUniformLocation(this.solidProgram, 'uFogStrength'),
      uSunColor: gl.getUniformLocation(this.solidProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.solidProgram, 'uAmbientColor'),
      uAlbedo: gl.getUniformLocation(this.solidProgram, 'uAlbedo'),
      uEdgeHighlight: gl.getUniformLocation(this.solidProgram, 'uEdgeHighlight'),
      uEmissive: gl.getUniformLocation(this.solidProgram, 'uEmissive'),
      uClipY: gl.getUniformLocation(this.solidProgram, 'uClipY'),
      uUnravelFactor: gl.getUniformLocation(this.solidProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.solidProgram, 'uOutputLinear'),
    };

    this.waterProgram = createProgram(gl, WATER_VERTEX_SHADER, WATER_FRAGMENT_SHADER);
    this.registry.trackProgram(this.waterProgram);
    bindFrameGlobals(this.waterProgram);
    this.wLoc = {
      uCenterLocal: gl.getUniformLocation(this.waterProgram, 'uCenterLocal'),
      uReflectionTex: gl.getUniformLocation(this.waterProgram, 'uReflectionTex'),
      uSunColor: gl.getUniformLocation(this.waterProgram, 'uSunColor'),
      uWaterTint: gl.getUniformLocation(this.waterProgram, 'uWaterTint'),
      uWaterCalm: gl.getUniformLocation(this.waterProgram, 'uWaterCalm'),
      uUnravelFactor: gl.getUniformLocation(this.waterProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.waterProgram, 'uOutputLinear'),
      uHasReflection: gl.getUniformLocation(this.waterProgram, 'uHasReflection'),
    };

    this.foliageProgram = createProgram(gl, FOLIAGE_VERTEX_SHADER, FOLIAGE_FRAGMENT_SHADER);
    this.registry.trackProgram(this.foliageProgram);
    bindFrameGlobals(this.foliageProgram);
    this.fLoc = {
      uChunkLocalOrigin: gl.getUniformLocation(this.foliageProgram, 'uChunkLocalOrigin'),
      uWindAmp: gl.getUniformLocation(this.foliageProgram, 'uWindAmp'),
      uCullStart: gl.getUniformLocation(this.foliageProgram, 'uCullStart'),
      uCullEnd: gl.getUniformLocation(this.foliageProgram, 'uCullEnd'),
      uSunColor: gl.getUniformLocation(this.foliageProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.foliageProgram, 'uAmbientColor'),
      uSssColor: gl.getUniformLocation(this.foliageProgram, 'uSssColor'),
      uBaseAlbedo: gl.getUniformLocation(this.foliageProgram, 'uBaseAlbedo'),
      uSssStrength: gl.getUniformLocation(this.foliageProgram, 'uSssStrength'),
      uUnravelFactor: gl.getUniformLocation(this.foliageProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.foliageProgram, 'uOutputLinear'),
    };

    this.postProgram = createProgram(gl, POST_VERTEX_SHADER, POST_FRAGMENT_SHADER);
    this.registry.trackProgram(this.postProgram);
    this.postLoc = {
      uHdrTex: gl.getUniformLocation(this.postProgram, 'uHdrTex'),
      uExposure: gl.getUniformLocation(this.postProgram, 'uExposure'),
      uChalkFade: gl.getUniformLocation(this.postProgram, 'uChalkFade'),
      uMonoFlash: gl.getUniformLocation(this.postProgram, 'uMonoFlash'),
    };

    // Stage 3 resource, drifting-mote, and solitary NPC shaders
    this.resourceProgram = createProgram(gl, RESOURCE_VERTEX_SHADER, RESOURCE_FRAGMENT_SHADER);
    this.registry.trackProgram(this.resourceProgram);
    bindFrameGlobals(this.resourceProgram);
    this.rLoc = {
      uChunkLocalOrigin: gl.getUniformLocation(this.resourceProgram, 'uChunkLocalOrigin'),
      uSunColor: gl.getUniformLocation(this.resourceProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.resourceProgram, 'uAmbientColor'),
      uBaseAlbedo: gl.getUniformLocation(this.resourceProgram, 'uBaseAlbedo'),
      uEmissiveColor: gl.getUniformLocation(this.resourceProgram, 'uEmissiveColor'),
      uEmissiveStrength: gl.getUniformLocation(this.resourceProgram, 'uEmissiveStrength'),
      uGlintBoost: gl.getUniformLocation(this.resourceProgram, 'uGlintBoost'),
      uUnravelFactor: gl.getUniformLocation(this.resourceProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.resourceProgram, 'uOutputLinear'),
    };

    this.moteProgram = createProgram(gl, MOTE_VERTEX_SHADER, MOTE_FRAGMENT_SHADER);
    this.registry.trackProgram(this.moteProgram);
    bindFrameGlobals(this.moteProgram);
    this.mLoc = {
      uChunkLocalOrigin: gl.getUniformLocation(this.moteProgram, 'uChunkLocalOrigin'),
      uMoteColor: gl.getUniformLocation(this.moteProgram, 'uMoteColor'),
      uOutputLinear: gl.getUniformLocation(this.moteProgram, 'uOutputLinear'),
    };

    this.npcProgram = createProgram(gl, NPC_VERTEX_SHADER, NPC_FRAGMENT_SHADER);
    this.registry.trackProgram(this.npcProgram);
    bindFrameGlobals(this.npcProgram);
    this.nLoc = {
      uModel: gl.getUniformLocation(this.npcProgram, 'uModel'),
      uSwayAmp: gl.getUniformLocation(this.npcProgram, 'uSwayAmp'),
      uSunColor: gl.getUniformLocation(this.npcProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.npcProgram, 'uAmbientColor'),
      uAlbedo: gl.getUniformLocation(this.npcProgram, 'uAlbedo'),
      uEmissive: gl.getUniformLocation(this.npcProgram, 'uEmissive'),
      uUnravelFactor: gl.getUniformLocation(this.npcProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.npcProgram, 'uOutputLinear'),
    };

    this.playerProgram = createProgram(gl, PLAYER_VERTEX_SHADER, PLAYER_FRAGMENT_SHADER);
    this.registry.trackProgram(this.playerProgram);
    bindFrameGlobals(this.playerProgram);
    this.pLoc = {
      uModel: gl.getUniformLocation(this.playerProgram, 'uModel'),
      uBones: gl.getUniformLocation(this.playerProgram, 'uBones[0]'),
      uPlayerVel: gl.getUniformLocation(this.playerProgram, 'uPlayerVel'),
      uWingSpread: gl.getUniformLocation(this.playerProgram, 'uWingSpread'),
      uGunScale: gl.getUniformLocation(this.playerProgram, 'uGunScale'),
      uSunColor: gl.getUniformLocation(this.playerProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.playerProgram, 'uAmbientColor'),
      uFogStrength: gl.getUniformLocation(this.playerProgram, 'uFogStrength'),
      uClipY: gl.getUniformLocation(this.playerProgram, 'uClipY'),
      uGhostMix: gl.getUniformLocation(this.playerProgram, 'uGhostMix'),
      uGhostAlpha: gl.getUniformLocation(this.playerProgram, 'uGhostAlpha'),
      uPlayerFracture: gl.getUniformLocation(this.playerProgram, 'uPlayerFracture'),
      uUnravelFactor: gl.getUniformLocation(this.playerProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.playerProgram, 'uOutputLinear'),
    };

    this.structureProgram = createProgram(gl, STRUCTURE_VERTEX_SHADER, STRUCTURE_FRAGMENT_SHADER);
    this.registry.trackProgram(this.structureProgram);
    bindFrameGlobals(this.structureProgram);
    this.stLoc = {
      uSunColor: gl.getUniformLocation(this.structureProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.structureProgram, 'uAmbientColor'),
      uFogStrength: gl.getUniformLocation(this.structureProgram, 'uFogStrength'),
      uClipY: gl.getUniformLocation(this.structureProgram, 'uClipY'),
      uUnravelFactor: gl.getUniformLocation(this.structureProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.structureProgram, 'uOutputLinear'),
    };

    this.propProgram = createProgram(gl, PROP_VERTEX_SHADER, PROP_FRAGMENT_SHADER);
    this.registry.trackProgram(this.propProgram);
    bindFrameGlobals(this.propProgram);
    this.prLoc = {
      uChunkLocalOrigin: gl.getUniformLocation(this.propProgram, 'uChunkLocalOrigin'),
      uWindScale: gl.getUniformLocation(this.propProgram, 'uWindScale'),
      uSunColor: gl.getUniformLocation(this.propProgram, 'uSunColor'),
      uAmbientColor: gl.getUniformLocation(this.propProgram, 'uAmbientColor'),
      uUnravelFactor: gl.getUniformLocation(this.propProgram, 'uUnravelFactor'),
      uOutputLinear: gl.getUniformLocation(this.propProgram, 'uOutputLinear'),
    };

    // 2. Upload procedural meshes & shared foliage/resource templates
    this.doorwayMeshes = createDoorwayMeshes(gl);
    this.resonanceMeshes = createResonanceMonolithMeshes(gl);
    this.playerMesh = new PlayerMesh(gl);
    this.npcMeshes = createSolitaryNpcMeshes(gl);
    this.maskShardMesh = createMaskShardMesh(gl);
    for (const m of this.doorwayMeshes) this.registry.track(m);
    for (const m of this.resonanceMeshes) this.registry.track(m);
    this.registry.track(this.playerMesh);
    for (const m of this.npcMeshes) this.registry.track(m);
    this.registry.track(this.maskShardMesh);

    this.relicRenderer.init(gl);
    this.registry.track(this.relicRenderer);
    this.anomalyRenderer.init(gl);
    this.registry.track(this.anomalyRenderer);
    this.faunaRenderer.init(gl);
    this.registry.track(this.faunaRenderer);
    this.threatRenderer.init(gl);
    this.registry.track(this.threatRenderer);
    this.bendRenderer.init(gl);
    this.registry.track(this.bendRenderer);
    this.tracerRenderer.init(gl);
    this.registry.track(this.tracerRenderer);

    const reedTpl = uploadFoliageTemplate(gl, createReedClumpTemplate());
    const treeDatas = createSkeletonTreeArchetypes();
    const treeTpls: [SharedFoliageGpu, SharedFoliageGpu, SharedFoliageGpu, SharedFoliageGpu] = [
      uploadFoliageTemplate(gl, treeDatas[0]),
      uploadFoliageTemplate(gl, treeDatas[1]),
      uploadFoliageTemplate(gl, treeDatas[2]),
      uploadFoliageTemplate(gl, treeDatas[3]),
    ];
    const stalkTpl = uploadFoliageTemplate(gl, createFossilStalkTemplate());
    const saltTpl = uploadFoliageTemplate(gl, createMirrorSaltTemplate());
    const resinTpl = uploadFoliageTemplate(gl, createAshResinTemplate());
    const shardTpl = uploadFoliageTemplate(gl, createBasaltShardTemplate());
    const moteTpl = uploadFoliageTemplate(gl, createResourceMoteTemplate());
    const cairnTpl = createPropGpuTemplate(gl, 'cairn');
    const poleTpl = createPropGpuTemplate(gl, 'pole');
    const polyTpl = createPropGpuTemplate(gl, 'poly');
    const slabTpl = createPropGpuTemplate(gl, 'slab');
    this.registry.track(reedTpl);
    for (let i = 0; i < 4; i++) this.registry.track(treeTpls[i]);
    this.registry.track(stalkTpl);
    this.registry.track(saltTpl);
    this.registry.track(resinTpl);
    this.registry.track(shardTpl);
    this.registry.track(moteTpl);
    this.registry.track(cairnTpl);
    this.registry.track(poleTpl);
    this.registry.track(polyTpl);
    this.registry.track(slabTpl);
    this.foliageTemplates = {
      reeds: reedTpl,
      trees: treeTpls,
      stalks: stalkTpl,
      salt: saltTpl,
      resin: resinTpl,
      shard: shardTpl,
      mote: moteTpl,
      cairns: cairnTpl,
      poles: poleTpl,
      polys: polyTpl,
      slabs: slabTpl,
    };

    this.structureSystem.init(gl);
    this.registry.track(this.structureSystem);

    this.waterMesh = createWaterPlaneMesh(gl);
    this.registry.track(this.waterMesh);

    // 3. Allocate quarter-res PlanarPass reflection FBO
    this.planarPass = new PlanarPass(gl, this.width, this.height, this.hdrSupported);
    this.registry.track(this.planarPass);

    // 4. Allocate optional RGBA16F HDR FBO
    if (this.hdrSupported) {
      this.allocateHdrFbo(gl, this.width, this.height);
    }

    this.glState.setDepthTest(true);
    this.glState.setDepthFunc(gl.LESS);
    this.glState.setCullFace(true);
    this.glState.setCullMode(gl.BACK);
    this.glState.setFrontFace(gl.CCW);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    // 5. Seed initial sightline chunks & dispatch rest to atomic chunk.worker.ts
    this.chunkManager.init(gl, this.foliageTemplates, this.resourceSystem);
    const wx = this.player.x + this.originOffsetX;
    const wz = this.player.z + this.originOffsetZ;
    this.chunkManager.seedInitialImmediate(
      wx,
      wz,
      Math.sin(this.spawnFacingYaw),
      Math.cos(this.spawnFacingYaw)
    );
    this.structureSystem.update(gl, wx, wz, this.originOffsetX, this.originOffsetZ);

    checkGlError(gl, 'initWebGL');
  }

  private allocateHdrFbo(gl: WebGL2RenderingContext, w: number, h: number): void {
    this.releaseHdrFbo(gl);

    // Prefer 32 bpp R11F_G11F_B10F (halves TBDR tile bandwidth); fall back cleanly to RGBA16F
    const candidates: ReadonlyArray<{ internalFormat: number; format: number; type: number }> = [
      { internalFormat: gl.R11F_G11F_B10F, format: gl.RGB, type: gl.UNSIGNED_INT_10F_11F_11F_REV },
      { internalFormat: gl.RGBA16F, format: gl.RGBA, type: gl.HALF_FLOAT },
    ];

    for (let i = 0; i < candidates.length; i++) {
      const cfg = candidates[i];
      const fbo = gl.createFramebuffer();
      const tex = gl.createTexture();
      const rb = gl.createRenderbuffer();
      if (!fbo || !tex || !rb) {
        if (fbo) gl.deleteFramebuffer(fbo);
        if (tex) gl.deleteTexture(tex);
        if (rb) gl.deleteRenderbuffer(rb);
        continue;
      }

      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, cfg.internalFormat, w, h, 0, cfg.format, cfg.type, null);

      gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);

      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rb);

      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindRenderbuffer(gl.RENDERBUFFER, null);

      if (status === gl.FRAMEBUFFER_COMPLETE) {
        this.hdrFbo = fbo;
        this.hdrColorTex = tex;
        this.hdrDepthRb = rb;
        return;
      }
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      gl.deleteRenderbuffer(rb);
    }

    this.hdrSupported = false;
  }

  private releaseHdrFbo(gl: WebGL2RenderingContext): void {
    if (this.hdrFbo) {
      gl.deleteFramebuffer(this.hdrFbo);
      this.hdrFbo = null;
    }
    if (this.hdrColorTex) {
      gl.deleteTexture(this.hdrColorTex);
      this.hdrColorTex = null;
    }
    if (this.hdrDepthRb) {
      gl.deleteRenderbuffer(this.hdrDepthRb);
      this.hdrDepthRb = null;
    }
  }

  private bindEvents(): void {
    this.input.attach(this.canvas, {
      onMonolithInteract: () => this.interactMonolith(),
      onWorldInteract: () => this.interactWorld(),
      onOrbitDelta: (dx, dy) => {
        if (this.freeCam.mode === 'FREE') {
          this.freeCam.applyLookDelta(dx, dy);
          return;
        }
        this.camYaw -= dx * 0.0052;
        this.camPitch = Math.max(-0.22, Math.min(1.08, this.camPitch + dy * 0.0044));
        // Thumb drag immediately overrides any soft threat camera bias
        this.camThreatBiasTimer = 0;
      },
      onZoomDelta: (deltaY) => {
        if (this.freeCam.mode === 'FREE') return;
        this.targetCamDistance = Math.max(4.5, Math.min(20.0, this.targetCamDistance + deltaY * 0.01));
      },
    });
    this.input.setActive(this.mode === 'playing');

    this.canvas.addEventListener('webglcontextlost', this.handleContextLost);
    this.canvas.addEventListener('webglcontextrestored', this.handleContextRestored);
    document.addEventListener('visibilitychange', this.handleVisibilityChange);
    window.addEventListener('pointerdown', this.handleAudioUnlock, { passive: true });
    window.addEventListener('touchstart', this.handleAudioUnlock, { passive: true });
    window.addEventListener('keydown', this.handleAudioUnlock, { passive: true });
    window.addEventListener('pagehide', this.handlePageHide);

    this.resizeObserver = new ResizeObserver(() => this.updateCanvasSize());
    this.resizeObserver.observe(this.canvas);
  }

  private handleAudioUnlock = (e: Event): void => {
    if (e.type === 'keydown') {
      const ke = e as KeyboardEvent;
      if (
        ke.code === 'Escape' ||
        ke.code === 'KeyP' ||
        ke.code === 'Tab' ||
        ke.metaKey ||
        ke.ctrlKey ||
        ke.altKey
      ) {
        return;
      }
    }
    if (this.mode === 'paused') return;
    this.audio.unlock();
    this.audio.setSuspended(this.tabHidden);
  };

  private handlePageHide = (): void => {
    this.input.clearAll();
    this.audio.setSuspended(true);
    this.resourceSystem.flushSave();
    this.questManager.flushSave();
  };

  private readonly handleFootstep = (speed: number): void => {
    const quietScale = this.player.isQuietWalk ? 0.35 : 1.0;
    this.audio.playFootstep(classifySurfaceType(this.player.y, this.onCausewayNow), speed, quietScale);
    this.ecosystemBus.emit(
      StimulusType.Footstep,
      this.player.x + this.originOffsetX,
      this.player.z + this.originOffsetZ,
      this.player.isQuietWalk ? 8.0 : 22.0,
      this.player.isQuietWalk ? 0.25 : 0.65,
      0.8,
      1
    );
  };

  /** Applies a directional horizontal camera jolt (ready for future Disruption Hits). */
  applyHorizontalCameraJolt(dirX: number, dirZ: number, strength = 0.28): void {
    const len = Math.hypot(dirX, dirZ) || 1.0;
    this.camTraumaX += (dirX / len) * strength;
    this.camTraumaZ += (dirZ / len) * strength;
  }

  /** Soft +1.4m camera pullback slot for upcoming threat lock/stalk states. */
  setThreatCameraPullback(active: boolean): void {
    this.camThreatPullback = active ? 1.4 : 0.0;
    if (active) {
      this.camThreatBiasTimer = 0.5;
    }
  }

  private handleContextLost = (e: Event): void => {
    e.preventDefault();
    this.contextLost = true;
    if (this.gl) {
      this.releaseHdrFbo(this.gl);
      this.chunkManager.disposeGL(this.gl, true);
      this.structureSystem.resetWithoutDelete();
      this.anomalyRenderer.resetWithoutDelete();
      this.faunaRenderer.resetWithoutDelete();
      this.threatRenderer.resetWithoutDelete();
      this.bendRenderer.resetWithoutDelete();
      this.relicRenderer.resetWithoutDelete();
      this.tracerRenderer.resetWithoutDelete();
      this.planarPass?.resetWithoutDelete();
      this.planarPass = null;
      this.waterMesh = null;
      this.foliageTemplates = null;
      this.maskShardMesh = null;
      this.registry.clear();
      this.frameGlobalsUbo = null;
    }
    this.glState.reset();
    this.callbacks.onContextLost(true);
    this.pushHudSnapshot();
  };

  private handleContextRestored = (): void => {
    this.contextLost = false;
    try {
      this.initWebGL();
      this.updateCanvasSize();
      this.callbacks.onContextLost(false);
    } catch {
      this.callbacks.onContextLost(true);
    }
    this.pushHudSnapshot();
  };

  private handleVisibilityChange = (): void => {
    this.tabHidden = document.hidden;
    this.audio.setSuspended(this.tabHidden || this.mode === 'paused');
    if (this.tabHidden) {
      this.input.clearAll();
      this.resourceSystem.flushSave();
      this.questManager.flushSave();
      if (this.rafId !== null) {
        cancelAnimationFrame(this.rafId);
        this.rafId = null;
      }
      this.lastTimestamp = 0;
    } else if (!this.destroyed && this.rafId === null) {
      this.lastTimestamp = 0;
      this.rafId = requestAnimationFrame(this.tick);
    }
  };

  private updateCanvasSize(): void {
    const rect = this.canvas.getBoundingClientRect();
    const cssW = Math.max(1, Math.floor(rect.width || window.innerWidth));
    const cssH = Math.max(1, Math.floor(rect.height || window.innerHeight));
    this.cssWidth = cssW;
    this.cssHeight = cssH;
    const maxDpr = this.isSoftwareGl ? Math.min(1.0, this.dprGuard.dprCap) : this.dprGuard.dprCap;
    const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
    const w = Math.max(1, Math.floor(cssW * dpr));
    const h = Math.max(1, Math.floor(cssH * dpr));

    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.width = w;
      this.height = h;
      if (this.gl && !this.contextLost) {
        this.planarPass?.resize(this.gl, w, h);
        if (this.hdrSupported) {
          this.allocateHdrFbo(this.gl, w, h);
        }
        this.glState.setViewport(0, 0, w, h);
      }
    }
    const aspect = w / h;
    setPerspective(this.projMat, (this.currentFovDeg * Math.PI) / 180, aspect, 0.35, 950);
    this.lastAppliedFovDeg = this.currentFovDeg;
    this.lastAppliedAspect = aspect;
  }

  private refreshProjectionIfNeeded(): void {
    const aspect = this.width / Math.max(1, this.height);
    if (
      Math.abs(this.currentFovDeg - this.lastAppliedFovDeg) > 0.015 ||
      Math.abs(aspect - this.lastAppliedAspect) > 0.001
    ) {
      setPerspective(this.projMat, (this.currentFovDeg * Math.PI) / 180, aspect, 0.35, 950);
      this.lastAppliedFovDeg = this.currentFovDeg;
      this.lastAppliedAspect = aspect;
    }
  }

  /* ──────────────────────────────────────────────────────────────────────────
   * Public React shell API
   * ────────────────────────────────────────────────────────────────────────── */
  setMode(mode: GameMode): void {
    this.mode = mode;
    this.input.setActive(mode === 'playing');
    this.audio.setSuspended(mode === 'paused' || this.tabHidden);
    if (mode !== 'playing') {
      this.audio.setApertureLockPitch(false, 0, 0);
      this.staminaProj.visible = false;
      this.callbacks.onStaminaFrame(this.staminaProj);
      if (this.callbacks.onCombatFrame) {
        this.combatHudFrame.combatActive = false;
        this.combatHudFrame.reticleVisible = false;
        this.combatHudFrame.lockVisible = false;
        this.combatHudFrame.maskShardVisible = false;
        this.combatHudFrame.unravelActive = false;
        this.callbacks.onCombatFrame(this.combatHudFrame);
      }
      this.resourceSystem.flushSave();
      this.questManager.flushSave();
    }
    this.pushHudSnapshot();
  }

  setAudioMuted(muted: boolean): void {
    this.audio.setMuted(muted);
    this.pushHudSnapshot();
  }

  isAudioMuted(): boolean {
    return this.audio.muted;
  }

  unlockAudio(): void {
    this.audio.unlock();
  }

  setSunPhaseTarget(phase: number): void {
    this.targetSunPhase = Math.max(0, Math.min(1, phase));
    // Jump immediately while paused so Pause modal dial gives instant visual preview
    if (this.mode === 'paused') {
      this.sunPhase = this.targetSunPhase;
      evaluateSunCurve(this.sunPhase, this.sunBuf);
    }
    this.pushHudSnapshot();
  }

  setTargetFps(fps: 30 | 60): void {
    this.targetFps = fps;
    this.lastRenderTimestamp = 0;
    this.pushHudSnapshot();
  }

  cycleSunPhase(): void {
    if (this.targetSunPhase < 0.25) {
      this.setSunPhaseTarget(0.5);
    } else if (this.targetSunPhase < 0.75) {
      this.setSunPhaseTarget(1.0);
    } else {
      this.setSunPhaseTarget(0.0);
    }
  }

  private showSubtitle(text: string, duration = 4.6): void {
    this.subtitleText = text;
    this.subtitleTimer = duration;
  }

  /** Strictly [E]: Resonance Monolith sun phase shifting (grounded only). */
  interactMonolith(): void {
    if (!isGroundedForInteract(this.player.state)) return;
    if (this.nearInteractable) {
      this.cycleSunPhase();
      this.audio.playSpatialPulse(0, 4);
    }
  }

  /** Strictly [F] / mobile world pill: Retrieve Relic -> Gather Resource -> NPC Dialogue/Quest. */
  interactWorld(): void {
    if (!isGroundedForInteract(this.player.state)) return;

    if (this.nearLostRelic) {
      const msg = this.questManager.retrieveLostRelic();
      if (msg) {
        this.relicRenderer.resetCarry();
        this.showSubtitle(msg);
        this.audio.playSpatialPulse(0, 5);
        triggerMicroHaptic(12);
      }
      this.pushHudSnapshot();
      return;
    }

    if (this.nearShedSaltIdx >= 0) {
      if (this.entityManager.collectShedSalt(this.nearShedSaltIdx)) {
        this.resourceSystem.grantResource('salt', 1);
        this.questManager.onInventoryUpdated(this.resourceSystem.inventory);
        this.showSubtitle('+1 Mirror Salt', 2.4);
        this.audio.playPickup('salt');
        this.nearShedSaltIdx = -1;
        triggerMicroHaptic(12);
      }
      this.pushHudSnapshot();
      return;
    }

    if (this.nearestResourceHit.found) {
      const hit = this.nearestResourceHit;
      if (this.resourceSystem.collectNode(hit.cx, hit.cz, hit.type, hit.idx)) {
        // Zero-rebuild in-place gl.bufferSubData update (collapses mesh + drifting motes)
        this.chunkManager.zeroResourceNodeInstance(hit.chunkKey, hit.type, hit.idx);
        this.questManager.onInventoryUpdated(this.resourceSystem.inventory);
        this.showSubtitle(`+1 ${getResourceDisplayName(hit.type)}`, 2.4);
        this.audio.playPickup(hit.type);
        this.nearestResourceHit.found = false;
        triggerMicroHaptic(12);
      }
      this.pushHudSnapshot();
      return;
    }

    const npc = this.npcManager.nearestNpc;
    if (npc) {
      this.visitedNpcIds.add(npc.id);
      const res = this.questManager.interactWithNpc(npc, this.resourceSystem.inventory);
      this.showSubtitle(res.subtitle, res.action === 'completed' ? 5.2 : 4.5);
      if (res.action === 'accepted' || res.action === 'completed') {
        this.relicRenderer.resetCarry();
        this.audio.playQuestCue(res.action === 'completed');
      }
      if (res.action === 'completed') {
        triggerMicroHaptic(12);
      }
      // Subtle atmospheric sun-elevation nudge when completing a world-shift quest
      if (res.rewardUnlocked === 'fog' && this.targetSunPhase > 0.08) {
        this.setSunPhaseTarget(Math.max(0.0, this.targetSunPhase - 0.14));
      } else if (res.rewardUnlocked === 'beacons' && this.targetSunPhase < 0.35) {
        this.setSunPhaseTarget(0.45);
      }
      this.pushHudSnapshot();
    }
  }

  /** Context-aware mobile tap router (matches whichever contextual pill is shown). */
  interact(): void {
    if (!isGroundedForInteract(this.player.state)) return;
    if (this.worldPrompt?.keyHint === 'F') {
      this.interactWorld();
    } else if (this.nearInteractable) {
      this.interactMonolith();
    }
  }

  setVirtualJoystick(x: number, y: number): void {
    this.input.setVirtualJoystick(x, y);
  }

  setVirtualJumpGlide(held: boolean): void {
    this.input.setVirtualJumpHeld(held);
  }

  setVirtualDash(active: boolean): void {
    if (active) {
      this.input.triggerVirtualDash();
    } else {
      this.input.releaseVirtualDash();
    }
  }

  setLeftThumbFireMirror(mirror: boolean): void {
    this.leftThumbFireMirror = mirror;
    this.pushHudSnapshot();
  }

  setVirtualFire(held: boolean, pitchDeltaRad = 0): void {
    this.input.setVirtualFireActive(held, pitchDeltaRad);
  }

  triggerVirtualLock(): void {
    this.input.triggerVirtualLock();
  }

  triggerVirtualReload(): void {
    this.input.triggerVirtualReload();
  }

  /* ── Creative / Debug Mode Public API ───────────────────────────────────── */

  setDebugEnabled(enabled: boolean): void {
    this.debugState.enabled = enabled;
    if (!enabled) {
      if (this.freeCam.mode === 'FREE') {
        this.setFreeCam(false);
      }
      this.debugState.godMode = false;
      this.debugState.freezeWorldAI = false;
      this.debugState.panelOpen = false;
    }
    this.pushHudSnapshot();
  }

  toggleDebugEnabled(): void {
    this.setDebugEnabled(!this.debugState.enabled);
  }

  setFreeCam(enabled: boolean): void {
    if (enabled && !this.debugState.enabled) {
      this.debugState.enabled = true;
    }
    if (enabled && this.freeCam.mode !== 'FREE') {
      this.freeCam.enterFree(
        this.camPosX,
        this.camPosY,
        this.camPosZ,
        this.camLookX,
        this.camLookY,
        this.camLookZ
      );
      this.debugState.freeCam = true;
      this.clearCameraLock();
      this.input.setFreeCamActiveHint(true);
    } else if (!enabled && this.freeCam.mode === 'FREE') {
      this.freeCam.exitFree();
      this.debugState.freeCam = false;
      this.input.setFreeCamActiveHint(false);
    }
    this.pushHudSnapshot();
  }

  toggleFreeCam(): void {
    this.setFreeCam(this.freeCam.mode !== 'FREE');
  }

  setFreeCamSpeedTier(tier: FreeCamSpeedTier): void {
    this.debugState.freeCamSpeedTier = tier;
    this.pushHudSnapshot();
  }

  setGodMode(enabled: boolean): void {
    this.debugState.godMode = enabled;
    if (enabled) {
      this.player.stamina = 100;
      this.projectiles.magazine = MAGAZINE_SIZE;
      this.projectiles.reloading = false;
    }
    this.pushHudSnapshot();
  }

  setFreezeWorldAI(enabled: boolean): void {
    this.debugState.freezeWorldAI = enabled;
    this.pushHudSnapshot();
  }

  /** Safely drops the Wanderer directly below the current Free Cam on terrain surface. */
  teleportPlayerToFreeCam(): void {
    const camWorldX =
      (this.freeCam.mode === 'FREE' ? this.freeCam.posX : this.camPosX) + this.originOffsetX;
    const camWorldZ =
      (this.freeCam.mode === 'FREE' ? this.freeCam.posZ : this.camPosZ) + this.originOffsetZ;
    const safeY = getDreamHeight(camWorldX, camWorldZ) + 0.05;
    this.player.reset(
      camWorldX - this.originOffsetX,
      safeY,
      camWorldZ - this.originOffsetZ,
      this.player.facingYaw
    );
    this.chunkManager.update(camWorldX, camWorldZ);
    this.structureSystem.update(this.gl, camWorldX, camWorldZ, this.originOffsetX, this.originOffsetZ);
    this.pushHudSnapshot();
  }

  private getActiveLookTargetXZ(distance: number): { wx: number; wz: number; yaw: number } {
    if (this.freeCam.mode === 'FREE') {
      this.freeCam.getForwardXZ(this.freeCamFwdScratch);
      const wx = this.freeCam.posX + this.originOffsetX + this.freeCamFwdScratch.x * distance;
      const wz = this.freeCam.posZ + this.originOffsetZ + this.freeCamFwdScratch.z * distance;
      return { wx, wz, yaw: Math.atan2(-this.freeCamFwdScratch.x, -this.freeCamFwdScratch.z) };
    }
    const fwdX = -Math.sin(this.camYaw);
    const fwdZ = -Math.cos(this.camYaw);
    const wx = this.player.x + this.originOffsetX + fwdX * distance;
    const wz = this.player.z + this.originOffsetZ + fwdZ * distance;
    return { wx, wz, yaw: Math.atan2(-fwdX, -fwdZ) };
  }

  /**
   * Smart Call-or-Spawn for any mob archetype ahead of the active camera look vector.
   * Zero per-frame heap allocations inside pool selection.
   */
  callOrSpawnMob(type: DebugMobType, forceExtra = false): void {
    const dist = getMobCallDistance(type);
    const target = this.getActiveLookTargetXZ(dist);
    switch (type) {
      case 'hound':
        this.threatManager.callOrSpawnHound(
          target.wx,
          target.wz,
          this.originOffsetX,
          this.originOffsetZ,
          target.yaw,
          forceExtra
        );
        break;
      case 'aperture':
        this.threatManager.callOrSpawnAperture(
          target.wx,
          target.wz,
          this.originOffsetX,
          this.originOffsetZ,
          target.yaw
        );
        break;
      case 'skitter':
        this.entityManager.callOrSpawnSkitter(
          target.wx,
          target.wz,
          this.originOffsetX,
          this.originOffsetZ,
          forceExtra
        );
        break;
      case 'drifter':
        this.entityManager.callOrSpawnDrifter(
          target.wx,
          target.wz,
          this.originOffsetX,
          this.originOffsetZ,
          forceExtra
        );
        break;
      case 'bend':
        this.bendManager.callOrSpawnBend(
          target.wx,
          target.wz,
          this.originOffsetX,
          this.originOffsetZ,
          target.yaw,
          forceExtra
        );
        break;
    }
  }

  triggerBendBreach(): void {
    const target = this.getActiveLookTargetXZ(getMobCallDistance('bend'));
    this.bendManager.triggerDebugBreach(
      target.wx,
      target.wz,
      this.originOffsetX,
      this.originOffsetZ,
      target.yaw
    );
  }

  triggerBendBehavior(behavior: BendDebugBehavior): void {
    const target = this.getActiveLookTargetXZ(getMobCallDistance('bend'));
    this.bendManager.triggerDebugBehavior(
      behavior,
      target.wx,
      target.wz,
      this.originOffsetX,
      this.originOffsetZ,
      target.yaw
    );
  }

  pokeNearbyMobAggro(): void {
    const refX =
      (this.freeCam.mode === 'FREE' ? this.freeCam.posX : this.player.x) + this.originOffsetX;
    const refZ =
      (this.freeCam.mode === 'FREE' ? this.freeCam.posZ : this.player.z) + this.originOffsetZ;
    this.threatManager.pokeNearestThreatAggro(refX, refZ);
  }

  clearSummonedMobs(): void {
    this.entityManager.clearSummoned(this.originOffsetX, this.originOffsetZ);
    this.threatManager.clearSummoned(this.originOffsetX, this.originOffsetZ);
    this.bendManager.clearSummoned();
  }

  private clearCameraLock(): void {
    this.lockedTargetKind = 'none';
    this.lockedTargetIndex = -1;
    this.lockLosLostTimer = 0;
    this.input.setCameraLockedHint(false);
  }

  private resetCombatState(): void {
    this.projectiles.reset();
    this.clearCameraLock();
    this.combatStanceActive = false;
    this.stanceBlend = 0.0;
    this.holsterIdleTimer = 0.0;
    this.unravelVisualFactor = 0.0;
    this.unravelTickTimer = 0.0;
    this.reticleHitFlash = 0.0;
    this.reticleWeakPointActive = false;
  }

  /** Read-only physical footing probe honoring >=2.0m structure AABB clearance. */
  private isPointBlockedByNearbyStructures(wx: number, wy: number, wz: number): boolean {
    getNearbyStructures(wx, wz, this.entryStructScratch, 1);
    for (let i = 0; i < this.entryStructScratch.length; i++) {
      const cols = this.entryStructScratch[i].colliders;
      for (let j = 0; j < cols.length; j++) {
        const c = cols[j];
        if (wy < c.minY - 0.5 || wy > c.maxY + 2.0) continue;
        if (wx >= c.minX - 2.0 && wx <= c.maxX + 2.0 && wz >= c.minZ - 2.0 && wz <= c.maxZ + 2.0) {
          return true;
        }
      }
    }
    return false;
  }

  private solveNaturalEntryPoint(): SpawnPoint {
    return findNaturalEntry(this.worldSeed, {
      isBlocked: (x, y, z) => this.isPointBlockedByNearbyStructures(x, y, z),
    });
  }

  private isEntryClippedByEntities(wx: number, wz: number): boolean {
    for (let i = 0; i < this.entityManager.skitters.length; i++) {
      const s = this.entityManager.skitters[i];
      if (!s.active || s.state === 'vanished') continue;
      if (Math.hypot(wx - s.worldX, wz - s.worldZ) < 3.0) return true;
    }
    for (let i = 0; i < this.threatManager.hounds.length; i++) {
      const h = this.threatManager.hounds[i];
      if (!h.active || h.state === 'vaporized') continue;
      if (Math.hypot(wx - h.worldX, wz - h.worldZ) < 3.0) return true;
    }
    const ap = this.threatManager.aperture;
    if (ap.active && Math.hypot(wx - ap.worldX, wz - ap.worldZ) < 4.0) return true;
    return false;
  }

  private ensureEntityClearEntry(current: SpawnPoint): SpawnPoint {
    if (!this.isEntryClippedByEntities(current.x, current.z)) return current;
    return findNaturalEntry(this.worldSeed, {
      isBlocked: (x, y, z) =>
        this.isPointBlockedByNearbyStructures(x, y, z) || this.isEntryClippedByEntities(x, z),
    });
  }

  resetPlayerToSpawn(): void {
    this.originOffsetX = this.spawnX;
    this.originOffsetZ = this.spawnZ;
    this.originShifts = 0;
    this.player.reset(0, this.spawnY, 0, this.spawnFacingYaw);
    this.playerMesh?.rig.reset();
    this.resetCombatState();
    this.prevFacingYaw = this.spawnFacingYaw;
    this.camLeadX = 0;
    this.camLeadZ = 0;
    this.camTraumaX = 0;
    this.camTraumaY = 0;
    this.camTraumaZ = 0;
    this.camFovPunchTimer = 0;
    this.camThreatPullback = 0;
    this.camThreatBiasTimer = 0;
    this.camYaw = this.spawnFacingYaw + Math.PI;
    this.camPitch = 0.2;
    this.walkPhase = 0;
    getNearbyLandmarks(this.spawnX, this.spawnZ, this.nearbyLandmarks);
    this.npcManager.syncWithLandmarks(this.nearbyLandmarks);
    this.relicRenderer.resetCarry();
    this.nearShedSaltIdx = -1;
    this.entityManager.reset(this.spawnX, this.spawnZ, this.spawnX, this.spawnZ, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    this.threatManager.reset(this.spawnX, this.spawnZ, this.spawnX, this.spawnZ, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    this.ecosystemBus.clear();
    this.ecosystemBus.setOrigin(this.spawnX, this.spawnZ);
    this.bendManager.reset(this.spawnX, this.spawnZ, this.spawnX, this.spawnZ);
    this.audio.setApertureLockPitch(false, 0, 0);
    this.chunkManager.update(this.spawnX, this.spawnZ);
    this.pushHudSnapshot();
  }

  getWorldSeed(): number {
    return this.worldSeed;
  }

  /**
   * Generates (or applies) a new deterministic world seed:
   * persists it, clears per-world progress/modifiers, resets floating origin to (0, 0),
   * recycles all chunk VAOs/VBOs via ChunkManager.resetForNewSeed(), rebuilds world
   * systems, and places the player at natural entry findNaturalEntry().
   */
  regenerateWorld(newSeed?: number): number {
    const nextSeed = newSeed !== undefined ? (newSeed >>> 0) : mintRandomWorldSeed();
    this.worldSeed = setWorldSeed(nextSeed);
    try {
      window.localStorage.setItem(WORLD_SEED_STORAGE_KEY, String(this.worldSeed));
    } catch {
      // Ignore restricted storage errors
    }

    // Clear per-world progress & transient interaction state
    this.resourceSystem.resetAll();
    this.questManager.resetAll();
    this.visitedNpcIds.clear();
    this.anomalyRngState = mix32(this.worldSeed ^ 0x9e3779b1) | 0 || 1;
    this.anomalyManager.setRng(this.nextAnomalyRand);
    this.anomalyManager.reset();
    this.subtitleText = null;
    this.subtitleTimer = 0;
    this.nearInteractable = false;
    this.worldPrompt = null;
    this.nearLostRelic = false;
    this.nearShedSaltIdx = -1;
    this.nearestResourceHit.found = false;

    // Reset floating-origin offset cleanly to (0, 0) and solve fresh natural entry
    this.originOffsetX = 0;
    this.originOffsetZ = 0;
    this.originShifts = 0;

    let spawn = this.solveNaturalEntryPoint();
    getNearbyLandmarks(spawn.x, spawn.z, this.nearbyLandmarks);
    this.npcManager.clear();
    this.npcManager.syncWithLandmarks(this.nearbyLandmarks);
    this.structureSystem.resetForNewSeed();
    this.structureSystem.update(null, spawn.x, spawn.z, 0, 0);
    this.relicRenderer.rebuildBeacons(spawn.x, spawn.z);
    this.relicRenderer.resetCarry();
    this.entityManager.reset(spawn.x, spawn.z, 0, 0, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    this.threatManager.reset(spawn.x, spawn.z, 0, 0, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    this.ecosystemBus.clear();
    this.ecosystemBus.setOrigin(0, 0);
    this.bendManager.reset(spawn.x, spawn.z, 0, 0);
    spawn = this.ensureEntityClearEntry(spawn);

    this.spawnX = spawn.x;
    this.spawnY = spawn.y;
    this.spawnZ = spawn.z;
    this.spawnFacingYaw = spawn.facingYaw;

    this.player.reset(spawn.x, spawn.y, spawn.z, this.spawnFacingYaw);
    this.playerMesh?.rig.reset();
    this.resetCombatState();
    this.prevFacingYaw = this.spawnFacingYaw;
    this.prevPlayerVx = 0;
    this.prevPlayerVz = 0;
    this.walkPhase = 0;

    this.camLeadX = 0;
    this.camLeadZ = 0;
    this.camTraumaX = 0;
    this.camTraumaY = 0;
    this.camTraumaZ = 0;
    this.camFovPunchTimer = 0;
    this.camThreatPullback = 0;
    this.camThreatBiasTimer = 0;
    this.camYaw = this.spawnFacingYaw + Math.PI;
    this.camPitch = 0.2;
    this.camDistance = 9.4;
    this.targetCamDistance = 9.4;
    this.audio.setApertureLockPitch(false, 0, 0);

    if (this.gl && !this.contextLost) {
      this.chunkManager.resetForNewSeed(this.gl, this.worldSeed);
      this.chunkManager.seedInitialImmediate(
        spawn.x,
        spawn.z,
        Math.sin(this.spawnFacingYaw),
        Math.cos(this.spawnFacingYaw)
      );
      this.structureSystem.update(this.gl, spawn.x, spawn.z, 0, 0);
    }

    this.showSubtitle(`World ${formatWorldSeed(this.worldSeed)}`, 3.2);
    this.pushHudSnapshot();
    return this.worldSeed;
  }

  /**
   * Natural local recovery: relocates strictly to the nearest safe landmark pad or stone
   * causeway relative to the player's current canonical position (zero spawn dependency).
   */
  respawnToSafePoint(): void {
    const wx = this.player.x + this.originOffsetX;
    const wz = this.player.z + this.originOffsetZ;
    const lm = getNearestLandmark(wx, wz);

    const approachDist = lm.kind === 'doorway' ? 46.0 : 42.0;
    let targetWX = lm.worldX + Math.sin(lm.rotY) * approachDist;
    let targetWZ = lm.worldZ + Math.cos(lm.rotY) * approachDist;
    if (Math.hypot(targetWX - wx, targetWZ - wz) < 16.0) {
      targetWX = lm.worldX + Math.sin(lm.rotY + 0.65) * approachDist;
      targetWZ = lm.worldZ + Math.cos(lm.rotY + 0.65) * approachDist;
    }
    const targetY = getDreamHeight(targetWX, targetWZ);
    const faceYaw = Math.atan2(lm.worldX - targetWX, lm.worldZ - targetWZ);

    this.originOffsetX = targetWX;
    this.originOffsetZ = targetWZ;
    this.originShifts++;
    this.player.reset(0, targetY, 0, faceYaw);
    this.playerMesh?.rig.reset();
    this.resetCombatState();
    this.prevFacingYaw = faceYaw;
    this.prevPlayerVx = 0;
    this.prevPlayerVz = 0;
    this.camLeadX = 0;
    this.camLeadZ = 0;
    this.camTraumaX = 0;
    this.camTraumaY = 0;
    this.camTraumaZ = 0;
    this.camFovPunchTimer = 0;
    this.camThreatPullback = 0;
    this.camThreatBiasTimer = 0;
    this.camYaw = faceYaw + Math.PI;
    this.camPitch = 0.14;
    this.walkPhase = 0;
    getNearbyLandmarks(targetWX, targetWZ, this.nearbyLandmarks);
    this.npcManager.syncWithLandmarks(this.nearbyLandmarks);
    this.relicRenderer.resetCarry();
    this.nearShedSaltIdx = -1;
    this.structureSystem.update(null, targetWX, targetWZ, targetWX, targetWZ);
    this.entityManager.reset(targetWX, targetWZ, targetWX, targetWZ, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    this.threatManager.reset(targetWX, targetWZ, targetWX, targetWZ, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    this.ecosystemBus.clear();
    this.ecosystemBus.setOrigin(targetWX, targetWZ);
    this.bendManager.reset(targetWX, targetWZ, targetWX, targetWZ);
    this.audio.setApertureLockPitch(false, 0, 0);
    if (this.gl && !this.contextLost) {
      this.chunkManager.seedInitialImmediate(
        targetWX,
        targetWZ,
        Math.sin(faceYaw),
        Math.cos(faceYaw)
      );
      this.structureSystem.update(this.gl, targetWX, targetWZ, targetWX, targetWZ);
    }
    this.pushHudSnapshot();
  }

  teleportNearestLandmark(): void {
    const wx = this.player.x + this.originOffsetX;
    const wz = this.player.z + this.originOffsetZ;
    const lm = getNearestLandmark(wx, wz);

    // Place player back far enough to frame the full 24m landmark silhouette + Mirror Flat reflection
    const approachDist = lm.kind === 'doorway' ? 50.0 : 46.0;
    const cosR = Math.cos(lm.rotY);
    const sinR = Math.sin(lm.rotY);
    const targetWX = lm.worldX + sinR * approachDist;
    const targetWZ = lm.worldZ + cosR * approachDist;
    const targetY = getDreamHeight(targetWX, targetWZ);

    this.originOffsetX = targetWX;
    this.originOffsetZ = targetWZ;
    this.originShifts++;
    const faceYaw = Math.atan2(lm.worldX - targetWX, lm.worldZ - targetWZ);
    this.player.reset(0, targetY, 0, faceYaw);
    this.playerMesh?.rig.reset();
    this.resetCombatState();
    this.prevFacingYaw = faceYaw;
    this.camLeadX = 0;
    this.camLeadZ = 0;
    this.camTraumaX = 0;
    this.camTraumaY = 0;
    this.camTraumaZ = 0;
    this.camFovPunchTimer = 0;
    this.camThreatPullback = 0;
    this.camThreatBiasTimer = 0;
    this.camYaw = faceYaw + Math.PI;
    this.camPitch = 0.02;
    this.camDistance = 11.5;
    this.targetCamDistance = 11.5;
    getNearbyLandmarks(targetWX, targetWZ, this.nearbyLandmarks);
    this.npcManager.syncWithLandmarks(this.nearbyLandmarks);
    this.relicRenderer.resetCarry();
    this.nearShedSaltIdx = -1;
    this.structureSystem.update(null, targetWX, targetWZ, targetWX, targetWZ);
    this.entityManager.reset(targetWX, targetWZ, targetWX, targetWZ, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    this.threatManager.reset(targetWX, targetWZ, targetWX, targetWZ, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    this.ecosystemBus.clear();
    this.ecosystemBus.setOrigin(targetWX, targetWZ);
    this.bendManager.reset(targetWX, targetWZ, targetWX, targetWZ);
    this.audio.setApertureLockPitch(false, 0, 0);
    this.chunkManager.seedInitialImmediate(
      targetWX,
      targetWZ,
      Math.sin(faceYaw),
      Math.cos(faceYaw)
    );
    this.pushHudSnapshot();
  }

  /* ──────────────────────────────────────────────────────────────────────────
   * Fixed-timestep simulation loop
   * ────────────────────────────────────────────────────────────────────────── */
  private startLoop(): void {
    if (this.rafId !== null) return;
    this.lastTimestamp = 0;
    this.rafId = requestAnimationFrame(this.tick);
  }

  private tick = (now: number): void => {
    if (this.destroyed || this.tabHidden) {
      this.rafId = null;
      return;
    }

    if (this.lastTimestamp === 0) {
      this.lastTimestamp = now;
    }
    const rawDt = (now - this.lastTimestamp) * 0.001;
    this.lastTimestamp = now;
    const dt = Math.min(Math.max(rawDt, 0), MAX_FRAME_DT);

    this.accumulator += dt;
    while (this.accumulator >= FIXED_DT) {
      this.fixedStep(FIXED_DT);
      this.accumulator -= FIXED_DT;
    }

    // Optional 30 FPS render pacing for phone thermals while keeping fixed-step physics smooth
    const minRenderGapMs = this.targetFps === 30 ? 32.0 : 0.0;
    const elapsedSinceRender = now - this.lastRenderTimestamp;
    const shouldRender =
      !this.contextLost &&
      this.gl !== null &&
      (this.lastRenderTimestamp === 0 || elapsedSinceRender >= minRenderGapMs);

    if (shouldRender) {
      const frameMs = this.lastRenderTimestamp > 0 ? elapsedSinceRender : 16.67;
      this.lastRenderTimestamp = now;
      this.refreshProjectionIfNeeded();
      this.render();
      this.fpsFrames++;
      // Thermal adaptive DPR guard (skips software GL so CI screenshots never downscale unexpectedly)
      if (!this.isSoftwareGl && this.mode === 'playing' && this.dprGuard.recordFrame(frameMs)) {
        this.updateCanvasSize();
      }
    }

    this.fpsTimer += dt;
    if (this.fpsTimer >= 0.5) {
      this.currentFps = Math.round(this.fpsFrames / this.fpsTimer);
      this.fpsFrames = 0;
      this.fpsTimer = 0;
    }

    this.hudTimer += dt;
    if (this.hudTimer >= 0.12) {
      this.hudTimer = 0;
      this.pushHudSnapshot();
    }

    this.rafId = requestAnimationFrame(this.tick);
  };

  private fixedStep(dt: number): void {
    if (this.mode !== 'paused') {
      this.elapsedTime += dt;
    }

    // Smooth coupled 3-stop sun elevation transition
    if (Math.abs(this.sunPhase - this.targetSunPhase) > 0.0005) {
      this.sunPhase = damp(this.sunPhase, this.targetSunPhase, 3.2, dt);
      evaluateSunCurve(this.sunPhase, this.sunBuf);
    }

    if (this.mode === 'title') {
      // Gentle living title tour framing player + sweeping reeds + hashed landmark silhouette
      const tourAngle = this.spawnFacingYaw + Math.PI + Math.sin(this.elapsedTime * 0.14) * 0.18;
      const dist = 13.8;
      const px = this.player.x;
      const py = this.player.y;
      const pz = this.player.z;
      this.camPosX = px + Math.sin(tourAngle) * dist;
      this.camPosZ = pz + Math.cos(tourAngle) * dist;
      this.camPosY = Math.max(getDreamHeight(this.camPosX + this.originOffsetX, this.camPosZ + this.originOffsetZ) + 1.8, py + 3.4);

      const aimX = Math.sin(this.spawnFacingYaw);
      const aimZ = Math.cos(this.spawnFacingYaw);
      this.camLookX = px + aimX * 26.0;
      this.camLookY = py + 2.8;
      this.camLookZ = pz + aimZ * 26.0;
      this.playerMesh?.rig.updatePose(dt, 'IDLE', 0, 0, 0, this.elapsedTime);
      const ectx = this.entityCtx;
      ectx.worldX = px + this.originOffsetX;
      ectx.worldY = py;
      ectx.worldZ = pz + this.originOffsetZ;
      ectx.originOffsetX = this.originOffsetX;
      ectx.originOffsetZ = this.originOffsetZ;
      ectx.noiseRadius = 0;
      ectx.isQuietWalk = true;
      ectx.playerSpeed = 0;
      this.entityManager.update(dt, ectx, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
      while (this.entityManager.popAudioCue() !== null) {
        // Silence fauna cues until player leaves the title screen
      }
      // Natural world-first title horizon drift (Aperture sweeps independently of spawn)
      this.threatManager.aperture.prismAngle += dt * 0.75;
      if (this.threatManager.aperture.active) {
        this.threatManager.aperture.yaw = wrapAnglePi(this.threatManager.aperture.yaw + dt * 0.14);
      }
      this.threatManager.packInstanceBuffers(this.originOffsetX, this.originOffsetZ);
      return;
    }

    if (this.mode === 'paused') {
      return;
    }

    if (this.subtitleTimer > 0) {
      this.subtitleTimer -= dt;
      if (this.subtitleTimer <= 0) {
        this.subtitleText = null;
      }
    }

    // Refresh local world-space landmark neighborhood (for collision + Resonance Monolith + NPCs)
    const worldX = this.player.x + this.originOffsetX;
    const worldZ = this.player.z + this.originOffsetZ;
    getNearbyLandmarks(worldX, worldZ, this.nearbyLandmarks);
    this.npcManager.syncWithLandmarks(this.nearbyLandmarks);
    this.npcManager.update(dt, worldX, worldZ);

    // Grounded interaction gate (Guardrail #5: disable Interact while airborne)
    const groundedOk = isGroundedForInteract(this.player.state);

    // Check Resonance Monolith proximity ([E] strictly)
    let foundResonance = false;
    if (groundedOk) {
      for (let i = 0; i < this.nearbyLandmarks.length; i++) {
        const lm = this.nearbyLandmarks[i];
        if (lm.kind === 'resonance') {
          const d = Math.hypot(worldX - lm.worldX, worldZ - lm.worldZ);
          if (d <= lm.interactRadius) {
            foundResonance = true;
            break;
          }
        }
      }
    }
    this.nearInteractable = foundResonance;

    // Check world [F] targets: Lost Relic -> Shed Mirror Salt -> Uncollected Resource -> Solitary NPC
    this.nearLostRelic = false;
    this.nearShedSaltIdx = -1;
    this.nearestResourceHit.found = false;
    let nextPrompt: WorldPromptState | null = null;
    if (groundedOk) {
      const lostRelic = this.questManager.getLostRelicCanonicalPos();
      if (lostRelic) {
        const rd = Math.hypot(worldX - lostRelic.worldX, worldZ - lostRelic.worldZ);
        if (rd <= RELIC_RETRIEVE_RADIUS) {
          this.nearLostRelic = true;
          nextPrompt = { kind: 'relic', label: 'Retrieve', keyHint: 'F' };
        }
      }
      if (!nextPrompt) {
        const shedIdx = this.entityManager.findNearestShedSalt(worldX, worldZ, RESOURCE_COLLECT_RADIUS);
        if (shedIdx >= 0) {
          this.nearShedSaltIdx = shedIdx;
          nextPrompt = { kind: 'gather', label: 'Gather', keyHint: 'F', resourceType: 'salt' };
        }
      }
      if (!nextPrompt) {
        const foundRes = this.chunkManager.findNearestUncollectedResource(
          worldX,
          this.player.y,
          worldZ,
          RESOURCE_COLLECT_RADIUS,
          this.nearestResourceHit
        );
        if (foundRes) {
          nextPrompt = {
            kind: 'gather',
            label: 'Gather',
            keyHint: 'F',
            resourceType: this.nearestResourceHit.type,
          };
        }
      }
      if (!nextPrompt && this.npcManager.nearestNpc) {
        const npc = this.npcManager.nearestNpc;
        nextPrompt = {
          kind: 'npc',
          label: this.questManager.getNpcPromptLabel(npc, this.resourceSystem.inventory),
          keyHint: 'F',
          npcId: npc.id,
        };
      }
    }
    this.worldPrompt = nextPrompt;

    // Creative / Debug mode keyboard shortcuts (F9 toggle, C/F8 Free Cam, T teleport)
    if (this.input.consumeCreativeTogglePressed()) {
      this.toggleDebugEnabled();
    }
    const freeCamToggleHit = this.input.consumeFreeCamTogglePressed();
    const teleportHit = this.input.consumeTeleportToCamPressed();
    if (this.debugState.enabled) {
      if (freeCamToggleHit) this.toggleFreeCam();
      if (teleportHit && this.freeCam.mode === 'FREE') this.teleportPlayerToFreeCam();
    }

    // Advance mobile auto-sprint timer (> 85% joystick radius held for 0.25s)
    this.input.updateVirtualAutoSprint(dt);

    // Build camera-basis movement input (zero allocations)
    this.input.readRawMoveAxes(this.moveRawAxes);
    const inX = this.moveRawAxes.x;
    const inY = this.moveRawAxes.y;
    const inFreeCam = this.freeCam.mode === 'FREE';

    if (inFreeCam) {
      // Keep Wanderer safely parked while Free Cam flies freely (zero player input)
      this.playerInput.moveX = 0;
      this.playerInput.moveZ = 0;
      this.playerInput.moveMag = 0;
      this.playerInput.stickPitch = 0;
      this.playerInput.sprintHeld = false;
      this.playerInput.dashHeld = false;
      this.playerInput.dashPressed = false;
      this.playerInput.jumpPressed = false;
      this.playerInput.jumpHeld = false;
      this.input.consumeDashPressed();
      this.input.consumeJumpPressed();

      this.freeCam.step(
        dt,
        inX,
        inY,
        this.input.freeCamVerticalAxis,
        FREE_CAM_SPEEDS[this.debugState.freeCamSpeedTier],
        this.input.freeCamBoostHeld
      );
      this.camPosX = this.freeCam.posX;
      this.camPosY = this.freeCam.posY;
      this.camPosZ = this.freeCam.posZ;
      this.freeCam.getLookTarget(20.0, this.freeCamLookScratch);
      this.camLookX = this.freeCamLookScratch.x;
      this.camLookY = this.freeCamLookScratch.y;
      this.camLookZ = this.freeCamLookScratch.z;
    } else {
      const moveMag = Math.min(1, Math.hypot(inX, inY));

      const fwdX = -Math.sin(this.camYaw);
      const fwdZ = -Math.cos(this.camYaw);
      const rightX = Math.cos(this.camYaw);
      const rightZ = -Math.sin(this.camYaw);

      let wishX = rightX * inX + fwdX * -inY;
      let wishZ = rightZ * inX + fwdZ * -inY;
      const wLen = Math.hypot(wishX, wishZ);
      if (wLen > 0.001) {
        wishX /= wLen;
        wishZ /= wLen;
      } else {
        wishX = 0;
        wishZ = 0;
      }

      this.playerInput.moveX = wishX;
      this.playerInput.moveZ = wishZ;
      this.playerInput.moveMag = moveMag;
      this.playerInput.stickPitch = inY;
      this.playerInput.sprintHeld = this.input.sprintHeld;
      this.playerInput.dashHeld = this.input.dashHeld;
      this.playerInput.dashPressed = this.input.consumeDashPressed();
      this.playerInput.jumpPressed = this.input.consumeJumpPressed();
      this.playerInput.jumpHeld = this.input.jumpHeld;
    }

    if (this.debugState.godMode) {
      this.player.stamina = 100;
      this.projectiles.magazine = MAGAZINE_SIZE;
      this.projectiles.reloading = false;
    }

    // Temporarily run PlayerFSM in canonical world coordinates so landmark & structure AABBs never drift
    this.player.staminaDrainMultiplier = this.debugState.godMode
      ? 0
      : this.questManager.getStaminaDrainMultiplier();
    this.player.x = worldX;
    this.player.z = worldZ;
    if (this.entityManager.hitStopTimer <= 0) {
      this.player.step(dt, this.playerInput, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    }
    if (this.player.consumeVaultedEvent()) {
      triggerMicroHaptic(12);
    }
    if (this.player.consumeDashVaultEvent()) {
      this.camFovPunchTimer = DASH_VAULT_FOV_PUNCH_SEC;
      triggerMicroHaptic(16);
    }
    if (this.player.consumeMantleStartedEvent()) {
      this.audio.playMantleThud();
      triggerMicroHaptic(14);
    }
    if (this.player.consumeExhaustedEvent()) {
      this.audio.playExhaustBreath();
    }
    const landImpactVy = this.player.consumeLandingImpactVy();
    if (landImpactVy > 1.5) {
      this.playerMesh?.rig.triggerLandingImpulse(landImpactVy);
      this.camTraumaY = Math.min(0.32, this.camTraumaY + landImpactVy * 0.024);
    }
    const newWorldX = this.player.x;
    const newWorldZ = this.player.z;
    this.player.x = newWorldX - this.originOffsetX;
    this.player.z = newWorldZ - this.originOffsetZ;

    // Floating-origin shift when |player| > 1000m (eliminates jitter at deep distances)
    const shift = computeFloatingOriginShift(this.player.x, this.player.z, FLOATING_ORIGIN_THRESHOLD);
    if (shift.shifted) {
      this.originOffsetX += shift.shiftX;
      this.originOffsetZ += shift.shiftZ;
      this.player.shiftOrigin(shift.shiftX, shift.shiftZ);
      this.projectiles.shiftOrigin(shift.shiftX, shift.shiftZ);
      this.relicRenderer.shiftOrigin(shift.shiftX, shift.shiftZ);
      this.anomalyManager.shiftOrigin(shift.shiftX, shift.shiftZ);
      this.entityManager.shiftOrigin(shift.shiftX, shift.shiftZ);
      this.threatManager.shiftOrigin(shift.shiftX, shift.shiftZ);
      this.bendManager.shiftOrigin(shift.shiftX, shift.shiftZ);
      this.ecosystemBus.shiftOrigin(shift.shiftX, shift.shiftZ);
      this.freeCam.shiftOrigin(shift.shiftX, shift.shiftZ);
      this.camPosX -= shift.shiftX;
      this.camPosZ -= shift.shiftZ;
      this.camLookX -= shift.shiftX;
      this.camLookZ -= shift.shiftZ;
      this.originShifts++;
    }

    // Update carried shoulder Relic interpolation state
    if (this.questManager.isCarryingRelic) {
      this.relicRenderer.updateCarried(
        dt,
        this.player.x,
        this.player.visualY,
        this.player.z,
        this.player.facingYaw,
        this.elapsedTime
      );
    }

    // Stream concentric 5x5 atomic chunks & refresh 320m meso-scale structures
    // In FREE cam mode, stream around the flying camera position instead of the parked player.
    const streamWorldX = inFreeCam ? this.freeCam.posX + this.originOffsetX : newWorldX;
    const streamWorldZ = inFreeCam ? this.freeCam.posZ + this.originOffsetZ : newWorldZ;
    this.chunkManager.update(streamWorldX, streamWorldZ);
    this.structureSystem.update(this.gl, streamWorldX, streamWorldZ, this.originOffsetX, this.originOffsetZ);

    // Phase 4 uncanny random events state machine + Web Audio synthesis
    const qTarget = this.questManager.getHudTarget((id) => this.npcManager.getById(id));
    let unvisitedDist = Infinity;
    let unvisitedX = 0;
    let unvisitedZ = 0;
    const activeNpcs = this.npcManager.activeNpcs;
    for (let i = 0; i < activeNpcs.length; i++) {
      const npc = activeNpcs[i];
      if (this.visitedNpcIds.has(npc.id)) continue;
      const d = Math.hypot(npc.worldX - newWorldX, npc.worldZ - newWorldZ);
      if (d < unvisitedDist) {
        unvisitedDist = d;
        unvisitedX = npc.worldX;
        unvisitedZ = npc.worldZ;
      }
    }
    const onCauseway = isStoneCauseway(newWorldX, newWorldZ);
    const inCrater = isAmphitheaterZone(newWorldX, newWorldZ);
    this.onCausewayNow = onCauseway;

    const actx = this.anomalyCtx;
    actx.worldX = newWorldX;
    actx.worldY = this.player.y;
    actx.worldZ = newWorldZ;
    actx.playerFacingYaw = this.player.facingYaw;
    actx.onStoneCauseway = onCauseway;
    actx.hasActiveQuestTarget = qTarget !== null;
    actx.questTargetWorldX = qTarget ? qTarget.worldX : 0;
    actx.questTargetWorldZ = qTarget ? qTarget.worldZ : 0;
    actx.nearestUnvisitedNpcDist = unvisitedDist;
    actx.nearestUnvisitedNpcWorldX = unvisitedX;
    actx.nearestUnvisitedNpcWorldZ = unvisitedZ;
    actx.paused = false;
    actx.inTitle = false;
    actx.isOutdoors = true;
    const anom = this.anomalyManager.update(dt, actx, getDreamHeight);
    this.anomalyRenderer.update(dt);
    this.ecosystemBus.step(dt);
    // Feed NPC sanctuary calm stimuli into EcosystemBus (18m radius)
    for (let i = 0; i < activeNpcs.length; i++) {
      const npc = activeNpcs[i];
      if (Math.hypot(npc.worldX - newWorldX, npc.worldZ - newWorldZ) < 120.0) {
        this.ecosystemBus.emit(StimulusType.Sanctuary, npc.worldX, npc.worldZ, 18.0, 0.85, 0.25, 100 + i);
      }
    }

    const bctx = this.bendCtx;
    bctx.worldX = newWorldX;
    bctx.worldY = this.player.y;
    bctx.worldZ = newWorldZ;
    bctx.originOffsetX = this.originOffsetX;
    bctx.originOffsetZ = this.originOffsetZ;
    bctx.localGroundY = getDreamHeight(newWorldX, newWorldZ);
    bctx.isSprinting = this.player.state === 'SPRINT';
    bctx.bus = this.ecosystemBus;
    if (landImpactVy > 4.0) {
      this.bendManager.notifyPlayerActivity(newWorldX, newWorldZ, 0.35);
      this.ecosystemBus.emit(StimulusType.Footstep, newWorldX, newWorldZ, 28.0, 0.9, 1.0, 1);
    }
    if (anom.activeId === 'causeway_pulse' && anom.envelope > 0.2) {
      this.bendManager.notifyPlayerActivity(anom.pulseOriginX, anom.pulseOriginZ, dt * 0.65);
      this.ecosystemBus.emit(
        StimulusType.Pulse,
        anom.pulseOriginX,
        anom.pulseOriginZ,
        Math.max(40.0, anom.pulseRadius + 24.0),
        anom.envelope,
        0.5,
        2
      );
    }
    if (!this.debugState.freezeWorldAI) {
      this.bendManager.update(dt, bctx);
    }

    // Apply Bend's unified gravity field & SKY_ARC_GLIDE 18m Micro-Gravity Slipstream to player
    if (this.bendManager.sampleBendGravityField(newWorldX, this.player.y, newWorldZ, this.gravModScratch)) {
      this.player.bendGravityMult = this.gravModScratch[0];
      this.player.bendImpulseX = this.gravModScratch[1];
      this.player.bendImpulseY = this.gravModScratch[2];
      this.player.bendImpulseZ = this.gravModScratch[3];
      this.player.bendSlipstreamActive = this.bendManager.isInsideSlipstream(newWorldX, this.player.y, newWorldZ);
    } else {
      this.player.bendGravityMult = 1.0;
      this.player.bendImpulseX = 0.0;
      this.player.bendImpulseY = 0.0;
      this.player.bendImpulseZ = 0.0;
      this.player.bendSlipstreamActive = false;
    }

    const hasPrimaryBend = this.bendManager.getPrimaryDomainUniform(
      newWorldX,
      newWorldZ,
      this.originOffsetX,
      this.originOffsetZ,
      this.bendDomainOut
    );
    const primaryBendSlot = hasPrimaryBend ? this.bendManager.slots[this.bendDomainOut.slotIndex] : null;
    this.audio.setBendAudioState(
      hasPrimaryBend,
      primaryBendSlot ? primaryBendSlot.variant : 'deep_glider',
      this.bendManager.isAnyBreachLockActive()
    );

    let bevt = this.bendManager.popEvent();
    while (bevt !== null) {
      const pan = computeStereoPan(bevt.worldX, bevt.worldZ, newWorldX, newWorldZ, this.camYaw);
      if (bevt.kind === 'breach_lock') {
        this.entityManager.triggerDrifterScatter(bevt.worldX, bevt.worldZ, DRIFTER_SCATTER_RADIUS * 1.6);
        this.ecosystemBus.emit(StimulusType.Tremor, bevt.worldX, bevt.worldZ, bevt.radius + 40.0, 1.0, 2.4, 500);
      } else if (bevt.kind === 'warning_rumble') {
        this.audio.playBendWarningRumble(pan);
        this.ecosystemBus.emit(StimulusType.Tremor, bevt.worldX, bevt.worldZ, bevt.radius, 0.85, 2.0, 501);
      } else if (bevt.kind === 'pulse_echo') {
        this.audio.playBendPulseEcho(pan);
      } else if (bevt.kind === 'lens_song') {
        this.audio.playBendLensSong(pan);
        this.ecosystemBus.emit(StimulusType.Tremor, bevt.worldX, bevt.worldZ, bevt.radius, 0.7, 3.0, 502);
      } else if (bevt.kind === 'sky_arc_launch' || bevt.kind === 'gravity_pulse') {
        this.ecosystemBus.emit(StimulusType.Tremor, bevt.worldX, bevt.worldZ, bevt.radius + 25.0, 0.75, 1.8, 503);
      } else if (bevt.kind === 'glass_crackle') {
        this.audio.playBendGlassCrackle(pan);
      } else if (bevt.kind === 'impact_crash') {
        this.audio.triggerBendCrashBoom(bevt.variant === 'shallow_breaker');
        this.ecosystemBus.emit(StimulusType.Tremor, bevt.worldX, bevt.worldZ, 90.0, 1.0, 2.5, 504);
        this.threatManager.vaporizeHoundsInRadius(bevt.worldX, bevt.worldZ, 14.0);
        this.entityManager.vaporizeSkittersInRadius(bevt.worldX, bevt.worldZ, 14.0);
        this.camTraumaY = Math.min(0.42, this.camTraumaY + 0.38);
        triggerMicroHaptic(24);
      } else if (bevt.kind === 'core_crush') {
        if (!this.debugState.godMode) {
          this.threatManager.triggerSilentBanishVisual();
          if (this.questManager.isCarryingRelic) {
            findSafeRelicDropPosition(
              bevt.worldX + bevt.dirX * 16.0,
              bevt.worldZ + bevt.dirZ * 16.0,
              this.nearbyLandmarks,
              this.structureSystem.nearbyStructures,
              this.safePosScratch
            );
            this.questManager.dropCarriedRelicAt(this.safePosScratch.x, this.safePosScratch.z);
            this.relicRenderer.resetCarry();
          }
          findNearestSafeBanishLocation(newWorldX, newWorldZ, this.safePosScratch);
          const safeY = getDreamHeight(this.safePosScratch.x, this.safePosScratch.z);
          this.player.reset(
            this.safePosScratch.x - this.originOffsetX,
            safeY,
            this.safePosScratch.z - this.originOffsetZ,
            this.player.facingYaw
          );
        }
      } else if (bevt.kind === 'mid_shockwave') {
        if (!this.debugState.godMode) {
          this.player.applyBendMidStun(bevt.dirX, bevt.dirZ);
          this.applyHorizontalCameraJolt(bevt.dirX, bevt.dirZ, 0.45);
          if (this.questManager.isCarryingRelic) {
            findSafeRelicDropPosition(
              newWorldX + bevt.dirX * 8.0,
              newWorldZ + bevt.dirZ * 8.0,
              this.nearbyLandmarks,
              this.structureSystem.nearbyStructures,
              this.safePosScratch
            );
            this.questManager.dropCarriedRelicAt(this.safePosScratch.x, this.safePosScratch.z);
            this.relicRenderer.resetCarry();
          }
          triggerMicroHaptic(22);
        }
      } else if (bevt.kind === 'outer_wake') {
        if (!this.debugState.godMode) {
          this.player.applyBendOuterWake(bevt.dirX, bevt.dirZ);
          this.applyHorizontalCameraJolt(bevt.dirX, bevt.dirZ, 0.28);
          triggerMicroHaptic(16);
        }
      } else if (bevt.kind === 'spawn_rim_loot') {
        this.entityManager.spawnRimSaltNodes(bevt.worldX, bevt.worldZ, this.originOffsetX, this.originOffsetZ, 3);
      }
      bevt = this.bendManager.popEvent();
    }

    const ectx = this.entityCtx;
    ectx.worldX = newWorldX;
    ectx.worldY = this.player.y;
    ectx.worldZ = newWorldZ;
    ectx.originOffsetX = this.originOffsetX;
    ectx.originOffsetZ = this.originOffsetZ;
    ectx.noiseRadius = this.player.noiseRadius;
    ectx.isQuietWalk = this.player.isQuietWalk;
    ectx.playerSpeed = Math.hypot(this.player.vx, this.player.vz);
    ectx.bendActive = hasPrimaryBend && primaryBendSlot !== null;
    ectx.bendWorldX = primaryBendSlot ? primaryBendSlot.worldX : 0;
    ectx.bendWorldZ = primaryBendSlot ? primaryBendSlot.worldZ : 0;
    ectx.bendRadius = primaryBendSlot ? primaryBendSlot.domainRadius : 0;
    ectx.bus = this.ecosystemBus;
    ectx.sampleGravityField = this.sampleGravityField;
    if (!this.debugState.freezeWorldAI) {
      this.entityManager.update(dt, ectx, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    } else {
      this.entityManager.packInstanceBuffers(this.originOffsetX, this.originOffsetZ);
    }
    let cue = this.entityManager.popAudioCue();
    while (cue !== null) {
      const pan = computeStereoPan(cue.worldX, cue.worldZ, newWorldX, newWorldZ, this.camYaw);
      if (cue.kind === 'skitter_clack') {
        this.audio.playSkitterClack(pan);
      } else {
        this.audio.playDrifterPaperSnap(pan);
      }
      cue = this.entityManager.popAudioCue();
    }

    // Milestone 3 active threats (Wire-Hound pack + The Aperture + silent Fog-Banish)
    const tctx = this.threatCtx;
    tctx.worldX = newWorldX;
    tctx.worldY = this.player.y;
    tctx.worldZ = newWorldZ;
    tctx.originOffsetX = this.originOffsetX;
    tctx.originOffsetZ = this.originOffsetZ;
    tctx.postureHeight = this.player.postureHeight;
    tctx.isQuietWalk = this.player.isQuietWalk;
    tctx.isDashOrSkim = this.player.state === 'DASH' || this.player.isSkimActive;
    tctx.noiseRadius = this.player.noiseRadius;
    tctx.bendActive = hasPrimaryBend && primaryBendSlot !== null;
    tctx.bendWorldX = primaryBendSlot ? primaryBendSlot.worldX : 0;
    tctx.bendWorldZ = primaryBendSlot ? primaryBendSlot.worldZ : 0;
    tctx.bendRadius = primaryBendSlot ? primaryBendSlot.domainRadius : 0;
    tctx.npcs = this.npcManager.activeNpcs;
    tctx.bus = this.ecosystemBus;
    tctx.sampleGravityField = this.sampleGravityField;
    tctx.isInZenithSanctuary = this.isInZenithSanctuary;
    if (!this.debugState.freezeWorldAI) {
      this.threatManager.update(dt, tctx, this.entityManager, this.nearbyLandmarks, this.structureSystem.nearbyStructures);
    } else {
      this.threatManager.packInstanceBuffers(this.originOffsetX, this.originOffsetZ);
    }

    let tevt = this.threatManager.popEvent();
    while (tevt !== null) {
      const pan = computeStereoPan(tevt.worldX, tevt.worldZ, newWorldX, newWorldZ, this.camYaw);
      if (tevt.kind === 'hound_ratchet') {
        this.audio.playHoundRatchet(pan);
      } else if (tevt.kind === 'hound_lunge') {
        this.audio.playHoundLungeRasp(pan);
        this.ecosystemBus.emit(StimulusType.Howl, tevt.worldX, tevt.worldZ, 38.0, 0.7, 1.4, 300);
      } else if (tevt.kind === 'aperture_shutter') {
        this.audio.playApertureShutter(pan);
      } else if (tevt.kind === 'aperture_sever') {
        this.audio.triggerApertureSeverBoom();
        this.ecosystemBus.emit(StimulusType.Beam, tevt.worldX, tevt.worldZ, 75.0, 1.0, 2.0, 400);
      } else if (tevt.kind === 'disruption_hit') {
        if (!this.debugState.godMode) {
          this.entityManager.hitStopTimer = 0.06;
          const apRef = this.threatManager.aperture;
          const fromAperture =
            apRef.active &&
            apRef.state === 'sever' &&
            Math.hypot(tevt.worldX - apRef.worldX, tevt.worldZ - apRef.worldZ) < 1.5;
          this.player.applyCombatHit(
            tevt.dirX,
            tevt.dirZ,
            12.0,
            fromAperture ? 'aperture_beam' : 'hound',
            this.originOffsetX,
            this.originOffsetZ
          );
          this.applyHorizontalCameraJolt(tevt.dirX, tevt.dirZ, 0.34);
          this.audio.playProjectileImpact('body', pan);
          triggerMicroHaptic(18);
          if (this.player.consumeUnraveledTriggerEvent()) {
            this.projectiles.grantEmergencyRounds(8);
          }
        }
      } else if (tevt.kind === 'fog_banish') {
        if (!this.debugState.godMode) {
          this.triggerSilentBanishReset(newWorldX, newWorldZ);
        }
      }
      tevt = this.threatManager.popEvent();
    }

    const ap = this.threatManager.aperture;
    if (ap.active && ap.state === 'lock') {
      const apPan = computeStereoPan(ap.worldX, ap.worldZ, newWorldX, newWorldZ, this.camYaw);
      this.audio.setApertureLockPitch(true, ap.lockProgress, apPan);
    } else {
      this.audio.setApertureLockPitch(false, 0, 0);
    }
    this.setThreatCameraPullback(this.threatManager.isThreatActiveForCamera());

    this.player.glideTailwindBoost = anom.glideTailwindBoost;
    this.player.windDirX = anom.windDirX;
    this.player.windDirZ = anom.windDirZ;

    // Acoustic enclosure for stereo ping-pong slapback reverb (craters, landmarks, viaducts/structures)
    let reverbEnclosure = inCrater ? 0.72 : 0.0;
    for (let i = 0; i < this.nearbyLandmarks.length; i++) {
      const lm = this.nearbyLandmarks[i];
      const d = Math.hypot(newWorldX - lm.worldX, newWorldZ - lm.worldZ);
      if (d < 75.0) {
        const enc = 1.0 - d / 75.0;
        if (enc > reverbEnclosure) reverbEnclosure = enc;
      }
    }
    const nearbyStructs = this.structureSystem.nearbyStructures;
    for (let i = 0; i < nearbyStructs.length; i++) {
      const st = nearbyStructs[i];
      const d = Math.hypot(newWorldX - st.worldX, newWorldZ - st.worldZ);
      if (d < 45.0) {
        const enc = (1.0 - d / 45.0) * (st.kind === 'viaduct' || st.kind === 'threshold' ? 1.0 : 0.75);
        if (enc > reverbEnclosure) reverbEnclosure = enc;
      }
    }

    // Solitary NPC proximity hum & Sanctuary check (within 18m)
    let npcProximity = 0.0;
    for (let i = 0; i < activeNpcs.length; i++) {
      const npc = activeNpcs[i];
      const d = Math.hypot(npc.worldX - newWorldX, npc.worldZ - newWorldZ);
      if (d < 18.0) {
        const prox = 1.0 - d / 18.0;
        if (prox > npcProximity) npcProximity = prox;
      }
    }

    // Porcelain Fracture vitals, Mask Shard reclaim, Unraveling countdown & audio cues
    const inActiveCombat =
      this.combatStanceActive ||
      this.lockedTargetKind !== 'none' ||
      this.projectiles.activeCount > 0 ||
      this.threatManager.isThreatActiveForCamera();
    this.player.stepCombatVitals(dt, inActiveCombat, npcProximity > 0.01);
    if (this.player.consumeKnittedHealEvent() || this.player.consumeReclaimedUnravelEvent()) {
      this.audio.playPorcelainKnittingChime();
      triggerMicroHaptic(14);
    }
    if (this.player.consumeBanishedShatterEvent() && !this.debugState.godMode) {
      this.triggerSilentBanishReset(newWorldX, newWorldZ);
    }
    this.unravelVisualFactor = damp(
      this.unravelVisualFactor,
      this.player.unravelActive ? 1.0 : 0.0,
      6.0,
      dt
    );
    if (this.player.unravelActive) {
      const urgency =
        1.0 - Math.max(0, Math.min(1, this.player.unravelTimer / Math.max(0.1, this.player.unravelMaxSec)));
      const tickInterval = 0.85 - urgency * 0.61;
      this.unravelTickTimer -= dt;
      if (this.unravelTickTimer <= 0) {
        this.unravelTickTimer = tickInterval;
        this.audio.playUnravelTick(urgency);
      }
    } else {
      this.unravelTickTimer = 0;
    }
    if (this.reticleHitFlash > 0) {
      this.reticleHitFlash = Math.max(0, this.reticleHitFlash - dt * 6.5);
    }

    // Camera-Only Lock acquisition, LOS check & left/right target cycling (disabled during FREE cam)
    if (!inFreeCam) {
      this.stepCameraLock(dt, newWorldX, newWorldZ);
    }

    // Dual-mode Grease Gun combat stance & aim angles
    const pitchDeltaRad = this.input.consumeManualPitchDeltaRad();
    if (!inFreeCam && pitchDeltaRad !== 0) {
      this.projectiles.adjustManualPitch(pitchDeltaRad);
    }
    if (
      !inFreeCam &&
      ENABLE_COMBAT_STANCE &&
      this.input.consumeReloadPressed() &&
      !this.questManager.isCarryingRelic
    ) {
      if (this.projectiles.startReload()) {
        this.combatStanceActive = true;
        this.stanceBlend = Math.max(this.stanceBlend, 0.75);
        this.holsterIdleTimer = 0;
        this.hudTimer = 0.12;
      }
    }

    const wantsFire =
      !inFreeCam && ENABLE_COMBAT_STANCE && this.input.fireHeld && !this.questManager.isCarryingRelic;
    if (wantsFire || this.lockedTargetKind !== 'none' || this.projectiles.reloading) {
      this.combatStanceActive = true;
      this.holsterIdleTimer = 0;
    } else if (this.combatStanceActive) {
      this.holsterIdleTimer += dt;
      if (this.holsterIdleTimer >= 8.0) {
        this.combatStanceActive = false;
      }
    }
    const stanceTarget = this.combatStanceActive && !this.questManager.isCarryingRelic ? 1.0 : 0.0;
    if (stanceTarget > 0.5) {
      this.stanceBlend = Math.min(1.0, this.stanceBlend + dt / 0.16);
    } else {
      this.stanceBlend = damp(this.stanceBlend, 0.0, 12.0, dt);
      if (this.stanceBlend < 0.005) this.stanceBlend = 0.0;
    }

    if (this.getLockedTargetPos(this.lockPosScratch)) {
      const txW = this.lockPosScratch.worldX;
      const ty = this.lockPosScratch.weakY;
      const tzW = this.lockPosScratch.worldZ;
      const dHoriz = Math.max(0.5, Math.hypot(txW - newWorldX, tzW - newWorldZ));
      const muzzleYEst = this.stanceBlend > 0.25 ? this.muzzleLocalY : this.player.visualY + 1.25;
      this.currentAimYaw = Math.atan2(txW - newWorldX, tzW - newWorldZ);
      const midGrav = this.bendManager.sampleBendGravityField(
        (newWorldX + txW) * 0.5,
        (muzzleYEst + ty) * 0.5,
        (newWorldZ + tzW) * 0.5,
        this.gravModScratch
      )
        ? this.gravModScratch[0]
        : 1.0;
      this.currentAimBasePitch = computeBallisticAimPitch(dHoriz, ty - muzzleYEst, midGrav);
      this.reticleWeakPointActive = this.lockedTargetKind === 'hound' || this.lockedTargetKind === 'aperture';
    } else {
      this.currentAimYaw = Math.atan2(-Math.sin(this.camYaw), -Math.cos(this.camYaw));
      this.currentAimBasePitch = -this.camPitch * 0.45;
      this.reticleWeakPointActive = false;
    }

    if (
      this.combatStanceActive &&
      !this.questManager.isCarryingRelic &&
      (this.lockedTargetKind !== 'none' || Math.hypot(this.player.vx, this.player.vz) < 1.8)
    ) {
      const aimTurnDiff = wrapAnglePi(this.currentAimYaw - this.player.facingYaw);
      this.player.facingYaw = wrapAnglePi(
        this.player.facingYaw + aimTurnDiff * (1.0 - Math.exp(-15.0 * dt))
      );
    }

    // Procedural Wanderer locomotion stride phase locked strictly to horizSpeed / strideLen
    const speed = Math.hypot(this.player.vx, this.player.vz);
    if (this.player.state === 'RUN' || this.player.state === 'SPRINT') {
      this.walkPhase = advanceStridePhase(this.walkPhase, speed, dt);
    }
    this.audio.setSkimState(
      this.player.state === 'SKIM' || this.player.state === 'SLIDE',
      this.player.y <= SKIM_WATER_MAX_Y,
      speed / (DASH_SPEED * 1.15)
    );
    if (this.audioParams) {
      this.audioParams.anomaly = anom;
      this.audioParams.playerY = this.player.y;
      this.audioParams.horizSpeed = speed;
      this.audioParams.isGliding = this.player.state === 'GLIDE';
      this.audioParams.inCrater = inCrater;
      this.audioParams.reverbEnclosure = reverbEnclosure;
      this.audioParams.npcProximity = npcProximity;
      this.audio.update(this.audioParams);
    }

    // Populate zero-alloc rig extras (camera-follow, turn banking, accel lean/inertia, 2-foot slope, head glance, combat stance)
    const safeDt = Math.max(dt, 1e-4);
    const turnRate = wrapAnglePi(this.player.facingYaw - this.prevFacingYaw) / safeDt;
    this.prevFacingYaw = this.player.facingYaw;

    const rawAx = (this.player.vx - this.prevPlayerVx) / safeDt;
    const rawAz = (this.player.vz - this.prevPlayerVz) / safeDt;
    this.prevPlayerVx = this.player.vx;
    this.prevPlayerVz = this.player.vz;
    const fSin = Math.sin(this.player.facingYaw);
    const fCos = Math.cos(this.player.facingYaw);
    const accelForward = rawAx * fSin + rawAz * fCos;
    const accelRight = rawAx * fCos - rawAz * fSin;

    // Active camera forward vector (camLook - camPos) for smooth head/spine follow
    const camFwdX = this.camLookX - this.camPosX;
    const camFwdY = this.camLookY - this.camPosY;
    const camFwdZ = this.camLookZ - this.camPosZ;
    const camFwdYaw = Math.atan2(camFwdX, camFwdZ);
    const camFwdPitch = Math.atan2(-camFwdY, Math.hypot(camFwdX, camFwdZ));

    const ex = this.rigPoseExtras;
    ex.upperBodyMode =
      ENABLE_COMBAT_STANCE && this.combatStanceActive && !this.questManager.isCarryingRelic
        ? 'COMBAT_AIM'
        : this.questManager.isCarryingRelic
          ? 'CARRY_RELIC'
          : 'LOCOMOTION';
    ex.aimYaw = this.currentAimYaw;
    ex.aimPitch = this.currentAimBasePitch + this.projectiles.manualPitchNudgeRad;
    ex.recoilKick = this.projectiles.recoilKick;
    ex.isReloading = this.projectiles.reloading;
    ex.reloadProgress = this.projectiles.reloadProgress;
    ex.isKneeCrawl = this.player.unravelActive;
    ex.moveYaw = this.player.facingYaw;
    ex.camYaw = camFwdYaw;
    ex.camPitch = camFwdPitch;
    ex.turnRate = turnRate;
    ex.accelForward = accelForward;
    ex.accelRight = accelRight;
    ex.glidePitchDeg = this.player.glidePitchDeg;
    ex.exhausted = this.player.isExhausted;
    ex.quietWalk = this.player.isQuietWalk;

    if (this.player.state === 'IDLE' || (this.player.state === 'RUN' && this.player.isQuietWalk)) {
      const sideX = Math.cos(this.player.facingYaw) * 0.14;
      const sideZ = -Math.sin(this.player.facingYaw) * 0.14;
      ex.footHeightL = getDreamHeight(newWorldX + sideX, newWorldZ + sideZ);
      ex.footHeightR = getDreamHeight(newWorldX - sideX, newWorldZ - sideZ);
      ex.groundY = this.player.y;
    } else {
      ex.footHeightL = this.player.y;
      ex.footHeightR = this.player.y;
      ex.groundY = this.player.y;
    }

    // Priority environmental head glance within 30m: Aperture lock > Wire-Hound > solitary NPC > dropped Stage 3B Relic
    let glanceYaw = 0;
    let bestGlanceDist = 30.0;
    if (this.threatManager.getHighestPriorityGlanceTarget(newWorldX, newWorldZ, this.glanceScratch)) {
      glanceYaw = wrapAnglePi(
        Math.atan2(this.glanceScratch.worldX - newWorldX, this.glanceScratch.worldZ - newWorldZ) -
          this.player.facingYaw
      );
    } else {
      const lostGlanceRelic = this.questManager.getLostRelicCanonicalPos();
      if (lostGlanceRelic) {
        const rd = Math.hypot(lostGlanceRelic.worldX - newWorldX, lostGlanceRelic.worldZ - newWorldZ);
        if (rd > 0.5 && rd < bestGlanceDist) {
          bestGlanceDist = rd;
          glanceYaw = wrapAnglePi(
            Math.atan2(lostGlanceRelic.worldX - newWorldX, lostGlanceRelic.worldZ - newWorldZ) - this.player.facingYaw
          );
        }
      }
      for (let i = 0; i < activeNpcs.length; i++) {
        const npc = activeNpcs[i];
        const nd = Math.hypot(npc.worldX - newWorldX, npc.worldZ - newWorldZ);
        if (nd > 0.5 && nd < 30.0) {
          glanceYaw = wrapAnglePi(
            Math.atan2(npc.worldX - newWorldX, npc.worldZ - newWorldZ) - this.player.facingYaw
          );
          break;
        }
      }
    }
    ex.headGlanceYaw = glanceYaw;

    this.playerMesh?.rig.updatePose(
      dt,
      this.player.state,
      speed,
      this.player.vy,
      this.walkPhase,
      this.elapsedTime,
      this.handleFootstep,
      ex
    );

    // Compute exact muzzle world-local position from hierarchical RightForearm bone matrix
    if (this.playerMesh && this.stanceBlend > 0.25) {
      const mr = this.playerMesh.rig.muzzleRigPos;
      this.muzzleLocalX = this.player.x + fCos * mr[0] + fSin * mr[2];
      this.muzzleLocalY = this.player.visualY + mr[1];
      this.muzzleLocalZ = this.player.z - fSin * mr[0] + fCos * mr[2];
    } else {
      this.muzzleLocalX = this.player.x + Math.sin(this.currentAimYaw) * 0.45;
      this.muzzleLocalY = this.player.visualY + 1.22;
      this.muzzleLocalZ = this.player.z + Math.cos(this.currentAimYaw) * 0.45;
    }

    // Step 48-slot zero-GC ballistic pool, handle open-bolt shots & drain impact events
    const pctx = this.projStepCtx;
    pctx.originOffsetX = this.originOffsetX;
    pctx.originOffsetZ = this.originOffsetZ;
    pctx.maskShardActive = this.player.maskShardActive;
    pctx.maskShardLocalX = this.player.maskShardX;
    pctx.maskShardY = this.player.maskShardY;
    pctx.maskShardLocalZ = this.player.maskShardZ;
    pctx.sampleGravityField = this.sampleGravityField;
    this.projectiles.step(
      dt,
      pctx,
      this.threatManager,
      this.entityManager,
      this.nearbyLandmarks,
      this.structureSystem.nearbyStructures
    );
    if (this.projectiles.reloadStageEvent !== 'none') {
      this.audio.playReloadStage(this.projectiles.reloadStageEvent);
    }

    if (wantsFire && this.combatStanceActive) {
      this.stanceBlend = Math.max(this.stanceBlend, 0.78);
      if (
        this.projectiles.tryFire(
          this.muzzleLocalX,
          this.muzzleLocalY,
          this.muzzleLocalZ,
          this.currentAimYaw,
          this.currentAimBasePitch,
          this.player.vx,
          this.player.vz
        )
      ) {
        this.audio.playGreaseGunShot();
        this.player.notifyAirShot(Math.sin(this.currentAimYaw), Math.cos(this.currentAimYaw));
        this.threatManager.notifyGunshotNoise(newWorldX, newWorldZ, 44.0);
        this.entityManager.notifyGunshotNoise(newWorldX, newWorldZ, 30.0);
        this.bendManager.notifyPlayerActivity(newWorldX, newWorldZ, 0.22);
        this.ecosystemBus.emit(StimulusType.Gunshot, newWorldX, newWorldZ, 48.0, 0.95, 1.5, 1);
        this.hudTimer = 0.12;
        triggerMicroHaptic(8);
      } else if (this.projectiles.reloadStageEvent === 'eject') {
        this.audio.playReloadStage('eject');
        this.hudTimer = 0.12;
      }
    }

    let ievt = this.projectiles.popImpactEvent();
    while (ievt !== null) {
      const ipan = computeStereoPan(ievt.worldX, ievt.worldZ, newWorldX, newWorldZ, this.camYaw);
      if (ievt.kind === 'mask_shard') {
        this.audio.playProjectileImpact('weakpoint', ipan);
        this.anomalyRenderer.triggerMirageBurst(ievt.worldX, ievt.worldY, ievt.worldZ);
        this.reticleHitFlash = 1.0;
        triggerMicroHaptic(12);
        if (this.player.notifyMaskShardShot()) {
          this.audio.playPorcelainKnittingChime();
          triggerMicroHaptic(16);
        }
      } else {
        this.audio.playProjectileImpact(ievt.kind, ipan);
        if (ievt.weakPoint) {
          this.reticleHitFlash = 1.0;
          triggerMicroHaptic(10);
        }
        if (ievt.kind === 'weakpoint' || ievt.kind === 'body' || ievt.kind === 'stone') {
          this.anomalyRenderer.triggerMirageBurst(ievt.worldX, ievt.worldY, ievt.worldZ);
        }
        if (ievt.killed) {
          this.ecosystemBus.emit(StimulusType.Death, ievt.worldX, ievt.worldZ, 42.0, 0.85, 2.2, 200);
          if (this.player.notifyEnemyKilled()) {
            this.audio.playPorcelainKnittingChime();
            triggerMicroHaptic(16);
          }
        }
      }
      ievt = this.projectiles.popImpactEvent();
    }

    // Monumental 56° mobile base FOV with +3° Sprint / +3.5° Skim / +4° Glide & 40ms -2.5° Dash-Vault punch
    if (this.camFovPunchTimer > 0) {
      this.camFovPunchTimer = Math.max(0, this.camFovPunchTimer - dt);
    }
    if (this.camThreatBiasTimer > 0) {
      this.camThreatBiasTimer = Math.max(0, this.camThreatBiasTimer - dt);
    }
    const targetFov = getTargetFovDeg(this.player.state);
    const fovPunchOffset = this.camFovPunchTimer > 0 ? DASH_VAULT_FOV_PUNCH_DEG : 0.0;
    this.currentFovDeg = damp(
      this.currentFovDeg,
      targetFov + fovPunchOffset,
      this.camFovPunchTimer > 0 ? 28.0 : 7.5,
      dt
    );

    // Velocity framing lead (0.6m pivot lead on SPRINT / GLIDE / SKIM) + dormant +1.4m threat pullback
    const leadActive =
      this.player.state === 'SPRINT' || this.player.state === 'GLIDE' || this.player.state === 'SKIM';
    const spdNorm = speed > 0.1 ? Math.min(1, speed / 12.0) : 0;
    const tgtLeadX = leadActive && speed > 0.1 ? (this.player.vx / speed) * 0.6 * spdNorm : 0;
    const tgtLeadZ = leadActive && speed > 0.1 ? (this.player.vz / speed) * 0.6 * spdNorm : 0;
    this.camLeadX = damp(this.camLeadX, tgtLeadX, 6.5, dt);
    this.camLeadZ = damp(this.camLeadZ, tgtLeadZ, 6.5, dt);

    // Directional micro-trauma decay (vertical landing thud + horizontal jolt slot)
    this.camTraumaX = damp(this.camTraumaX, 0, 16.0, dt);
    this.camTraumaY = damp(this.camTraumaY, 0, 16.0, dt);
    this.camTraumaZ = damp(this.camTraumaZ, 0, 16.0, dt);

    if (!inFreeCam) {
      // Third-person orbit camera with smooth damping, 90ms step visualY & terrain clearance
      this.camDistance = damp(this.camDistance, this.targetCamDistance + this.camThreatPullback, 10, dt);
      const cp = Math.cos(this.camPitch);
      const sp = Math.sin(this.camPitch);
      const sy = Math.sin(this.camYaw);
      const cy = Math.cos(this.camYaw);

      const pivotX = this.player.x + this.camLeadX;
      const pivotZ = this.player.z + this.camLeadZ;

      const desiredX = pivotX + sy * cp * this.camDistance + this.camTraumaX;
      const desiredZ = pivotZ + cy * cp * this.camDistance + this.camTraumaZ;
      let desiredY = this.player.visualY + 1.85 + sp * this.camDistance - this.camTraumaY;
      const camGround = getDreamHeight(desiredX + this.originOffsetX, desiredZ + this.originOffsetZ);
      if (desiredY < camGround + 0.95) {
        desiredY = camGround + 0.95;
      }

      this.camPosX = damp(this.camPosX, desiredX, 12, dt);
      this.camPosY = damp(this.camPosY, desiredY, 12, dt);
      this.camPosZ = damp(this.camPosZ, desiredZ, 12, dt);

      this.camLookX = damp(this.camLookX, pivotX, 14, dt);
      this.camLookY = damp(this.camLookY, this.player.visualY + 1.7 - this.camTraumaY * 0.45, 14, dt);
      this.camLookZ = damp(this.camLookZ, pivotZ, 14, dt);
    }
  }

  /* ──────────────────────────────────────────────────────────────────────────
   * Multi-Pass WebGL 2 Render Graph
   * ────────────────────────────────────────────────────────────────────────── */
  private render(): void {
    const gl = this.gl;
    if (!gl || !this.skyProgram || !this.terrainProgram || !this.solidProgram || !this.waterProgram || !this.foliageProgram) {
      return;
    }

    const useHdr = this.hdrSupported && this.hdrFbo !== null && this.hdrColorTex !== null && this.postProgram !== null;
    const outLinearFlag = useHdr ? 1 : 0;

    setLookAt(
      this.viewMat,
      this.camPosX,
      this.camPosY,
      this.camPosZ,
      this.camLookX,
      this.camLookY,
      this.camLookZ,
      0,
      1,
      0
    );
    multiplyMat4(this.viewProjMat, this.projMat, this.viewMat);
    invertMat4(this.invViewProjMat, this.viewProjMat);

    this.originOffsetVec[0] = this.originOffsetX;
    this.originOffsetVec[1] = 0;
    this.originOffsetVec[2] = this.originOffsetZ;
    this.camPosVec[0] = this.camPosX;
    this.camPosVec[1] = this.camPosY;
    this.camPosVec[2] = this.camPosZ;
    this.playerLocalVec[0] = this.player.x;
    this.playerLocalVec[1] = this.player.visualY;
    this.playerLocalVec[2] = this.player.z;

    // Effective fog density reduced smoothly as player unlocks fog-lift quest rewards
    const effectiveFogDensity = this.sunBuf.fogDensity * this.questManager.getFogDensityMultiplier();

    // Update character-local velocity for speed-reactive scarf & mantle flutter (zero GC)
    const pSinY = Math.sin(this.player.facingYaw);
    const pCosY = Math.cos(this.player.facingYaw);
    this.playerVelLocalVec[0] = this.player.vx * pCosY - this.player.vz * pSinY;
    this.playerVelLocalVec[1] = this.player.vy;
    this.playerVelLocalVec[2] = this.player.vx * pSinY + this.player.vz * pCosY;

    // ── Pass 1: Quarter-res (0.25x) Planar Reflection for Mirror Flats (y = 0.0) ──
    // Skip pass entirely when active camera > 12m AND camera pitch is above the horizon (TBDR savings)
    const mainTargetFbo = useHdr ? this.hdrFbo : null;
    const activeCamPitch = this.freeCam.mode === 'FREE' ? -this.freeCam.pitch : this.camPitch;
    const skipPlanar = shouldSkipPlanarPass(this.camPosY, activeCamPitch);
    let renderedPlanar = false;
    if (this.planarPass && this.planarPass.isReady && !skipPlanar) {
      this.planarFogDensity = effectiveFogDensity;
      this.planarOutLinear = outLinearFlag;
      this.planarPass.render(
        gl,
        this.glState,
        this.projMat,
        this.viewMat,
        this.camPosY,
        MIRROR_FLAT_WATER_Y,
        mainTargetFbo,
        this.width,
        this.height,
        invertMat4,
        this.renderPlanarCallback
      );
      renderedPlanar = true;
    }

    // ── Pass 2: Main Linear Forward Pass (R11F_G11F_B10F HDR -> RGBA16F fallback -> sRGB) ──
    this.glState.bindFramebuffer(mainTargetFbo);
    this.glState.setViewport(0, 0, this.width, this.height);
    this.glState.setFrontFace(gl.CCW);
    this.glState.setBlend(false);
    this.glState.setDepthTest(true);
    this.glState.setDepthMask(true);
    this.glState.setDepthFunc(gl.LESS);
    gl.clearColor(this.sunBuf.fogColor[0], this.sunBuf.fogColor[1], this.sunBuf.fogColor[2], 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    this.frustum.extractFrustumPlanes(this.viewProjMat);
    this.uploadFrameGlobals(gl, this.viewProjMat, effectiveFogDensity);

    // 2a. Opaque brutalist terrain (populates shared visibleChunks once for all archetype-first passes)
    const anom = this.anomalyManager.state;
    this.glState.setCullFace(true);
    this.glState.setCullMode(gl.BACK);
    this.glState.useProgram(this.terrainProgram);
    const tl = this.tLoc!;
    gl.uniform3fv(tl.uSunColor, this.sunBuf.sunColor);
    gl.uniform3fv(tl.uAmbientColor, this.sunBuf.ambientColor);
    gl.uniform2f(tl.uPulseOriginXZ, anom.pulseOriginX, anom.pulseOriginZ);
    gl.uniform1f(tl.uPulseRadius, anom.pulseRadius);
    gl.uniform1f(tl.uPulseStrength, anom.activeId === 'causeway_pulse' ? anom.envelope : 0.0);
    gl.uniform1f(tl.uUnravelFactor, this.unravelVisualFactor);
    gl.uniform1i(tl.uOutputLinear, outLinearFlag);
    const bendVis = this.bendManager.getPrimaryDomainUniform(
      this.player.x + this.originOffsetX,
      this.player.z + this.originOffsetZ,
      this.originOffsetX,
      this.originOffsetZ,
      this.bendDomainOut
    );
    const domainOverlap = this.chunkManager.renderTerrainWithDomainSplit(
      gl,
      this.glState,
      this.frustum,
      this.originOffsetX,
      this.originOffsetZ,
      tl.uChunkLocalOrigin,
      bendVis,
      this.bendDomainOut.localX,
      this.bendDomainOut.localZ,
      this.bendDomainOut.radius
    );

    // 3-Step Bend Domain Draw Order (ONLY when a Bend is inside 240m & overlaps 1-4 chunks)
    if (bendVis && domainOverlap.length > 0 && this.terrainDomainProgram && this.tdLoc) {
      const tdl = this.tdLoc;
      this.glState.useProgram(this.terrainDomainProgram);
      gl.uniform3fv(tdl.uSunColor, this.sunBuf.sunColor);
      gl.uniform3fv(tdl.uAmbientColor, this.sunBuf.ambientColor);
      gl.uniform2f(tdl.uPulseOriginXZ, anom.pulseOriginX, anom.pulseOriginZ);
      gl.uniform1f(tdl.uPulseRadius, anom.pulseRadius);
      gl.uniform1f(tdl.uPulseStrength, anom.activeId === 'causeway_pulse' ? anom.envelope : 0.0);
      gl.uniform4f(
        tdl.uBendDomain,
        this.bendDomainOut.localX,
        this.bendDomainOut.localZ,
        this.bendDomainOut.radius,
        this.bendDomainOut.alpha
      );
      gl.uniform1f(tdl.uUnravelFactor, this.unravelVisualFactor);
      gl.uniform1i(tdl.uOutputLinear, outLinearFlag);
      // Step 1: Draw overlapping 1-4 chunks discarding inside radius (leaves depth open)
      this.chunkManager.drawChunkSubset(
        gl,
        this.glState,
        domainOverlap,
        this.originOffsetX,
        this.originOffsetZ,
        tdl.uChunkLocalOrigin
      );

      // Step 2: Draw Bend leviathan gliding beneath the open pool (1 draw call)
      this.bendRenderer.drawSlot(
        gl,
        this.glState,
        this.bendManager,
        this.bendDomainOut.slotIndex,
        this.sunBuf.sunColor,
        this.sunBuf.ambientColor,
        outLinearFlag,
        this.unravelVisualFactor
      );

      // Step 3: Re-draw those 1-4 chunks as walkable mirrored glass shell (zero new FBOs)
      if (this.terrainGlassProgram && this.tgLoc) {
        const tgl = this.tgLoc;
        this.glState.setDepthMask(false);
        this.glState.setBlend(true);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        this.glState.useProgram(this.terrainGlassProgram);
        gl.uniform3fv(tgl.uSunColor, this.sunBuf.sunColor);
        gl.uniform4f(
          tgl.uBendDomain,
          this.bendDomainOut.localX,
          this.bendDomainOut.localZ,
          this.bendDomainOut.radius,
          this.bendDomainOut.alpha
        );
        gl.uniform1f(tgl.uFractureProg, this.bendDomainOut.fractureProgress);
        gl.uniform2f(tgl.uViewportSize, this.width, this.height);
        gl.uniform1f(tgl.uUnravelFactor, this.unravelVisualFactor);
        gl.uniform1i(tgl.uOutputLinear, outLinearFlag);
        const hasPlanar = renderedPlanar && this.planarPass ? 1 : 0;
        gl.uniform1i(tgl.uHasReflection, hasPlanar);
        if (hasPlanar && this.planarPass) {
          this.glState.bindTexture2D(0, this.planarPass.texture);
          gl.uniform1i(tgl.uReflectionTex, 0);
        }
        this.chunkManager.drawChunkSubset(
          gl,
          this.glState,
          domainOverlap,
          this.originOffsetX,
          this.originOffsetZ,
          tgl.uChunkLocalOrigin
        );
        this.glState.bindTexture2D(0, null);
        this.glState.setBlend(false);
        this.glState.setDepthMask(true);
      }
    }

    // 2b. Procedural 1500m grid landmarks + Phase 2 meso structures + causeway beacons + relics + Mask Shard
    this.drawLandmarks(gl, -9999.0, 0.72, outLinearFlag, false);
    this.drawStructures(gl, -9999.0, 0.72, outLinearFlag, false);
    this.drawRelicsAndBeacons(gl, outLinearFlag);
    this.drawMaskShard(gl, outLinearFlag);

    // 2c. Solitary landmark-bound NPCs (highp uTime cloak drift, planar atan2 yaw)
    this.drawNpcs(gl, outLinearFlag);

    // 2d. Articulated Wanderer Silhouette (1 single draw call, 12-bone GPU rig)
    this.drawPlayer(gl, -9999.0, 0.45, outLinearFlag);

    // 2e. Archetype-first opaque instanced foliage & resources (ZERO discard -> full Early-Z)
    if (this.foliageTemplates) {
      const windMult = anom.windMultiplier;
      this.glState.setCullFace(false);
      this.glState.useProgram(this.foliageProgram);
      const fl = this.fLoc!;
      gl.uniform3fv(fl.uSunColor, this.sunBuf.sunColor);
      gl.uniform3fv(fl.uAmbientColor, this.sunBuf.ambientColor);
      gl.uniform3fv(fl.uSssColor, this.sunBuf.sssColor);
      gl.uniform1f(fl.uUnravelFactor, this.unravelVisualFactor);
      gl.uniform1i(fl.uOutputLinear, outLinearFlag);

      // Reeds
      gl.uniform1f(fl.uWindAmp, 0.42 * windMult);
      gl.uniform1f(fl.uCullStart, 48.0);
      gl.uniform1f(fl.uCullEnd, 64.0);
      gl.uniform3fv(fl.uBaseAlbedo, REED_ALBEDO);
      gl.uniform1f(fl.uSssStrength, 0.72);
      this.chunkManager.renderFoliageLayer(
        gl,
        this.glState,
        'reeds',
        this.foliageTemplates.reeds.indexCount,
        this.originOffsetX,
        this.originOffsetZ,
        this.camPosX,
        this.camPosZ,
        fl.uChunkLocalOrigin
      );

      // 4 distinct angular fractal tree archetypes
      gl.uniform1f(fl.uWindAmp, 0.065 * windMult);
      gl.uniform1f(fl.uCullStart, 185.0);
      gl.uniform1f(fl.uCullEnd, 248.0);
      gl.uniform1f(fl.uSssStrength, 0.04);
      for (let v = 0; v < 4; v++) {
        gl.uniform3fv(fl.uBaseAlbedo, TREE_ALBEDOS[v]);
        this.chunkManager.renderTreeVariantLayer(
          gl,
          this.glState,
          v as 0 | 1 | 2 | 3,
          this.foliageTemplates.trees[v].indexCount,
          this.originOffsetX,
          this.originOffsetZ,
          fl.uChunkLocalOrigin
        );
      }

      // Oversized fossilized stalks
      gl.uniform1f(fl.uWindAmp, 0.16 * windMult);
      gl.uniform1f(fl.uCullStart, 130.0);
      gl.uniform1f(fl.uCullEnd, 185.0);
      gl.uniform3fv(fl.uBaseAlbedo, STALK_ALBEDO);
      gl.uniform1f(fl.uSssStrength, 0.36);
      this.chunkManager.renderFoliageLayer(
        gl,
        this.glState,
        'stalks',
        this.foliageTemplates.stalks.indexCount,
        this.originOffsetX,
        this.originOffsetZ,
        this.camPosX,
        this.camPosZ,
        fl.uChunkLocalOrigin
      );
      this.glState.setCullFace(true);

      // Opaque faceted resource nodes & Phase 3 sparse storytelling props (zero discard -> full Early-Z)
      this.drawOpaqueResources(gl, outLinearFlag);
      this.drawProps(gl, outLinearFlag);
    }

    // Phase 4 Ash-Wind Squall (64 opaque GPU-wrapped shards, ZERO discard — strictly before sky)
    if (anom.activeId === 'ash_squall') {
      this.anomalyRenderer.drawAshFlecks(
        gl,
        this.glState,
        anom.windDirX,
        anom.windDirZ,
        anom.envelope,
        this.sunBuf.fogColor,
        outLinearFlag
      );
    }

    // Milestone 2 common fauna (Salt-Skitter, Folded Drifter, shed Mirror Salt — zero discard, strictly before sky)
    this.faunaRenderer.draw(
      gl,
      this.glState,
      this.entityManager,
      this.sunBuf.sunColor,
      this.sunBuf.ambientColor,
      outLinearFlag,
      this.unravelVisualFactor
    );

    // Milestone 3 opaque threats (Wire-Hound pack + The Aperture hollow frame — zero discard, strictly before sky)
    this.threatRenderer.drawOpaque(
      gl,
      this.glState,
      this.threatManager,
      this.sunBuf.sunColor,
      this.sunBuf.ambientColor,
      outLinearFlag,
      this.unravelVisualFactor
    );

    // Distant airborne Bend silhouettes & instanced chalk/water breach droplets (zero discard)
    this.bendRenderer.drawAirborneAndSecondary(
      gl,
      this.glState,
      this.bendManager,
      bendVis ? this.bendDomainOut.slotIndex : -1,
      this.sunBuf.sunColor,
      this.sunBuf.ambientColor,
      outLinearFlag,
      this.unravelVisualFactor
    );
    this.bendRenderer.drawDroplets(gl, this.glState, this.bendManager, outLinearFlag);

    // 2f. Sky dome rendered LAST among opaque geometry (LEQUAL, depthMask=false, pos.xyww)
    this.drawSkyPass(gl, this.invViewProjMat, outLinearFlag);

    // Phase 4 Skyward Monolith Drift (distant drifting slabs blended softly against sky haze)
    if (anom.activeId === 'skyward_drift') {
      this.anomalyRenderer.drawSkySlabs(
        gl,
        this.glState,
        anom.skySlabProgress,
        anom.envelope,
        this.sunBuf.sunColor,
        outLinearFlag
      );
    }

    // 2g. Mirror Flats shallow reflective water plane (blends gently onto salt flats)
    if (this.waterMesh) {
      this.glState.setBlend(true);
      this.glState.setDepthMask(false);
      this.glState.setCullFace(false);
      this.glState.useProgram(this.waterProgram);
      const wl = this.wLoc!;
      this.waterCenterVec[0] = Math.round(this.player.x / 32) * 32;
      this.waterCenterVec[1] = 0;
      this.waterCenterVec[2] = Math.round(this.player.z / 32) * 32;
      gl.uniform3fv(wl.uCenterLocal, this.waterCenterVec);
      gl.uniform3fv(wl.uSunColor, this.sunBuf.sunColor);
      gl.uniform3fv(wl.uWaterTint, this.sunBuf.waterTint);
      gl.uniform1f(wl.uWaterCalm, anom.waterCalmFactor);
      gl.uniform1f(wl.uUnravelFactor, this.unravelVisualFactor);
      gl.uniform1i(wl.uOutputLinear, outLinearFlag);
      const hasRefl = renderedPlanar && this.planarPass ? 1 : 0;
      gl.uniform1i(wl.uHasReflection, hasRefl);
      if (hasRefl && this.planarPass) {
        this.glState.bindTexture2D(0, this.planarPass.texture);
        gl.uniform1i(wl.uReflectionTex, 0);
      }
      this.glState.bindVertexArray(this.waterMesh.vao);
      gl.drawElements(gl.TRIANGLES, this.waterMesh.indexCount, gl.UNSIGNED_SHORT, 0);
      this.glState.bindVertexArray(null);
      this.glState.bindTexture2D(0, null);
      this.glState.setDepthMask(true);
      this.glState.setBlend(false);
    }

    // 2h. Blended drifting resource motes, Echo Mirage silhouette, tracers & dissolve salt burst
    if (this.foliageTemplates) {
      this.drawResourceMotes(gl, outLinearFlag);
    }
    if (anom.mirageActive) {
      this.drawEchoMirage(gl, anom, outLinearFlag);
    }
    this.anomalyRenderer.drawMirageBurst(
      gl,
      this.glState,
      this.originOffsetX,
      this.originOffsetZ,
      outLinearFlag
    );
    this.tracerRenderer.draw(gl, this.glState, this.projectiles, outLinearFlag);
    this.threatRenderer.drawBeam(gl, this.glState, this.threatManager, outLinearFlag);

    // ── Pass 3: ACES Filmic Tonemapping Composite (HDR -> default framebuffer) ──
    if (useHdr && this.postProgram && this.hdrColorTex) {
      this.glState.bindFramebuffer(null);
      this.glState.setViewport(0, 0, this.width, this.height);
      this.glState.setDepthTest(false);
      this.glState.setDepthMask(false);
      this.glState.setCullFace(false);
      this.glState.useProgram(this.postProgram);
      this.glState.bindTexture2D(0, this.hdrColorTex);
      gl.uniform1i(this.postLoc!.uHdrTex, 0);
      gl.uniform1f(this.postLoc!.uExposure, 1.0);
      gl.uniform1f(this.postLoc!.uChalkFade, this.threatManager.chalkFade);
      gl.uniform1f(
        this.postLoc!.uMonoFlash,
        Math.max(this.threatManager.monoFlash, this.bendManager.crashMonoFlash)
      );
      this.glState.bindVertexArray(this.skyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      this.glState.bindVertexArray(null);
      this.glState.bindTexture2D(0, null);
      this.glState.setDepthMask(true);
      this.glState.setDepthTest(true);
      this.glState.setCullFace(true);
    }

    // Zero-GC diegetic radial stamina arc & combat HUD projections onto screen coordinates
    this.projectStaminaArc();
    this.projectCombatFrame();
    checkGlError(gl, 'render');
  }

  /** Uploads shared 144-byte std140 FrameGlobals UBO once per pass (zero allocations). */
  private uploadFrameGlobals(
    gl: WebGL2RenderingContext,
    vp: Float32Array,
    effectiveFogDensity: number
  ): void {
    if (!this.frameGlobalsUbo) return;
    const d = this.frameGlobalsData;
    d.set(vp, 0);
    d[16] = this.originOffsetX;
    d[17] = 0;
    d[18] = this.originOffsetZ;
    d[19] = this.elapsedTime;
    d[20] = this.player.x;
    d[21] = this.player.visualY;
    d[22] = this.player.z;
    d[23] = TERRACE_STEP_HEIGHT;
    d[24] = this.camPosX;
    d[25] = this.camPosY;
    d[26] = this.camPosZ;
    d[27] = this.sunBuf.exposure;
    applySunElevationDip(
      this.sunBuf.sunDir,
      this.anomalyManager.state.sunElevOffset,
      this.effectiveSunDir
    );
    d[28] = this.effectiveSunDir[0];
    d[29] = this.effectiveSunDir[1];
    d[30] = this.effectiveSunDir[2];
    d[31] = this.sunBuf.sunIntensity;
    d[32] = this.sunBuf.fogColor[0];
    d[33] = this.sunBuf.fogColor[1];
    d[34] = this.sunBuf.fogColor[2];
    d[35] = effectiveFogDensity;

    gl.bindBuffer(gl.UNIFORM_BUFFER, this.frameGlobalsUbo);
    gl.bufferSubData(gl.UNIFORM_BUFFER, 0, d);
    gl.bindBuffer(gl.UNIFORM_BUFFER, null);
  }

  /** Sky-last Early-Z pass: depth test LEQUAL, depthMask false, far-plane pos.xyww. */
  private drawSkyPass(gl: WebGL2RenderingContext, invVP: Float32Array, outLinear: number): void {
    if (!this.skyProgram || !this.skyLoc) return;
    this.glState.setDepthTest(true);
    this.glState.setDepthFunc(gl.LEQUAL);
    this.glState.setDepthMask(false);
    this.glState.setCullFace(false);
    this.glState.useProgram(this.skyProgram);
    const k = this.skyLoc;
    gl.uniformMatrix4fv(k.uInvViewProj, false, invVP);
    gl.uniform3fv(k.uSunColor, this.sunBuf.sunColor);
    gl.uniform3fv(k.uSkyHorizon, this.sunBuf.skyHorizon);
    gl.uniform3fv(k.uSkyMid, this.sunBuf.skyMid);
    gl.uniform3fv(k.uSkyZenith, this.sunBuf.skyZenith);
    gl.uniform1f(k.uUnravelFactor, this.unravelVisualFactor);
    gl.uniform1i(k.uOutputLinear, outLinear);
    this.glState.bindVertexArray(this.skyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.glState.bindVertexArray(null);
    this.glState.setDepthFunc(gl.LESS);
    this.glState.setDepthMask(true);
    this.glState.setCullFace(true);
  }

  private drawLandmarks(
    gl: WebGL2RenderingContext,
    clipY: number,
    fogStrength: number,
    outLinear: number,
    reflectionOnly: boolean
  ): void {
    if (!this.solidProgram || !this.sLoc) return;
    const sl = this.sLoc;
    this.glState.useProgram(this.solidProgram);
    gl.uniform3fv(sl.uSunColor, this.sunBuf.sunColor);
    gl.uniform3fv(sl.uAmbientColor, this.sunBuf.ambientColor);
    gl.uniform1f(sl.uFogStrength, fogStrength);
    gl.uniform1f(sl.uClipY, clipY);
    gl.uniform1f(sl.uUnravelFactor, this.unravelVisualFactor);
    gl.uniform1i(sl.uOutputLinear, outLinear);

    for (let i = 0; i < this.nearbyLandmarks.length; i++) {
      const lm = this.nearbyLandmarks[i];
      const lx = lm.worldX - this.originOffsetX;
      const lz = lm.worldZ - this.originOffsetZ;
      const dist = Math.hypot(lx - this.camPosX, lz - this.camPosZ);
      if (dist > 920.0) continue;

      setTranslationScaleRotY(this.modelMat, lx, 0, lz, lm.rotY, 1, 1, 1, 0);
      gl.uniformMatrix4fv(sl.uModel, false, this.modelMat);

      const meshes = lm.kind === 'doorway' ? this.doorwayMeshes : this.resonanceMeshes;
      for (let j = 0; j < meshes.length; j++) {
        const mesh = meshes[j];
        if (reflectionOnly && !mesh.castReflection) continue;
        gl.uniform3f(sl.uAlbedo, mesh.albedo[0], mesh.albedo[1], mesh.albedo[2]);
        gl.uniform1f(sl.uEdgeHighlight, mesh.edgeHighlight);
        const em =
          lm.kind === 'resonance' && j === 2
            ? mesh.emissive * (0.85 + 0.25 * Math.sin(this.elapsedTime * 2.2))
            : mesh.emissive;
        gl.uniform1f(sl.uEmissive, em);
        this.glState.bindVertexArray(mesh.vao);
        gl.drawElements(gl.TRIANGLES, mesh.indexCount, gl.UNSIGNED_SHORT, 0);
      }
    }
    this.glState.bindVertexArray(null);
  }

  private drawPlayer(
    gl: WebGL2RenderingContext,
    clipY: number,
    fogStrength: number,
    outLinear: number
  ): void {
    if (!this.playerProgram || !this.pLoc || !this.playerMesh) return;
    const pl = this.pLoc;
    this.glState.useProgram(this.playerProgram);
    gl.uniformMatrix4fv(pl.uBones, false, this.playerMesh.rig.boneMatrices);
    gl.uniform3fv(pl.uPlayerVel, this.playerVelLocalVec);
    gl.uniform1f(pl.uWingSpread, this.playerMesh.rig.wingSpread);
    gl.uniform1f(pl.uGunScale, this.questManager.isCarryingRelic ? 0.0 : this.stanceBlend);
    gl.uniform3fv(pl.uSunColor, this.sunBuf.sunColor);
    gl.uniform3fv(pl.uAmbientColor, this.sunBuf.ambientColor);
    gl.uniform1f(pl.uFogStrength, fogStrength);
    gl.uniform1f(pl.uClipY, clipY);
    gl.uniform1f(pl.uGhostMix, 0.0);
    gl.uniform1f(pl.uGhostAlpha, 1.0);
    gl.uniform1f(pl.uPlayerFracture, this.player.unravelActive ? 2.0 : this.player.fractureLevel);
    gl.uniform1f(pl.uUnravelFactor, this.unravelVisualFactor);
    gl.uniform1i(pl.uOutputLinear, outLinear);

    setTranslationScaleRotY(
      this.modelMat,
      this.player.x,
      this.player.visualY,
      this.player.z,
      this.player.facingYaw,
      1,
      1,
      1,
      0
    );
    gl.uniformMatrix4fv(pl.uModel, false, this.modelMat);

    this.playerMesh.draw(gl, (vao) => this.glState.bindVertexArray(vao));
    this.glState.bindVertexArray(null);
  }

  /** Reuses existing PlayerMesh geometry for Resonance Echo Mirage (zero duplicate VRAM). */
  private drawEchoMirage(
    gl: WebGL2RenderingContext,
    anom: { mirageWorldX: number; mirageWorldY: number; mirageWorldZ: number; mirageYaw: number; envelope: number },
    outLinear: number
  ): void {
    if (!this.playerProgram || !this.pLoc || !this.playerMesh) return;
    const alpha = Math.max(0, Math.min(0.55, anom.envelope * 0.44));
    if (alpha <= 0.004) return;
    const pl = this.pLoc;
    this.glState.setBlend(true);
    this.glState.setDepthMask(false);
    this.glState.setCullFace(true);
    this.glState.useProgram(this.playerProgram);
    gl.uniformMatrix4fv(pl.uBones, false, this.playerMesh.rig.boneMatrices);
    gl.uniform3fv(pl.uPlayerVel, this.mirageZeroVel);
    gl.uniform1f(pl.uWingSpread, 0.0);
    gl.uniform1f(pl.uGunScale, 0.0);
    gl.uniform3fv(pl.uSunColor, this.sunBuf.sunColor);
    gl.uniform3fv(pl.uAmbientColor, this.sunBuf.ambientColor);
    gl.uniform1f(pl.uFogStrength, 0.35);
    gl.uniform1f(pl.uClipY, -9999.0);
    gl.uniform1f(pl.uGhostMix, 1.0);
    gl.uniform1f(pl.uGhostAlpha, alpha);
    gl.uniform1f(pl.uPlayerFracture, 0.0);
    gl.uniform1f(pl.uUnravelFactor, this.unravelVisualFactor);
    gl.uniform1i(pl.uOutputLinear, outLinear);

    setTranslationScaleRotY(
      this.modelMat,
      anom.mirageWorldX - this.originOffsetX,
      anom.mirageWorldY,
      anom.mirageWorldZ - this.originOffsetZ,
      anom.mirageYaw,
      1,
      1,
      1,
      0
    );
    gl.uniformMatrix4fv(pl.uModel, false, this.modelMat);
    this.playerMesh.draw(gl, (vao) => this.glState.bindVertexArray(vao));
    this.glState.bindVertexArray(null);
    this.glState.setDepthMask(true);
    this.glState.setBlend(false);
  }

  private drawStructures(
    gl: WebGL2RenderingContext,
    clipY: number,
    fogStrength: number,
    outLinear: number,
    onlyBasinReflectors: boolean
  ): void {
    if (!this.structureProgram || !this.stLoc) return;
    if (this.structureSystem.getActiveCount() <= 0) return;
    const sl = this.stLoc;
    this.glState.setCullFace(true);
    this.glState.setCullMode(gl.BACK);
    this.glState.useProgram(this.structureProgram);
    gl.uniform3fv(sl.uSunColor, this.sunBuf.sunColor);
    gl.uniform3fv(sl.uAmbientColor, this.sunBuf.ambientColor);
    gl.uniform1f(sl.uFogStrength, fogStrength);
    gl.uniform1f(sl.uClipY, clipY);
    gl.uniform1f(sl.uUnravelFactor, this.unravelVisualFactor);
    gl.uniform1i(sl.uOutputLinear, outLinear);
    this.structureSystem.draw(gl, this.glState, onlyBasinReflectors);
  }

  private drawProps(gl: WebGL2RenderingContext, outLinear: number): void {
    if (!this.propProgram || !this.prLoc || !this.foliageTemplates) return;
    const pr = this.prLoc;
    this.glState.setCullFace(true);
    this.glState.setCullMode(gl.BACK);
    this.glState.useProgram(this.propProgram);
    gl.uniform1f(pr.uWindScale, this.anomalyManager.state.windMultiplier);
    gl.uniform3fv(pr.uSunColor, this.sunBuf.sunColor);
    gl.uniform3fv(pr.uAmbientColor, this.sunBuf.ambientColor);
    gl.uniform1f(pr.uUnravelFactor, this.unravelVisualFactor);
    gl.uniform1i(pr.uOutputLinear, outLinear);

    const tpl = this.foliageTemplates;
    const entries: ReadonlyArray<[PropKind, number]> = [
      ['cairn', tpl.cairns.indexCount],
      ['pole', tpl.poles.indexCount],
      ['poly', tpl.polys.indexCount],
      ['slab', tpl.slabs.indexCount],
    ];
    for (let i = 0; i < entries.length; i++) {
      this.chunkManager.renderPropLayer(
        gl,
        this.glState,
        entries[i][0],
        entries[i][1],
        this.originOffsetX,
        this.originOffsetZ,
        this.camPosX,
        this.camPosZ,
        pr.uChunkLocalOrigin
      );
    }
  }

  private drawNpcs(gl: WebGL2RenderingContext, outLinear: number): void {
    if (!this.npcProgram || !this.nLoc || this.npcMeshes.length === 0) return;
    const nl = this.nLoc;
    this.glState.useProgram(this.npcProgram);
    gl.uniform3fv(nl.uSunColor, this.sunBuf.sunColor);
    gl.uniform3fv(nl.uAmbientColor, this.sunBuf.ambientColor);
    gl.uniform1f(nl.uUnravelFactor, this.unravelVisualFactor);
    gl.uniform1i(nl.uOutputLinear, outLinear);

    const active = this.npcManager.activeNpcs;
    for (let i = 0; i < active.length; i++) {
      const npc = active[i];
      const lx = npc.worldX - this.originOffsetX;
      const lz = npc.worldZ - this.originOffsetZ;
      if (Math.hypot(lx - this.camPosX, lz - this.camPosZ) > 480.0) continue;

      setTranslationScaleRotY(this.modelMat, lx, npc.worldY, lz, npc.yaw, 1, 1, 1, 0);
      gl.uniformMatrix4fv(nl.uModel, false, this.modelMat);
      for (let p = 0; p < this.npcMeshes.length; p++) {
        const part = this.npcMeshes[p];
        gl.uniform1f(nl.uSwayAmp, part.swayAmp);
        gl.uniform3f(nl.uAlbedo, part.albedo[0], part.albedo[1], part.albedo[2]);
        gl.uniform1f(nl.uEmissive, part.emissive);
        this.glState.bindVertexArray(part.vao);
        gl.drawElements(gl.TRIANGLES, part.indexCount, gl.UNSIGNED_SHORT, 0);
      }
    }
    this.glState.bindVertexArray(null);
  }

  private drawRelicsAndBeacons(gl: WebGL2RenderingContext, outLinear: number): void {
    const carrying = this.questManager.isCarryingRelic;
    const lostPos = this.questManager.getLostRelicCanonicalPos();
    const showBeacons = this.questManager.rewards.beaconsLit;
    if (!carrying && !lostPos && !showBeacons) return;
    if (!this.solidProgram || !this.sLoc) return;

    const sl = this.sLoc;
    this.glState.useProgram(this.solidProgram);
    gl.uniform3fv(sl.uSunColor, this.sunBuf.sunColor);
    gl.uniform3fv(sl.uAmbientColor, this.sunBuf.ambientColor);
    gl.uniform1f(sl.uFogStrength, 0.55);
    gl.uniform1f(sl.uClipY, -9999.0);
    gl.uniform1f(sl.uUnravelFactor, this.unravelVisualFactor);
    gl.uniform1i(sl.uOutputLinear, outLinear);

    const bindVao = (vao: WebGLVertexArrayObject | null) => this.glState.bindVertexArray(vao);

    if (showBeacons) {
      this.relicRenderer.updateBeaconsAroundPlayer(
        this.player.x + this.originOffsetX,
        this.player.z + this.originOffsetZ
      );
      this.relicRenderer.drawBeacons(
        gl,
        bindVao,
        sl,
        this.originOffsetX,
        this.originOffsetZ,
        this.camPosX,
        this.camPosZ,
        this.elapsedTime
      );
    }
    if (lostPos) {
      const lx = lostPos.worldX - this.originOffsetX;
      const lz = lostPos.worldZ - this.originOffsetZ;
      const wy = getDreamHeight(lostPos.worldX, lostPos.worldZ);
      this.relicRenderer.drawLostRelic(gl, bindVao, sl, lx, wy, lz, this.elapsedTime);
    }
    if (carrying) {
      this.relicRenderer.drawCarried(gl, bindVao, sl, this.elapsedTime);
    }
    this.glState.bindVertexArray(null);
  }

  /** Renders the dropped cracked Mask Shard in crisp porcelain white & rust (exempt from Unravel desat). */
  private drawMaskShard(gl: WebGL2RenderingContext, outLinear: number): void {
    if (!this.player.maskShardActive || !this.maskShardMesh || !this.solidProgram || !this.sLoc) return;
    const sl = this.sLoc;
    const mesh = this.maskShardMesh;
    this.glState.setCullFace(false);
    this.glState.useProgram(this.solidProgram);
    gl.uniform3fv(sl.uSunColor, this.sunBuf.sunColor);
    gl.uniform3fv(sl.uAmbientColor, this.sunBuf.ambientColor);
    gl.uniform1f(sl.uFogStrength, 0.2);
    gl.uniform1f(sl.uClipY, -9999.0);
    gl.uniform1f(sl.uUnravelFactor, 0.0);
    gl.uniform1i(sl.uOutputLinear, outLinear);
    const bob = Math.sin(this.elapsedTime * 3.8) * 0.14;
    setTranslationScaleRotY(
      this.modelMat,
      this.player.maskShardX,
      this.player.maskShardY + 0.34 + bob,
      this.player.maskShardZ,
      this.elapsedTime * 1.6,
      1.3,
      1.3,
      1.3,
      0.35
    );
    gl.uniformMatrix4fv(sl.uModel, false, this.modelMat);
    gl.uniform3f(sl.uAlbedo, mesh.albedo[0], mesh.albedo[1], mesh.albedo[2]);
    gl.uniform1f(sl.uEdgeHighlight, mesh.edgeHighlight);
    gl.uniform1f(sl.uEmissive, mesh.emissive + 0.22 * Math.sin(this.elapsedTime * 5.0));
    this.glState.bindVertexArray(mesh.vao);
    gl.drawElements(gl.TRIANGLES, mesh.indexCount, gl.UNSIGNED_SHORT, 0);
    this.glState.bindVertexArray(null);
    this.glState.setCullFace(true);
  }

  private drawOpaqueResources(gl: WebGL2RenderingContext, outLinear: number): void {
    if (!this.foliageTemplates || !this.resourceProgram || !this.rLoc) return;

    this.glState.setCullFace(true);
    this.glState.useProgram(this.resourceProgram);
    const rl = this.rLoc;
    gl.uniform3fv(rl.uSunColor, this.sunBuf.sunColor);
    gl.uniform3fv(rl.uAmbientColor, this.sunBuf.ambientColor);
    gl.uniform1f(rl.uUnravelFactor, this.unravelVisualFactor);
    gl.uniform1i(rl.uOutputLinear, outLinear);

    for (let i = 0; i < RESOURCE_TYPES.length; i++) {
      const type = RESOURCE_TYPES[i];
      const vis = RESOURCE_VISUALS[type];
      gl.uniform3fv(rl.uBaseAlbedo, vis.albedo);
      gl.uniform3fv(rl.uEmissiveColor, vis.emissive);
      gl.uniform1f(rl.uEmissiveStrength, vis.emissiveStrength);
      gl.uniform1f(
        rl.uGlintBoost,
        type === 'salt' ? this.anomalyManager.state.saltGlintBoost : 0.0
      );
      this.chunkManager.renderResourceLayer(
        gl,
        this.glState,
        type,
        this.foliageTemplates[type].indexCount,
        this.originOffsetX,
        this.originOffsetZ,
        this.camPosX,
        this.camPosZ,
        rl.uChunkLocalOrigin
      );
    }
  }

  private drawResourceMotes(gl: WebGL2RenderingContext, outLinear: number): void {
    if (!this.foliageTemplates || !this.moteProgram || !this.mLoc) return;

    this.glState.setBlend(true);
    this.glState.setDepthMask(false);
    this.glState.useProgram(this.moteProgram);
    const ml = this.mLoc;
    gl.uniform1i(ml.uOutputLinear, outLinear);

    for (let i = 0; i < RESOURCE_TYPES.length; i++) {
      const type = RESOURCE_TYPES[i];
      gl.uniform3fv(ml.uMoteColor, RESOURCE_VISUALS[type].moteColor);
      this.chunkManager.renderResourceMotesLayer(
        gl,
        this.glState,
        type,
        this.foliageTemplates.mote.indexCount,
        this.originOffsetX,
        this.originOffsetZ,
        this.camPosX,
        this.camPosZ,
        ml.uChunkLocalOrigin
      );
    }
    this.glState.setDepthMask(true);
    this.glState.setBlend(false);
  }

  private readonly lockPosScratch = {
    worldX: 0,
    worldY: 0,
    worldZ: 0,
    weakY: 0,
    alive: false,
  };

  private triggerSilentBanishReset(newWorldX: number, newWorldZ: number): void {
    this.threatManager.triggerSilentBanishVisual();
    if (this.questManager.isCarryingRelic) {
      findSafeRelicDropPosition(
        newWorldX,
        newWorldZ,
        this.nearbyLandmarks,
        this.structureSystem.nearbyStructures,
        this.safePosScratch
      );
      this.questManager.dropCarriedRelicAt(this.safePosScratch.x, this.safePosScratch.z);
      this.relicRenderer.resetCarry();
    }
    findNearestSafeBanishLocation(newWorldX, newWorldZ, this.safePosScratch);
    const safeY = getDreamHeight(this.safePosScratch.x, this.safePosScratch.z);
    this.player.reset(
      this.safePosScratch.x - this.originOffsetX,
      safeY,
      this.safePosScratch.z - this.originOffsetZ,
      this.player.facingYaw
    );
    this.clearCameraLock();
    this.unravelVisualFactor = 0.0;
  }

  private getLockedTargetPos(out: {
    worldX: number;
    worldY: number;
    worldZ: number;
    weakY: number;
    alive: boolean;
  }): boolean {
    if (this.lockedTargetKind === 'hound') {
      const h = this.threatManager.hounds[this.lockedTargetIndex];
      if (h && h.active && h.state !== 'vaporized') {
        out.worldX = h.worldX;
        out.worldY = h.worldY + 0.92 * h.scale;
        out.weakY = h.worldY + 0.98 * h.scale;
        out.worldZ = h.worldZ;
        out.alive = true;
        return true;
      }
    } else if (this.lockedTargetKind === 'aperture') {
      const ap = this.threatManager.aperture;
      if (ap.active) {
        out.worldX = ap.worldX;
        out.worldY = ap.worldY + 4.6;
        out.weakY = ap.worldY + 4.6;
        out.worldZ = ap.worldZ;
        out.alive = true;
        return true;
      }
    } else if (this.lockedTargetKind === 'skitter') {
      const s = this.entityManager.skitters[this.lockedTargetIndex];
      if (s && s.active && s.state !== 'vanished') {
        out.worldX = s.worldX;
        out.worldY = s.worldY + 0.36;
        out.weakY = s.worldY + 0.36;
        out.worldZ = s.worldZ;
        out.alive = true;
        return true;
      }
    }
    out.alive = false;
    return false;
  }

  private acquireBestLockTarget(newWorldX: number, newWorldZ: number): void {
    const camFwdX = -Math.sin(this.camYaw);
    const camFwdZ = -Math.cos(this.camYaw);
    const eyeY = this.player.y + 1.55;
    let bestScore = -1e9;
    let bestKind: 'none' | 'hound' | 'aperture' | 'skitter' = 'none';
    let bestIdx = -1;

    for (let i = 0; i < this.threatManager.hounds.length; i++) {
      const h = this.threatManager.hounds[i];
      if (!h.active || h.state === 'vaporized') continue;
      const dx = h.worldX - newWorldX;
      const dz = h.worldZ - newWorldZ;
      const d = Math.hypot(dx, dz);
      if (d > CAMERA_LOCK_MAX_DIST || d < 0.4) continue;
      const dot = (dx * camFwdX + dz * camFwdZ) / d;
      if (dot < -0.3) continue;
      if (
        !hasApertureLineOfSight(
          newWorldX,
          eyeY,
          newWorldZ,
          h.worldX,
          h.worldY + 0.9 * h.scale,
          h.worldZ,
          this.nearbyLandmarks,
          this.structureSystem.nearbyStructures
        )
      ) {
        continue;
      }
      const score = dot * 1.4 - d / CAMERA_LOCK_MAX_DIST + 0.45;
      if (score > bestScore) {
        bestScore = score;
        bestKind = 'hound';
        bestIdx = i;
      }
    }

    const ap = this.threatManager.aperture;
    if (ap.active) {
      const dx = ap.worldX - newWorldX;
      const dz = ap.worldZ - newWorldZ;
      const d = Math.hypot(dx, dz);
      if (d <= CAMERA_LOCK_MAX_DIST && d >= 0.4) {
        const dot = (dx * camFwdX + dz * camFwdZ) / d;
        if (
          dot >= -0.3 &&
          hasApertureLineOfSight(
            newWorldX,
            eyeY,
            newWorldZ,
            ap.worldX,
            ap.worldY + 4.6,
            ap.worldZ,
            this.nearbyLandmarks,
            this.structureSystem.nearbyStructures
          )
        ) {
          const score = dot * 1.4 - d / CAMERA_LOCK_MAX_DIST + 0.35;
          if (score > bestScore) {
            bestScore = score;
            bestKind = 'aperture';
            bestIdx = 0;
          }
        }
      }
    }

    for (let i = 0; i < this.entityManager.skitters.length; i++) {
      const s = this.entityManager.skitters[i];
      if (!s.active || s.state === 'vanished') continue;
      const dx = s.worldX - newWorldX;
      const dz = s.worldZ - newWorldZ;
      const d = Math.hypot(dx, dz);
      if (d > CAMERA_LOCK_MAX_DIST || d < 0.4) continue;
      const dot = (dx * camFwdX + dz * camFwdZ) / d;
      if (dot < -0.1) continue;
      const score = dot * 1.2 - d / CAMERA_LOCK_MAX_DIST + 0.05;
      if (score > bestScore) {
        bestScore = score;
        bestKind = 'skitter';
        bestIdx = i;
      }
    }

    if (bestKind !== 'none') {
      this.lockedTargetKind = bestKind;
      this.lockedTargetIndex = bestIdx;
      this.lockLosLostTimer = 0;
      this.input.setCameraLockedHint(true);
      this.combatStanceActive = true;
      this.stanceBlend = Math.max(this.stanceBlend, 0.75);
      this.holsterIdleTimer = 0;
    }
  }

  private switchLockTargetByScreenX(dir: -1 | 1, newWorldX: number, newWorldZ: number): void {
    if (!this.getLockedTargetPos(this.lockPosScratch)) return;
    if (
      !this.projectLocalToScreen(
        this.lockPosScratch.worldX - this.originOffsetX,
        this.lockPosScratch.worldY,
        this.lockPosScratch.worldZ - this.originOffsetZ
      )
    ) {
      return;
    }
    const curNdcX = this.screenProjScratch.ndcX;
    let bestDelta = 1e9;
    let nextKind: 'none' | 'hound' | 'aperture' | 'skitter' = 'none';
    let nextIdx = -1;

    for (let i = 0; i < this.threatManager.hounds.length; i++) {
      if (this.lockedTargetKind === 'hound' && this.lockedTargetIndex === i) continue;
      const h = this.threatManager.hounds[i];
      if (!h.active || h.state === 'vaporized') continue;
      if (Math.hypot(h.worldX - newWorldX, h.worldZ - newWorldZ) > CAMERA_LOCK_MAX_DIST) continue;
      if (!this.projectLocalToScreen(h.localX, h.worldY + 0.92 * h.scale, h.localZ)) continue;
      const delta = this.screenProjScratch.ndcX - curNdcX;
      if ((dir < 0 && delta < -0.02 && -delta < bestDelta) || (dir > 0 && delta > 0.02 && delta < bestDelta)) {
        bestDelta = Math.abs(delta);
        nextKind = 'hound';
        nextIdx = i;
      }
    }

    const ap = this.threatManager.aperture;
    if (ap.active && this.lockedTargetKind !== 'aperture') {
      if (Math.hypot(ap.worldX - newWorldX, ap.worldZ - newWorldZ) <= CAMERA_LOCK_MAX_DIST) {
        if (this.projectLocalToScreen(ap.localX, ap.worldY + 4.6, ap.localZ)) {
          const delta = this.screenProjScratch.ndcX - curNdcX;
          if ((dir < 0 && delta < -0.02 && -delta < bestDelta) || (dir > 0 && delta > 0.02 && delta < bestDelta)) {
            bestDelta = Math.abs(delta);
            nextKind = 'aperture';
            nextIdx = 0;
          }
        }
      }
    }

    for (let i = 0; i < this.entityManager.skitters.length; i++) {
      if (this.lockedTargetKind === 'skitter' && this.lockedTargetIndex === i) continue;
      const s = this.entityManager.skitters[i];
      if (!s.active || s.state === 'vanished') continue;
      if (Math.hypot(s.worldX - newWorldX, s.worldZ - newWorldZ) > CAMERA_LOCK_MAX_DIST) continue;
      if (!this.projectLocalToScreen(s.localX, s.worldY + 0.36, s.localZ)) continue;
      const delta = this.screenProjScratch.ndcX - curNdcX;
      if ((dir < 0 && delta < -0.02 && -delta < bestDelta) || (dir > 0 && delta > 0.02 && delta < bestDelta)) {
        bestDelta = Math.abs(delta);
        nextKind = 'skitter';
        nextIdx = i;
      }
    }

    if (nextKind !== 'none') {
      this.lockedTargetKind = nextKind;
      this.lockedTargetIndex = nextIdx;
      this.lockLosLostTimer = 0;
    }
  }

  private stepCameraLock(dt: number, newWorldX: number, newWorldZ: number): void {
    if (this.input.consumeLockTogglePressed()) {
      if (this.lockedTargetKind !== 'none') {
        this.clearCameraLock();
      } else {
        this.acquireBestLockTarget(newWorldX, newWorldZ);
      }
    }

    if (this.lockedTargetKind === 'none') {
      this.input.consumeLockSwitchDir();
      return;
    }

    const switchDir = this.input.consumeLockSwitchDir();
    if (switchDir !== 0) {
      this.switchLockTargetByScreenX(switchDir, newWorldX, newWorldZ);
    }

    if (!this.getLockedTargetPos(this.lockPosScratch)) {
      this.clearCameraLock();
      return;
    }

    const txW = this.lockPosScratch.worldX;
    const ty = this.lockPosScratch.worldY;
    const tzW = this.lockPosScratch.worldZ;
    const dHoriz = Math.hypot(txW - newWorldX, tzW - newWorldZ);
    if (dHoriz > CAMERA_LOCK_MAX_DIST) {
      this.clearCameraLock();
      return;
    }

    const hasLos = hasApertureLineOfSight(
      newWorldX,
      this.player.y + 1.55,
      newWorldZ,
      txW,
      ty,
      tzW,
      this.nearbyLandmarks,
      this.structureSystem.nearbyStructures
    );
    if (hasLos) {
      this.lockLosLostTimer = 0;
    } else {
      this.lockLosLostTimer += dt;
      if (this.lockLosLostTimer >= CAMERA_LOCK_LOS_BREAK_SEC) {
        this.clearCameraLock();
        return;
      }
    }

    // Camera-Only Lock steering: subtle +0.15 rad over-right-shoulder framing keeps target & Grease Gun clear of torso
    const desiredCamYaw = wrapAnglePi(Math.atan2(newWorldX - txW, newWorldZ - tzW) + 0.15);
    const yawDiff = wrapAnglePi(desiredCamYaw - this.camYaw);
    this.camYaw += yawDiff * (1.0 - Math.exp(-8.5 * dt));

    const desiredPitch = Math.max(
      -0.16,
      Math.min(0.62, Math.atan2(this.player.visualY + 1.85 - ty, Math.max(2.0, dHoriz)) + 0.08)
    );
    this.camPitch = damp(this.camPitch, desiredPitch, 6.5, dt);
  }

  private projectLocalToScreen(lx: number, ly: number, lz: number): boolean {
    const m = this.viewProjMat;
    const clipX = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
    const clipY = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
    const clipZ = m[2] * lx + m[6] * ly + m[10] * lz + m[14];
    const clipW = m[3] * lx + m[7] * ly + m[11] * lz + m[15];
    if (clipW <= 0.05) {
      this.screenProjScratch.visible = false;
      return false;
    }
    const ndcX = clipX / clipW;
    const ndcY = clipY / clipW;
    const ndcZ = clipZ / clipW;
    if (ndcZ < -1 || ndcZ > 1) {
      this.screenProjScratch.visible = false;
      return false;
    }
    this.screenProjScratch.visible = true;
    this.screenProjScratch.ndcX = ndcX;
    this.screenProjScratch.screenX = (ndcX * 0.5 + 0.5) * this.cssWidth;
    this.screenProjScratch.screenY = (1 - (ndcY * 0.5 + 0.5)) * this.cssHeight;
    return true;
  }

  /** Projects anchor beside player shoulder directly to viewport px for 60Hz DOM SVG arc. */
  private projectStaminaArc(): void {
    const out = this.staminaProj;
    const ratio = this.player.stamina / 100;
    const show = this.mode === 'playing' && ratio < 0.995;
    if (!show) {
      out.visible = false;
      this.callbacks.onStaminaFrame(out);
      return;
    }

    // Offset slightly right of player shoulder in camera space
    const rx = Math.cos(this.camYaw) * 0.92;
    const rz = -Math.sin(this.camYaw) * 0.92;
    const px = this.player.x + rx;
    const py = this.player.visualY + 1.65;
    const pz = this.player.z + rz;

    if (!this.projectLocalToScreen(px, py, pz)) {
      out.visible = false;
      this.callbacks.onStaminaFrame(out);
      return;
    }
    out.visible = true;
    out.screenX = this.screenProjScratch.screenX;
    out.screenY = this.screenProjScratch.screenY;
    out.ratio = Math.max(0, Math.min(1, ratio));
    out.state = this.player.state;
    out.critical = ratio < 0.25;
    this.callbacks.onStaminaFrame(out);
  }

  /** Projects world-space aim reticle, Camera-Lock bracket, Mask Shard beacon & Unraveling HUD frame at 60Hz (zero GC). */
  private projectCombatFrame(): void {
    if (!this.callbacks.onCombatFrame) return;
    const f = this.combatHudFrame;
    const playing = this.mode === 'playing';
    f.combatActive = playing && this.combatStanceActive && !this.questManager.isCarryingRelic;
    f.stanceBlend = this.stanceBlend;
    f.magazine = this.projectiles.magazine;
    f.magazineSize = MAGAZINE_SIZE;
    f.reserve = this.projectiles.reserve;
    f.reloading = this.projectiles.reloading;
    f.reloadProgress = this.projectiles.reloadProgress;
    f.pitchNudgeDeg = (this.projectiles.manualPitchNudgeRad * 180) / Math.PI;
    f.fractureLevel = this.player.fractureLevel;
    f.unravelActive = playing && this.player.unravelActive;
    f.unravelSecondsLeft = this.player.unravelTimer;
    f.unravelProgress = this.player.unravelActive
      ? Math.max(0, Math.min(1, this.player.unravelTimer / Math.max(0.1, this.player.unravelMaxSec)))
      : 0;
    f.reticleHitFlash = this.reticleHitFlash;
    f.reticleWeakPoint = this.reticleWeakPointActive;
    f.lockTargetKind = this.lockedTargetKind;

    if (f.combatActive && this.stanceBlend > 0.25) {
      if (this.getLockedTargetPos(this.lockPosScratch)) {
        const txL = this.lockPosScratch.worldX - this.originOffsetX;
        const tzL = this.lockPosScratch.worldZ - this.originOffsetZ;
        const dHoriz = Math.max(0.5, Math.hypot(txL - this.player.x, tzL - this.player.z));
        const tyNudged =
          this.lockPosScratch.weakY +
          Math.tan(this.projectiles.manualPitchNudgeRad) * dHoriz;
        if (this.projectLocalToScreen(txL, tyNudged, tzL)) {
          f.reticleVisible = true;
          f.reticleX = this.screenProjScratch.screenX;
          f.reticleY = this.screenProjScratch.screenY;
        } else {
          f.reticleVisible = false;
        }
      } else {
        const pitch = this.currentAimBasePitch + BORE_ZERO_RAD + this.projectiles.manualPitchNudgeRad;
        const cosP = Math.cos(pitch);
        const aimDist = 28.0;
        const ax = this.muzzleLocalX + Math.sin(this.currentAimYaw) * cosP * aimDist;
        const ay = this.muzzleLocalY + Math.sin(pitch) * aimDist;
        const az = this.muzzleLocalZ + Math.cos(this.currentAimYaw) * cosP * aimDist;
        if (this.projectLocalToScreen(ax, ay, az)) {
          f.reticleVisible = true;
          f.reticleX = this.screenProjScratch.screenX;
          f.reticleY = this.screenProjScratch.screenY;
        } else {
          f.reticleVisible = false;
        }
      }
    } else {
      f.reticleVisible = false;
    }

    if (playing && this.getLockedTargetPos(this.lockPosScratch)) {
      const lx = this.lockPosScratch.worldX - this.originOffsetX;
      const lz = this.lockPosScratch.worldZ - this.originOffsetZ;
      if (this.projectLocalToScreen(lx, this.lockPosScratch.worldY, lz)) {
        f.lockVisible = true;
        f.lockX = this.screenProjScratch.screenX;
        f.lockY = this.screenProjScratch.screenY;
        f.lockDistance = Math.hypot(lx - this.player.x, lz - this.player.z);
      } else {
        f.lockVisible = false;
      }
    } else {
      f.lockVisible = false;
      f.lockDistance = 0;
    }

    if (playing && this.player.maskShardActive) {
      if (
        this.projectLocalToScreen(
          this.player.maskShardX,
          this.player.maskShardY + 0.55,
          this.player.maskShardZ
        )
      ) {
        f.maskShardVisible = true;
        f.maskShardX = this.screenProjScratch.screenX;
        f.maskShardY = this.screenProjScratch.screenY;
        f.maskShardHits = this.player.maskShardHits;
      } else {
        f.maskShardVisible = false;
      }
    } else {
      f.maskShardVisible = false;
      f.maskShardHits = 0;
    }

    this.callbacks.onCombatFrame(f);
  }

  private pushHudSnapshot(): void {
    const worldX = this.player.x + this.originOffsetX;
    const worldZ = this.player.z + this.originOffsetZ;
    const nearest = getNearestLandmark(worldX, worldZ);

    // Drive directional HUD indicator toward canonical active quest target when present
    const questTarget = this.questManager.getHudTarget((id) => this.npcManager.getById(id));
    const trackingQuestTarget = questTarget !== null;
    const tx = questTarget ? questTarget.worldX : nearest.worldX;
    const tz = questTarget ? questTarget.worldZ : nearest.worldZ;
    const dx = tx - worldX;
    const dz = tz - worldZ;
    const dist = Math.hypot(dx, dz);

    // Relative bearing angle from camera forward (+deg = clockwise / right, -deg = left)
    const targetYaw = Math.atan2(dx, dz);
    const camFwdYaw = this.camYaw + Math.PI;
    let rel = ((camFwdYaw - targetYaw) * 180) / Math.PI;
    while (rel > 180) rel -= 360;
    while (rel < -180) rel += 360;

    this.callbacks.onHudUpdate({
      distanceToLandmark: Math.round(dist),
      landmarkKind: nearest.kind,
      landmarkBearingDeg: Math.round(rel),
      trackingQuestTarget,
      worldX: Math.round(worldX),
      worldZ: Math.round(worldZ),
      altitude: Math.round(this.player.y * 10) / 10,
      chunksLoaded: this.chunkManager.getLoadedCount(),
      chunksTarget: this.chunkManager.getTargetGridCount(),
      chunksVisible: this.chunkManager.getVisibleCount(),
      originShifts: this.originShifts,
      playerState: this.player.state,
      stamina: Math.round(this.player.stamina),
      dashReady: this.player.isDashReady,
      nearInteractable: this.nearInteractable,
      worldPrompt: this.worldPrompt,
      inventory: this.resourceSystem.getInventorySnapshot(),
      hasCollectedAny: this.resourceSystem.hasCollectedAny,
      subtitle: this.subtitleText,
      activeQuest: this.questManager.activeQuest ? { ...this.questManager.activeQuest } : null,
      completedQuestCount: this.questManager.completedQuestIds.size,
      carryingRelic: this.questManager.isCarryingRelic,
      rewards: { ...this.questManager.rewards },
      sunPhase: this.sunPhase,
      sunStopLabel: this.sunBuf.label,
      fps: this.currentFps,
      targetFps: this.targetFps,
      dprCap: this.dprGuard.dprCap,
      contextLost: this.contextLost,
      planarActive: Boolean(this.planarPass?.isReady),
      hdrActive: this.hdrSupported && this.hdrFbo !== null,
      audioMuted: this.audio.muted,
      activeAnomaly: this.anomalyManager.state.activeId,
      worldSeed: this.worldSeed,
      worldSeedLabel: formatWorldSeed(this.worldSeed),
      magazine: this.projectiles.magazine,
      magazineSize: MAGAZINE_SIZE,
      reserve: this.projectiles.reserve,
      reloading: this.projectiles.reloading,
      fractureLevel: this.player.fractureLevel,
      unravelActive: this.player.unravelActive,
      combatStanceActive: this.combatStanceActive && !this.questManager.isCarryingRelic,
      lockedTargetKind: this.lockedTargetKind,
      leftThumbFireMirror: this.leftThumbFireMirror,
      debugEnabled: this.debugState.enabled,
      freeCam: this.freeCam.mode === 'FREE',
      freeCamSpeedTier: this.debugState.freeCamSpeedTier,
      godMode: this.debugState.godMode,
      freezeWorldAI: this.debugState.freezeWorldAI,
    });
  }

  destroy(): void {
    this.destroyed = true;
    this.resourceSystem.dispose();
    this.questManager.dispose();
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.input.detach();
    this.canvas.removeEventListener('webglcontextlost', this.handleContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.handleContextRestored);
    document.removeEventListener('visibilitychange', this.handleVisibilityChange);
    window.removeEventListener('pointerdown', this.handleAudioUnlock);
    window.removeEventListener('touchstart', this.handleAudioUnlock);
    window.removeEventListener('keydown', this.handleAudioUnlock);
    window.removeEventListener('pagehide', this.handlePageHide);
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;

    this.audio.dispose();
    this.chunkManager.destroy();
    if (this.gl) {
      this.releaseHdrFbo(this.gl);
      this.registry.disposeAll(this.gl);
    }
    this.gl = null;
  }
}
