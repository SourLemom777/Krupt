/**
 * Pinned shared interfaces for Babyl Engine — Stage 2 (2A + 2B).
 * Prevents interface signature drift across core, renderer, game, scene, and workers.
 */

export type GameMode = 'title' | 'playing' | 'paused';

export type PlayerState =
  | 'IDLE'
  | 'RUN'
  | 'SPRINT'
  | 'DASH'
  | 'SKIM'
  | 'SLIDE'
  | 'MANTLE'
  | 'JUMP'
  | 'FALL'
  | 'GLIDE'
  | 'CLIMB';

export type LandmarkKind = 'doorway' | 'resonance';

export interface AABB {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  climbable: boolean;
}

export interface CollisionBody {
  worldX: number;
  worldZ: number;
  colliders: AABB[];
}

export interface LandmarkRecord extends CollisionBody {
  id: string;
  cellX: number;
  cellZ: number;
  kind: LandmarkKind;
  rotY: number;
  flattenRadius: number;
  interactRadius: number;
}

export type StructureKind = 'threshold' | 'pylon' | 'viaduct' | 'dais';

export interface StructureRecord extends CollisionBody {
  id: string;
  cellX: number;
  cellZ: number;
  kind: StructureKind;
  worldY: number;
  rotY: number;
  scale: number;
  footprintRadius: number;
}

export interface DisposableResource {
  dispose(gl: WebGL2RenderingContext): void;
}

export interface StaminaProjection {
  visible: boolean;
  screenX: number;
  screenY: number;
  ratio: number; // 0..1
  state: PlayerState;
  critical: boolean;
}

export interface CombatHudFrame {
  combatActive: boolean;
  stanceBlend: number; // 0..1 gun unfold
  reticleVisible: boolean;
  reticleX: number;
  reticleY: number;
  reticleWeakPoint: boolean;
  reticleHitFlash: number; // 0..1 rust flash
  lockVisible: boolean;
  lockX: number;
  lockY: number;
  lockDistance: number;
  lockTargetKind: 'none' | 'hound' | 'aperture' | 'skitter';
  magazine: number;
  magazineSize: number;
  reserve: number;
  reloading: boolean;
  reloadProgress: number; // 0..1
  pitchNudgeDeg: number; // -8..+18
  fractureLevel: 0 | 1 | 2;
  unravelActive: boolean;
  unravelProgress: number; // 0..1 remaining
  unravelSecondsLeft: number;
  maskShardVisible: boolean;
  maskShardX: number;
  maskShardY: number;
  maskShardHits: number;
}

export type ResourceType = 'salt' | 'resin' | 'shard';

export interface InventoryCounts {
  salt: number;
  resin: number;
  shards: number;
}

export type QuestKind = 'gather' | 'delivery' | 'retrieval';

export type QuestStatus = 'available' | 'active' | 'ready_to_turn_in' | 'completed';

export interface CanonicalPos2D {
  worldX: number;
  worldZ: number;
}

export interface QuestRecord {
  id: string;
  kind: QuestKind;
  status: QuestStatus;
  giverNpcId: string;
  giverLandmarkId: string;
  title: string;
  promptLine: string;
  turnInLine: string;
  /** Gather parameters */
  targetResource?: ResourceType;
  targetCount?: number;
  /** Baseline inventory at accept (or total gathered) so progress is clean */
  startInventoryCount?: number;
  /** Delivery / Retrieval canonical world coordinates */
  targetLandmarkId?: string;
  targetWorldPos?: CanonicalPos2D;
  /** Temporary canonical world coordinates when a carried relic is knocked loose */
  droppedRelicPos?: CanonicalPos2D;
  carryingRelic: boolean;
  relicRetrieved: boolean;
  /** Reward type granted upon completion */
  rewardKind: 'fog' | 'beacons' | 'glide';
}

export interface WorldRewards {
  fogLiftLevel: number;    // 0..3 (each slightly lowers effective fog density)
  beaconsLit: boolean;     // lights pale beacons along exposed stone causeways
  glideBoostLevel: number; // 0..3 (reduces glide/sprint/climb stamina drain)
}

export interface NpcRecord {
  id: string; // "${cellX}_${cellZ}"
  landmarkId: string;
  cellX: number;
  cellZ: number;
  worldX: number;
  worldY: number;
  worldZ: number;
  yaw: number;
  baseYaw: number;
  greeting: string;
}

export type WorldInteractKind = 'gather' | 'npc' | 'relic' | 'monolith';

export interface WorldPromptState {
  kind: WorldInteractKind;
  label: string;
  keyHint: 'F' | 'E';
  resourceType?: ResourceType;
  npcId?: string;
}

export type AnomalyId =
  | 'none'
  | 'skyward_drift'
  | 'echo_mirage'
  | 'ash_squall'
  | 'causeway_pulse'
  | 'still_mirror';

export interface EngineHudSnapshot {
  distanceToLandmark: number;
  landmarkKind: LandmarkKind;
  landmarkBearingDeg: number; // relative to camera forward (-180..180)
  /** When an active quest points to a delivery/retrieval target, HUD pulses cleanly */
  trackingQuestTarget: boolean;
  worldX: number;
  worldZ: number;
  altitude: number;
  chunksLoaded: number;
  chunksTarget: number;
  chunksVisible: number;
  originShifts: number;
  playerState: PlayerState;
  stamina: number; // 0..100
  dashReady: boolean;
  nearInteractable: boolean;
  worldPrompt: WorldPromptState | null;
  inventory: InventoryCounts;
  hasCollectedAny: boolean;
  subtitle: string | null;
  activeQuest: QuestRecord | null;
  completedQuestCount: number;
  carryingRelic: boolean;
  rewards: WorldRewards;
  sunPhase: number; // 0..1
  sunStopLabel: 'Chalk Haze' | 'Ash-Amber' | 'Petrol Dusk';
  fps: number;
  targetFps: 30 | 60;
  dprCap: number;
  contextLost: boolean;
  planarActive: boolean;
  hdrActive: boolean;
  audioMuted: boolean;
  activeAnomaly: AnomalyId;
  worldSeed: number;
  worldSeedLabel: string;
  magazine: number;
  magazineSize: number;
  reserve: number;
  reloading: boolean;
  fractureLevel: 0 | 1 | 2;
  unravelActive: boolean;
  combatStanceActive: boolean;
  lockedTargetKind: 'none' | 'hound' | 'aperture' | 'skitter';
  leftThumbFireMirror: boolean;
  debugEnabled: boolean;
  freeCam: boolean;
  freeCamSpeedTier: 0 | 1 | 2;
  godMode: boolean;
  freezeWorldAI: boolean;
}

export interface EngineCallbacks {
  onHudUpdate: (snapshot: EngineHudSnapshot) => void;
  onStaminaFrame: (proj: StaminaProjection) => void;
  onCombatFrame?: (frame: CombatHudFrame) => void;
  onContextLost: (lost: boolean) => void;
}

export interface GpuMesh extends DisposableResource {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  ibo: WebGLBuffer;
  indexCount: number;
  albedo: [number, number, number];
  edgeHighlight: number;
  emissive: number;
  castReflection?: boolean;
}

export interface ChunkGeometryData {
  cx: number;
  cz: number;
  /** Interleaved Float32Array [px, py, pz, nx, ny, nz] per vertex (24 bytes/vert for hybrid smooth/faceted normals). */
  vertices: Float32Array;
  /** Triangle list Uint16Array (< 65,535 vertices guaranteed, includes perimeter skirts). */
  indices: Uint16Array;
  vertexCount: number;
  indexCount: number;
  minY: number;
  maxY: number;
}

export interface FoliageInstanceBuffers {
  /** 4 floats per instance: [localX, localY, localZ, packedScaleYaw] */
  reeds: Float32Array;
  reedCount: number;
  /** 4 distinct fractal tree archetype buffers */
  treeVariants: [Float32Array, Float32Array, Float32Array, Float32Array];
  treeVariantCounts: [number, number, number, number];
  stalks: Float32Array;
  stalkCount: number;
  /** Stage 3 biome-locked resource instance buffers (16B vec4/instance, w=0.0 when harvested) */
  saltNodes: Float32Array;
  saltCount: number;
  resinNodes: Float32Array;
  resinCount: number;
  shardNodes: Float32Array;
  shardCount: number;
  /** Phase 3 sparse non-colliding storytelling props (16B vec4/instance) */
  cairnNodes: Float32Array;
  cairnCount: number;
  poleNodes: Float32Array;
  poleCount: number;
  polyNodes: Float32Array;
  polyCount: number;
  slabNodes: Float32Array;
  slabCount: number;
}

export interface FloatingOriginResult {
  shifted: boolean;
  shiftX: number;
  shiftZ: number;
}

export interface SetSeedWorkerRequest {
  type: 'SET_SEED';
  seed: number;
}

export interface BuildChunkWorkerRequest {
  type: 'build';
  key: number;
  cx: number;
  cz: number;
  size: number;
  segments: number;
  generationId: number;
  seed: number;
}

export type AtomicChunkRequest = BuildChunkWorkerRequest | SetSeedWorkerRequest;

export interface AtomicChunkResponse {
  type: 'built';
  key: number;
  cx: number;
  cz: number;
  vertices: Float32Array;
  indices: Uint16Array;
  vertexCount: number;
  indexCount: number;
  minY: number;
  maxY: number;
  reeds: Float32Array;
  reedCount: number;
  treeVariants: [Float32Array, Float32Array, Float32Array, Float32Array];
  treeVariantCounts: [number, number, number, number];
  stalks: Float32Array;
  stalkCount: number;
  saltNodes: Float32Array;
  saltCount: number;
  resinNodes: Float32Array;
  resinCount: number;
  shardNodes: Float32Array;
  shardCount: number;
  cairnNodes: Float32Array;
  cairnCount: number;
  poleNodes: Float32Array;
  poleCount: number;
  polyNodes: Float32Array;
  polyCount: number;
  slabNodes: Float32Array;
  slabCount: number;
  generationId: number;
  seed: number;
}
