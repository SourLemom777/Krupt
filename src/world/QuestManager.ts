/**
 * Pure, decoupled Stage 3B QuestManager (Gather / Delivery / Retrieval + World Rewards).
 *
 * Guardrails enforced:
 * - All delivery targets and retrieval relics stored strictly in canonical (worldX, worldZ)
 * - Zero dependency on WebGL or React; unit-testable directly under node:test
 * - Debounced (~500ms) localStorage persistence strictly inside try/catch blocks
 */

import type {
  InventoryCounts,
  LandmarkRecord,
  NpcRecord,
  QuestKind,
  QuestRecord,
  ResourceType,
  WorldRewards,
} from '../core/BabylTypes';
import { findCraterRelicSite, getWorldSeed, mix32 } from '../shared/dreamMath';
import { getLandmarkForCell } from '../shared/landmarkGrid';
import { getInventoryCountForType, type StorageLike } from './ResourceSystem';

const STORAGE_KEY = 'whoare.stage3.quests.v1';
const SAVE_DEBOUNCE_MS = 500;
export const RELIC_RETRIEVE_RADIUS = 3.0;

interface PersistedQuestState {
  activeQuest: QuestRecord | null;
  completedQuestIds: string[];
  rewards: WorldRewards;
}

function hashNpcSeed(cellX: number, cellZ: number): number {
  const ws = getWorldSeed();
  const seedTerm = ws === 0 ? 0x9e3779b9 : ((0x9e3779b9 ^ mix32(ws)) | 0);
  let h =
    (Math.imul(cellX | 0, 0x27d4eb2d) ^
      Math.imul(cellZ | 0, 0x165667b1) ^
      seedTerm) |
    0;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}

/** Picks a neighboring landmark cell for Delivery quests (deterministic canonical coordinates). */
function pickDeliveryTarget(giver: NpcRecord): LandmarkRecord {
  const dirs: ReadonlyArray<[number, number]> = [
    [1, 0],
    [0, 1],
    [-1, 0],
    [0, -1],
  ];
  const h = hashNpcSeed(giver.cellX, giver.cellZ);
  const [dx, dz] = dirs[h % dirs.length];
  return getLandmarkForCell(giver.cellX + dx, giver.cellZ + dz);
}

/**
 * Generates a deterministic quest tied to a specific landmark-bound NPC.
 * Cycles cleanly across Gather -> Delivery -> Retrieval so every archetype is accessible.
 */
export function buildQuestForNpc(npc: NpcRecord): QuestRecord {
  const h = hashNpcSeed(npc.cellX, npc.cellZ);
  const kinds: ReadonlyArray<QuestKind> = ['gather', 'delivery', 'retrieval'];
  const kind = kinds[Math.abs(npc.cellX + npc.cellZ + (h % 3)) % 3];
  const id = `q:${npc.id}:${kind}`;

  if (kind === 'gather') {
    const resPool: ReadonlyArray<{ type: ResourceType; count: number; title: string; prompt: string; turnIn: string }> = [
      {
        type: 'salt',
        count: 3,
        title: 'Salt of the Rim',
        prompt: 'Bring three grains of Mirror Salt from the shallow edge.',
        turnIn: 'The haze thins a little. Walk further along the flat.',
      },
      {
        type: 'resin',
        count: 2,
        title: 'Bark Tears',
        prompt: 'Gather two Pale Resin nodules beneath the dead trees.',
        turnIn: 'The causeway beacons remember their fire now.',
      },
      {
        type: 'shard',
        count: 2,
        title: 'High Fractures',
        prompt: 'Claim two Basalt Shards from the terraced ridges or hollows.',
        turnIn: 'Your wings will hold longer against the cold drift.',
      },
    ];
    const pick = resPool[h % resPool.length];
    return {
      id,
      kind: 'gather',
      status: 'available',
      giverNpcId: npc.id,
      giverLandmarkId: npc.landmarkId,
      title: pick.title,
      promptLine: pick.prompt,
      turnInLine: pick.turnIn,
      targetResource: pick.type,
      targetCount: pick.count,
      startInventoryCount: 0,
      carryingRelic: false,
      relicRetrieved: false,
      rewardKind: pick.type === 'salt' ? 'fog' : pick.type === 'resin' ? 'beacons' : 'glide',
    };
  }

  if (kind === 'delivery') {
    const targetLm = pickDeliveryTarget(npc);
    return {
      id,
      kind: 'delivery',
      status: 'available',
      giverNpcId: npc.id,
      giverLandmarkId: npc.landmarkId,
      title: 'Carry the Echo',
      promptLine: 'Take this weight across the flats to the distant watcher.',
      turnInLine: 'The far arch heard it. The stone lamps will wake.',
      targetLandmarkId: targetLm.id,
      targetWorldPos: {
        worldX: targetLm.worldX,
        worldZ: targetLm.worldZ,
      },
      carryingRelic: true,
      relicRetrieved: false,
      rewardKind: 'beacons',
    };
  }

  // Retrieval quest: locate a deterministic lost Relic near a Voronoi amphitheater crater
  const craterPos = findCraterRelicSite(npc.worldX, npc.worldZ, 280.0, 680.0, h & 0xff);
  return {
    id,
    kind: 'retrieval',
    status: 'available',
    giverNpcId: npc.id,
    giverLandmarkId: npc.landmarkId,
    title: 'Hollow Relic',
    promptLine: 'Follow the pulse to the stepped crater and return what rests there.',
    turnInLine: 'Returned from the basin. The horizon lifts for you.',
    targetWorldPos: {
      worldX: craterPos.worldX,
      worldZ: craterPos.worldZ,
    },
    carryingRelic: false,
    relicRetrieved: false,
    rewardKind: 'fog',
  };
}

export interface NpcInteractResult {
  subtitle: string;
  action: 'accepted' | 'completed' | 'greeted' | 'progress';
  rewardUnlocked?: 'fog' | 'beacons' | 'glide';
}

export class QuestManager {
  activeQuest: QuestRecord | null = null;
  readonly completedQuestIds = new Set<string>();
  readonly rewards: WorldRewards = {
    fogLiftLevel: 0,
    beaconsLit: false,
    glideBoostLevel: 0,
  };

  private readonly storage: StorageLike | null;
  private readonly debounceMs: number;
  private saveTimer: ReturnType<typeof setTimeout> | null = null;
  private dirty = false;

  constructor(storage?: StorageLike | null, debounceMs = SAVE_DEBOUNCE_MS) {
    this.debounceMs = debounceMs;
    if (storage !== undefined) {
      this.storage = storage;
    } else if (typeof window !== 'undefined') {
      try {
        this.storage = window.localStorage;
      } catch {
        this.storage = null;
      }
    } else {
      this.storage = null;
    }
    this.load();
  }

  load(): void {
    if (!this.storage) return;
    try {
      const raw = this.storage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as Partial<PersistedQuestState>;
      this.activeQuest = parsed.activeQuest ?? null;
      this.completedQuestIds.clear();
      if (Array.isArray(parsed.completedQuestIds)) {
        for (let i = 0; i < parsed.completedQuestIds.length; i++) {
          const id = parsed.completedQuestIds[i];
          if (typeof id === 'string') {
            this.completedQuestIds.add(id);
          }
        }
      }
      if (parsed.rewards && typeof parsed.rewards === 'object') {
        this.rewards.fogLiftLevel = Math.max(0, Math.min(3, Number(parsed.rewards.fogLiftLevel) || 0));
        this.rewards.beaconsLit = Boolean(parsed.rewards.beaconsLit);
        this.rewards.glideBoostLevel = Math.max(0, Math.min(3, Number(parsed.rewards.glideBoostLevel) || 0));
      }
    } catch {
      // Ignore corrupt or blocked storage gracefully
    }
  }

  private scheduleSave(): void {
    this.dirty = true;
    if (!this.storage) return;
    if (this.saveTimer !== null) return;
    this.saveTimer = setTimeout(() => {
      this.saveTimer = null;
      this.flushSave();
    }, this.debounceMs);
  }

  flushSave(): void {
    if (this.saveTimer !== null) {
      clearTimeout(this.saveTimer);
      this.saveTimer = null;
    }
    if (!this.dirty || !this.storage) return;
    this.dirty = false;
    try {
      const payload: PersistedQuestState = {
        activeQuest: this.activeQuest,
        completedQuestIds: Array.from(this.completedQuestIds),
        rewards: { ...this.rewards },
      };
      this.storage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore quota / sandbox storage errors
    }
  }

  get isCarryingRelic(): boolean {
    return Boolean(this.activeQuest && this.activeQuest.carryingRelic && this.activeQuest.status !== 'completed');
  }

  /** Returns the canonical lost/dropped Relic position when pickup is needed. */
  getLostRelicCanonicalPos(): { worldX: number; worldZ: number } | null {
    const q = this.activeQuest;
    if (!q || q.status === 'completed') return null;
    if (q.droppedRelicPos && !q.carryingRelic) {
      return q.droppedRelicPos;
    }
    if (q.kind === 'retrieval' && !q.relicRetrieved && q.targetWorldPos) {
      return q.targetWorldPos;
    }
    return null;
  }

  /** Evaluates contextual action label when standing near `npc`. */
  getNpcPromptLabel(npc: NpcRecord, inventory: InventoryCounts): string {
    const q = this.activeQuest;
    if (q) {
      if (q.kind === 'delivery' && q.targetLandmarkId === npc.landmarkId) {
        return q.carryingRelic ? 'Deliver' : 'Speak';
      }
      if (q.kind === 'gather' && q.giverNpcId === npc.id) {
        const have = q.targetResource ? getInventoryCountForType(inventory, q.targetResource) : 0;
        const need = (q.startInventoryCount ?? 0) + (q.targetCount ?? 1);
        if (have >= need) return 'Deliver';
        return 'Speak';
      }
      if (q.kind === 'retrieval' && q.giverNpcId === npc.id && q.relicRetrieved) {
        return 'Deliver';
      }
      return 'Speak';
    }
    const candidate = buildQuestForNpc(npc);
    if (this.completedQuestIds.has(candidate.id)) {
      return 'Speak';
    }
    return 'Accept';
  }

  /** Returns canonical (worldX, worldZ) target for HUD directional pulse when quest is active. */
  getHudTarget(npcLookup: (npcId: string) => NpcRecord | undefined): { worldX: number; worldZ: number } | null {
    const q = this.activeQuest;
    if (!q || q.status === 'completed') return null;

    if (q.kind === 'delivery') {
      if (q.droppedRelicPos && !q.carryingRelic) {
        return q.droppedRelicPos;
      }
      if (q.targetWorldPos) {
        return q.targetWorldPos;
      }
    }
    if (q.kind === 'retrieval') {
      if (!q.relicRetrieved && q.targetWorldPos) {
        return q.targetWorldPos;
      }
      const giver = npcLookup(q.giverNpcId);
      if (giver) {
        return { worldX: giver.worldX, worldZ: giver.worldZ };
      }
    }
    if (q.kind === 'gather' && q.status === 'ready_to_turn_in') {
      const giver = npcLookup(q.giverNpcId);
      if (giver) {
        return { worldX: giver.worldX, worldZ: giver.worldZ };
      }
    }
    return null;
  }

  /** Checks Gather completion whenever inventory changes. */
  onInventoryUpdated(inventory: InventoryCounts): void {
    const q = this.activeQuest;
    if (!q || q.kind !== 'gather' || q.status !== 'active' || !q.targetResource) return;
    const have = getInventoryCountForType(inventory, q.targetResource);
    const need = (q.startInventoryCount ?? 0) + (q.targetCount ?? 1);
    if (have >= need) {
      q.status = 'ready_to_turn_in';
      this.scheduleSave();
    }
  }

  /** Picks up a lost/dropped Relic during a Retrieval or Delivery quest. */
  retrieveLostRelic(): string | null {
    const q = this.activeQuest;
    if (!q || q.status === 'completed') return null;
    if (q.droppedRelicPos && !q.carryingRelic) {
      q.droppedRelicPos = undefined;
      q.carryingRelic = true;
      if (q.kind === 'retrieval') {
        q.relicRetrieved = true;
        q.status = 'ready_to_turn_in';
        this.scheduleSave();
        return 'Relic recovered. Return it to the watcher.';
      }
      q.status = 'active';
      this.scheduleSave();
      return 'Relic recovered. Continue to the watcher.';
    }
    if (q.kind !== 'retrieval' || q.relicRetrieved) return null;
    q.relicRetrieved = true;
    q.carryingRelic = true;
    q.status = 'ready_to_turn_in';
    this.scheduleSave();
    return 'Relic recovered. Return it to the watcher.';
  }

  /** Drops a carried Stage 3B Relic at a safe canonical edge position so the player can recover it. */
  dropCarriedRelicAt(worldX: number, worldZ: number): boolean {
    const q = this.activeQuest;
    if (!q || !q.carryingRelic || q.status === 'completed') return false;
    q.carryingRelic = false;
    q.droppedRelicPos = { worldX, worldZ };
    if (q.kind === 'retrieval') {
      q.relicRetrieved = false;
      q.targetWorldPos = { worldX, worldZ };
    }
    q.status = 'active';
    this.scheduleSave();
    return true;
  }

  /** Handles pressing [F] beside a solitary landmark NPC. */
  interactWithNpc(npc: NpcRecord, inventory: InventoryCounts): NpcInteractResult {
    const q = this.activeQuest;

    if (q) {
      // Delivery turn-in at target landmark NPC (requires relic in hand)
      if (q.kind === 'delivery' && q.targetLandmarkId === npc.landmarkId) {
        if (!q.carryingRelic) {
          return {
            subtitle: 'Retrieve the dropped relic first.',
            action: 'progress',
          };
        }
        const reward = this.completeActiveQuest();
        return {
          subtitle: q.turnInLine,
          action: 'completed',
          rewardUnlocked: reward,
        };
      }
      // Gather turn-in at giver NPC
      if (q.kind === 'gather' && q.giverNpcId === npc.id && q.targetResource) {
        const have = getInventoryCountForType(inventory, q.targetResource);
        const need = (q.startInventoryCount ?? 0) + (q.targetCount ?? 1);
        if (have >= need) {
          const reward = this.completeActiveQuest();
          return {
            subtitle: q.turnInLine,
            action: 'completed',
            rewardUnlocked: reward,
          };
        }
        const remaining = Math.max(0, need - have);
        return {
          subtitle: `${remaining} more needed. ${q.promptLine}`,
          action: 'progress',
        };
      }
      // Retrieval turn-in at giver NPC
      if (q.kind === 'retrieval' && q.giverNpcId === npc.id) {
        if (q.relicRetrieved) {
          const reward = this.completeActiveQuest();
          return {
            subtitle: q.turnInLine,
            action: 'completed',
            rewardUnlocked: reward,
          };
        }
        return {
          subtitle: q.promptLine,
          action: 'progress',
        };
      }
      return {
        subtitle: npc.greeting,
        action: 'greeted',
      };
    }

    // Offer this NPC's deterministic quest if not yet completed
    const offered = buildQuestForNpc(npc);
    if (this.completedQuestIds.has(offered.id)) {
      return {
        subtitle: npc.greeting,
        action: 'greeted',
      };
    }

    offered.status = 'active';
    if (offered.kind === 'gather' && offered.targetResource) {
      offered.startInventoryCount = getInventoryCountForType(inventory, offered.targetResource);
    }
    this.activeQuest = offered;
    this.scheduleSave();
    return {
      subtitle: offered.promptLine,
      action: 'accepted',
    };
  }

  private completeActiveQuest(): 'fog' | 'beacons' | 'glide' {
    const q = this.activeQuest!;
    const reward = q.rewardKind;
    q.status = 'completed';
    q.carryingRelic = false;
    this.completedQuestIds.add(q.id);
    this.activeQuest = null;

    if (reward === 'fog') {
      this.rewards.fogLiftLevel = Math.min(3, this.rewards.fogLiftLevel + 1);
    } else if (reward === 'beacons') {
      this.rewards.beaconsLit = true;
    } else {
      this.rewards.glideBoostLevel = Math.min(3, this.rewards.glideBoostLevel + 1);
    }
    this.scheduleSave();
    return reward;
  }

  /** Effective fog multiplier from completed fog-lift quests. */
  getFogDensityMultiplier(): number {
    return Math.max(0.58, 1.0 - this.rewards.fogLiftLevel * 0.14);
  }

  /** Stamina drain multiplier from completed glide-boost quests (passed into PlayerFSM). */
  getStaminaDrainMultiplier(): number {
    return Math.max(0.64, 1.0 - this.rewards.glideBoostLevel * 0.12);
  }

  resetAll(): void {
    this.activeQuest = null;
    this.completedQuestIds.clear();
    this.rewards.fogLiftLevel = 0;
    this.rewards.beaconsLit = false;
    this.rewards.glideBoostLevel = 0;
    this.dirty = true;
    this.flushSave();
  }

  dispose(): void {
    this.flushSave();
  }
}
