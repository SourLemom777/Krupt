/**
 * Pure, decoupled Stage 3A ResourceSystem.
 * - Deterministic node key format: "${cx}_${cz}_${type}_${idx}"
 * - Tracks collectedNodeIds: Set<string> and flat inventory { salt, resin, shards }
 * - Debounced (~500ms) localStorage persistence strictly inside try/catch blocks
 * - Pre-zeroes incoming chunk Float32Arrays for already-collected nodes before VBO upload
 */

import type { InventoryCounts, ResourceType } from '../core/BabylTypes';
import { INSTANCE_STRIDE_FLOATS } from '../shared/poissonScatter';

const STORAGE_KEY = 'whoare.stage3.resources.v1';
const SAVE_DEBOUNCE_MS = 500;

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export interface PersistedResourceState {
  collectedNodeIds: string[];
  inventory: InventoryCounts;
  hasCollectedAny: boolean;
}

export function makeResourceNodeId(
  cx: number,
  cz: number,
  type: ResourceType,
  idx: number
): string {
  return `${cx}_${cz}_${type}_${idx}`;
}

export function getResourceDisplayName(type: ResourceType): string {
  switch (type) {
    case 'salt':
      return 'Mirror Salt';
    case 'resin':
      return 'Ash Resin';
    case 'shard':
      return 'Basalt Shard';
  }
}

export function getInventoryCountForType(
  inventory: InventoryCounts,
  type: ResourceType
): number {
  switch (type) {
    case 'salt':
      return inventory.salt;
    case 'resin':
      return inventory.resin;
    case 'shard':
      return inventory.shards;
  }
}

export class ResourceSystem {
  readonly collectedNodeIds = new Set<string>();
  readonly inventory: InventoryCounts = { salt: 0, resin: 0, shards: 0 };
  hasCollectedAny = false;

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
      const parsed = JSON.parse(raw) as Partial<PersistedResourceState>;
      this.collectedNodeIds.clear();
      if (Array.isArray(parsed.collectedNodeIds)) {
        for (let i = 0; i < parsed.collectedNodeIds.length; i++) {
          const id = parsed.collectedNodeIds[i];
          if (typeof id === 'string') {
            this.collectedNodeIds.add(id);
          }
        }
      }
      if (parsed.inventory && typeof parsed.inventory === 'object') {
        this.inventory.salt = Math.max(0, Math.floor(Number(parsed.inventory.salt) || 0));
        this.inventory.resin = Math.max(0, Math.floor(Number(parsed.inventory.resin) || 0));
        this.inventory.shards = Math.max(0, Math.floor(Number(parsed.inventory.shards) || 0));
      }
      const total = this.inventory.salt + this.inventory.resin + this.inventory.shards;
      this.hasCollectedAny = Boolean(parsed.hasCollectedAny) || total > 0;
    } catch {
      // Ignore corrupt or blocked storage gracefully
    }
  }

  /** Debounced (~500ms) persistence guarded with try/catch. */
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
      const payload: PersistedResourceState = {
        collectedNodeIds: Array.from(this.collectedNodeIds),
        inventory: {
          salt: this.inventory.salt,
          resin: this.inventory.resin,
          shards: this.inventory.shards,
        },
        hasCollectedAny: this.hasCollectedAny,
      };
      this.storage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore quota / sandbox storage errors
    }
  }

  isCollected(cx: number, cz: number, type: ResourceType, idx: number): boolean {
    return this.collectedNodeIds.has(makeResourceNodeId(cx, cz, type, idx));
  }

  /**
   * Immediately zero-scales any node in `data` whose deterministic key exists
   * in `collectedNodeIds`. Call strictly before uploading the chunk's DYNAMIC_DRAW VBO.
   */
  preZeroCollectedBuffer(
    cx: number,
    cz: number,
    type: ResourceType,
    data: Float32Array,
    count: number
  ): number {
    let zeroed = 0;
    if (this.collectedNodeIds.size === 0) return 0;
    for (let i = 0; i < count; i++) {
      if (this.collectedNodeIds.has(makeResourceNodeId(cx, cz, type, i))) {
        data[i * INSTANCE_STRIDE_FLOATS + 3] = 0.0;
        zeroed++;
      }
    }
    return zeroed;
  }

  /** Marks a node collected, increments flat inventory, and schedules debounced save. */
  collectNode(cx: number, cz: number, type: ResourceType, idx: number): boolean {
    const id = makeResourceNodeId(cx, cz, type, idx);
    if (this.collectedNodeIds.has(id)) {
      return false;
    }
    this.collectedNodeIds.add(id);
    if (type === 'salt') this.inventory.salt++;
    else if (type === 'resin') this.inventory.resin++;
    else this.inventory.shards++;
    this.hasCollectedAny = true;
    this.scheduleSave();
    return true;
  }

  /** Grants a dynamic resource pickup (e.g., shed Mirror Salt from a flushed Salt-Skitter). */
  grantResource(type: ResourceType, amount = 1): void {
    const n = Math.max(0, Math.floor(amount));
    if (n === 0) return;
    if (type === 'salt') this.inventory.salt += n;
    else if (type === 'resin') this.inventory.resin += n;
    else this.inventory.shards += n;
    this.hasCollectedAny = true;
    this.scheduleSave();
  }

  /** Snapshot copy for throttled React HUD updates (never called per frame). */
  getInventorySnapshot(): InventoryCounts {
    return {
      salt: this.inventory.salt,
      resin: this.inventory.resin,
      shards: this.inventory.shards,
    };
  }

  resetAll(): void {
    this.collectedNodeIds.clear();
    this.inventory.salt = 0;
    this.inventory.resin = 0;
    this.inventory.shards = 0;
    this.hasCollectedAny = false;
    this.dirty = true;
    this.flushSave();
  }

  dispose(): void {
    this.flushSave();
  }
}
