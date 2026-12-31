import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  ECOSYSTEM_BUS_CAPACITY,
  EcosystemBus,
  STIMULUS_MASK_GUNSHOT,
  STIMULUS_MASK_PULSE,
  STIMULUS_MASK_SANCTUARY,
  StimulusType,
  createStimulusQueryOut,
} from './EcosystemBus';

describe('EcosystemBus — zero-GC 16-slot stimulus ring buffer', () => {
  it('wraps cleanly at capacity 16, expires via TTL, and ignores excluded sourceId', () => {
    const bus = new EcosystemBus();
    for (let i = 0; i < ECOSYSTEM_BUS_CAPACITY + 5; i++) {
      bus.emit(StimulusType.Gunshot, i * 2, 0, 50, 0.8, 1.5, i);
    }
    assert.equal(bus.activeCount, ECOSYSTEM_BUS_CAPACITY);

    const out = createStimulusQueryOut();
    assert.equal(bus.queryStrongest(40, 0, STIMULUS_MASK_GUNSHOT, out), true);
    assert.equal(out.found, true);
    assert.equal(out.sourceId, 20); // closest recent slot (20 * 2 = 40)

    // Excluding sourceId=20 falls back cleanly to next nearest
    assert.equal(bus.queryStrongest(40, 0, STIMULUS_MASK_GUNSHOT, out, 20), true);
    assert.notEqual(out.sourceId, 20);

    // Expire all stimuli
    bus.step(2.0);
    assert.equal(bus.activeCount, 0);
    assert.equal(bus.queryStrongest(40, 0, STIMULUS_MASK_GUNSHOT, out), false);
  });

  it('filters by stimulus bitmask and shifts local coords in lockstep on ±1000m origin shift', () => {
    const bus = new EcosystemBus();
    bus.setOrigin(0, 0);
    bus.emit(StimulusType.Pulse, 1200, -800, 90, 0.9, 3.0, 77);
    bus.emit(StimulusType.Sanctuary, 1210, -805, 18, 0.85, 2.0, 88);

    bus.shiftOrigin(1000, -1000);
    const out = createStimulusQueryOut();
    assert.equal(bus.queryStrongest(1205, -802, STIMULUS_MASK_PULSE, out), true);
    assert.equal(out.worldX, 1200);
    assert.equal(out.worldZ, -800);
    assert.equal(out.localX, 200);
    assert.equal(out.localZ, 200);

    assert.equal(bus.hasNearby(1212, -804, STIMULUS_MASK_SANCTUARY), true);
    assert.equal(bus.hasNearby(1500, -804, STIMULUS_MASK_SANCTUARY), false);
    assert.ok(bus.sumInfluence(1205, -802, STIMULUS_MASK_PULSE) > 0.5);
  });
});
