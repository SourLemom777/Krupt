import test from 'node:test';
import assert from 'node:assert/strict';
import { InputManager } from './InputManager';

test('InputManager combat bindings queue and consume one-shot triggers cleanly', () => {
  const input = new InputManager();

  // Virtual fire + vertical pitch nudge accumulation
  assert.equal(input.fireHeld, false);
  input.setVirtualFireActive(true, 0.08);
  assert.equal(input.fireHeld, true);
  input.setVirtualFireActive(true, -0.03);
  assert.ok(Math.abs(input.consumeManualPitchDeltaRad() - 0.05) < 1e-6);
  assert.equal(input.consumeManualPitchDeltaRad(), 0);
  input.setVirtualFireActive(false);
  assert.equal(input.fireHeld, false);

  // One-shot lock and reload triggers
  assert.equal(input.consumeLockTogglePressed(), false);
  input.triggerVirtualLock();
  assert.equal(input.consumeLockTogglePressed(), true);
  assert.equal(input.consumeLockTogglePressed(), false);

  assert.equal(input.consumeReloadPressed(), false);
  input.triggerVirtualReload();
  assert.equal(input.consumeReloadPressed(), true);
  assert.equal(input.consumeReloadPressed(), false);

  // Target lock cycling swipe direction
  assert.equal(input.consumeLockSwitchDir(), 0);
  input.triggerSwipeTargetSwitch(-1);
  assert.equal(input.consumeLockSwitchDir(), -1);
  assert.equal(input.consumeLockSwitchDir(), 0);
  input.triggerSwipeTargetSwitch(1);
  assert.equal(input.consumeLockSwitchDir(), 1);
  assert.equal(input.consumeLockSwitchDir(), 0);
});

test('InputManager desktop LMB/RMB/Q/R/E/F bindings and blur/pointercancel cleanup', () => {
  const winListeners = new Map<string, Set<EventListener>>();
  const canvasListeners = new Map<string, Set<EventListener>>();

  const prevWindow = (globalThis as { window?: unknown }).window;
  (globalThis as { window: unknown }).window = {
    addEventListener: (type: string, fn: EventListener) => {
      if (!winListeners.has(type)) winListeners.set(type, new Set());
      winListeners.get(type)!.add(fn);
    },
    removeEventListener: (type: string, fn: EventListener) => {
      winListeners.get(type)?.delete(fn);
    },
  };

  const mockCanvas = {
    addEventListener: (type: string, fn: EventListener) => {
      if (!canvasListeners.has(type)) canvasListeners.set(type, new Set());
      canvasListeners.get(type)!.add(fn);
    },
    removeEventListener: (type: string, fn: EventListener) => {
      canvasListeners.get(type)?.delete(fn);
    },
  } as unknown as HTMLCanvasElement;

  let monolithCalls = 0;
  let worldInteractCalls = 0;
  let orbitDx = 0;
  const input = new InputManager();

  try {
    input.attach(mockCanvas, {
      onMonolithInteract: () => monolithCalls++,
      onWorldInteract: () => worldInteractCalls++,
      onOrbitDelta: (dx) => {
        orbitDx += dx;
      },
    });
    input.setActive(true);

    const dispatchWin = (type: string, ev: Record<string, unknown>) => {
      for (const fn of winListeners.get(type) ?? []) {
        fn(ev as unknown as Event);
      }
    };
    const dispatchCanvas = (type: string, ev: Record<string, unknown>) => {
      for (const fn of canvasListeners.get(type) ?? []) {
        fn(ev as unknown as Event);
      }
    };

    // Keyboard E/F/Q/R/Shift/Space
    dispatchWin('keydown', { code: 'KeyQ', repeat: false, preventDefault: () => {} });
    assert.equal(input.consumeLockTogglePressed(), true);

    dispatchWin('keydown', { code: 'KeyR', repeat: false, preventDefault: () => {} });
    assert.equal(input.consumeReloadPressed(), true);

    dispatchWin('keydown', { code: 'KeyE', repeat: false, preventDefault: () => {} });
    dispatchWin('keydown', { code: 'KeyF', repeat: false, preventDefault: () => {} });
    assert.equal(monolithCalls, 1);
    assert.equal(worldInteractCalls, 1);

    // Mouse LMB fires + vertical drag adds subtle elevation nudge
    dispatchCanvas('pointerdown', {
      pointerType: 'mouse',
      button: 0,
      pointerId: 1,
      clientX: 400,
      clientY: 300,
    });
    assert.equal(input.fireHeld, true);
    dispatchWin('pointermove', {
      pointerType: 'mouse',
      pointerId: 1,
      clientX: 420,
      clientY: 280,
    });
    assert.equal(orbitDx, 20);
    assert.ok(input.consumeManualPitchDeltaRad() > 0);

    // RMB toggles camera lock
    dispatchCanvas('pointerdown', {
      pointerType: 'mouse',
      button: 2,
      pointerId: 2,
      clientX: 420,
      clientY: 280,
      preventDefault: () => {},
    });
    assert.equal(input.consumeLockTogglePressed(), true);

    // Locked swipe cycles target left/right instead of orbiting
    input.setCameraLockedHint(true);
    dispatchWin('pointermove', {
      pointerType: 'mouse',
      pointerId: 1,
      clientX: 480,
      clientY: 280,
    });
    assert.equal(input.consumeLockSwitchDir(), 1);
    assert.equal(orbitDx, 20);

    // Window blur and pointercancel clear every held/queued flag
    dispatchWin('keydown', { code: 'ShiftLeft', repeat: false, preventDefault: () => {} });
    input.triggerVirtualReload();
    assert.equal(input.sprintHeld, true);
    dispatchWin('blur', {});
    assert.equal(input.fireHeld, false);
    assert.equal(input.sprintHeld, false);
    assert.equal(input.consumeReloadPressed(), false);

    // pointercancel also clears active states
    input.setVirtualFireActive(true, 0.05);
    input.setVirtualJumpHeld(true);
    dispatchWin('pointercancel', {});
    assert.equal(input.fireHeld, false);
    assert.equal(input.jumpHeld, false);
    assert.equal(input.consumeManualPitchDeltaRad(), 0);

    input.detach();
  } finally {
    (globalThis as { window?: unknown }).window = prevWindow;
  }
});
