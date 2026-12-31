/**
 * Unified Pointer + Keyboard InputManager with strict multi-touch pointerId isolation
 * (Stage 2 Blueprint & Glitch Hitlist — prevents camera drag from locking virtual joystick).
 *
 * Combat bindings (Plan 6):
 * - Desktop: LMB hold fires (+ vertical drag nudges pitch while locked), RMB or Q toggles
 *   Camera-Only Lock, R reloads Grease Gun, E monolith, F gather/speak.
 * - Mobile: Right-thumb FIRE (with vertical elevation swipe), LOCK toggle, RELOAD, plus
 *   horizontal swipe across open canvas while locked to cycle targets left/right.
 */

export interface InputCallbacks {
  onMonolithInteract?: () => void;
  onWorldInteract?: () => void;
  onTogglePause?: () => void;
  onOrbitDelta?: (dx: number, dy: number) => void;
  onZoomDelta?: (deltaY: number) => void;
}

export const AUTO_SPRINT_RADIUS = 0.85;
export const AUTO_SPRINT_HOLD_SEC = 0.25;
export const JOYSTICK_ZONE_FRACTION = 0.4;
export const STICK_DEADZONE = 0.12;
export const WALK_BAND_THRESHOLD = 0.45;

export function isInLeftJoystickZone(clientX: number, viewportWidth: number): boolean {
  return clientX <= viewportWidth * JOYSTICK_ZONE_FRACTION;
}

/**
 * Applies a tight radial deadzone (0.12) and rescales remaining travel smoothly onto [0..1]
 * without allocating. Keeps < 0.45 cleanly in the WALK band and instant RUN/SPRINT above.
 */
export function applyRadialDeadzone(
  rawX: number,
  rawY: number,
  out: { x: number; y: number }
): number {
  const len = Math.hypot(rawX, rawY);
  if (len <= STICK_DEADZONE) {
    out.x = 0;
    out.y = 0;
    return 0;
  }
  const clamped = Math.min(1, len);
  const rescaled = (clamped - STICK_DEADZONE) / (1 - STICK_DEADZONE);
  const scale = rescaled / len;
  out.x = rawX * scale;
  out.y = rawY * scale;
  return rescaled;
}

export class InputManager {
  private readonly keys = new Set<string>();
  private orbitPointerId: number | null = null;
  private orbitPointerIsMouse = false;
  private orbitSwipeAccumX = 0;
  private orbitSwipeTriggered = false;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private mouseFireHeld = false;
  private cameraLockedHint = false;
  private freeCamActiveHint = false;

  // Virtual touch state (set cleanly by TouchControls via separate pointerIds)
  virtualMoveX = 0;
  virtualMoveY = 0;
  virtualJumpHeld = false;
  private virtualJumpQueued = false;
  private virtualDashQueued = false;
  private virtualSprintHeld = false;
  private virtualAutoSprint = false;
  private virtualAutoSprintTimer = 0;
  private virtualFireHeld = false;
  private virtualLockQueued = false;
  private virtualReloadQueued = false;
  private pendingPitchDeltaRad = 0;

  // One-shot queued edge presses consumed each fixedStep
  private dashQueued = false;
  private jumpQueued = false;
  private lockToggleQueued = false;
  private reloadQueued = false;
  private lockSwitchDir: -1 | 0 | 1 = 0;
  private creativeToggleQueued = false;
  private freeCamToggleQueued = false;
  private teleportToCamQueued = false;
  private virtualFreeCamDownHeld = false;

  private canvas: HTMLCanvasElement | null = null;
  private callbacks: InputCallbacks = {};
  private active = false;

  attach(canvas: HTMLCanvasElement, callbacks: InputCallbacks): void {
    this.canvas = canvas;
    this.callbacks = callbacks;

    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('blur', this.clearAll);
    canvas.addEventListener('pointerdown', this.handlePointerDown);
    canvas.addEventListener('contextmenu', this.handleContextMenu);
    window.addEventListener('pointermove', this.handlePointerMove);
    window.addEventListener('pointerup', this.handlePointerUp);
    window.addEventListener('pointercancel', this.clearAll);
    canvas.addEventListener('wheel', this.handleWheel, { passive: true });
  }

  detach(): void {
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('blur', this.clearAll);
    if (this.canvas) {
      this.canvas.removeEventListener('pointerdown', this.handlePointerDown);
      this.canvas.removeEventListener('contextmenu', this.handleContextMenu);
      this.canvas.removeEventListener('wheel', this.handleWheel);
    }
    window.removeEventListener('pointermove', this.handlePointerMove);
    window.removeEventListener('pointerup', this.handlePointerUp);
    window.removeEventListener('pointercancel', this.clearAll);
    this.canvas = null;
  }

  setActive(active: boolean): void {
    this.active = active;
    if (!active) {
      this.clearAll();
    }
  }

  setCameraLockedHint(locked: boolean): void {
    this.cameraLockedHint = locked;
  }

  setFreeCamActiveHint(active: boolean): void {
    this.freeCamActiveHint = active;
    if (active) {
      this.mouseFireHeld = false;
      this.virtualFireHeld = false;
      this.virtualLockQueued = false;
      this.virtualReloadQueued = false;
      this.lockToggleQueued = false;
      this.reloadQueued = false;
    }
  }

  clearAll = (): void => {
    this.keys.clear();
    this.orbitPointerId = null;
    this.orbitPointerIsMouse = false;
    this.orbitSwipeAccumX = 0;
    this.orbitSwipeTriggered = false;
    this.mouseFireHeld = false;
    this.dashQueued = false;
    this.jumpQueued = false;
    this.lockToggleQueued = false;
    this.reloadQueued = false;
    this.lockSwitchDir = 0;
    this.creativeToggleQueued = false;
    this.freeCamToggleQueued = false;
    this.teleportToCamQueued = false;
    this.virtualDashQueued = false;
    this.virtualJumpQueued = false;
    this.virtualJumpHeld = false;
    this.virtualSprintHeld = false;
    this.virtualFreeCamDownHeld = false;
    this.virtualAutoSprint = false;
    this.virtualAutoSprintTimer = 0;
    this.virtualMoveX = 0;
    this.virtualMoveY = 0;
    this.virtualFireHeld = false;
    this.virtualLockQueued = false;
    this.virtualReloadQueued = false;
    this.pendingPitchDeltaRad = 0;
  };

  setVirtualJoystick(x: number, y: number): void {
    this.virtualMoveX = Math.max(-1, Math.min(1, x));
    this.virtualMoveY = Math.max(-1, Math.min(1, y));
    if (Math.hypot(this.virtualMoveX, this.virtualMoveY) < 0.8) {
      this.virtualAutoSprint = false;
      this.virtualAutoSprintTimer = 0;
    }
  }

  /** Advances the 0.25s auto-sprint hold timer when thumb exceeds 85% joystick radius. */
  updateVirtualAutoSprint(dt: number): void {
    const mag = Math.hypot(this.virtualMoveX, this.virtualMoveY);
    if (mag >= AUTO_SPRINT_RADIUS) {
      this.virtualAutoSprintTimer += dt;
      if (this.virtualAutoSprintTimer >= AUTO_SPRINT_HOLD_SEC) {
        this.virtualAutoSprint = true;
      }
    } else if (mag < 0.8) {
      this.virtualAutoSprintTimer = 0;
      this.virtualAutoSprint = false;
    }
  }

  get autoSprintActive(): boolean {
    return this.virtualAutoSprint;
  }

  setVirtualJumpHeld(held: boolean): void {
    if (held && !this.virtualJumpHeld) {
      this.virtualJumpQueued = true;
    }
    this.virtualJumpHeld = held;
  }

  triggerVirtualDash(): void {
    this.virtualDashQueued = true;
    this.virtualSprintHeld = true;
    this.virtualFreeCamDownHeld = true;
  }

  releaseVirtualDash(): void {
    this.virtualSprintHeld = false;
    this.virtualFreeCamDownHeld = false;
  }

  setVirtualFireActive(held: boolean, pitchDeltaRad = 0): void {
    this.virtualFireHeld = held;
    if (pitchDeltaRad !== 0) {
      this.pendingPitchDeltaRad += pitchDeltaRad;
    }
  }

  triggerVirtualLock(): void {
    this.virtualLockQueued = true;
  }

  triggerVirtualReload(): void {
    this.virtualReloadQueued = true;
  }

  triggerSwipeTargetSwitch(dir: -1 | 1): void {
    this.lockSwitchDir = dir;
  }

  consumeJumpPressed(): boolean {
    const out = this.jumpQueued || this.virtualJumpQueued;
    this.jumpQueued = false;
    this.virtualJumpQueued = false;
    return out;
  }

  consumeDashPressed(): boolean {
    const out = this.dashQueued || this.virtualDashQueued;
    this.dashQueued = false;
    this.virtualDashQueued = false;
    return out;
  }

  consumeLockTogglePressed(): boolean {
    const out = this.lockToggleQueued || this.virtualLockQueued;
    this.lockToggleQueued = false;
    this.virtualLockQueued = false;
    return out;
  }

  consumeReloadPressed(): boolean {
    const out = this.reloadQueued || this.virtualReloadQueued;
    this.reloadQueued = false;
    this.virtualReloadQueued = false;
    return out;
  }

  consumeLockSwitchDir(): -1 | 0 | 1 {
    const d = this.lockSwitchDir;
    this.lockSwitchDir = 0;
    return d;
  }

  consumeManualPitchDeltaRad(): number {
    const p = this.pendingPitchDeltaRad;
    this.pendingPitchDeltaRad = 0;
    return p;
  }

  consumeCreativeTogglePressed(): boolean {
    const out = this.creativeToggleQueued;
    this.creativeToggleQueued = false;
    return out;
  }

  consumeFreeCamTogglePressed(): boolean {
    const out = this.freeCamToggleQueued;
    this.freeCamToggleQueued = false;
    return out;
  }

  consumeTeleportToCamPressed(): boolean {
    const out = this.teleportToCamQueued;
    this.teleportToCamQueued = false;
    return out;
  }

  get freeCamVerticalAxis(): number {
    const up =
      this.keys.has('Space') ||
      this.keys.has('KeyE') ||
      this.virtualJumpHeld;
    const down =
      this.keys.has('ControlLeft') ||
      this.keys.has('ControlRight') ||
      this.keys.has('KeyQ') ||
      this.virtualFreeCamDownHeld;
    return (up ? 1 : 0) - (down ? 1 : 0);
  }

  get freeCamBoostHeld(): boolean {
    return this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');
  }

  get fireHeld(): boolean {
    if (this.freeCamActiveHint) return false;
    return this.mouseFireHeld || this.virtualFireHeld;
  }

  get jumpHeld(): boolean {
    return this.keys.has('Space') || this.virtualJumpHeld;
  }

  get dashHeld(): boolean {
    return (
      this.keys.has('ShiftLeft') ||
      this.keys.has('ShiftRight') ||
      this.virtualSprintHeld
    );
  }

  get sprintHeld(): boolean {
    return (
      this.keys.has('ShiftLeft') ||
      this.keys.has('ShiftRight') ||
      this.virtualSprintHeld ||
      this.virtualAutoSprint
    );
  }

  readRawMoveAxes(out: { x: number; y: number }): void {
    let x = this.virtualMoveX;
    let y = this.virtualMoveY;
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) x -= 1;
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) x += 1;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) y -= 1;
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) y += 1;
    applyRadialDeadzone(x, y, out);
  }

  private handleContextMenu = (e: MouseEvent): void => {
    if (this.active) {
      e.preventDefault();
    }
  };

  private handleKeyDown = (e: KeyboardEvent): void => {
    if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(e.code)) {
      e.preventDefault();
    }
    if (e.code === 'Escape' && !e.repeat) {
      this.callbacks.onTogglePause?.();
      return;
    }
    if (!this.active) return;

    if (!e.repeat) {
      if (e.code === 'F9') {
        e.preventDefault();
        this.creativeToggleQueued = true;
        return;
      }
      if (e.code === 'F8' || e.code === 'KeyC') {
        this.freeCamToggleQueued = true;
        return;
      }
      if (e.code === 'KeyT') {
        this.teleportToCamQueued = true;
        return;
      }
      if (this.freeCamActiveHint) {
        // In FREE cam, Space/E/Q/Shift/Ctrl drive flight instead of gameplay actions
        this.keys.add(e.code);
        return;
      }
      if (e.code === 'Space') this.jumpQueued = true;
      if (e.code === 'ShiftLeft' || e.code === 'ShiftRight') this.dashQueued = true;
      if (e.code === 'KeyE') this.callbacks.onMonolithInteract?.();
      if (e.code === 'KeyF') this.callbacks.onWorldInteract?.();
      if (e.code === 'KeyQ') this.lockToggleQueued = true;
      if (e.code === 'KeyR') this.reloadQueued = true;
    }
    this.keys.add(e.code);
  };

  private handleKeyUp = (e: KeyboardEvent): void => {
    this.keys.delete(e.code);
  };

  private handlePointerDown = (e: PointerEvent): void => {
    if (!this.active) return;
    if (!this.freeCamActiveHint) {
      if (e.pointerType !== 'touch' && e.button === 2) {
        e.preventDefault();
        this.lockToggleQueued = true;
        return;
      }
      if (e.pointerType !== 'touch' && e.button === 0) {
        this.mouseFireHeld = true;
      }
    }
    if (this.orbitPointerId !== null) return;
    // Claim strictly this pointerId for camera orbit / locked swipe (isolated from TouchControls)
    this.orbitPointerId = e.pointerId;
    this.orbitPointerIsMouse = e.pointerType !== 'touch';
    this.orbitSwipeAccumX = 0;
    this.orbitSwipeTriggered = false;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;
  };

  private handlePointerMove = (e: PointerEvent): void => {
    if (!this.active || e.pointerId !== this.orbitPointerId) return;
    const dx = e.clientX - this.lastPointerX;
    const dy = e.clientY - this.lastPointerY;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;

    if (!this.freeCamActiveHint && this.cameraLockedHint) {
      // Horizontal open-canvas swipe while locked cycles target left/right; vertical drag adjusts barrel elevation
      if (!this.orbitSwipeTriggered) {
        this.orbitSwipeAccumX += dx;
        if (Math.abs(this.orbitSwipeAccumX) >= 48) {
          this.lockSwitchDir = this.orbitSwipeAccumX > 0 ? 1 : -1;
          this.orbitSwipeTriggered = true;
        }
      }
      if (this.mouseFireHeld || !this.orbitPointerIsMouse) {
        this.pendingPitchDeltaRad += -dy * 0.0032;
      }
      return;
    }

    if (!this.freeCamActiveHint && this.orbitPointerIsMouse && this.mouseFireHeld) {
      this.pendingPitchDeltaRad += -dy * 0.0018;
    }
    this.callbacks.onOrbitDelta?.(dx, dy);
  };

  private handlePointerUp = (e: PointerEvent): void => {
    if (e.pointerType !== 'touch' && e.button === 0) {
      this.mouseFireHeld = false;
    }
    if (e.pointerId === this.orbitPointerId) {
      this.orbitPointerId = null;
      this.orbitPointerIsMouse = false;
    }
  };

  private handleWheel = (e: WheelEvent): void => {
    if (!this.active) return;
    this.callbacks.onZoomDelta?.(e.deltaY);
  };
}
