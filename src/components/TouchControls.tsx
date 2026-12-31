import React, { useEffect, useRef, useState } from 'react';
import type { PlayerState, WorldPromptState } from '../core/BabylTypes';

interface TouchControlsProps {
  playerState: PlayerState;
  dashReady: boolean;
  nearInteractable: boolean;
  worldPrompt: WorldPromptState | null;
  magazine: number;
  magazineSize: number;
  reloading: boolean;
  locked: boolean;
  combatActive: boolean;
  leftThumbFireMirror: boolean;
  freeCam?: boolean;
  onJoystick: (x: number, y: number) => void;
  onDash: (active: boolean) => void;
  onJumpGlide: (held: boolean) => void;
  onInteract: () => void;
  onFire: (held: boolean, pitchDeltaRad?: number) => void;
  onLockToggle: () => void;
  onReload: () => void;
}

const JOY_RADIUS = 44;

/**
 * Isolated multi-touch mobile controls:
 * - Left 40% zone dynamically anchors the joystick center at thumb-down coordinates.
 * - Right cluster preserves identical bottom-right DASH/SLIDE & JUMP/GLIDE coordinates
 *   while layering FIRE (68px + vertical elevation drag), LOCK (46px), and 30-rd gauge.
 * - Optional Left-Thumb Fire Mirror adds a mirrored thumb FIRE pad above the left stick.
 */
export const TouchControls: React.FC<TouchControlsProps> = ({
  playerState,
  dashReady,
  nearInteractable,
  worldPrompt,
  magazine,
  magazineSize,
  reloading,
  locked,
  combatActive,
  leftThumbFireMirror,
  freeCam = false,
  onJoystick,
  onDash,
  onJumpGlide,
  onInteract,
  onFire,
  onLockToggle,
  onReload,
}) => {
  const joyPointerIdRef = useRef<number | null>(null);
  const joyOriginRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const dashPointerIdRef = useRef<number | null>(null);
  const jumpPointerIdRef = useRef<number | null>(null);
  const firePointerIdRef = useRef<number | null>(null);
  const fireLastYRef = useRef<number>(0);
  const mirrorFirePointerIdRef = useRef<number | null>(null);
  const mirrorFireLastYRef = useRef<number>(0);

  const [joy, setJoy] = useState<{
    active: boolean;
    anchorX: number;
    anchorY: number;
    knobX: number;
    knobY: number;
    sprintZone: boolean;
  }>({
    active: false,
    anchorX: 0,
    anchorY: 0,
    knobX: 0,
    knobY: 0,
    sprintZone: false,
  });
  const [dashHeld, setDashHeld] = useState(false);
  const [jumpHeld, setJumpHeld] = useState(false);
  const [fireHeld, setFireHeld] = useState(false);
  const [mirrorFireHeld, setMirrorFireHeld] = useState(false);

  const onJoystickRef = useRef(onJoystick);
  const onDashRef = useRef(onDash);
  const onJumpGlideRef = useRef(onJumpGlide);
  const onFireRef = useRef(onFire);
  onJoystickRef.current = onJoystick;
  onDashRef.current = onDash;
  onJumpGlideRef.current = onJumpGlide;
  onFireRef.current = onFire;

  useEffect(() => {
    const clearStuckTouch = () => {
      if (joyPointerIdRef.current !== null) {
        joyPointerIdRef.current = null;
        setJoy((prev) => ({
          ...prev,
          active: false,
          knobX: 0,
          knobY: 0,
          sprintZone: false,
        }));
        onJoystickRef.current(0, 0);
      }
      if (dashPointerIdRef.current !== null) {
        dashPointerIdRef.current = null;
        setDashHeld(false);
        onDashRef.current(false);
      }
      if (jumpPointerIdRef.current !== null) {
        jumpPointerIdRef.current = null;
        setJumpHeld(false);
        onJumpGlideRef.current(false);
      }
      if (firePointerIdRef.current !== null) {
        firePointerIdRef.current = null;
        setFireHeld(false);
        onFireRef.current(false, 0);
      }
      if (mirrorFirePointerIdRef.current !== null) {
        mirrorFirePointerIdRef.current = null;
        setMirrorFireHeld(false);
        onFireRef.current(false, 0);
      }
    };
    const onVisChange = () => {
      if (document.hidden) clearStuckTouch();
    };
    window.addEventListener('blur', clearStuckTouch);
    window.addEventListener('pointercancel', clearStuckTouch);
    document.addEventListener('visibilitychange', onVisChange);
    return () => {
      window.removeEventListener('blur', clearStuckTouch);
      window.removeEventListener('pointercancel', clearStuckTouch);
      document.removeEventListener('visibilitychange', onVisChange);
    };
  }, []);

  const airborne = playerState === 'JUMP' || playerState === 'FALL' || playerState === 'GLIDE';
  const interactBlocked = freeCam || airborne || playerState === 'MANTLE';
  const jumpLabel = freeCam ? 'UP' : airborne ? 'Glide' : 'Jump';
  const dashLabel = freeCam
    ? 'DOWN'
    : playerState === 'SKIM'
      ? 'Skim'
      : playerState === 'SLIDE'
        ? 'Slide'
        : 'Dash';
  const interactLabel = !interactBlocked
    ? worldPrompt?.label ?? (nearInteractable ? 'Shift Sun' : null)
    : null;
  const magRatio = magazineSize > 0 ? Math.max(0, Math.min(1, magazine / magazineSize)) : 0;
  const lowAmmo = magazine < 6;

  const updateFromPointer = (clientX: number, clientY: number) => {
    const origin = joyOriginRef.current;
    let dx = clientX - origin.x;
    let dy = clientY - origin.y;
    const rawDist = Math.hypot(dx, dy);
    if (rawDist > JOY_RADIUS) {
      dx = (dx / rawDist) * JOY_RADIUS;
      dy = (dy / rawDist) * JOY_RADIUS;
    }
    const normX = dx / JOY_RADIUS;
    const normY = dy / JOY_RADIUS;
    const sprintZone = Math.hypot(normX, normY) >= 0.85;
    setJoy({
      active: true,
      anchorX: origin.x,
      anchorY: origin.y,
      knobX: dx,
      knobY: dy,
      sprintZone,
    });
    onJoystick(normX, normY);
  };

  const handleJoyDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    if (joyPointerIdRef.current !== null) return;
    joyPointerIdRef.current = e.pointerId;
    joyOriginRef.current = { x: e.clientX, y: e.clientY };
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore synthetic events
    }
    setJoy({
      active: true,
      anchorX: e.clientX,
      anchorY: e.clientY,
      knobX: 0,
      knobY: 0,
      sprintZone: false,
    });
    onJoystick(0, 0);
  };

  const handleJoyMove = (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    if (joyPointerIdRef.current !== e.pointerId) return;
    updateFromPointer(e.clientX, e.clientY);
  };

  const handleJoyUp = (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    if (joyPointerIdRef.current !== e.pointerId) return;
    joyPointerIdRef.current = null;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    setJoy((prev) => ({
      ...prev,
      active: false,
      knobX: 0,
      knobY: 0,
      sprintZone: false,
    }));
    onJoystick(0, 0);
  };

  const handleDashDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (dashPointerIdRef.current !== null) return;
    dashPointerIdRef.current = e.pointerId;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    setDashHeld(true);
    onDash(true);
  };

  const handleDashUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (dashPointerIdRef.current !== e.pointerId) return;
    dashPointerIdRef.current = null;
    setDashHeld(false);
    onDash(false);
  };

  const handleJumpDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (jumpPointerIdRef.current !== null) return;
    jumpPointerIdRef.current = e.pointerId;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    setJumpHeld(true);
    onJumpGlide(true);
  };

  const handleJumpUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (jumpPointerIdRef.current !== e.pointerId) return;
    jumpPointerIdRef.current = null;
    setJumpHeld(false);
    onJumpGlide(false);
  };

  const handleFireDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (firePointerIdRef.current !== null) return;
    firePointerIdRef.current = e.pointerId;
    fireLastYRef.current = e.clientY;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    setFireHeld(true);
    onFire(true, 0);
  };

  const handleFireMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (firePointerIdRef.current !== e.pointerId) return;
    const dy = e.clientY - fireLastYRef.current;
    fireLastYRef.current = e.clientY;
    if (Math.abs(dy) > 0.5) {
      onFire(true, -dy * 0.0045);
    }
  };

  const handleFireUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (firePointerIdRef.current !== e.pointerId) return;
    firePointerIdRef.current = null;
    setFireHeld(false);
    onFire(false, 0);
  };

  const handleMirrorFireDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (mirrorFirePointerIdRef.current !== null) return;
    mirrorFirePointerIdRef.current = e.pointerId;
    mirrorFireLastYRef.current = e.clientY;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    setMirrorFireHeld(true);
    onFire(true, 0);
  };

  const handleMirrorFireMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (mirrorFirePointerIdRef.current !== e.pointerId) return;
    const dy = e.clientY - mirrorFireLastYRef.current;
    mirrorFireLastYRef.current = e.clientY;
    if (Math.abs(dy) > 0.5) {
      onFire(true, -dy * 0.0045);
    }
  };

  const handleMirrorFireUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (mirrorFirePointerIdRef.current !== e.pointerId) return;
    mirrorFirePointerIdRef.current = null;
    setMirrorFireHeld(false);
    onFire(false, 0);
  };

  return (
    <div className="pointer-events-none fixed inset-0 z-20 lg:hidden" aria-label="Touch controls">
      {/* Left 40% dynamic thumb joystick capture zone (leaves top-left HUD clear) */}
      <div
        role="application"
        aria-label="Movement joystick"
        onPointerDown={handleJoyDown}
        onPointerMove={handleJoyMove}
        onPointerUp={handleJoyUp}
        onPointerCancel={handleJoyUp}
        className="pointer-events-auto fixed bottom-0 left-0 w-[40vw] touch-none"
        style={{
          top: 'max(4.5rem, calc(env(safe-area-inset-top) + 3.5rem))',
        }}
      />

      {/* Optional Left-Thumb Fire Mirror pad above movement anchor */}
      {!freeCam && leftThumbFireMirror && (
        <button
          type="button"
          tabIndex={-1}
          aria-label="Fire mirror"
          aria-pressed={mirrorFireHeld}
          onPointerDown={handleMirrorFireDown}
          onPointerMove={handleMirrorFireMove}
          onPointerUp={handleMirrorFireUp}
          onPointerCancel={handleMirrorFireUp}
          className="pointer-events-auto fixed flex h-[60px] w-[60px] touch-none items-center justify-center border text-xs font-medium tracking-wider uppercase transition-colors duration-150"
          style={{
            left: 'max(1.25rem, env(safe-area-inset-left))',
            bottom: 'calc(max(1.5rem, env(safe-area-inset-bottom)) + 8.25rem)',
            borderColor: mirrorFireHeld ? '#DCD8D0' : '#8C3B2B',
            backgroundColor: mirrorFireHeld ? 'rgba(140, 59, 43, 0.94)' : 'rgba(20, 23, 29, 0.86)',
            color: '#DCD8D0',
          }}
        >
          Fire
        </button>
      )}

      {/* Faint idle anchor ring — discoverable hint before thumb touches down */}
      {!joy.active && (
        <div
          aria-hidden="true"
          className="pointer-events-none fixed flex h-28 w-28 items-center justify-center rounded-full border border-[#14171D]/30 bg-[#DCD8D0]/20"
          style={{
            left: 'max(1.25rem, env(safe-area-inset-left))',
            bottom: 'max(1.5rem, env(safe-area-inset-bottom))',
            boxShadow: 'inset 0 0 0 1px rgba(220,216,208,0.18)',
          }}
        >
          <div className="h-11 w-11 rounded-full border border-[#DCD8D0]/55 bg-[#14171D]/38" />
        </div>
      )}

      {/* Active dynamically anchored joystick centered precisely at pointerdown */}
      {joy.active && (
        <div
          aria-hidden="true"
          className="pointer-events-none fixed flex h-28 w-28 items-center justify-center rounded-full border bg-[#DCD8D0]/34"
          style={{
            left: joy.anchorX,
            top: joy.anchorY,
            transform: 'translate(-50%, -50%)',
            borderColor:
              joy.sprintZone || playerState === 'SPRINT'
                ? '#8C3B2B'
                : 'rgba(20, 23, 29, 0.56)',
            boxShadow:
              joy.sprintZone || playerState === 'SPRINT'
                ? 'inset 0 0 0 1px rgba(140,59,43,0.45)'
                : 'inset 0 0 0 1px rgba(220,216,208,0.28)',
          }}
        >
          <div
            className="h-12 w-12 rounded-full border border-[#DCD8D0]/90"
            style={{
              backgroundColor: 'rgba(20, 23, 29, 0.92)',
              transform: `translate3d(${joy.knobX}px, ${joy.knobY}px, 0)`,
            }}
          />
        </div>
      )}

      {/* Right thumb contextual actions: Interact, Combat (Lock / Fire / 30-rd gauge), Dash/Slide, Jump/Glide */}
      <div
        className="pointer-events-auto fixed flex flex-col items-end gap-2.5"
        style={{
          right: 'max(1.25rem, env(safe-area-inset-right))',
          bottom: 'max(1.5rem, env(safe-area-inset-bottom))',
        }}
      >
        {interactLabel && (
          <button
            type="button"
            tabIndex={-1}
            data-testid="mobile-interact-pill"
            aria-label={interactLabel}
            onPointerDown={(e) => {
              e.stopPropagation();
              onInteract();
            }}
            onPointerUp={(e) => {
              e.stopPropagation();
            }}
            onPointerCancel={(e) => {
              e.stopPropagation();
            }}
            className="flex h-11 touch-none items-center justify-center border border-[#8C3B2B] bg-[#8C3B2B]/92 px-4 text-xs font-medium tracking-wider text-[#DCD8D0] uppercase whitespace-nowrap"
          >
            {interactLabel}
          </button>
        )}

        {/* Right-thumb Combat Row (LOCK + 30-rd Stick Mag Reload + FIRE 68px; hidden in FREE cam) */}
        {!freeCam && (
        <div className="flex items-end gap-2.5">
          <div className="flex flex-col items-end gap-1.5">
            <button
              type="button"
              tabIndex={-1}
              data-testid="mobile-lock-btn"
              aria-label={locked ? 'Unlock camera target' : 'Lock camera target'}
              aria-pressed={locked}
              onPointerDown={(e) => {
                e.stopPropagation();
                onLockToggle();
              }}
              onPointerUp={(e) => e.stopPropagation()}
              onPointerCancel={(e) => e.stopPropagation()}
              className="flex h-[46px] min-w-[46px] touch-none items-center justify-center border px-2.5 text-[11px] font-medium tracking-wider uppercase transition-colors duration-150"
              style={{
                borderColor: locked ? '#8C3B2B' : 'rgba(20, 23, 29, 0.55)',
                backgroundColor: locked ? 'rgba(140, 59, 43, 0.92)' : 'rgba(220, 216, 208, 0.84)',
                color: locked ? '#DCD8D0' : '#14171D',
              }}
            >
              Lock
            </button>
            {(combatActive || magazine < magazineSize || reloading) && (
              <button
                type="button"
                tabIndex={-1}
                data-testid="mobile-reload-btn"
                aria-label="Reload Grease Gun"
                onPointerDown={(e) => {
                  e.stopPropagation();
                  onReload();
                }}
                onPointerUp={(e) => e.stopPropagation()}
                onPointerCancel={(e) => e.stopPropagation()}
                className="font-mono-tabular flex h-8 min-w-[46px] touch-none flex-col items-center justify-center gap-0.5 border border-[#14171D]/60 bg-[#14171D]/88 px-2 text-[10px] tracking-wider text-[#DCD8D0] uppercase"
              >
                <span>{reloading ? 'Rld' : magazine}</span>
                <span className="h-1 w-full bg-[#323842]">
                  <span
                    className="block h-full transition-all duration-75"
                    style={{
                      width: `${Math.round(magRatio * 100)}%`,
                      backgroundColor: lowAmmo || reloading ? '#8C3B2B' : '#E2DDD2',
                    }}
                  />
                </span>
              </button>
            )}
          </div>

          <button
            type="button"
            tabIndex={-1}
            data-testid="mobile-fire-btn"
            aria-label="Fire Grease Gun"
            aria-pressed={fireHeld}
            onPointerDown={handleFireDown}
            onPointerMove={handleFireMove}
            onPointerUp={handleFireUp}
            onPointerCancel={handleFireUp}
            className="flex h-[68px] w-[68px] touch-none flex-col items-center justify-center border text-xs font-medium tracking-wider uppercase transition-colors duration-150"
            style={{
              borderColor: fireHeld ? '#DCD8D0' : '#8C3B2B',
              backgroundColor: fireHeld ? 'rgba(140, 59, 43, 0.94)' : 'rgba(20, 23, 29, 0.88)',
              color: '#DCD8D0',
            }}
          >
            <span>Fire</span>
            <span className="font-mono-tabular text-[10px] text-[#9AA1A6]">{magazine}</span>
          </button>
        </div>
        )}

        {/* Bottom-right identical locomotion coordinates: Dash/Slide (or DOWN) + Jump/Glide (or UP) */}
        <div className="flex items-end gap-3">
          <button
            type="button"
            tabIndex={-1}
            aria-label={dashLabel}
            aria-pressed={dashHeld}
            onPointerDown={handleDashDown}
            onPointerUp={handleDashUp}
            onPointerCancel={handleDashUp}
            className="flex h-12 min-w-[68px] touch-none items-center justify-center border px-4 text-xs font-medium tracking-wider uppercase transition-colors duration-150 whitespace-nowrap"
            style={{
              opacity: dashReady || dashHeld || playerState === 'SKIM' || playerState === 'SLIDE' ? 1 : 0.55,
              borderColor:
                playerState === 'SKIM' || playerState === 'SLIDE'
                  ? '#8C3B2B'
                  : dashHeld
                  ? '#DCD8D0'
                  : 'rgba(20, 23, 29, 0.52)',
              backgroundColor: dashHeld
                ? 'rgba(20, 23, 29, 0.94)'
                : 'rgba(220, 216, 208, 0.84)',
              color: dashHeld ? '#DCD8D0' : '#14171D',
            }}
          >
            {dashLabel}
          </button>
          <button
            type="button"
            tabIndex={-1}
            aria-label={jumpLabel}
            onPointerDown={handleJumpDown}
            onPointerUp={handleJumpUp}
            onPointerCancel={handleJumpUp}
            className="flex h-16 w-16 touch-none items-center justify-center border text-xs font-medium tracking-wider uppercase transition-colors duration-150 whitespace-nowrap"
            style={{
              borderColor:
                playerState === 'GLIDE'
                  ? '#8C3B2B'
                  : jumpHeld
                  ? '#DCD8D0'
                  : 'rgba(20, 23, 29, 0.65)',
              backgroundColor: jumpHeld
                ? 'rgba(220, 216, 208, 0.96)'
                : 'rgba(20, 23, 29, 0.88)',
              color: jumpHeld ? '#14171D' : '#DCD8D0',
            }}
          >
            {jumpLabel}
          </button>
        </div>
      </div>
    </div>
  );
};
