import { useCallback, useEffect, useRef, useState } from 'react';
import { Pause, RotateCcw } from 'lucide-react';
import { BabylEngine } from './core/Engine';
import type { EngineHudSnapshot, GameMode } from './core/BabylTypes';
import { TouchControls } from './components/TouchControls';
import { PaperHorizonVeil } from './components/PaperHorizonVeil';
import { PauseDrawer } from './components/PauseDrawer';
import { FREE_CAM_SPEED_LABELS, type DebugMobType, type FreeCamSpeedTier } from './core/DebugState';
import type { BendDebugBehavior } from './gameplay/BendDomainManager';

const STAMINA_RADIUS = 17;
const STAMINA_CIRCUMFERENCE = 2 * Math.PI * STAMINA_RADIUS;

const INITIAL_HUD: EngineHudSnapshot = {
  distanceToLandmark: 260,
  landmarkKind: 'doorway',
  landmarkBearingDeg: 0,
  trackingQuestTarget: false,
  worldX: 0,
  worldZ: 0,
  altitude: 0,
  chunksLoaded: 0,
  chunksTarget: 25,
  chunksVisible: 0,
  originShifts: 0,
  playerState: 'IDLE',
  stamina: 100,
  dashReady: true,
  nearInteractable: false,
  worldPrompt: null,
  inventory: { salt: 0, resin: 0, shards: 0 },
  hasCollectedAny: false,
  subtitle: null,
  activeQuest: null,
  completedQuestCount: 0,
  carryingRelic: false,
  rewards: { fogLiftLevel: 0, beaconsLit: false, glideBoostLevel: 0 },
  sunPhase: 0,
  sunStopLabel: 'Chalk Haze',
  fps: 60,
  targetFps: 60,
  dprCap: 1.25,
  contextLost: false,
  planarActive: false,
  hdrActive: false,
  audioMuted: false,
  activeAnomaly: 'none',
  worldSeed: 0,
  worldSeedLabel: '00000000',
  magazine: 30,
  magazineSize: 30,
  reserve: 999,
  reloading: false,
  fractureLevel: 0,
  unravelActive: false,
  combatStanceActive: false,
  lockedTargetKind: 'none',
  leftThumbFireMirror: false,
  debugEnabled: false,
  freeCam: false,
  freeCamSpeedTier: 0,
  godMode: false,
  freezeWorldAI: false,
};

const LEFT_THUMB_FIRE_STORAGE_KEY = 'babyl_left_thumb_fire';

function readInitialLeftThumbFire(): boolean {
  try {
    return window.localStorage.getItem(LEFT_THUMB_FIRE_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

function isAutostartEnabled(): boolean {
  if (typeof window !== 'undefined') {
    const params = new URLSearchParams(window.location.search);
    return params.get('autostart') === '1';
  }
  return false;
}

function getInitialMode(): GameMode {
  return isAutostartEnabled() ? 'playing' : 'title';
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<BabylEngine | null>(null);

  // Direct 60Hz DOM refs for diegetic radial stamina arc & combat reticles (zero React reconciliation)
  const staminaGroupRef = useRef<HTMLDivElement | null>(null);
  const staminaArcRef = useRef<SVGCircleElement | null>(null);
  const reticleGroupRef = useRef<HTMLDivElement | null>(null);
  const reticleInnerRef = useRef<HTMLDivElement | null>(null);
  const lockBracketRef = useRef<HTMLDivElement | null>(null);
  const lockDistRef = useRef<HTMLSpanElement | null>(null);
  const maskShardRef = useRef<HTMLDivElement | null>(null);
  const maskShardHitsRef = useRef<HTMLSpanElement | null>(null);
  const unravelFrameRef = useRef<HTMLDivElement | null>(null);
  const unravelTLRef = useRef<HTMLDivElement | null>(null);
  const unravelTRRef = useRef<HTMLDivElement | null>(null);
  const unravelBLRef = useRef<HTMLDivElement | null>(null);
  const unravelBRRef = useRef<HTMLDivElement | null>(null);

  const [mode, setMode] = useState<GameMode>(getInitialMode);
  const [showVeil, setShowVeil] = useState<boolean>(() => !isAutostartEnabled());
  const [hud, setHud] = useState<EngineHudSnapshot>(() => ({
    ...INITIAL_HUD,
    leftThumbFireMirror: readInitialLeftThumbFire(),
  }));
  const [leftThumbFireMirror, setLeftThumbFireMirror] = useState<boolean>(readInitialLeftThumbFire);
  const [devPanelOpen, setDevPanelOpen] = useState(false);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [contextLost, setContextLost] = useState(false);

  useEffect(() => {
    if (!hud.debugEnabled && devPanelOpen) {
      setDevPanelOpen(false);
    }
  }, [hud.debugEnabled, devPanelOpen]);

  const modeRef = useRef<GameMode>(mode);
  modeRef.current = mode;
  const showVeilRef = useRef<boolean>(showVeil);
  showVeilRef.current = showVeil;

  useEffect(() => {
    document.body.dataset.state = mode;
  }, [mode]);

  useEffect(() => {
    document.body.dataset.anomaly = hud.activeAnomaly;
  }, [hud.activeAnomaly]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    try {
      const engine = new BabylEngine(canvas, {
        onHudUpdate: (snapshot) => {
          setHud(snapshot);
        },
        onStaminaFrame: (proj) => {
          const group = staminaGroupRef.current;
          const arc = staminaArcRef.current;
          if (!group || !arc) return;
          if (!proj.visible) {
            group.style.opacity = '0';
            return;
          }
          group.style.opacity = '1';
          group.style.transform = `translate3d(${proj.screenX}px, ${proj.screenY}px, 0) translate(-50%, -50%)`;
          arc.style.strokeDashoffset = String(STAMINA_CIRCUMFERENCE * (1 - proj.ratio));
          arc.style.stroke = proj.critical ? '#8C3B2B' : '#DCD8D0';
        },
        onCombatFrame: (frame) => {
          const ret = reticleGroupRef.current;
          const retIn = reticleInnerRef.current;
          if (ret && retIn) {
            if (!frame.reticleVisible) {
              ret.style.opacity = '0';
            } else {
              ret.style.opacity = '1';
              ret.style.transform = `translate3d(${frame.reticleX}px, ${frame.reticleY}px, 0) translate(-50%, -50%)`;
              const flash = frame.reticleHitFlash > 0.05 || frame.reticleWeakPoint;
              retIn.style.borderColor = flash ? '#8C3B2B' : 'rgba(226, 221, 210, 0.85)';
              retIn.style.transform = flash ? 'scale(1.18)' : 'scale(1)';
            }
          }

          const brk = lockBracketRef.current;
          const brkDist = lockDistRef.current;
          if (brk) {
            if (!frame.lockVisible) {
              brk.style.opacity = '0';
            } else {
              brk.style.opacity = '1';
              brk.style.transform = `translate3d(${frame.lockX}px, ${frame.lockY}px, 0) translate(-50%, -50%)`;
              if (brkDist) {
                brkDist.textContent = `${Math.round(frame.lockDistance)}m`;
              }
            }
          }

          const shard = maskShardRef.current;
          const shardHits = maskShardHitsRef.current;
          if (shard) {
            if (!frame.maskShardVisible) {
              shard.style.opacity = '0';
            } else {
              shard.style.opacity = '1';
              shard.style.transform = `translate3d(${frame.maskShardX}px, ${frame.maskShardY}px, 0) translate(-50%, -50%)`;
              if (shardHits) {
                shardHits.textContent = String(Math.max(0, 2 - frame.maskShardHits));
              }
            }
          }

          const unrav = unravelFrameRef.current;
          if (unrav) {
            if (!frame.unravelActive) {
              unrav.style.opacity = '0';
            } else {
              unrav.style.opacity = '1';
              const elapsedNorm = Math.max(0, Math.min(1, 1 - frame.unravelProgress));
              const insetPx = elapsedNorm * 56;
              if (unravelTLRef.current) {
                unravelTLRef.current.style.transform = `translate3d(${insetPx}px, ${insetPx}px, 0)`;
              }
              if (unravelTRRef.current) {
                unravelTRRef.current.style.transform = `translate3d(${-insetPx}px, ${insetPx}px, 0)`;
              }
              if (unravelBLRef.current) {
                unravelBLRef.current.style.transform = `translate3d(${insetPx}px, ${-insetPx}px, 0)`;
              }
              if (unravelBRRef.current) {
                unravelBRRef.current.style.transform = `translate3d(${-insetPx}px, ${-insetPx}px, 0)`;
              }
            }
          }
        },
        onContextLost: (lost) => {
          setContextLost(lost);
        },
      });
      engineRef.current = engine;
      engine.setLeftThumbFireMirror(readInitialLeftThumbFire());
      if (modeRef.current === 'playing') {
        engine.setMode('playing');
      }
      setWebglError(null);
    } catch (err) {
      setWebglError(err instanceof Error ? err.message : 'Unable to initialize WebGL 2.');
    }

    return () => {
      engineRef.current?.destroy();
      engineRef.current = null;
    };
  }, []);

  const transitionMode = useCallback((next: GameMode) => {
    modeRef.current = next;
    setMode(next);
    document.body.dataset.state = next;
    engineRef.current?.setMode(next);
    if (next === 'playing') {
      if (document.activeElement instanceof HTMLElement) {
        document.activeElement.blur();
      }
      canvasRef.current?.focus();
    }
  }, []);

  const requestAppFullscreen = useCallback(() => {
    try {
      const doc = document as Document & { webkitFullscreenElement?: Element | null };
      if (doc.fullscreenElement || doc.webkitFullscreenElement) return;
      const el = document.documentElement as HTMLElement & {
        webkitRequestFullscreen?: () => Promise<void> | void;
      };
      if (typeof el.requestFullscreen === 'function') {
        const res = el.requestFullscreen({ navigationUI: 'hide' });
        if (res && typeof res.catch === 'function') {
          res.catch(() => {
            // Silently ignore if iframe permissions or browser policy block fullscreen
          });
        }
      } else if (typeof el.webkitRequestFullscreen === 'function') {
        const res = el.webkitRequestFullscreen();
        if (res && typeof res.catch === 'function') {
          res.catch(() => {});
        }
      }
    } catch {
      // Silently ignore unsupported/blocked fullscreen requests
    }
  }, []);

  const handleVeilGesture = useCallback(() => {
    engineRef.current?.unlockAudio();
  }, []);

  const handleVeilComplete = useCallback(() => {
    setShowVeil(false);
  }, []);

  const handleStart = useCallback(() => {
    requestAppFullscreen();
    transitionMode('playing');
  }, [requestAppFullscreen, transitionMode]);

  const handleTogglePause = useCallback(() => {
    const cur = modeRef.current;
    if (cur === 'playing') {
      transitionMode('paused');
    } else if (cur === 'paused') {
      transitionMode('playing');
    }
  }, [transitionMode]);

  const handleResume = useCallback(() => {
    transitionMode('playing');
  }, [transitionMode]);

  const handleRestart = useCallback(() => {
    engineRef.current?.resetPlayerToSpawn();
    transitionMode('playing');
  }, [transitionMode]);

  const handleTravelNearest = useCallback(() => {
    engineRef.current?.teleportNearestLandmark();
    transitionMode('playing');
  }, [transitionMode]);

  const handleNewWorld = useCallback(() => {
    engineRef.current?.regenerateWorld();
    transitionMode('playing');
  }, [transitionMode]);

  const handleRespawn = useCallback(() => {
    engineRef.current?.respawnToSafePoint();
    transitionMode('playing');
  }, [transitionMode]);

  const handleReturnTitle = useCallback(() => {
    engineRef.current?.resetPlayerToSpawn();
    transitionMode('title');
  }, [transitionMode]);

  const handleSetSunPhase = useCallback((phase: number) => {
    engineRef.current?.setSunPhaseTarget(phase);
  }, []);

  const handleSetTargetFps = useCallback((fps: 30 | 60) => {
    engineRef.current?.setTargetFps(fps);
  }, []);

  const handleSetAudioMuted = useCallback((muted: boolean) => {
    engineRef.current?.setAudioMuted(muted);
  }, []);

  const handleSetLeftThumbFireMirror = useCallback((mirror: boolean) => {
    setLeftThumbFireMirror(mirror);
    try {
      window.localStorage.setItem(LEFT_THUMB_FIRE_STORAGE_KEY, mirror ? '1' : '0');
    } catch {
      // ignore storage failure
    }
    engineRef.current?.setLeftThumbFireMirror(mirror);
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const cur = modeRef.current;
      if (cur === 'title' && (e.code === 'Enter' || e.code === 'Space')) {
        if (showVeilRef.current) return;
        e.preventDefault();
        handleStart();
        return;
      }
      if ((e.code === 'Escape' || e.code === 'KeyP') && cur !== 'title') {
        e.preventDefault();
        handleTogglePause();
        return;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleStart, handleTogglePause]);

  const isDusk = hud.sunPhase > 0.55;
  const hudInk = isDusk ? '#DCD8D0' : '#14171D';
  const hudMutedInk = isDusk ? 'rgba(220, 216, 208, 0.85)' : 'rgba(20, 23, 29, 0.82)';
  const hudHintInk = isDusk ? 'rgba(220, 216, 208, 0.72)' : 'rgba(20, 23, 29, 0.72)';
  const hudTextShadow = isDusk
    ? '0 1px 4px rgba(0, 0, 0, 0.75)'
    : '0 1px 3px rgba(220, 216, 208, 0.78)';
  const altFormatted = `${hud.altitude.toFixed(1)}m`;

  return (
    <main className="relative h-[100dvh] w-full overflow-hidden bg-[#14171D]">
      {/* Isolated raw WebGL 2 canvas */}
      <canvas
        ref={canvasRef}
        tabIndex={0}
        data-testid="babyl-canvas"
        aria-label="who Are procedural WebGL 2 dreamspace"
        className="block h-full w-full outline-none touch-none"
      />

      {/* Diegetic radial stamina arc anchored beside player shoulder (60Hz DOM ref updates) */}
      <div
        ref={staminaGroupRef}
        aria-hidden="true"
        data-testid="stamina-arc"
        className="pointer-events-none fixed left-0 top-0 z-10 opacity-0 transition-opacity duration-150"
        style={{ willChange: 'transform, opacity' }}
      >
        <svg width="42" height="42" viewBox="0 0 42 42" className="-rotate-90">
          <circle
            cx="21"
            cy="21"
            r={STAMINA_RADIUS}
            fill="rgba(20, 23, 29, 0.45)"
            stroke="rgba(220, 216, 208, 0.25)"
            strokeWidth="3.5"
          />
          <circle
            ref={staminaArcRef}
            cx="21"
            cy="21"
            r={STAMINA_RADIUS}
            fill="none"
            stroke="#DCD8D0"
            strokeWidth="3.5"
            strokeLinecap="butt"
            strokeDasharray={STAMINA_CIRCUMFERENCE}
            strokeDashoffset={0}
          />
        </svg>
      </div>

      {/* 60Hz Aim Reticle (world-projected during combat stance) */}
      <div
        ref={reticleGroupRef}
        aria-hidden="true"
        data-testid="combat-reticle"
        className="pointer-events-none fixed left-0 top-0 z-10 opacity-0"
        style={{ willChange: 'transform, opacity' }}
      >
        <div
          ref={reticleInnerRef}
          className="relative h-5 w-5 border border-[#E2DDD2]/85 transition-transform duration-75"
        >
          <span className="absolute left-1/2 top-1/2 h-1 w-1 -translate-x-1/2 -translate-y-1/2 bg-[#E2DDD2]" />
        </div>
      </div>

      {/* 60Hz Screen-Space Camera-Lock Viewfinder Bracket */}
      <div
        ref={lockBracketRef}
        aria-hidden="true"
        data-testid="combat-lock-bracket"
        className="pointer-events-none fixed left-0 top-0 z-10 opacity-0"
        style={{ willChange: 'transform, opacity' }}
      >
        <div className="relative flex h-12 w-12 items-center justify-center">
          <span className="absolute left-0 top-0 h-2.5 w-2.5 border-l-2 border-t-2 border-[#E2DDD2]" />
          <span className="absolute right-0 top-0 h-2.5 w-2.5 border-r-2 border-t-2 border-[#E2DDD2]" />
          <span className="absolute bottom-0 left-0 h-2.5 w-2.5 border-b-2 border-l-2 border-[#8C3B2B]" />
          <span className="absolute bottom-0 right-0 h-2.5 w-2.5 border-b-2 border-r-2 border-[#8C3B2B]" />
          <span
            ref={lockDistRef}
            className="font-mono-tabular absolute -bottom-4 text-[10px] tracking-wider text-[#E2DDD2]"
            style={{ textShadow: '0 1px 3px rgba(0,0,0,0.85)' }}
          >
            0m
          </span>
        </div>
      </div>

      {/* 60Hz Dropped Mask Shard Beacon during The Unraveling */}
      <div
        ref={maskShardRef}
        aria-hidden="true"
        data-testid="mask-shard-beacon"
        className="pointer-events-none fixed left-0 top-0 z-10 opacity-0"
        style={{ willChange: 'transform, opacity' }}
      >
        <div className="flex flex-col items-center gap-0.5">
          <div className="h-4 w-4 rotate-45 border-2 border-[#8C3B2B] bg-[#E2DDD2]/85" />
          <span
            ref={maskShardHitsRef}
            className="font-mono-tabular text-[10px] font-semibold text-[#E2DDD2]"
            style={{ textShadow: '0 1px 3px rgba(0,0,0,0.9)' }}
          >
            2
          </span>
        </div>
      </div>

      {/* The Unraveling contracting perimeter ticks (zero blur, pure GPU transform) */}
      <div
        ref={unravelFrameRef}
        aria-hidden="true"
        data-testid="unravel-frame"
        className="pointer-events-none fixed inset-4 z-10 opacity-0"
        style={{ willChange: 'opacity' }}
      >
        <div
          ref={unravelTLRef}
          className="absolute left-0 top-0 h-6 w-6 border-l-2 border-t-2 border-[#8C3B2B]"
        />
        <div
          ref={unravelTRRef}
          className="absolute right-0 top-0 h-6 w-6 border-r-2 border-t-2 border-[#8C3B2B]"
        />
        <div
          ref={unravelBLRef}
          className="absolute bottom-0 left-0 h-6 w-6 border-b-2 border-l-2 border-[#8C3B2B]"
        />
        <div
          ref={unravelBRRef}
          className="absolute bottom-0 right-0 h-6 w-6 border-b-2 border-r-2 border-[#8C3B2B]"
        />
      </div>

      {/* WebGL unavailable fallback */}
      {webglError && (
        <div
          role="alert"
          className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-[#14171D] px-6 text-center text-[#DCD8D0]"
        >
          <h1 className="font-display text-2xl font-semibold tracking-tight">
            WebGL 2 Required
          </h1>
          <p className="mt-3 max-w-md text-sm text-[#9AA1A6]">{webglError}</p>
        </div>
      )}

      {/* WebGL context lost notice */}
      {contextLost && !webglError && (
        <div
          role="status"
          className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-[#14171D]/95 px-6 text-center text-[#DCD8D0]"
        >
          <h2 className="font-display text-xl font-semibold tracking-tight">
            Graphics Context Interrupted
          </h2>
          <p className="mt-2 max-w-sm text-sm text-[#9AA1A6]">
            Waiting for the WebGL 2 context to restore. Terrain chunks and foliage will reload automatically.
          </p>
        </div>
      )}

      {/* TITLE SCREEN — Live World Tour over Mirror Flats & sweeping reeds */}
      {mode === 'title' && !webglError && (
        <div
          className="pointer-events-none fixed inset-0 z-20 flex flex-col justify-between p-4 sm:p-6 md:p-10"
          style={{
            paddingTop: 'max(1.25rem, env(safe-area-inset-top))',
            paddingRight: 'max(1.25rem, env(safe-area-inset-right))',
            paddingBottom: 'max(1.25rem, env(safe-area-inset-bottom))',
            paddingLeft: 'max(1.25rem, env(safe-area-inset-left))',
          }}
        >
          <div className="flex flex-col items-start">
            <svg
              viewBox="0 0 360 72"
              className="h-auto w-[220px] sm:w-[290px] md:w-[330px]"
              role="img"
              aria-label="who Are"
              style={{
                filter: isDusk
                  ? 'drop-shadow(0 1px 4px rgba(0, 0, 0, 0.7))'
                  : 'drop-shadow(0 1px 2px rgba(220, 216, 208, 0.55))',
              }}
            >
              <path d="M4 62V10H38V62H28V20H14V62H4Z" fill={hudInk} />
              <rect x="19" y="30" width="4" height="32" fill="#8C3B2B" />
              <text
                x="56"
                y="50"
                fill={hudInk}
                fontFamily="Archivo, sans-serif"
                fontSize="50"
                fontWeight="700"
                letterSpacing="-2"
              >
                who Are
              </text>
              <line x1="56" y1="61" x2="262" y2="61" stroke={hudInk} strokeWidth="2" />
            </svg>

            <div className="pointer-events-auto mt-6 flex items-center gap-4">
              <button
                type="button"
                data-start="true"
                onClick={(e) => {
                  e.stopPropagation();
                  handleStart();
                }}
                className="min-h-[44px] cursor-pointer border px-8 py-2.5 text-sm font-medium tracking-wide transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 whitespace-nowrap"
                style={{
                  borderColor: hudInk,
                  backgroundColor: isDusk ? '#DCD8D0' : '#14171D',
                  color: isDusk ? '#14171D' : '#DCD8D0',
                  outlineColor: hudInk,
                }}
              >
                Start
              </button>
            </div>
          </div>

          <p
            className="font-mono-tabular hidden text-xs tracking-wide lg:block"
            style={{ color: hudMutedInk, textShadow: hudTextShadow }}
          >
            WASD Move · Shift Dash/Slide · Space Jump/Glide · LMB Fire · RMB/Q Lock · R Reload · F/E Interact · Esc Pause
          </p>
        </div>
      )}

      {/* PLAYING HUD — bleak desaturated perimeter readouts (>= 88% clear viewport) */}
      {mode === 'playing' && !webglError && (
        <div
          className="pointer-events-none fixed inset-0 z-10 flex flex-col justify-between p-4 sm:p-6"
          style={{
            paddingTop: 'max(1rem, env(safe-area-inset-top))',
            paddingRight: 'max(1rem, env(safe-area-inset-right))',
            paddingBottom: 'max(1rem, env(safe-area-inset-bottom))',
            paddingLeft: 'max(1rem, env(safe-area-inset-left))',
          }}
        >
          <div className="flex items-start justify-between">
            {/* Minimalist borderless floating direction + distance (pulses subtly on active quest target) */}
            <div className="flex flex-col items-start gap-2">
              <div
                className={`flex items-center gap-2 ${hud.trackingQuestTarget ? 'animate-pulse' : ''}`}
                style={{
                  color: hudInk,
                  textShadow: hudTextShadow,
                  filter: isDusk
                    ? 'drop-shadow(0 1px 3px rgba(0, 0, 0, 0.6))'
                    : 'drop-shadow(0 1px 2px rgba(220, 216, 208, 0.55))',
                }}
              >
                <svg
                  width="10"
                  height="10"
                  viewBox="0 0 10 10"
                  aria-hidden="true"
                  className="transition-transform duration-150"
                  style={{ transform: `rotate(${hud.landmarkBearingDeg}deg)` }}
                >
                  <polygon
                    points="5,0 9.5,9 0.5,9"
                    fill={hud.trackingQuestTarget ? '#DCD8D0' : '#8C3B2B'}
                    stroke={hud.trackingQuestTarget ? '#8C3B2B' : 'none'}
                    strokeWidth={hud.trackingQuestTarget ? '1.2' : '0'}
                  />
                </svg>
                <span
                  data-testid="hud-distance"
                  className="font-mono-tabular text-sm font-medium leading-none tracking-wide"
                >
                  {hud.distanceToLandmark}m
                </span>
              </div>

              {/* Conditional inventory strip — hidden until first pickup */}
              {hud.hasCollectedAny && (
                <div
                  data-testid="hud-inventory"
                  className="font-mono-tabular flex items-center gap-2 text-[11px] tracking-wide"
                  style={{
                    color: hudMutedInk,
                    textShadow: hudTextShadow,
                  }}
                >
                  <span aria-hidden="true">◆</span>
                  <span>Salt {hud.inventory.salt}</span>
                  <span aria-hidden="true">·</span>
                  <span>Resin {hud.inventory.resin}</span>
                  <span aria-hidden="true">·</span>
                  <span>Shards {hud.inventory.shards}</span>
                </div>
              )}

              {/* Minimal Grease Gun & Porcelain Fracture strip — appears only when active */}
              {(hud.combatStanceActive ||
                hud.magazine < hud.magazineSize ||
                hud.reloading ||
                hud.fractureLevel > 0 ||
                hud.unravelActive) && (
                <div
                  data-testid="hud-combat-strip"
                  className="font-mono-tabular flex items-center gap-2.5 text-[11px] tracking-wide whitespace-nowrap"
                  style={{
                    color: hudInk,
                    textShadow: hudTextShadow,
                  }}
                >
                  <span>
                    {hud.reloading ? 'Reloading' : `${hud.magazine}/${hud.magazineSize}`}
                  </span>
                  <span className="h-1.5 w-14 border border-current/45 bg-[#14171D]/35">
                    <span
                      className="block h-full transition-all duration-75"
                      style={{
                        width: `${Math.round((hud.magazine / Math.max(1, hud.magazineSize)) * 100)}%`,
                        backgroundColor: hud.magazine < 6 || hud.reloading ? '#8C3B2B' : '#E2DDD2',
                      }}
                    />
                  </span>
                  {(hud.fractureLevel > 0 || hud.unravelActive) && (
                    <span className="text-[#8C3B2B]">
                      {hud.unravelActive ? 'Unraveling' : `Fracture ${hud.fractureLevel}`}
                    </span>
                  )}
                </div>
              )}
            </div>

            {/* Compact top-right utility controls (unified 44px touch targets) */}
            <div className="pointer-events-auto flex items-center gap-2">
              {hud.debugEnabled && (
                <>
                  <button
                    type="button"
                    tabIndex={-1}
                    data-testid="debug-freecam-pill"
                    aria-pressed={hud.freeCam}
                    onClick={(e) => {
                      e.stopPropagation();
                      e.currentTarget.blur();
                      engineRef.current?.toggleFreeCam();
                    }}
                    className="flex h-11 cursor-pointer items-center justify-center border px-3 text-[11px] font-medium tracking-wider uppercase whitespace-nowrap transition-colors duration-150"
                    style={{
                      borderColor: hud.freeCam ? '#8C3B2B' : 'rgba(220, 216, 208, 0.35)',
                      backgroundColor: hud.freeCam
                        ? 'rgba(140, 59, 43, 0.90)'
                        : 'rgba(20, 23, 29, 0.78)',
                      color: '#DCD8D0',
                    }}
                  >
                    Free Cam
                  </button>
                  <button
                    type="button"
                    tabIndex={-1}
                    data-testid="debug-dev-pill"
                    aria-pressed={devPanelOpen}
                    onClick={(e) => {
                      e.stopPropagation();
                      e.currentTarget.blur();
                      setDevPanelOpen((prev) => !prev);
                    }}
                    className="flex h-11 cursor-pointer items-center justify-center border px-3 text-[11px] font-medium tracking-wider uppercase whitespace-nowrap transition-colors duration-150"
                    style={{
                      borderColor: devPanelOpen ? '#DCD8D0' : 'rgba(220, 216, 208, 0.35)',
                      backgroundColor: devPanelOpen
                        ? 'rgba(30, 36, 46, 0.92)'
                        : 'rgba(20, 23, 29, 0.78)',
                      color: '#DCD8D0',
                    }}
                  >
                    DEV
                  </button>
                </>
              )}
              <button
                type="button"
                tabIndex={-1}
                aria-label="Reset position"
                title="Reset origin"
                onClick={(e) => {
                  e.stopPropagation();
                  e.currentTarget.blur();
                  engineRef.current?.resetPlayerToSpawn();
                }}
                className="flex h-11 w-11 cursor-pointer items-center justify-center border border-[#14171D]/55 bg-[#DCD8D0]/90 text-[#14171D] transition-colors duration-150 hover:bg-[#14171D] hover:text-[#DCD8D0]"
              >
                <RotateCcw className="h-4 w-4" strokeWidth={1.75} />
              </button>
              <button
                type="button"
                tabIndex={-1}
                aria-label="Pause"
                title="Pause (Esc)"
                onClick={(e) => {
                  e.stopPropagation();
                  e.currentTarget.blur();
                  handleTogglePause();
                }}
                className="flex h-11 w-11 cursor-pointer items-center justify-center border border-[#14171D]/55 bg-[#DCD8D0]/90 text-[#14171D] transition-colors duration-150 hover:bg-[#14171D] hover:text-[#DCD8D0]"
              >
                <Pause className="h-4 w-4" strokeWidth={1.75} />
              </button>
            </div>
          </div>

          {/* Expandable 260px Creative / Debug side panel (zero backdrop-filter blur during live play) */}
          {hud.debugEnabled && devPanelOpen && (
            <aside
              data-testid="debug-panel"
              aria-label="Creative and Debug Controls"
              onClick={(e) => e.stopPropagation()}
              onPointerDown={(e) => e.stopPropagation()}
              onPointerUp={(e) => e.stopPropagation()}
              onWheel={(e) => e.stopPropagation()}
              className="pointer-events-auto fixed right-3 top-[max(4.5rem,calc(env(safe-area-inset-top)+3.75rem))] z-20 flex max-h-[calc(100vh-8rem)] w-[260px] flex-col gap-3 overflow-y-auto border border-[#DCD8D0]/30 bg-[#14171D]/88 p-3 text-[#DCD8D0]"
            >
              {/* Camera section */}
              <div className="flex flex-col gap-1.5">
                <div className="text-[10px] font-medium uppercase tracking-widest text-[#9AA1A6]">
                  Camera
                </div>
                <button
                  type="button"
                  data-testid="debug-btn-freecam"
                  onClick={(e) => {
                    e.stopPropagation();
                    engineRef.current?.toggleFreeCam();
                  }}
                  className="min-h-[44px] w-full cursor-pointer border px-2.5 text-xs font-medium tracking-wider uppercase transition-colors duration-150"
                  style={{
                    borderColor: hud.freeCam ? '#8C3B2B' : 'rgba(220, 216, 208, 0.24)',
                    backgroundColor: hud.freeCam ? 'rgba(140, 59, 43, 0.85)' : 'transparent',
                    color: '#DCD8D0',
                  }}
                >
                  Free Cam ({hud.freeCam ? 'ON' : 'OFF'})
                </button>
                <div className="grid grid-cols-3 gap-1" role="group" aria-label="Free Cam Speed">
                  {([0, 1, 2] as FreeCamSpeedTier[]).map((tier) => {
                    const active = hud.freeCamSpeedTier === tier;
                    return (
                      <button
                        key={tier}
                        type="button"
                        data-testid={`debug-speed-${tier}`}
                        aria-pressed={active}
                        onClick={(e) => {
                          e.stopPropagation();
                          engineRef.current?.setFreeCamSpeedTier(tier);
                        }}
                        className="min-h-[44px] cursor-pointer border text-xs font-medium transition-colors duration-150"
                        style={{
                          borderColor: active ? '#8C3B2B' : 'rgba(220, 216, 208, 0.22)',
                          backgroundColor: active ? 'rgba(140, 59, 43, 0.72)' : 'transparent',
                          color: active ? '#DCD8D0' : '#9AA1A6',
                        }}
                      >
                        {FREE_CAM_SPEED_LABELS[tier]}
                      </button>
                    );
                  })}
                </div>
                <div className="grid grid-cols-2 gap-1">
                  <button
                    type="button"
                    data-testid="debug-btn-teleport"
                    onClick={(e) => {
                      e.stopPropagation();
                      engineRef.current?.teleportPlayerToFreeCam();
                    }}
                    className="min-h-[44px] cursor-pointer border border-[#DCD8D0]/22 bg-transparent px-1.5 text-[11px] font-medium text-[#DCD8D0] transition-colors duration-150 hover:bg-[#222834]"
                  >
                    Drop Player
                  </button>
                  <button
                    type="button"
                    data-testid="debug-btn-freeze-ai"
                    aria-pressed={hud.freezeWorldAI}
                    onClick={(e) => {
                      e.stopPropagation();
                      engineRef.current?.setFreezeWorldAI(!hud.freezeWorldAI);
                    }}
                    className="min-h-[44px] cursor-pointer border px-1.5 text-[11px] font-medium transition-colors duration-150"
                    style={{
                      borderColor: hud.freezeWorldAI ? '#8C3B2B' : 'rgba(220, 216, 208, 0.22)',
                      backgroundColor: hud.freezeWorldAI ? 'rgba(140, 59, 43, 0.72)' : 'transparent',
                      color: '#DCD8D0',
                    }}
                  >
                    AI: {hud.freezeWorldAI ? 'Frozen' : 'Live'}
                  </button>
                </div>
              </div>

              {/* Call Mobs section */}
              <div className="flex flex-col gap-1.5 border-t border-[#DCD8D0]/14 pt-2.5">
                <div className="text-[10px] font-medium uppercase tracking-widest text-[#9AA1A6]">
                  Call Mobs
                </div>
                <div className="grid grid-cols-2 gap-1">
                  {(
                    [
                      ['hound', 'Call Hound'],
                      ['aperture', 'Call Aperture'],
                      ['skitter', 'Call Skitter'],
                      ['drifter', 'Call Drifter'],
                      ['bend', 'Call Bend'],
                    ] as Array<[DebugMobType, string]>
                  ).map(([mobType, label]) => (
                    <button
                      key={mobType}
                      type="button"
                      data-testid={`debug-call-${mobType}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        engineRef.current?.callOrSpawnMob(mobType);
                      }}
                      className="min-h-[44px] cursor-pointer border border-[#DCD8D0]/22 bg-transparent px-2 text-[11px] font-medium text-[#DCD8D0] transition-colors duration-150 hover:bg-[#222834]"
                    >
                      {label}
                    </button>
                  ))}
                  <button
                    type="button"
                    data-testid="debug-btn-breach-bend"
                    onClick={(e) => {
                      e.stopPropagation();
                      engineRef.current?.triggerBendBreach();
                    }}
                    className="min-h-[44px] cursor-pointer border border-[#8C3B2B]/75 bg-[#8C3B2B]/25 px-2 text-[11px] font-medium text-[#DCD8D0] transition-colors duration-150 hover:bg-[#8C3B2B]/45"
                  >
                    Breach Bend
                  </button>
                  <button
                    type="button"
                    data-testid="debug-btn-poke-aggro"
                    onClick={(e) => {
                      e.stopPropagation();
                      engineRef.current?.pokeNearbyMobAggro();
                    }}
                    className="min-h-[44px] cursor-pointer border border-[#DCD8D0]/22 bg-transparent px-2 text-[11px] font-medium text-[#DCD8D0] transition-colors duration-150 hover:bg-[#222834]"
                  >
                    Poke Aggro
                  </button>
                  <button
                    type="button"
                    data-testid="debug-btn-clear-called"
                    onClick={(e) => {
                      e.stopPropagation();
                      engineRef.current?.clearSummonedMobs();
                    }}
                    className="min-h-[44px] cursor-pointer border border-[#DCD8D0]/22 bg-transparent px-2 text-[11px] font-medium text-[#9AA1A6] transition-colors duration-150 hover:bg-[#222834] hover:text-[#DCD8D0]"
                  >
                    Clear Called
                  </button>
                </div>
              </div>

              {/* Bend Behaviors section */}
              <div className="flex flex-col gap-1.5 border-t border-[#DCD8D0]/14 pt-2.5">
                <div className="text-[10px] font-medium uppercase tracking-widest text-[#9AA1A6]">
                  Bend Behaviors
                </div>
                <div className="grid grid-cols-2 gap-1">
                  {(
                    [
                      ['SKY_ARC_GLIDE', 'Sky-Arc', 'debug-btn-bend-sky-arc'],
                      ['GRAVITY_SPYHOP', 'Spyhop', 'debug-btn-bend-spyhop'],
                      ['ZENITH_LOGGING', 'Zenith', 'debug-btn-bend-zenith'],
                      ['FLUKE_INVERSION', 'Fluke Ring', 'debug-btn-bend-fluke'],
                      ['ROCHE_CORRAL', 'Roche', 'debug-btn-bend-roche'],
                      ['TIDAL_LENS_SONG', 'Lens Song', 'debug-btn-bend-lens-song'],
                    ] as Array<[BendDebugBehavior, string, string]>
                  ).map(([behavior, label, testId]) => (
                    <button
                      key={behavior}
                      type="button"
                      data-testid={testId}
                      onClick={(e) => {
                        e.stopPropagation();
                        engineRef.current?.triggerBendBehavior(behavior);
                      }}
                      className="min-h-[44px] cursor-pointer border border-[#DCD8D0]/24 bg-[#1B2029]/70 px-2 text-[11px] font-medium text-[#DCD8D0] transition-colors duration-150 hover:border-[#8C3B2B] hover:bg-[#8C3B2B]/35"
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Survival section */}
              <div className="flex flex-col gap-1.5 border-t border-[#DCD8D0]/14 pt-2.5">
                <div className="text-[10px] font-medium uppercase tracking-widest text-[#9AA1A6]">
                  Survival
                </div>
                <button
                  type="button"
                  data-testid="debug-btn-godmode"
                  aria-pressed={hud.godMode}
                  onClick={(e) => {
                    e.stopPropagation();
                    engineRef.current?.setGodMode(!hud.godMode);
                  }}
                  className="min-h-[44px] w-full cursor-pointer border px-2.5 text-xs font-medium tracking-wider uppercase transition-colors duration-150"
                  style={{
                    borderColor: hud.godMode ? '#8C3B2B' : 'rgba(220, 216, 208, 0.24)',
                    backgroundColor: hud.godMode ? 'rgba(140, 59, 43, 0.85)' : 'transparent',
                    color: '#DCD8D0',
                  }}
                >
                  God Mode ({hud.godMode ? 'ON' : 'OFF'})
                </button>
              </div>
            </aside>
          )}

          {/* Bottom-center quiet prompts & sparse 1-line NPC/pickup subtitle */}
          <div className="flex flex-col items-center gap-2.5 self-center pb-44 sm:pb-36 lg:pb-3">
            {hud.worldPrompt && (
              <div
                data-testid="world-prompt"
                className="hidden border border-[#DCD8D0]/45 bg-[#14171D]/88 px-4 py-1.5 text-xs font-medium tracking-widest text-[#DCD8D0] uppercase lg:block"
              >
                [{hud.worldPrompt.keyHint}] {hud.worldPrompt.label}
              </div>
            )}
            {hud.nearInteractable && (
              <div
                data-testid="monolith-prompt"
                className="hidden border border-[#8C3B2B] bg-[#14171D]/88 px-4 py-1.5 text-xs font-medium tracking-widest text-[#DCD8D0] uppercase lg:block"
              >
                [E] Shift Sun
              </div>
            )}
            {hud.subtitle && (
              <p
                data-testid="hud-subtitle"
                className="max-w-md text-center text-sm tracking-wide"
                style={{
                  color: isDusk ? '#DCD8D0' : '#14171D',
                  textShadow: isDusk
                    ? '0 1px 6px rgba(0, 0, 0, 0.85)'
                    : '0 1px 5px rgba(220, 216, 208, 0.9)',
                }}
              >
                {hud.subtitle}
              </p>
            )}
          </div>

          {/* Quiet bottom-left desktop coordinate line */}
          <div className="hidden items-center justify-between lg:flex">
            <div
              data-testid="hud-coords"
              className="font-mono-tabular flex items-center gap-2 text-xs"
              style={{
                color: hudMutedInk,
                textShadow: hudTextShadow,
              }}
            >
              <span>
                {hud.worldX}, {hud.worldZ}
              </span>
              <span aria-hidden="true">·</span>
              <span>Alt {altFormatted}</span>
              <span aria-hidden="true">·</span>
              <span>{hud.sunStopLabel}</span>
              <span aria-hidden="true">·</span>
              <span>
                {hud.chunksLoaded}/{hud.chunksTarget}
              </span>
              {hud.playerState !== 'IDLE' && (
                <>
                  <span aria-hidden="true">·</span>
                  <span>{hud.playerState}</span>
                </>
              )}
            </div>
            <div
              className="font-mono-tabular text-xs"
              style={{
                color: hudHintInk,
                textShadow: hudTextShadow,
              }}
            >
              WASD · Shift · Space · LMB · RMB/Q · R · F/E · Esc
            </div>
          </div>
        </div>
      )}

      {/* Mobile multi-touch controls */}
      {mode === 'playing' && !webglError && (
        <TouchControls
          playerState={hud.playerState}
          dashReady={hud.dashReady}
          nearInteractable={hud.nearInteractable}
          worldPrompt={hud.worldPrompt}
          magazine={hud.magazine}
          magazineSize={hud.magazineSize}
          reloading={hud.reloading}
          locked={hud.lockedTargetKind !== 'none'}
          combatActive={hud.combatStanceActive}
          leftThumbFireMirror={leftThumbFireMirror}
          freeCam={hud.freeCam}
          onJoystick={(x, y) => engineRef.current?.setVirtualJoystick(x, y)}
          onDash={(active) => engineRef.current?.setVirtualDash(active)}
          onJumpGlide={(held) => engineRef.current?.setVirtualJumpGlide(held)}
          onInteract={() => engineRef.current?.interact()}
          onFire={(held, pitchDelta) => engineRef.current?.setVirtualFire(held, pitchDelta)}
          onLockToggle={() => engineRef.current?.triggerVirtualLock()}
          onReload={() => engineRef.current?.triggerVirtualReload()}
        />
      )}

      {/* THE PAPER HORIZON LOADING VEIL — plays first on boot, splits cleanly into Title */}
      {showVeil && mode === 'title' && !webglError && (
        <PaperHorizonVeil
          chunksLoaded={hud.chunksLoaded}
          chunksTarget={hud.chunksTarget}
          webglError={webglError}
          onUserGesture={handleVeilGesture}
          onComplete={handleVeilComplete}
        />
      )}

      {/* RIGHT-EDGE 300PX PAUSE DRAWER */}
      {mode === 'paused' && !webglError && (
        <PauseDrawer
          hud={hud}
          leftThumbFireMirror={leftThumbFireMirror}
          onResume={handleResume}
          onSetSunPhase={handleSetSunPhase}
          onSetTargetFps={handleSetTargetFps}
          onSetAudioMuted={handleSetAudioMuted}
          onSetLeftThumbFireMirror={handleSetLeftThumbFireMirror}
          onSetDebugEnabled={(enabled) => engineRef.current?.setDebugEnabled(enabled)}
          onNewWorld={handleNewWorld}
          onRespawn={handleRespawn}
          onTravelNearest={handleTravelNearest}
          onResetOrigin={handleRestart}
          onReturnTitle={handleReturnTitle}
        />
      )}
    </main>
  );
}
