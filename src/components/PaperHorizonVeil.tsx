import React, { useCallback, useEffect, useRef, useState } from 'react';

interface PaperHorizonVeilProps {
  chunksLoaded: number;
  chunksTarget: number;
  webglError: string | null;
  onUserGesture?: () => void;
  onComplete: () => void;
}

/**
 * Pure helper computing normalized streaming progress and split readiness.
 * Exported cleanly for deterministic Node unit testing.
 */
export function computePaperHorizonProgress(
  chunksLoaded: number,
  chunksTarget: number,
  safetyTimedOut: boolean
): { ratio: number; ready: boolean } {
  const safeTarget = Math.max(1, chunksTarget);
  const loadedNorm = Math.max(0, Math.min(1, chunksLoaded / safeTarget));
  const ready = chunksLoaded >= Math.min(safeTarget, 9) || safetyTimedOut;
  return {
    ratio: ready ? Math.max(0.85, loadedNorm) : loadedNorm,
    ready,
  };
}

/**
 * The Paper Horizon — Interactive 2D obsidian & chalk monolith veil shown on initial boot.
 * Supports subtle pointer/touch parallax across the landscape layers and splits cleanly
 * down the center seam to reveal the live Title screen underneath.
 */
export const PaperHorizonVeil: React.FC<PaperHorizonVeilProps> = ({
  chunksLoaded,
  chunksTarget,
  webglError,
  onUserGesture,
  onComplete,
}) => {
  const [phase, setPhase] = useState<'open' | 'splitting'>('open');
  const [safetyTimedOut, setSafetyTimedOut] = useState(false);
  const [minDwellMet, setMinDwellMet] = useState(false);
  const [parallax, setParallax] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const splitStartedRef = useRef(false);
  const webglErrorRef = useRef(webglError);
  const onCompleteRef = useRef(onComplete);
  const onUserGestureRef = useRef(onUserGesture);
  webglErrorRef.current = webglError;
  onCompleteRef.current = onComplete;
  onUserGestureRef.current = onUserGesture;

  const { ratio, ready } = computePaperHorizonProgress(chunksLoaded, chunksTarget, safetyTimedOut);

  // Respect minimum 520ms aesthetic presence + 1800ms safety fallback if chunks stream slowly
  useEffect(() => {
    const dwellTimer = window.setTimeout(() => setMinDwellMet(true), 520);
    const safetyTimer = window.setTimeout(() => setSafetyTimedOut(true), 1800);
    return () => {
      window.clearTimeout(dwellTimer);
      window.clearTimeout(safetyTimer);
    };
  }, []);

  const beginSplit = useCallback(() => {
    if (splitStartedRef.current || webglErrorRef.current) return;
    splitStartedRef.current = true;
    setPhase('splitting');
  }, []);

  // Auto-split smoothly ~380ms after streaming + minimum dwell both settle
  useEffect(() => {
    if (!ready || !minDwellMet || webglError || phase === 'splitting') return;
    const autoTimer = window.setTimeout(() => {
      beginSplit();
    }, 380);
    return () => window.clearTimeout(autoTimer);
  }, [ready, minDwellMet, webglError, phase, beginSplit]);

  // Complete unmount right after CSS transform finishes (540ms, or 40ms under reduced motion)
  useEffect(() => {
    if (phase !== 'splitting') return;
    const reduced =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const doneTimer = window.setTimeout(() => {
      onCompleteRef.current();
    }, reduced ? 40 : 560);
    return () => window.clearTimeout(doneTimer);
  }, [phase]);

  // Allow keyboard Enter/Space to split immediately once WebGL has initialized
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Enter' || e.code === 'Space') {
        if (chunksLoaded >= 1 || safetyTimedOut) {
          e.preventDefault();
          onUserGestureRef.current?.();
          beginSplit();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [chunksLoaded, safetyTimedOut, beginSplit]);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (phase === 'splitting') return;
    const w = window.innerWidth || 1;
    const h = window.innerHeight || 1;
    const nx = (e.clientX / w - 0.5) * 2;
    const ny = (e.clientY / h - 0.5) * 2;
    setParallax({ x: nx, y: ny });
  };

  const handleInteract = () => {
    onUserGestureRef.current?.();
    if (chunksLoaded >= 1 || safetyTimedOut) {
      beginSplit();
    }
  };

  if (webglError) return null;

  const isSplitting = phase === 'splitting';
  const pct = Math.round(ratio * 100);
  const farShiftX = Math.round(parallax.x * -10);
  const farShiftY = Math.round(parallax.y * -6);
  const nearShiftX = Math.round(parallax.x * 14);
  const nearShiftY = Math.round(parallax.y * 8);
  const transitionCurve = 'transform 540ms cubic-bezier(0.16, 1, 0.3, 1)';

  return (
    <div
      data-testid="paper-horizon-veil"
      data-veil={phase}
      onPointerMove={handlePointerMove}
      onClick={handleInteract}
      className={`fixed inset-0 z-40 overflow-hidden select-none ${
        isSplitting ? 'pointer-events-none' : 'pointer-events-auto cursor-pointer'
      }`}
      aria-label="Opening horizon"
    >
      {/* Left Paper Leaf */}
      <div
        className="absolute inset-y-0 left-0 w-1/2 overflow-hidden bg-[#14171D]"
        style={{
          transform: isSplitting ? 'translate3d(-100%, 0, 0)' : 'translate3d(0, 0, 0)',
          transition: transitionCurve,
          willChange: 'transform',
        }}
      >
        <PaperHorizonArt
          side="left"
          pct={pct}
          ready={ready}
          farShiftX={farShiftX}
          farShiftY={farShiftY}
          nearShiftX={nearShiftX}
          nearShiftY={nearShiftY}
        />
        <div className="pointer-events-none absolute inset-y-0 right-0 w-px bg-[#DCD8D0]/30" />
      </div>

      {/* Right Paper Leaf */}
      <div
        className="absolute inset-y-0 right-0 w-1/2 overflow-hidden bg-[#14171D]"
        style={{
          transform: isSplitting ? 'translate3d(100%, 0, 0)' : 'translate3d(0, 0, 0)',
          transition: transitionCurve,
          willChange: 'transform',
        }}
      >
        <PaperHorizonArt
          side="right"
          pct={pct}
          ready={ready}
          farShiftX={farShiftX}
          farShiftY={farShiftY}
          nearShiftX={nearShiftX}
          nearShiftY={nearShiftY}
        />
        <div className="pointer-events-none absolute inset-y-0 left-0 w-px bg-[#DCD8D0]/30" />
      </div>

      {/* Center hairline seam indicator */}
      <div
        className="pointer-events-none absolute inset-y-0 left-1/2 -translate-x-1/2 flex flex-col items-center justify-center transition-opacity duration-200"
        style={{ opacity: isSplitting ? 0 : 1 }}
      >
        <div
          className="h-24 w-px transition-all duration-300"
          style={{
            backgroundColor: ready ? '#8C3B2B' : 'rgba(220, 216, 208, 0.45)',
            transform: `scaleY(${0.35 + ratio * 0.65})`,
          }}
        />
      </div>
    </div>
  );
};

interface PaperHorizonArtProps {
  side: 'left' | 'right';
  pct: number;
  ready: boolean;
  farShiftX: number;
  farShiftY: number;
  nearShiftX: number;
  nearShiftY: number;
}

const PaperHorizonArt: React.FC<PaperHorizonArtProps> = ({
  side,
  pct,
  ready,
  farShiftX,
  farShiftY,
  nearShiftX,
  nearShiftY,
}) => {
  return (
    <div
      className="relative h-full w-[200%]"
      style={{
        transform: side === 'right' ? 'translate3d(-50%, 0, 0)' : 'translate3d(0, 0, 0)',
      }}
    >
      {/* Far chalk horizon gradient & oxidized-rust ember disc */}
      <div
        className="absolute inset-0 flex items-center justify-center"
        style={{
          transform: `translate3d(${farShiftX}px, ${farShiftY}px, 0)`,
          transition: 'transform 140ms cubic-bezier(0.16, 1, 0.3, 1)',
        }}
      >
        <svg
          viewBox="0 0 1440 900"
          preserveAspectRatio="xMidYMid slice"
          className="h-full w-full"
          aria-hidden="true"
        >
          <rect width="1440" height="900" fill="#14171D" />
          {/* Distant chalk sky band */}
          <rect x="0" y="340" width="1440" height="170" fill="#1D222B" />
          {/* Oxidized-rust solar marker bisecting the seam */}
          <circle cx="720" cy="435" r="48" fill="#8C3B2B" opacity="0.92" />
          {/* Far silhouetted monolith & viaduct horizon */}
          <path
            d="M0 510 L260 510 L260 475 L340 475 L340 510 L690 510 L690 365 L750 365 L750 510 L1080 510 L1080 462 L1130 462 L1130 510 L1440 510 L1440 900 L0 900 Z"
            fill="#191D24"
          />
          <rect x="716" y="395" width="8" height="115" fill="#14171D" />
        </svg>
      </div>

      {/* Near paper cut ridge & fine horizon rule */}
      <div
        className="absolute inset-0"
        style={{
          transform: `translate3d(${nearShiftX}px, ${nearShiftY}px, 0)`,
          transition: 'transform 120ms cubic-bezier(0.16, 1, 0.3, 1)',
        }}
      >
        <svg
          viewBox="0 0 1440 900"
          preserveAspectRatio="xMidYMid slice"
          className="h-full w-full"
          aria-hidden="true"
        >
          <path
            d="M0 545 L420 538 L610 552 L830 552 L1060 536 L1440 548 L1440 900 L0 900 Z"
            fill="#111419"
          />
          <line x1="0" y1="545" x2="1440" y2="545" stroke="#DCD8D0" strokeOpacity="0.22" strokeWidth="1" />
        </svg>
      </div>

      {/* Quiet centered wordmark & seam progress line */}
      <div className="absolute inset-0 flex flex-col items-center justify-center px-6 text-center pointer-events-none">
        <div className="translate-y-24 flex flex-col items-center gap-3">
          <div className="font-display text-sm font-medium tracking-[0.28em] text-[#DCD8D0] uppercase">
            who Are
          </div>
          <div className="h-px w-40 bg-[#2C333E] overflow-hidden">
            <div
              className="h-full bg-[#DCD8D0] transition-transform duration-150 origin-center"
              style={{ transform: `scaleX(${Math.max(0.08, pct / 100)})` }}
            />
          </div>
          <div className="font-mono-tabular text-[11px] tracking-widest text-[#9AA1A6]">
            {ready ? 'Click or press Enter to part the horizon' : `Dreamspace ${pct}%`}
          </div>
        </div>
      </div>
    </div>
  );
};
