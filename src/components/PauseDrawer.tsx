import React, { useEffect, useState } from 'react';
import type { EngineHudSnapshot } from '../core/BabylTypes';

const SUN_STOPS: ReadonlyArray<{ label: 'Chalk Haze' | 'Ash-Amber' | 'Petrol Dusk'; phase: number }> = [
  { label: 'Chalk Haze', phase: 0.0 },
  { label: 'Ash-Amber', phase: 0.5 },
  { label: 'Petrol Dusk', phase: 1.0 },
];

interface PauseDrawerProps {
  hud: EngineHudSnapshot;
  leftThumbFireMirror: boolean;
  onResume: () => void;
  onSetSunPhase: (phase: number) => void;
  onSetTargetFps: (fps: 30 | 60) => void;
  onSetAudioMuted: (muted: boolean) => void;
  onSetLeftThumbFireMirror: (mirror: boolean) => void;
  onSetDebugEnabled: (enabled: boolean) => void;
  onNewWorld: () => void;
  onRespawn: () => void;
  onTravelNearest: () => void;
  onResetOrigin: () => void;
  onReturnTitle: () => void;
}

/**
 * Brutalist 300px right-edge Pause Drawer (light backdrop-blur-[2px] reserved strictly
 * for the paused scrim, keeping 0 blur filters over live gameplay HUD).
 * Includes compact Sun Time stops, Landmark shortcuts, Frame Rate / Sound / Touch Fire toggles,
 * and a 2-tap New World safety confirmation.
 */
export const PauseDrawer: React.FC<PauseDrawerProps> = ({
  hud,
  leftThumbFireMirror,
  onResume,
  onSetSunPhase,
  onSetTargetFps,
  onSetAudioMuted,
  onSetLeftThumbFireMirror,
  onSetDebugEnabled,
  onNewWorld,
  onRespawn,
  onTravelNearest,
  onResetOrigin,
  onReturnTitle,
}) => {
  const [confirmNewWorld, setConfirmNewWorld] = useState(false);

  // Auto-disarm 2-tap New World confirmation after 4s of inactivity
  useEffect(() => {
    if (!confirmNewWorld) return;
    const timer = window.setTimeout(() => setConfirmNewWorld(false), 4000);
    return () => window.clearTimeout(timer);
  }, [confirmNewWorld]);

  const landmarkLabel = hud.landmarkKind === 'doorway' ? 'Doorway' : 'Monolith';
  const altFormatted = `${hud.altitude.toFixed(1)}m`;

  return (
    <div
      data-testid="pause-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onResume();
        }
      }}
      className="fixed inset-0 z-30 flex justify-end bg-[#14171D]/52 backdrop-blur-[2px]"
    >
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="Paused"
        data-testid="pause-drawer"
        onClick={(e) => e.stopPropagation()}
        className="flex h-full w-[300px] max-w-[calc(100vw-0.75rem)] flex-col justify-between overflow-y-auto border-l border-[#3a404a] bg-[#14171D] p-4 text-[#DCD8D0]"
        style={{
          paddingTop: 'max(1rem, env(safe-area-inset-top))',
          paddingRight: 'max(1rem, env(safe-area-inset-right))',
          paddingBottom: 'max(1rem, env(safe-area-inset-bottom))',
        }}
      >
        <div className="flex flex-col gap-3">
          {/* Header */}
          <div className="flex items-baseline justify-between gap-2">
            <h2 className="font-display text-lg font-semibold leading-tight tracking-tight">
              Paused
            </h2>
            <span
              data-testid="pause-seed-id"
              className="font-mono-tabular text-[11px] uppercase tracking-wider text-[#9AA1A6]"
            >
              Seed #{hud.worldSeedLabel}
            </span>
          </div>

          {/* World & Inventory Telemetry */}
          <div className="grid grid-cols-3 gap-2 border-y border-[#272c35] py-2">
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#9AA1A6]">
                {landmarkLabel}
              </div>
              <div className="font-mono-tabular mt-0.5 text-sm font-medium leading-tight">
                {hud.distanceToLandmark}m
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#9AA1A6]">Alt</div>
              <div className="font-mono-tabular mt-0.5 text-sm font-medium leading-tight">
                {altFormatted}
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#9AA1A6]">Grid</div>
              <div className="font-mono-tabular mt-0.5 text-sm font-medium leading-tight">
                {hud.chunksLoaded}/{hud.chunksTarget}
              </div>
            </div>
          </div>

          <div
            data-testid="pause-inventory"
            className="grid grid-cols-3 gap-2 border-b border-[#272c35] pb-2"
          >
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#9AA1A6]">Salt</div>
              <div className="font-mono-tabular mt-0.5 text-sm font-medium leading-tight">
                {hud.inventory.salt}
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#9AA1A6]">Resin</div>
              <div className="font-mono-tabular mt-0.5 text-sm font-medium leading-tight">
                {hud.inventory.resin}
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#9AA1A6]">Shards</div>
              <div className="font-mono-tabular mt-0.5 text-sm font-medium leading-tight">
                {hud.inventory.shards}
              </div>
            </div>
          </div>

          {/* Active Journey & Rewards */}
          {(hud.activeQuest ||
            hud.rewards.beaconsLit ||
            hud.rewards.fogLiftLevel > 0 ||
            hud.rewards.glideBoostLevel > 0) && (
            <div className="border-b border-[#272c35] pb-2 text-xs">
              {hud.activeQuest && (
                <div>
                  <div className="text-[10px] uppercase tracking-wider text-[#9AA1A6]">
                    Active Journey
                  </div>
                  <div className="mt-0.5 font-medium text-[#DCD8D0]">
                    {hud.activeQuest.title}
                  </div>
                  <div className="mt-0.5 text-[11px] text-[#9AA1A6]">
                    {hud.activeQuest.promptLine}
                  </div>
                </div>
              )}
              {(hud.rewards.fogLiftLevel > 0 ||
                hud.rewards.beaconsLit ||
                hud.rewards.glideBoostLevel > 0) && (
                <div
                  className={`${
                    hud.activeQuest ? 'mt-1.5' : ''
                  } flex flex-wrap gap-2 text-[10px] uppercase tracking-wider text-[#9AA1A6]`}
                >
                  {hud.rewards.fogLiftLevel > 0 && <span>Mist Lift {hud.rewards.fogLiftLevel}</span>}
                  {hud.rewards.beaconsLit && <span>Beacons Lit</span>}
                  {hud.rewards.glideBoostLevel > 0 && <span>Glide +{hud.rewards.glideBoostLevel}</span>}
                </div>
              )}
            </div>
          )}

          {/* Compact Sun Time Stops & Elevation Slider */}
          <div>
            <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-[#9AA1A6]">
              <span>Sun Time</span>
              <span className="text-[#DCD8D0]">{hud.sunStopLabel}</span>
            </div>
            <input
              type="range"
              aria-label="Sun elevation phase"
              min={0}
              max={1}
              step={0.01}
              value={hud.sunPhase}
              onChange={(e) => onSetSunPhase(Number(e.target.value))}
              className="mt-1.5 h-1.5 w-full cursor-pointer appearance-none bg-[#2c333e] accent-[#8C3B2B]"
            />
            <div className="mt-1.5 grid grid-cols-3 gap-1">
              {SUN_STOPS.map((stop) => {
                const active = Math.abs(hud.sunPhase - stop.phase) < 0.22;
                return (
                  <button
                    key={stop.label}
                    type="button"
                    onClick={() => onSetSunPhase(stop.phase)}
                    className="min-h-[40px] cursor-pointer border px-1 py-1 text-[10px] font-medium transition-colors duration-150 whitespace-nowrap"
                    style={{
                      borderColor: active ? '#8C3B2B' : '#323842',
                      backgroundColor: active ? '#8C3B2B' : 'transparent',
                      color: active ? '#DCD8D0' : '#9AA1A6',
                    }}
                  >
                    {stop.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Performance, Sound & Touch Fire Mirror */}
          <div className="space-y-2 border-t border-[#272c35] pt-2.5">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-[10px] uppercase tracking-wider text-[#9AA1A6]">Frame Rate</div>
                <div className="font-mono-tabular text-[11px] text-[#9AA1A6]">
                  DPR {hud.dprCap.toFixed(2)}×
                </div>
              </div>
              <div className="grid grid-cols-2 gap-1" role="group" aria-label="Target frame rate">
                {([30, 60] as const).map((fpsOpt) => {
                  const active = hud.targetFps === fpsOpt;
                  return (
                    <button
                      key={fpsOpt}
                      type="button"
                      data-testid={`fps-toggle-${fpsOpt}`}
                      aria-pressed={active}
                      onClick={() => onSetTargetFps(fpsOpt)}
                      className="min-h-[40px] min-w-[60px] cursor-pointer border px-2 py-1 text-[11px] font-medium transition-colors duration-150 whitespace-nowrap"
                      style={{
                        borderColor: active ? '#8C3B2B' : '#323842',
                        backgroundColor: active ? '#8C3B2B' : 'transparent',
                        color: active ? '#DCD8D0' : '#9AA1A6',
                      }}
                    >
                      {fpsOpt} FPS
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex items-center justify-between gap-2 border-t border-[#272c35]/70 pt-2">
              <div>
                <div className="text-[10px] uppercase tracking-wider text-[#9AA1A6]">Sound</div>
                <div className="text-[11px] text-[#9AA1A6]">
                  {hud.audioMuted ? 'Muted' : 'On'}
                </div>
              </div>
              <div className="grid grid-cols-2 gap-1" role="group" aria-label="Sound mute toggle">
                {([false, true] as const).map((muteOpt) => {
                  const active = hud.audioMuted === muteOpt;
                  const label = muteOpt ? 'Muted' : 'On';
                  return (
                    <button
                      key={label}
                      type="button"
                      data-testid={`sound-toggle-${muteOpt ? 'muted' : 'on'}`}
                      aria-pressed={active}
                      onClick={() => onSetAudioMuted(muteOpt)}
                      className="min-h-[40px] min-w-[60px] cursor-pointer border px-2 py-1 text-[11px] font-medium transition-colors duration-150 whitespace-nowrap"
                      style={{
                        borderColor: active ? '#8C3B2B' : '#323842',
                        backgroundColor: active ? '#8C3B2B' : 'transparent',
                        color: active ? '#DCD8D0' : '#9AA1A6',
                      }}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex items-center justify-between gap-2 border-t border-[#272c35]/70 pt-2">
              <div>
                <div className="text-[10px] uppercase tracking-wider text-[#9AA1A6]">Touch Fire</div>
                <div className="text-[11px] text-[#9AA1A6]">
                  {leftThumbFireMirror ? 'Left Mirror' : 'Right Thumb'}
                </div>
              </div>
              <div
                className="grid grid-cols-2 gap-1"
                role="group"
                aria-label="Left thumb fire mirror toggle"
              >
                {([false, true] as const).map((mirrorOpt) => {
                  const active = leftThumbFireMirror === mirrorOpt;
                  const label = mirrorOpt ? 'Mirror' : 'Right';
                  return (
                    <button
                      key={label}
                      type="button"
                      data-testid={`left-fire-toggle-${mirrorOpt ? 'mirror' : 'right'}`}
                      aria-pressed={active}
                      onClick={() => onSetLeftThumbFireMirror(mirrorOpt)}
                      className="min-h-[40px] min-w-[60px] cursor-pointer border px-2 py-1 text-[11px] font-medium transition-colors duration-150 whitespace-nowrap"
                      style={{
                        borderColor: active ? '#8C3B2B' : '#323842',
                        backgroundColor: active ? '#8C3B2B' : 'transparent',
                        color: active ? '#DCD8D0' : '#9AA1A6',
                      }}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex items-center justify-between gap-2 border-t border-[#272c35]/70 pt-2">
              <div>
                <div className="text-[10px] uppercase tracking-wider text-[#9AA1A6]">Creative / Debug</div>
                <div className="text-[11px] text-[#9AA1A6]">
                  {hud.debugEnabled ? 'On · F9' : 'Off · F9'}
                </div>
              </div>
              <div
                className="grid grid-cols-2 gap-1"
                role="group"
                aria-label="Creative debug mode toggle"
              >
                {([false, true] as const).map((dbgOpt) => {
                  const active = hud.debugEnabled === dbgOpt;
                  const label = dbgOpt ? 'On' : 'Off';
                  return (
                    <button
                      key={label}
                      type="button"
                      data-testid={`debug-toggle-${dbgOpt ? 'on' : 'off'}`}
                      aria-pressed={active}
                      onClick={(e) => {
                        e.stopPropagation();
                        onSetDebugEnabled(dbgOpt);
                      }}
                      className="min-h-[44px] min-w-[60px] cursor-pointer border px-2 py-1 text-[11px] font-medium transition-colors duration-150 whitespace-nowrap"
                      style={{
                        borderColor: active ? '#8C3B2B' : '#323842',
                        backgroundColor: active ? '#8C3B2B' : 'transparent',
                        color: active ? '#DCD8D0' : '#9AA1A6',
                      }}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>

        {/* Drawer Actions + 2-Tap New World Confirmation + Landmark Shortcuts */}
        <div className="flex flex-col gap-1.5 border-t border-[#272c35] pt-3">
          <button
            type="button"
            onClick={onResume}
            className="min-h-[44px] w-full cursor-pointer border border-[#DCD8D0] bg-[#DCD8D0] py-2 text-sm font-medium text-[#14171D] transition-colors duration-150 hover:bg-[#c8c3b9] whitespace-nowrap"
          >
            Resume
          </button>

          {!confirmNewWorld ? (
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                data-testid="pause-new-world"
                onClick={() => setConfirmNewWorld(true)}
                className="min-h-[44px] w-full cursor-pointer border border-[#8C3B2B] bg-[#8C3B2B]/20 px-2 py-2 text-xs font-medium text-[#DCD8D0] transition-colors duration-150 hover:bg-[#8C3B2B]/40 whitespace-nowrap"
              >
                New World
              </button>
              <button
                type="button"
                data-testid="pause-respawn"
                onClick={onRespawn}
                className="min-h-[44px] w-full cursor-pointer border border-[#3a404a] bg-transparent px-2 py-2 text-xs font-medium text-[#DCD8D0] transition-colors duration-150 hover:bg-[#222730] whitespace-nowrap"
              >
                Respawn
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-3 gap-1.5">
              <button
                type="button"
                data-testid="pause-new-world"
                onClick={() => {
                  setConfirmNewWorld(false);
                  onNewWorld();
                }}
                className="col-span-2 min-h-[44px] cursor-pointer border border-[#8C3B2B] bg-[#8C3B2B] px-2 py-2 text-xs font-semibold text-[#DCD8D0] transition-colors duration-150 hover:bg-[#a24634] whitespace-nowrap"
              >
                Confirm New World
              </button>
              <button
                type="button"
                data-testid="pause-cancel-new-world"
                onClick={() => setConfirmNewWorld(false)}
                className="min-h-[44px] cursor-pointer border border-[#3a404a] bg-transparent px-2 py-2 text-xs font-medium text-[#9AA1A6] transition-colors duration-150 hover:text-[#DCD8D0] whitespace-nowrap"
              >
                Cancel
              </button>
            </div>
          )}

          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={onTravelNearest}
              className="min-h-[44px] w-full cursor-pointer border border-[#3a404a] bg-transparent px-2 py-2 text-[11px] font-medium text-[#DCD8D0] transition-colors duration-150 hover:bg-[#222730] whitespace-nowrap"
            >
              Nearest Landmark
            </button>
            <button
              type="button"
              onClick={onResetOrigin}
              className="min-h-[44px] w-full cursor-pointer border border-[#3a404a] bg-transparent px-2 py-2 text-[11px] font-medium text-[#DCD8D0] transition-colors duration-150 hover:bg-[#222730] whitespace-nowrap"
            >
              Reset Origin
            </button>
          </div>

          <button
            type="button"
            onClick={onReturnTitle}
            className="min-h-[40px] w-full cursor-pointer py-1.5 text-xs font-medium text-[#9AA1A6] transition-colors duration-150 hover:text-[#DCD8D0] whitespace-nowrap"
          >
            Title
          </button>
        </div>
      </aside>
    </div>
  );
};
