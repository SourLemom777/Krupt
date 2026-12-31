/**
 * Zero-allocation adaptive DPR & thermal guardrail controller for phone TBDR GPUs.
 * - Default max DPR cap: 1.25
 * - Rolling 60-frame window: steps down 1.25 -> 1.0 -> 0.85 when avg frame time > 18ms
 * - Cool recovery hysteresis: steps back up one tier after sustained cool headroom (< 12.5ms)
 *   for 180 consecutive frames with cooldown so resolution never ping-pongs.
 */

export const DPR_STEPS: ReadonlyArray<number> = [1.25, 1.0, 0.85];
export const FRAME_WINDOW_SIZE = 60;
export const THERMAL_DOWN_THRESHOLD_MS = 18.0;
export const THERMAL_UP_THRESHOLD_MS = 12.5;
export const COOL_RECOVERY_FRAMES = 180;
const STEP_COOLDOWN_FRAMES = 60;

export class AdaptiveDprGuard {
  private readonly samples = new Float32Array(FRAME_WINDOW_SIZE);
  private index = 0;
  private filled = 0;
  private sumMs = 0;
  private stepIdx = 0;
  private cooldown = 0;
  private coolStreak = 0;

  get dprCap(): number {
    return DPR_STEPS[this.stepIdx];
  }

  get avgFrameMs(): number {
    return this.filled > 0 ? this.sumMs / this.filled : 16.67;
  }

  /** Resets rolling window and restores default 1.25 DPR cap. */
  reset(): void {
    this.samples.fill(0);
    this.index = 0;
    this.filled = 0;
    this.sumMs = 0;
    this.stepIdx = 0;
    this.cooldown = 0;
    this.coolStreak = 0;
  }

  /**
   * Records one rendered frame duration (ms).
   * Returns `true` if the DPR cap changed (stepped down OR recovered up).
   */
  recordFrame(frameMs: number): boolean {
    const clamped = Math.max(0, Math.min(200, frameMs));
    this.sumMs -= this.samples[this.index];
    this.samples[this.index] = clamped;
    this.sumMs += clamped;
    this.index = (this.index + 1) % FRAME_WINDOW_SIZE;
    if (this.filled < FRAME_WINDOW_SIZE) {
      this.filled++;
    }

    if (this.cooldown > 0) {
      this.cooldown--;
      return false;
    }

    if (this.filled < FRAME_WINDOW_SIZE) {
      return false;
    }

    const avg = this.avgFrameMs;

    if (avg > THERMAL_DOWN_THRESHOLD_MS) {
      this.coolStreak = 0;
      if (this.stepIdx < DPR_STEPS.length - 1) {
        this.stepIdx++;
        this.cooldown = STEP_COOLDOWN_FRAMES;
        return true;
      }
      return false;
    }

    if (this.stepIdx > 0 && avg < THERMAL_UP_THRESHOLD_MS) {
      this.coolStreak++;
      if (this.coolStreak >= COOL_RECOVERY_FRAMES) {
        this.stepIdx--;
        this.coolStreak = 0;
        this.cooldown = STEP_COOLDOWN_FRAMES;
        return true;
      }
    } else {
      this.coolStreak = 0;
    }

    return false;
  }
}
