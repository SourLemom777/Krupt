/**
 * Guarded micro-haptics for mobile touch confirmation on pickup and ledge vault.
 * Safely no-ops on desktop, iOS Safari, or sandboxed iframes without vibration API.
 */
export function triggerMicroHaptic(durationMs = 12): void {
  try {
    if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
      navigator.vibrate(durationMs);
    }
  } catch {
    // Ignore blocked or unsupported Vibration API calls
  }
}
