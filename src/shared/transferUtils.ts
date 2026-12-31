/**
 * Safe transferable ArrayBuffer filter for Web Worker postMessage payloads.
 * Strictly excludes empty (byteLength === 0) and duplicate buffers so shared
 * empty backing stores are never transferred/neutered.
 */
export function filterNonEmptyTransferables(buffers: readonly ArrayBufferLike[]): ArrayBuffer[] {
  const out: ArrayBuffer[] = [];
  const seen = new Set<ArrayBuffer>();
  for (let i = 0; i < buffers.length; i++) {
    const buf = buffers[i];
    if (!(buf instanceof ArrayBuffer) || buf.byteLength <= 0 || seen.has(buf)) continue;
    seen.add(buf);
    out.push(buf);
  }
  return out;
}
