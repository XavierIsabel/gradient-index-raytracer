/** How the main area is shared between the scene (left) and the sensor (right):
 *  the scene's fraction of the width, 0 (sensor only) … 1 (scene only). */
export const DEFAULT_SPLIT = 0.65;
const SNAP = 0.04; // this close to an end, the divider snaps to it
const KEY = "grinray.split";

type Store = { getItem(k: string): string | null; setItem(k: string, v: string): void };

/** The split with the divider at pointer x in a row starting at left, width wide. */
export function splitAt(x: number, left: number, width: number): number {
  const f = Math.min(1, Math.max(0, (x - left) / Math.max(width, 1)));
  return f < SNAP ? 0 : f > 1 - SNAP ? 1 : f;
}

export function loadSplit(store: Store | undefined = globalThis.localStorage): number {
  try {
    const v = Number(store?.getItem(KEY));
    return store?.getItem(KEY) != null && Number.isFinite(v) && v >= 0 && v <= 1 ? v : DEFAULT_SPLIT;
  } catch {
    return DEFAULT_SPLIT;
  }
}

export function saveSplit(f: number, store: Store | undefined = globalThis.localStorage): void {
  try { store?.setItem(KEY, String(f)); } catch { /* storage blocked: keep it for this session */ }
}
