/** The sensor view's grey scale: which power is white, linear or log, and the legend. */
export const LOG_DECADES = 4; // log scale: white = the maximum, black = 1e-4 of it and below
const KEY = "grinray.sensorScale";

export type ScaleSettings = { log: boolean; shared: boolean };
const DEFAULT: ScaleSettings = { log: false, shared: false };
type Store = { getItem(k: string): string | null; setItem(k: string, v: string): void };

/** Grey level 0 (black) … 1 (white) of power v when `white` is the power shown white. */
export function grayLevel(v: number, white: number, log: boolean): number {
  if (!(white > 0) || !(v > 0)) return 0;
  if (!log) return Math.min(1, v / white);
  return Math.min(1, Math.max(0, 1 + Math.log10(v / white) / LOG_DECADES));
}

export function imageMax(img: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < img.length; i++) if (img[i] > m) m = img[i];
  return m;
}

/** White: the image's own maximum, or with `shared` the larger of it and the other image's. */
export function whiteLevel(own: number, other: number | null, shared: boolean): number {
  return shared && other != null ? Math.max(own, other) : own;
}

const pct = (r: number) => `${Number((100 * r).toPrecision(2))} %`;

/** "linear, white = 2.4e-4 W/pixel", plus with a shared scale how bright the other image gets. */
export function scaleLegend(o: { white: number; log: boolean; other?: { label: string; max: number } }): string {
  if (!(o.white > 0)) return "no light on the sensor";
  let s = `${o.log ? `log, ${LOG_DECADES} decades` : "linear"}, white = ${o.white.toExponential(1)} W/pixel`;
  if (o.other) s += ` · ${o.other.label} max = ${pct(o.other.max / o.white)} of white`;
  return s;
}

export function loadScale(store: Store | undefined = globalThis.localStorage): ScaleSettings {
  try {
    const v = JSON.parse(store?.getItem(KEY) ?? "null");
    return v && typeof v === "object" ? { log: v.log === true, shared: v.shared === true } : { ...DEFAULT };
  } catch {
    return { ...DEFAULT };
  }
}

export function saveScale(s: ScaleSettings, store: Store | undefined = globalThis.localStorage): void {
  try { store?.setItem(KEY, JSON.stringify(s)); } catch { /* storage blocked: keep it for this session */ }
}
