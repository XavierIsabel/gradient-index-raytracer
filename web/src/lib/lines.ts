import type { Line, Range } from "./types";

export const COMMON_LINES: { title: string; lines: Line[] }[] = [
  { title: "F/d/C (486.1 / 587.6 / 656.3 nm)", lines: [486.13e-9, 587.56e-9, 656.27e-9].map((lam) => ({ lam, weight: 1 })) },
  { title: "single 550 nm", lines: [{ lam: 550e-9, weight: 1 }] },
  { title: "lasers 405 / 532 / 633 nm", lines: [405e-9, 532e-9, 632.8e-9].map((lam) => ({ lam, weight: 1 })) },
];

const UNIT = {
  lam: { sym: "λ", unit: "nm", scale: 1e9 }, T: { sym: "T", unit: "K", scale: 1 },
  p: { sym: "p", unit: "Pa", scale: 1 },
} as const;
const num = (v: number) => String(+v.toPrecision(6));

/** "λ 310–2500 nm", "T 253.15–343.15 K", "p 0–1e+06 Pa" (display units). */
export function formatRange(r: Range): string {
  const u = UNIT[r.var];
  return `${u.sym} ${num(r.min * u.scale)}–${num(r.max * u.scale)} ${u.unit}`;
}

/** The inverse of formatRange (also "lam" for λ and "-" for "–"); null if unreadable. */
export function parseRange(text: string): Range | null {
  const m = text.trim().match(/^(λ|lam|T|p)\s+([-\d.e+]+)\s*[–-]\s*([-\d.e+]+)\s*(nm|K|Pa)?$/i);
  if (!m) return null;
  const v = (m[1] === "λ" || m[1].toLowerCase() === "lam" ? "lam" : m[1]) as Range["var"];
  const s = UNIT[v].scale, lo = Number(m[2]) / s, hi = Number(m[3]) / s;
  return Number.isFinite(lo) && Number.isFinite(hi) ? { var: v, min: lo, max: hi } : null;
}
