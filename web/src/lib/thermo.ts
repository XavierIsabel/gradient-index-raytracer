import type { Vec3 } from "./types";

export type Shade = "n" | "T" | "p";
export interface FieldProfile { title: string; text: string; note: string }

/** Up to 6 significant digits, no trailing zeros (293.15, 101325, 10000). */
const num = (v: number) => String(+v.toPrecision(6));

function profiles(size: Vec3, base: number, bump: number, across: number, unit: string): FieldProfile[] {
  const sigma = num(0.15 * Math.min(...size));
  const b = num(base);
  return [
    { title: "uniform", text: b, note: `${b} ${unit} everywhere` },
    { title: "Gaussian hot spot", text: `${b} + ${num(bump)}*exp(-(x**2 + y**2 + z**2)/(2*${sigma}**2))`,
      note: `+${num(bump)} ${unit} at the centre, σ = ${num(+sigma * 1e3)} mm` },
    { title: "linear gradient", text: `${b} + ${num(across / size[0])}*x`,
      note: `${num(across)} ${unit} across the box along x` },
  ];
}

export const temperatureProfiles = (size: Vec3, ambientT: number) => profiles(size, ambientT, 300, 50, "K");
export const pressureProfiles = (size: Vec3, ambientP: number) => profiles(size, ambientP, 1e4, 1000, "Pa");

export function shadeLabel(shade: Shade): string {
  return { n: "n − n_amb", T: "T − T_amb (K)", p: "p − p_amb (Pa)" }[shade];
}

export function formatReadout(shade: Shade, delta: number, reference: number): string {
  const v = reference + delta;
  if (shade === "n") return `n = ${v.toFixed(8)}`;
  return shade === "T" ? `T = ${v.toFixed(1)} K` : `p = ${Math.round(v)} Pa`;
}

export function warningsByPath(list: { path: string; message: string }[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (const w of list) out[w.path] = out[w.path] ? `${out[w.path]}; ${w.message}` : w.message;
  return out;
}
