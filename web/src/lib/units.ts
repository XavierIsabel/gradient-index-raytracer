export const mm = (m: number) => m * 1e3;
export const m = (mm: number) => mm * 1e-3;
export const fmtMm = (v: number) => `${+(v * 1e3).toPrecision(4)} mm`;
