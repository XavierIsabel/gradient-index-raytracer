import type { FieldError, Grid, Preview, Range, RunResult, Spec } from "./types";
import type { Shade } from "./thermo";
import type { PixelWindow } from "./raster";

export function decodeGrid(b: { shape: number[]; data: string }): Grid {
  const bin = atob(b.data);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return { shape: b.shape, data: new Float32Array(bytes.buffer) };
}

export type Result<T> = { ok: true; data: T } | { ok: false; status: number; errors: FieldError[] };

async function send<T>(method: string, url: string, body?: unknown): Promise<Result<T>> {
  const res = await fetch(url, {
    method, headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const json = await res.json().catch(() => ({}));
  if (res.ok) return { ok: true, data: json as T };
  const errors: FieldError[] = json.errors ?? [{ path: "", message: json.detail ?? res.statusText }];
  return { ok: false, status: res.status, errors };
}

export const getJSON = <T>(url: string) => send<T>("GET", url);
export const putJSON = <T>(url: string, body: unknown) => send<T>("PUT", url, body);

export async function fetchPreview(spec: Spec, yCut: number, line = 0, quantity: Shade = "n"): Promise<Result<Preview>> {
  const r = await send<any>("POST", "/api/preview", { spec, y_cut: yCut, line, quantity });
  if (!r.ok) return r;
  return { ok: true, data: { ...r.data, side: decodeGrid(r.data.side), volume: decodeGrid(r.data.volume) } };
}

/** quantity − ambient (n, T or p) at the pixel centres of w on a plane ("xz" = side view at y = cut, "xy" =
 *  cross-section at z = cut); the server may return fewer pixels (it caps the count). */
export async function fetchPixelSlice(spec: Spec, plane: "xz" | "xy", cut: number, w: PixelWindow, line = 0, quantity: Shade = "n"): Promise<Result<{ win: PixelWindow; values: Float32Array; reference: number }>> {
  const r = await send<any>("POST", "/api/slice", { spec, plane, cut, window: [w.h0, w.h1, w.v0, w.v1], nx: w.nx, ny: w.ny, line, quantity });
  if (!r.ok) return r;
  const g = decodeGrid(r.data.slice);
  return { ok: true, data: { win: { ...w, ny: g.shape[0], nx: g.shape[1] }, values: g.data, reference: r.data.reference } };
}

export const runSpec = (spec: Spec) => send<RunResult>("POST", "/api/run", { spec });
export const dispersesLike = (key: string, lam_ref: number, T_ref: number) =>
  send<{ term: string; n_valid: Range[]; n_source: string }>("POST", "/api/disperses-like", { key, lam_ref, T_ref });
