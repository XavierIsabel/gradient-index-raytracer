/** World <-> pixel mapping for a 2D view; h = horizontal axis, v = vertical (upward). */
export interface View { h0: number; h1: number; v0: number; v1: number; width: number; height: number }
export interface Rect { h0: number; h1: number; v0: number; v1: number }
export type Handle = "body" | "h0" | "h1" | "v0" | "v1";

export function toPx(v: View, h: number, a: number): [number, number] {
  return [((h - v.h0) / (v.h1 - v.h0)) * v.width, ((v.v1 - a) / (v.v1 - v.v0)) * v.height];
}

export function fromPx(v: View, px: number, py: number): [number, number] {
  return [v.h0 + (px / v.width) * (v.h1 - v.h0), v.v1 - (py / v.height) * (v.v1 - v.v0)];
}

/** Which part of r is under (px, py): an edge within tol pixels, the body, or nothing. */
export function hitRect(v: View, r: Rect, px: number, py: number, tol = 6): Handle | null {
  const [x0, y1] = toPx(v, r.h0, r.v0);
  const [x1, y0] = toPx(v, r.h1, r.v1);
  const inX = px >= x0 - tol && px <= x1 + tol;
  const inY = py >= y0 - tol && py <= y1 + tol;
  if (!inX || !inY) return null;
  if (Math.abs(px - x0) <= tol) return "h0";
  if (Math.abs(px - x1) <= tol) return "h1";
  if (Math.abs(py - y0) <= tol) return "v1";
  if (Math.abs(py - y1) <= tol) return "v0";
  return px > x0 && px < x1 && py > y0 && py < y1 ? "body" : null;
}

/** New rect after dragging `handle` by (dh, dv) world units; sizes stay >= minSize. */
export function dragRect(r: Rect, handle: Handle, dh: number, dv: number, minSize: number): Rect {
  const o = { ...r };
  if (handle === "body") return { h0: r.h0 + dh, h1: r.h1 + dh, v0: r.v0 + dv, v1: r.v1 + dv };
  if (handle === "h0") o.h0 = Math.min(r.h0 + dh, r.h1 - minSize);
  if (handle === "h1") o.h1 = Math.max(r.h1 + dh, r.h0 + minSize);
  if (handle === "v0") o.v0 = Math.min(r.v0 + dv, r.v1 - minSize);
  if (handle === "v1") o.v1 = Math.max(r.v1 + dv, r.v0 + minSize);
  return o;
}
