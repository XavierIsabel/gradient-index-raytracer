/** Vector outlines of components: the zero contour of the inside function (min over the
 *  box planes and the shape's g, > 0 inside, as in grinray.component.Component.inside_value),
 *  traced by marching squares on a grid of about canvas resolution over the visible part. */
import { compileExpression } from "./expr";
import type { ComponentSpec } from "./types";
import { toPx, type Rect, type View } from "./view";

export type ShapeSpec = Pick<ComponentSpec, "center" | "size" | "shape" | "front" | "back" | "region">;
type G = (x: number, y: number, z: number) => number;
/** A polyline as alternating h, v world coordinates. */
export type Polyline = number[];

/** The shape's extra surfaces g_k(x, y, z) in local coordinates, as grinray.spec builds them. */
function surfaces(c: ShapeSpec): G[] | null {
  try {
    if (c.shape === "box") return [];
    if (c.shape === "surfaces") {
      const f1 = compileExpression(c.front), f2 = compileExpression(c.back);
      return [(x, y, z) => z - f1(x, y, z), (x, y, z) => f2(x, y, z) - z];
    }
    if (c.shape === "region") return [compileExpression(c.region)];
  } catch {
    return null; // not evaluable in the browser: no outline
  }
  return null;
}

/** Inside function of a component in world coordinates, or null when its expressions
 *  cannot be evaluated here. NaN surface values do not bound (as in Python). */
export function insideFunction(c: ShapeSpec): G | null {
  const gs = surfaces(c);
  if (!gs) return null;
  const [cx, cy, cz] = c.center;
  const [hx, hy, hz] = c.size.map((s) => s / 2);
  return (x, y, z) => {
    const u = x - cx, v = y - cy, w = z - cz;
    let m = Math.min(hx - Math.abs(u), hy - Math.abs(v), hz - Math.abs(w));
    for (const g of gs) {
      const s = g(u, v, w);
      if (s < m) m = s; // NaN compares false: ignored
    }
    return m;
  };
}

/** Zero contour of f over rect sampled on cols x rows nodes (marching squares, linear
 *  interpolation along cell edges, saddles resolved by the cell centre), joined into
 *  polylines; a closed loop repeats its first point at the end. */
export function contour(f: (h: number, v: number) => number, r: Rect, cols: number, rows: number): Polyline[] {
  const dh = (r.h1 - r.h0) / (cols - 1), dv = (r.v1 - r.v0) / (rows - 1);
  const val = new Float64Array(cols * rows);
  for (let j = 0; j < rows; j++) {
    const v = r.v0 + j * dv;
    for (let i = 0; i < cols; i++) {
      const s = f(r.h0 + i * dh, v);
      val[j * cols + i] = Number.isNaN(s) ? -Infinity : s;
    }
  }
  const inside = (k: number) => val[k] > 0;
  // edge ids: 2k = from node k to k + 1 (along h), 2k + 1 = from node k to k + cols (along v)
  const point = new Map<number, [number, number]>();
  const edgePoint = (e: number) => {
    let p = point.get(e);
    if (p) return p;
    const k = e >> 1, k2 = e & 1 ? k + cols : k + 1;
    const a = val[k], b = val[k2];
    const t = Number.isFinite(a) && Number.isFinite(b) ? a / (a - b) : a > b ? (Number.isFinite(a) ? 1 : 0) : 0.5;
    const i = k % cols, j = (k - i) / cols;
    p = e & 1 ? [r.h0 + i * dh, r.v0 + (j + t) * dv] : [r.h0 + (i + t) * dh, r.v0 + j * dv];
    point.set(e, p);
    return p;
  };
  const links = new Map<number, number[]>();
  const link = (a: number, b: number) => {
    (links.get(a) ?? links.set(a, []).get(a)!).push(b);
    (links.get(b) ?? links.set(b, []).get(b)!).push(a);
  };
  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < cols - 1; i++) {
      const a = j * cols + i, b = a + 1, c = a + cols + 1, d = a + cols;
      const ia = inside(a), ib = inside(b), ic = inside(c), id = inside(d);
      if (ia === ib && ib === ic && ic === id) continue;
      const e0 = 2 * a, e1 = 2 * b + 1, e2 = 2 * d, e3 = 2 * a + 1; // bottom, right, top, left
      const crossed = [ia !== ib && e0, ib !== ic && e1, id !== ic && e2, ia !== id && e3]
        .filter((e): e is number => e !== false);
      if (crossed.length === 2) { link(crossed[0], crossed[1]); continue; }
      const centre = (val[a] + val[b] + val[c] + val[d]) / 4 > 0;
      if (centre === ia) { link(e0, e1); link(e2, e3); } else { link(e0, e3); link(e1, e2); }
    }
  }
  const out: Polyline[] = [];
  const walk = (start: number) => {
    const line: Polyline = [...edgePoint(start)];
    let prev = -1, cur = start;
    for (;;) {
      const next = links.get(cur);
      if (!next) break;
      const k = next.findIndex((e) => e !== prev);
      if (k < 0) break;
      const n = next[k];
      next.splice(k, 1);
      const back = links.get(n)!;
      back.splice(back.indexOf(cur), 1);
      if (!back.length) links.delete(n);
      if (!next.length) links.delete(cur);
      line.push(...edgePoint(n));
      prev = cur; cur = n;
      if (n === start) break;
    }
    if (line.length >= 4) out.push(line);
  };
  // open ends first (contour leaving the grid), then closed loops
  for (const [e, l] of links) if (l.length === 1) walk(e);
  while (links.size) walk(links.keys().next().value!);
  return out;
}

/** Outline of a component on a view plane: "xz" = side view (h = z, v = x) at y = cut,
 *  "xy" = cross-section (h = x, v = y) at z = cut. Sampled every ~stepPx pixels over the
 *  part of the component's box that is visible; world-coordinate polylines. */
export function outlinePolylines(c: ShapeSpec, plane: "xz" | "xy", cut: number, view: View, stepPx = 1.5): Polyline[] {
  const g = insideFunction(c);
  if (!g) return [];
  const [ah, av, ac] = plane === "xz" ? [2, 0, 1] : [0, 1, 2];
  if (Math.abs(cut - c.center[ac]) > c.size[ac] / 2) return [];
  const f = plane === "xz" ? (h: number, v: number) => g(v, cut, h) : (h: number, v: number) => g(h, v, cut);
  const pxH = (view.h1 - view.h0) / view.width, pxV = (view.v1 - view.v0) / view.height;
  let dh = stepPx * pxH, dv = stepPx * pxV;
  // one cell beyond the box so its faces close the contour; no further than the view
  const lo = (a: number, d: number, v0: number) => Math.max(c.center[a] - c.size[a] / 2 - d, v0 - 2 * d);
  const hi = (a: number, d: number, v1: number) => Math.min(c.center[a] + c.size[a] / 2 + d, v1 + 2 * d);
  let r: Rect = { h0: lo(ah, dh, view.h0), h1: hi(ah, dh, view.h1), v0: lo(av, dv, view.v0), v1: hi(av, dv, view.v1) };
  if (r.h1 <= r.h0 || r.v1 <= r.v0) return [];
  const cells = ((r.h1 - r.h0) / dh) * ((r.v1 - r.v0) / dv);
  const MAX = 400_000;
  if (cells > MAX) { // keep dragging live: coarser grid for huge views
    const k = Math.sqrt(cells / MAX);
    dh *= k; dv *= k;
    r = { h0: lo(ah, dh, view.h0), h1: hi(ah, dh, view.h1), v0: lo(av, dv, view.v0), v1: hi(av, dv, view.v1) };
  }
  const cols = Math.max(2, Math.ceil((r.h1 - r.h0) / dh) + 1);
  const rows = Math.max(2, Math.ceil((r.v1 - r.v0) / dv) + 1);
  return contour(f, r, cols, rows);
}

/** SVG path data (pixels) for world-coordinate polylines. */
export function svgPath(lines: Polyline[], view: View): string {
  let d = "";
  for (const l of lines) {
    for (let i = 0; i < l.length; i += 2) {
      const [x, y] = toPx(view, l[i], l[i + 1]);
      d += `${i ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`;
    }
  }
  return d;
}
