/** Shading images of n − n_amb on the canvas.
 *
 *  Accurate images come from the server at the canvas's device-pixel resolution over
 *  exactly the plotted window (one sample = one screen pixel). Until one arrives, the
 *  pending image is built here from the coarse preview grid, clipped to the components'
 *  exact inside functions: a pixel inside a component interpolates only nodes inside that
 *  component (each node judged at its own position, also between the layers of the
 *  volume), a pixel in a component's box but outside its shape is ambient (smooth and
 *  sharp shapes are both ambient there), and elsewhere only outside nodes count. So the
 *  edge sits on the true outline, never on the coarse grid's staircase. */
import type { ImageGrid } from "./colormap";
import { insideFunction, type ShapeSpec } from "./outline";
import type { Rect, View } from "./view";

/** An image of nx × ny pixels over a window; samples at pixel centres, row 0 = v0. */
export interface PixelWindow { h0: number; h1: number; v0: number; v1: number; nx: number; ny: number }
/** A component (index id) on a plane: inside function f(h, v) > 0 and its box footprint. */
export interface Region { id: number; f: (h: number, v: number) => number; rect: Rect }
/** Coarse node values on one plane, weighted, with the regions on that plane. */
export interface Layer { values: Float32Array; weight: number; regions: Region[] }

export const MAX_PIXELS = 1_500_000;

/** The request for an accurate image of a view: its window at device-pixel resolution. */
export function pixelRequest(view: View, dpr: number, max = MAX_PIXELS): PixelWindow {
  let nx = Math.max(1, Math.round(view.width * dpr)), ny = Math.max(1, Math.round(view.height * dpr));
  if (nx * ny > max) {
    const k = Math.sqrt(max / (nx * ny));
    nx = Math.max(1, Math.floor(nx * k)); ny = Math.max(1, Math.floor(ny * k));
  }
  return { h0: view.h0, h1: view.h1, v0: view.v0, v1: view.v1, nx, ny };
}

/** Value of the pixel containing (h, v), or null outside the image. */
export function pixelValue(values: Float32Array, w: PixelWindow, h: number, v: number): number | null {
  const i = Math.floor(((h - w.h0) / (w.h1 - w.h0)) * w.nx);
  const j = Math.floor(((v - w.v0) / (w.v1 - w.v0)) * w.ny);
  if (i < 0 || j < 0 || i >= w.nx || j >= w.ny) return null;
  return values[j * w.nx + i];
}

/** Components cut by the plane ("xz": h = z, v = x at y = cut; "xy": h = x, v = y at
 *  z = cut) whose shape can be evaluated in the browser. */
export function regionsFor(comps: ShapeSpec[], plane: "xz" | "xy", cut: number): Region[] {
  const [ah, av, ac] = plane === "xz" ? [2, 0, 1] : [0, 1, 2];
  const out: Region[] = [];
  for (const [id, c] of comps.entries()) {
    if (Math.abs(cut - c.center[ac]) > c.size[ac] / 2) continue;
    const g = insideFunction(c);
    if (!g) continue;
    const f = plane === "xz" ? (h: number, v: number) => g(v, cut, h) : (h: number, v: number) => g(h, v, cut);
    out.push({ id, f, rect: { h0: c.center[ah] - c.size[ah] / 2, h1: c.center[ah] + c.size[ah] / 2,
                          v0: c.center[av] - c.size[av] / 2, v1: c.center[av] + c.size[av] / 2 } });
  }
  return out;
}

const inRect = (r: Rect, h: number, v: number) => h >= r.h0 && h <= r.h1 && v >= r.v0 && v <= r.v1;
/** Id of the region (h, v) is inside; -2 in a region's box but outside its shape; else -1. */
function label(regions: Region[], h: number, v: number): number {
  let out = -1;
  for (const r of regions) {
    if (!inRect(r.rect, h, v)) continue;
    if (r.f(h, v) > 0) return r.id;
    out = -2;
  }
  return out;
}

/** Coarse node values (grid: row r at v0 + r (v1 − v0)/(rows − 1)) of one or more layers
 *  resampled at the pixel centres of `out`: the weighted bilinear mean over the nodes
 *  whose label (judged with their layer's regions) is the pixel's (judged with
 *  `regions`). A pixel in a box outside its shape is 0 (ambient). With no matching node,
 *  a pixel inside a region takes the nearest such node in the surrounding 4 × 4 (else
 *  the plain mean); one outside takes 0. */
export function pendingImage(layers: Layer[], g: ImageGrid, out: PixelWindow, regions: Region[]): Float32Array {
  const { rows, cols } = g;
  const labels = layers.map((L) => {
    const lab = new Int16Array(rows * cols).fill(-1);
    if (!L.regions.length) return lab;
    for (let r = 0; r < rows; r++) {
      const v = g.v0 + (r * (g.v1 - g.v0)) / Math.max(1, rows - 1);
      for (let c = 0; c < cols; c++) {
        const l = label(L.regions, g.h0 + (c * (g.h1 - g.h0)) / Math.max(1, cols - 1), v);
        lab[r * cols + c] = l === -2 ? -1 : l; // nodes outside shapes count as outside
      }
    }
    return lab;
  });
  const img = new Float32Array(out.nx * out.ny);
  const sh = (cols - 1) / (g.h1 - g.h0), sv = (rows - 1) / (g.v1 - g.v0);
  const k = [0, 0, 0, 0], w = [0, 0, 0, 0];
  for (let j = 0; j < out.ny; j++) {
    const v = out.v0 + ((j + 0.5) * (out.v1 - out.v0)) / out.ny;
    const tv = Math.min(rows - 1, Math.max(0, (v - g.v0) * sv));
    const r0 = Math.min(Math.max(0, rows - 2), Math.floor(tv)), fv = tv - r0;
    const r1 = Math.min(rows - 1, r0 + 1);
    for (let i = 0; i < out.nx; i++) {
      const h = out.h0 + ((i + 0.5) * (out.h1 - out.h0)) / out.nx;
      const lab = regions.length ? label(regions, h, v) : -1;
      if (lab === -2) { img[j * out.nx + i] = 0; continue; }
      const th = Math.min(cols - 1, Math.max(0, (h - g.h0) * sh));
      const c0 = Math.min(Math.max(0, cols - 2), Math.floor(th)), fh = th - c0;
      const c1 = Math.min(cols - 1, c0 + 1);
      k[0] = r0 * cols + c0; k[1] = r0 * cols + c1; k[2] = r1 * cols + c0; k[3] = r1 * cols + c1;
      w[0] = (1 - fh) * (1 - fv); w[1] = fh * (1 - fv); w[2] = (1 - fh) * fv; w[3] = fh * fv;
      let s = 0, ws = 0, all = 0;
      for (let L = 0; L < layers.length; L++) {
        const vals = layers[L].values, labs = labels[L], lw = layers[L].weight;
        for (let q = 0; q < 4; q++) {
          all += lw * w[q] * vals[k[q]];
          if (labs[k[q]] === lab) { s += lw * w[q] * vals[k[q]]; ws += lw * w[q]; }
        }
      }
      let val: number;
      if (ws > 0) val = s / ws;
      else if (lab < 0) val = 0;
      else {
        let best = Infinity, bestV = all;
        for (let L = 0; L < layers.length; L++) {
          for (let rr = Math.max(0, r0 - 1); rr <= Math.min(rows - 1, r0 + 2); rr++) {
            for (let cc = Math.max(0, c0 - 1); cc <= Math.min(cols - 1, c0 + 2); cc++) {
              const n = rr * cols + cc;
              if (labels[L][n] !== lab) continue;
              const d = (rr - tv) ** 2 + (cc - th) ** 2;
              if (d < best) { best = d; bestV = layers[L].values[n]; }
            }
          }
        }
        val = bestV;
      }
      img[j * out.nx + i] = val;
    }
  }
  return img;
}
