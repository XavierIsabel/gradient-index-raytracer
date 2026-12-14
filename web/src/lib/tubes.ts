/** Ray tubes in the browser: the same exact deposit as grinray.tubes (golden: tube_cases.json).
 *  Each tube spreads its power over the quadrilateral of its four rays on the sensor
 *  (triangles A-B-C and A-C-D); pixels wholly inside a triangle take their full area,
 *  pixels on its edges are clipped exactly; a tube shrunk to a point goes to its pixel. */
import type { Sensor } from "./imaging";

type Pt = [number, number];
const POINT = 1e-12; // quad area (pixel²) below which a tube counts as a point

const signed = (a: Pt, b: Pt, c: Pt) => 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));

/** Keep the part of poly with p[axis] <= bound (below) or >= bound. */
function clip(poly: Pt[], axis: 0 | 1, bound: number, below: boolean): Pt[] {
  const out: Pt[] = [];
  const s = below ? 1 : -1;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    const da = s * (bound - a[axis]), db = s * (bound - b[axis]);
    if (da >= 0) out.push(a);
    if ((da >= 0) !== (db >= 0)) {
      const t = da / (da - db);
      out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
    }
  }
  return out;
}

function area(poly: Pt[]): number {
  let s = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    s += a[0] * b[1] - b[0] * a[1];
  }
  return 0.5 * Math.abs(s);
}

/** Area of triangle t inside the box [x0, x1] × [y0, y1] (same clip order as Python). */
export function clipArea(t: Pt[], x0: number, x1: number, y0: number, y1: number): number {
  let p = clip(t, 0, x0, false);
  p = clip(p, 0, x1, true);
  p = clip(p, 1, y0, false);
  p = clip(p, 1, y1, true);
  return p.length ? area(p) : 0;
}

function rasterise(img: Float64Array, nu: number, nv: number, t: Pt[], w: number) {
  const a = Math.abs(signed(t[0], t[1], t[2]));
  if (!(a > 0) || w === 0) return;
  const orient = Math.sign(signed(t[0], t[1], t[2]));
  const xs = t.map((p) => p[0]), ys = t.map((p) => p[1]);
  const x0 = Math.max(0, Math.floor(Math.min(...xs))), x1 = Math.min(nu, Math.ceil(Math.max(...xs)));
  const y0 = Math.max(0, Math.floor(Math.min(...ys))), y1 = Math.min(nv, Math.ceil(Math.max(...ys)));
  for (let iy = y0; iy < y1; iy++) {
    for (let ix = x0; ix < x1; ix++) {
      const cs: Pt[] = [[ix, iy], [ix + 1, iy], [ix + 1, iy + 1], [ix, iy + 1]];
      let full = true, empty = false;
      for (let j = 0; j < 3; j++) {
        const p = t[j], q = t[(j + 1) % 3];
        let allIn = true, allOut = true;
        for (const c of cs) {
          const side = ((q[0] - p[0]) * (c[1] - p[1]) - (q[1] - p[1]) * (c[0] - p[0])) * orient;
          if (!(side >= 0)) allIn = false;
          if (!(side <= 0)) allOut = false;
        }
        full &&= allIn;
        empty ||= allOut;
      }
      const frac = full ? 1 / a : empty ? 0 : clipArea(t, ix, ix + 1, iy, iy + 1) / a;
      if (frac) img[iy * nu + ix] += w * frac;
    }
  }
}

/** Power per pixel (rows from v = −h/2, columns from u = −w/2) from tubes (float32 for
 *  display; the accumulation is float64, see depositTubes64). */
export function depositTubes(uv: Float32Array, detected: (r: number) => boolean, corners: Int32Array,
                             power: ArrayLike<number>, s: Sensor): Float32Array {
  return Float32Array.from(depositTubes64(uv, detected, corners, power, s));
}

export function depositTubes64(uv: Float32Array, detected: (r: number) => boolean, corners: Int32Array,
                               power: ArrayLike<number>, s: Sensor): Float64Array {
  const [nu, nv] = s.pixels;
  const img = new Float64Array(nu * nv);
  const dx = s.width / nu, dy = s.height / nv;
  for (let k = 0; k < corners.length / 4; k++) {
    const ids = [corners[4 * k], corners[4 * k + 1], corners[4 * k + 2], corners[4 * k + 3]];
    if (!ids.every((r) => detected(r))) continue;
    const q = ids.map((r) => [(uv[2 * r] + s.width / 2) / dx, (uv[2 * r + 1] + s.height / 2) / dy] as Pt);
    const t1 = [q[0], q[1], q[2]], t2 = [q[0], q[2], q[3]];
    const a1 = Math.abs(signed(t1[0], t1[1], t1[2])), a2 = Math.abs(signed(t2[0], t2[1], t2[2]));
    const p = power[k];
    if (a1 + a2 < POINT) {
      const cx = Math.floor((q[0][0] + q[1][0] + q[2][0] + q[3][0]) / 4);
      const cy = Math.floor((q[0][1] + q[1][1] + q[2][1] + q[3][1]) / 4);
      if (cx >= 0 && cx < nu && cy >= 0 && cy < nv) img[cy * nu + cx] += p;
      continue;
    }
    rasterise(img, nu, nv, t1, (p * a1) / (a1 + a2));
    rasterise(img, nu, nv, t2, (p * a2) / (a1 + a2));
  }
  return img;
}
