import { describe, expect, it } from "vitest";
import { pendingImage, pixelRequest, pixelValue, regionsFor, type Layer, type PixelWindow, type Region } from "./raster";
import type { ImageGrid } from "./colormap";
import type { ShapeSpec } from "./outline";

/** Coarse node grid over [-1, 1]² with values f at the nodes (row = v). */
function coarse(f: (h: number, v: number) => number, rows = 8, cols = 8): { values: Float32Array; grid: ImageGrid } {
  const grid = { rows, cols, h0: -1, h1: 1, v0: -1, v1: 1 };
  const values = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    values[r * cols + c] = f(-1 + (2 * c) / (cols - 1), -1 + (2 * r) / (rows - 1));
  }
  return { values, grid };
}
const out: PixelWindow = { h0: -1, h1: 1, v0: -1, v1: 1, nx: 200, ny: 200 };
const centre = (w: PixelWindow, i: number, j: number) =>
  [w.h0 + ((i + 0.5) * (w.h1 - w.h0)) / w.nx, w.v0 + ((j + 0.5) * (w.v1 - w.v0)) / w.ny];
const disc = (r: number, h0 = 0, id = 0, half = r): Region => ({
  id, f: (h, v) => r - Math.hypot(h - h0, v), rect: { h0: h0 - half, h1: h0 + half, v0: -half, v1: half },
});
const one = (values: Float32Array, regions: Region[]): Layer[] => [{ values, weight: 1, regions }];

describe("pixel request for a view", () => {
  const view = { h0: 0, h1: 0.04, v0: -0.01, v1: 0.01, width: 800, height: 400 };
  it("covers exactly the plotted window at device-pixel resolution", () => {
    expect(pixelRequest(view, 2)).toEqual({ h0: 0, h1: 0.04, v0: -0.01, v1: 0.01, nx: 1600, ny: 800 });
    expect(pixelRequest(view, 1.25)).toMatchObject({ nx: 1000, ny: 500 });
  });
  it("is capped, keeping the aspect ratio", () => {
    const r = pixelRequest(view, 4, 1_500_000);
    expect(r.nx * r.ny).toBeLessThanOrEqual(1_500_000);
    expect(r.nx / r.ny).toBeCloseTo(2, 2);
  });
});

describe("value of an image at a point", () => {
  it("is the pixel that contains the point (row 0 = bottom), null outside", () => {
    const w: PixelWindow = { h0: 0, h1: 4, v0: 0, v1: 2, nx: 4, ny: 2 };
    const values = new Float32Array([0, 1, 2, 3, 4, 5, 6, 7]);
    expect(pixelValue(values, w, 2.5, 1.5)).toBe(6);
    expect(pixelValue(values, w, 0.1, 0.1)).toBe(0);
    expect(pixelValue(values, w, 5, 1)).toBeNull();
  });
});

describe("pending image from a coarse grid", () => {
  it("without regions it interpolates the nodes bilinearly", () => {
    const { values, grid } = coarse((h, v) => 2 * h + v);
    const img = pendingImage(one(values, []), grid, out, []);
    for (const [i, j] of [[3, 7], [100, 50], [150, 199]]) {
      const [h, v] = centre(out, i, j);
      expect(img[j * out.nx + i]).toBeCloseTo(2 * h + v, 5);
    }
  });
  it("gives colour exactly inside a sharp region and none outside it", () => {
    const reg = disc(0.6);
    const { values, grid } = coarse((h, v) => (reg.f(h, v) > 0 ? 1 : 0));
    const plain = pendingImage(one(values, []), grid, out, []);
    const img = pendingImage(one(values, [reg]), grid, out, [reg]);
    let bleed = 0;
    for (let j = 0; j < out.ny; j++) for (let i = 0; i < out.nx; i++) {
      const [h, v] = centre(out, i, j);
      const k = j * out.nx + i;
      if (reg.f(h, v) > 0) expect(img[k]).toBe(1);
      else {
        expect(img[k]).toBe(0);
        if (plain[k] > 0) bleed++;
      }
    }
    expect(bleed).toBeGreaterThan(0); // unclipped, the coarse grid smears across the edge
  });
  it("keeps touching regions apart (each takes its own nodes)", () => {
    const a = disc(0.5, -0.5, 0), b = disc(0.5, 0.5, 1);
    const { values, grid } = coarse((h, v) => (a.f(h, v) > 0 ? 1 : b.f(h, v) > 0 ? 2 : 0), 16, 16);
    const img = pendingImage(one(values, [a, b]), grid, out, [a, b]);
    for (let j = 0; j < out.ny; j++) for (let i = 0; i < out.nx; i++) {
      const [h, v] = centre(out, i, j);
      const want = a.f(h, v) > 0 ? 1 : b.f(h, v) > 0 ? 2 : 0;
      expect(img[j * out.nx + i]).toBe(want);
    }
  });
});

describe("pending image between two layers of a volume", () => {
  it("takes each layer's nodes by that layer's own shape; outside in the footprint is ambient", () => {
    // a cone-like component: radius 0.3 on layer 0, 0.9 on layer 1, 0.6 on the plane between
    const lay0 = disc(0.3, 0, 0, 0.95), lay1 = disc(0.9, 0, 0, 0.95), plane = disc(0.6, 0, 0, 0.95);
    const v0 = coarse((h, v) => (lay0.f(h, v) > 0 ? 1 : 0), 16, 16).values;
    const { values: v1, grid } = coarse((h, v) => (lay1.f(h, v) > 0 ? 1 : 0), 16, 16);
    const layers: Layer[] = [{ values: v0, weight: 0.5, regions: [lay0] }, { values: v1, weight: 0.5, regions: [lay1] }];
    const img = pendingImage(layers, grid, out, [plane]);
    for (let j = 0; j < out.ny; j++) for (let i = 0; i < out.nx; i++) {
      const [h, v] = centre(out, i, j);
      expect(img[j * out.nx + i]).toBe(plane.f(h, v) > 0 ? 1 : 0);
    }
  });
});

describe("regions of components on a plane", () => {
  const lens: ShapeSpec = { center: [0, 0, 0.01], size: [0.01, 0.01, 0.004], shape: "surfaces",
    front: "0.001 - (x**2 + y**2)/0.02", back: "0.002", region: "" };
  it("side view (h = z, v = x) at the y cut: the inside function and the box footprint", () => {
    const [r] = regionsFor([lens], "xz", 0);
    expect(r.id).toBe(0);
    expect(r.rect).toEqual({ h0: 0.008, h1: 0.012, v0: -0.005, v1: 0.005 });
    // inside between the front surface (local z = 0.001 on the axis) and the back (0.002)
    expect(r.f(0.0115, 0)).toBeGreaterThan(0);
    expect(r.f(0.0105, 0)).toBeLessThan(0);
  });
  it("leaves out components the cut misses or that cannot be evaluated here", () => {
    expect(regionsFor([lens], "xy", 0.02)).toEqual([]);
    expect(regionsFor([{ ...lens, front: "besselj(0, x)" }], "xz", 0)).toEqual([]);
    expect(regionsFor([{ ...lens, shape: "box" }], "xy", 0.01)).toHaveLength(1);
    expect(regionsFor([{ ...lens, center: [0, 0, 1] }, lens], "xy", 0.01).map((r) => r.id)).toEqual([1]);
  });
});
