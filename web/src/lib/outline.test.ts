import { describe, expect, it } from "vitest";
import { contour, insideFunction, outlinePolylines, svgPath, type ShapeSpec } from "./outline";
import type { View } from "./view";

const box = (over: Partial<ShapeSpec> = {}): ShapeSpec => ({
  center: [0, 0, 0.01], size: [0.01, 0.008, 0.02], shape: "box", front: "", back: "", region: "", ...over,
});
const radius = (pts: number[], i: number) => Math.hypot(pts[i], pts[i + 1]);

describe("marching squares contour", () => {
  it("traces a circle as one closed polyline on the zero level", () => {
    const r = 0.3;
    const lines = contour((h, v) => r * r - h * h - v * v, { h0: -1, h1: 1, v0: -1, v1: 1 }, 81, 61);
    expect(lines.length).toBe(1);
    const pts = lines[0];
    expect(pts.length).toBeGreaterThan(40);
    for (let i = 0; i < pts.length; i += 2) expect(Math.abs(radius(pts, i) - r)).toBeLessThan(2e-3);
    // closed: the last point repeats the first
    expect(pts[pts.length - 2]).toBeCloseTo(pts[0], 12);
    expect(pts[pts.length - 1]).toBeCloseTo(pts[1], 12);
  });
  it("gives nothing when the function has no zero crossing", () => {
    expect(contour(() => 1, { h0: 0, h1: 1, v0: 0, v1: 1 }, 10, 10)).toEqual([]);
    expect(contour(() => -1, { h0: 0, h1: 1, v0: 0, v1: 1 }, 10, 10)).toEqual([]);
  });
  it("separates two touching-corner blobs (saddle cells) into two loops", () => {
    const f = (h: number, v: number) => Math.max(0.2 - Math.hypot(h - 0.3, v - 0.3), 0.2 - Math.hypot(h + 0.3, v + 0.3));
    expect(contour(f, { h0: -1, h1: 1, v0: -1, v1: 1 }, 64, 64).length).toBe(2);
  });
});

describe("inside function of a component (world coordinates, > 0 inside)", () => {
  it("box: distance to the nearest face", () => {
    const g = insideFunction(box())!;
    expect(g(0, 0, 0.01)).toBeCloseTo(0.004, 12); // half of y size
    expect(g(0.004, 0, 0.01)).toBeCloseTo(0.001, 12);
    expect(g(0.006, 0, 0.01)).toBeLessThan(0);
  });
  it("region: g(x, y, z) > 0 in local coordinates, cut by the box", () => {
    const g = insideFunction(box({ shape: "region", region: "0.003**2 - x**2 - y**2" }))!;
    expect(g(0.0029, 0, 0.01)).toBeGreaterThan(0);
    expect(g(0.0031, 0, 0.01)).toBeLessThan(0);
    expect(g(0, 0, 0.021)).toBeLessThan(0); // beyond the box's back face
  });
  it("surfaces: inside between front z = f1(x, y) and back z = f2(x, y)", () => {
    const g = insideFunction(box({ shape: "surfaces", front: "-0.005 + 100*x**2", back: "0.005" }))!;
    expect(g(0, 0, 0.01)).toBeGreaterThan(0);
    expect(g(0, 0, 0.01 - 0.0051)).toBeLessThan(0);
    expect(g(0.004, 0, 0.01 - 0.0051)).toBeLessThan(0); // front at z = -0.0034 there
    expect(g(0.004, 0, 0.01 - 0.003)).toBeGreaterThan(0);
    expect(g(0, 0, 0.01 + 0.0051)).toBeLessThan(0);
  });
  it("a surface that is NaN somewhere does not bound there (as in Python)", () => {
    const g = insideFunction(box({ shape: "region", region: "sqrt(x)" }))!;
    expect(g(-0.001, 0, 0.01)).toBeCloseTo(0.004, 12);
  });
  it("returns null when an expression cannot be evaluated in the browser", () => {
    expect(insideFunction(box({ shape: "region", region: "foo(x)" }))).toBeNull();
    expect(insideFunction(box({ shape: "surfaces", front: "", back: "0" }))).toBeNull();
    expect(insideFunction(box({ shape: "blob" as ShapeSpec["shape"] }))).toBeNull();
  });
});

describe("outline of a component on a view plane", () => {
  const sphere = box({ center: [0, 0, 0.01], size: [0.01, 0.01, 0.01], shape: "region",
    region: "0.004**2 - x**2 - y**2 - z**2" });
  const side: View = { h0: 0, h1: 0.02, v0: -0.01, v1: 0.01, width: 400, height: 400 };
  it("side view (h = z, v = x) at a y cut: a circle of the right radius", () => {
    const lines = outlinePolylines(sphere, "xz", 0.002, side);
    expect(lines.length).toBe(1);
    const r = Math.sqrt(0.004 ** 2 - 0.002 ** 2);
    const pts = lines[0];
    for (let i = 0; i < pts.length; i += 2) {
      expect(Math.abs(Math.hypot(pts[i] - 0.01, pts[i + 1]) - r)).toBeLessThan(0.02 / 400);
    }
  });
  it("cross-section (h = x, v = y) at z", () => {
    const cross: View = { h0: -0.01, h1: 0.01, v0: -0.01, v1: 0.01, width: 300, height: 300 };
    const lines = outlinePolylines(sphere, "xy", 0.01, cross);
    expect(lines.length).toBe(1);
    const pts = lines[0];
    for (let i = 0; i < pts.length; i += 2) expect(Math.abs(radius(pts, i) - 0.004)).toBeLessThan(0.02 / 300);
  });
  it("a region clipped by the box closes along the box faces", () => {
    const rod = box({ size: [0.01, 0.01, 0.02], shape: "region", region: "0.003**2 - x**2 - y**2" });
    const lines = outlinePolylines(rod, "xz", 0, side);
    expect(lines.length).toBe(1);
    const zs = lines[0].filter((_, i) => i % 2 === 0);
    expect(Math.min(...zs)).toBeCloseTo(0, 4);
    expect(Math.max(...zs)).toBeCloseTo(0.02, 4);
  });
  it("nothing when the cut misses the component or the expression is unsupported", () => {
    expect(outlinePolylines(sphere, "xz", 0.02, side)).toEqual([]);
    expect(outlinePolylines(box({ shape: "region", region: "x +" }), "xz", 0, side)).toEqual([]);
  });
});

describe("svg path", () => {
  it("maps polylines to pixels, one subpath each", () => {
    const v: View = { h0: 0, h1: 1, v0: 0, v1: 1, width: 100, height: 100 };
    expect(svgPath([[0, 0, 0.5, 1], [1, 1, 1, 0.5]], v)).toBe("M0.00,100.00L50.00,0.00M100.00,0.00L100.00,50.00");
    expect(svgPath([], v)).toBe("");
  });
});
