import { describe, expect, it } from "vitest";
import { divergingRGB } from "./colormap";
import { History } from "./history";
import { dragRect, fromPx, hitRect, toPx, type View } from "./view";
import { layersAtZ, sliceAtZ } from "./volume";

const view: View = { h0: 0, h1: 0.1, v0: -0.01, v1: 0.01, width: 1000, height: 200 };

describe("view", () => {
  it("maps world to pixels and back, vertical axis upward", () => {
    expect(toPx(view, 0.05, 0.0)).toEqual([500, 100]);
    expect(toPx(view, 0, 0.01)).toEqual([0, 0]);
    const [h, v] = fromPx(view, 250, 150);
    expect(h).toBeCloseTo(0.025);
    expect(v).toBeCloseTo(-0.005);
  });
  it("hit-tests edges before the body", () => {
    const r = { h0: 0.04, h1: 0.06, v0: -0.005, v1: 0.005 };
    expect(hitRect(view, r, 400, 100)).toBe("h0");
    expect(hitRect(view, r, 600, 100)).toBe("h1");
    expect(hitRect(view, r, 500, 50)).toBe("v1");
    expect(hitRect(view, r, 500, 100)).toBe("body");
    expect(hitRect(view, r, 300, 100)).toBeNull();
  });
  it("drags body and edges, never below the minimum size", () => {
    const r = { h0: 0.04, h1: 0.06, v0: -0.005, v1: 0.005 };
    const moved = dragRect(r, "body", 0.01, 0.001, 1e-3);
    const want = { h0: 0.05, h1: 0.07, v0: -0.004, v1: 0.006 };
    for (const k of ["h0", "h1", "v0", "v1"] as const) expect(moved[k]).toBeCloseTo(want[k], 12);
    expect(dragRect(r, "h1", -0.05, 0, 1e-3).h1).toBeCloseTo(0.041);
    expect(dragRect(r, "v0", 0, -0.002, 1e-3).v0).toBeCloseTo(-0.007);
  });
});

describe("colormap", () => {
  it("is white at zero, red for positive, blue for negative", () => {
    expect(divergingRGB(0)).toEqual([255, 255, 255]);
    const [r, , b] = divergingRGB(1);
    expect(r).toBeGreaterThan(b);
    const [r2, , b2] = divergingRGB(-1);
    expect(b2).toBeGreaterThan(r2);
  });
});

describe("volume", () => {
  it("interpolates linearly between z layers", () => {
    const data = new Float32Array([0, 0, 0, 0, 2, 2, 2, 2]); // nz=2, ny=2, nx=2
    const s = sliceAtZ({ shape: [2, 2, 2], data }, 0, 1, 0.25);
    expect(Array.from(s)).toEqual([0.5, 0.5, 0.5, 0.5]);
    expect(Array.from(sliceAtZ({ shape: [2, 2, 2], data }, 0, 1, 5))).toEqual([2, 2, 2, 2]);
    // the same as the layers it blends, with their z and weights
    const ls = layersAtZ({ shape: [3, 1, 2], data: new Float32Array([0, 0, 1, 1, 2, 2]) }, 0, 2, 1.25);
    expect(ls.map((l) => [l.z, l.weight, Array.from(l.values)])).toEqual([[1, 0.75, [1, 1]], [2, 0.25, [2, 2]]]);
    expect(layersAtZ({ shape: [3, 1, 2], data: new Float32Array(6) }, 0, 2, 9).map((l) => l.z)).toEqual([2]);
  });
});

describe("history", () => {
  it("undoes and redoes snapshots", () => {
    const h = new History();
    h.push("a");
    h.push("b");
    expect(h.undo("c")).toBe("b");
    expect(h.undo("b")).toBe("a");
    expect(h.undo("a")).toBeNull();
    expect(h.redo("a")).toBe("b");
  });
});

import { maxAbsInRect } from "./colormap";

describe("colour scale of a selection", () => {
  it("takes the max |value| only inside the rectangle", () => {
    // 2 rows (v = 0, 1) x 4 cols (h = 0..3); big value outside the rect at col 3
    const data = new Float32Array([0.1, -0.2, 0.0, 5.0, 0.0, 0.05, 0.0, 5.0]);
    const grid = { rows: 2, cols: 4, h0: 0, h1: 3, v0: 0, v1: 1 };
    expect(maxAbsInRect(data, grid, { h0: 0, h1: 2, v0: 0, v1: 1 })).toBeCloseTo(0.2);
    expect(maxAbsInRect(data, grid, { h0: 10, h1: 12, v0: 0, v1: 1 })).toBe(0);
  });
});

import { componentsWithErrors, planeHits, sampleAt, adoptBuiltBoxes } from "./scene";

describe("scene helpers", () => {
  it("finds the components an error list points at", () => {
    const e = { "components[0]": "overlaps", "components[2].species[0].rho": "bad", "source": "x" };
    expect([...componentsWithErrors(e)].sort()).toEqual([0, 2]);
  });
  it("interpolates where each ray path crosses a z plane", () => {
    const paths = [
      { points: [[0, 0, 0], [1, 2, 1], [3, 2, 3]] as [number, number, number][], status: 1, ray: 0 },
      { points: [[0, 0, 5], [0, 0, 6]] as [number, number, number][], status: 3, ray: 1 },
    ];
    const hits = planeHits(paths, 2);
    expect(hits).toHaveLength(1);
    expect(hits[0].x).toBeCloseTo(2);
    expect(hits[0].y).toBeCloseTo(2);
    expect(hits[0].status).toBe(1);
  });
  it("reads the nearest sample of an image grid", () => {
    const data = new Float32Array([1, 2, 3, 4, 5, 6]); // rows v = 0, 1; cols h = 0, 1, 2
    const g = { rows: 2, cols: 3, h0: 0, h1: 2, v0: 0, v1: 1 };
    expect(sampleAt(data, g, 1.9, 0.9)).toBe(6);
    expect(sampleAt(data, g, 5, 0)).toBeNull();
  });
  it("adopts built box sizes for file components with a fixed spacing only", () => {
    const comps = [
      { center: [0, 0, 0], size: [0.02, 0.02, 0.02], spacing: 5e-4 },
      { center: [0, 0, 1], size: [0.01, 0.01, 0.01], spacing: null },
    ] as any;
    const boxes = [{ center: [0, 0, 0], size: [0.01, 0.01, 0.01] }, { center: [0, 0, 1], size: [0.01, 0.01, 0.01] }] as any;
    const out = adoptBuiltBoxes(comps, boxes)!;
    expect(out[0].size).toEqual([0.01, 0.01, 0.01]);
    expect(out[0].spacing).toBeNull();
    expect(out[1]).toBe(comps[1]);
    expect(adoptBuiltBoxes(comps.slice(1), boxes.slice(1))).toBeNull(); // nothing to change
  });
});
