import { describe, expect, it } from "vitest";
import { applyStops, binImage, compare, crossingXY, hitsFor, litHits, spotCentroid, stopCheck, type Sensor, type TraceData } from "./imaging";

/** Rays from launch states, one segment plane, and final positions (all given explicitly). */
function trace(rays: { launch: number[]; plane?: number[]; final: number[]; uv?: [number, number] }[], planeZ = 0.01): TraceData {
  const m = rays.length;
  const t: TraceData = {
    m, p: 1, launch: new Float32Array(m * 6), states: new Float32Array(m * 6).fill(NaN),
    final: new Float32Array(m * 3), finalDir: new Float32Array(m * 3), uv: new Float32Array(m * 2).fill(NaN),
    power: new Float32Array(m).fill(1), status: new Float32Array(m).fill(1), tubes: null,
  };
  rays.forEach((r, i) => {
    t.launch.set(r.launch, i * 6);
    if (r.plane) t.states.set(r.plane, i * 6);
    t.final.set(r.final, i * 3);
    t.finalDir.set([0, 0, 1], i * 3);
    if (r.uv) t.uv.set(r.uv, i * 2);
  });
  void planeZ;
  return t;
}
const P = [0.01];

describe("stops in the browser (mirror of grinray.imaging)", () => {
  it("extrapolates from the last state before the stop and counts rays that turned back", () => {
    const t = trace([
      { launch: [0, 0, 0, 0, 0, 1], plane: [0, 0, 0.01, 0, 0.6, 0.8], final: [0, 0, 0.05] },
      { launch: [0, 0, 0, 0, 0, 1], plane: [0, 0, 0.01, 0, 0.6, -0.8], final: [0, 0, 0.05] },
      { launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 0.015] }, // ended before the stop
    ]);
    const { xy, back } = crossingXY(t, P, 0.02);
    expect(xy[1]).toBeCloseTo(0.0075, 7);
    expect(Number.isNaN(xy[2]) && Number.isNaN(xy[4])).toBe(true);
    expect(Array.from(back)).toEqual([0, 1, 0]);
  });
  it("applies stops in z order and remembers which one blocked", () => {
    const t = trace([
      { launch: [0.001, 0, 0, 0, 0, 1], final: [0.001, 0, 0.05] },
      { launch: [-0.001, 0, 0, 0, 0, 1], final: [-0.001, 0, 0.05] },
    ]);
    const knife = { name: "k", z: 0.02, cx: 0, cy: 0, f: (x: number) => (x > 0 ? 1 : 0) };
    const half = { name: "h", z: 0.03, cx: 0, cy: 0, f: () => 0.5 };
    const e = applyStops(t, P, [half, knife]);
    expect(Array.from(e.factor)).toEqual([0.5, 0]);
    expect(Array.from(e.blockedBy)).toEqual([-1, 1]);
  });
  it("bins hits like the detector: row 0 at v = -h/2, columns along u", () => {
    const t = trace([{ launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 1], uv: [0.0049, -0.0049] }]);
    const s: Sensor = { center: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0], width: 0.01, height: 0.01, pixels: [4, 2] };
    const img = binImage(t, new Float32Array([1]), s);
    expect(img.length).toBe(8);
    expect(img[3]).toBe(1); // row 0, last column
  });
  it("pairs rays detected in both traces", () => {
    const o = trace([
      { launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 1], uv: [0.002, 0] },
      { launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 1] },
    ]);
    const r = trace([
      { launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 1], uv: [0.001, 0] },
      { launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 1], uv: [0, 0] },
    ]);
    const c = compare(o, r);
    expect(Array.from(c.rays)).toEqual([0]);
    expect(c.du[0]).toBeCloseTo(0.001);
  });
  it("flags a narrow slit, not a wide iris, and a point focus with a finite width", () => {
    const pts = new Float32Array(1000);
    for (let i = 0; i < pts.length; i++) pts[i] = (((i * 7919) % 1000) / 1000 - 0.5) * 0.01;
    const slit = { name: "s", z: 0, cx: 0, cy: 0, f: (x: number) => (0.000005 ** 2 - x * x > 0 ? 1 : 0) };
    const iris = { name: "i", z: 0, cx: 0, cy: 0, f: (x: number, y: number) => (0.01 ** 2 - x * x - y * y > 0 ? 1 : 0) };
    expect(stopCheck(slit, pts, 550e-9, 1e-3).flagged).toBe(true);
    expect(stopCheck(iris, pts, 550e-9, 1e-3).flagged).toBe(false);
    const focus = stopCheck(iris, new Float32Array(20), 550e-9, 1e-3);
    expect(focus.flagged).toBe(true);
    expect(Number.isFinite(focus.width)).toBe(true);
    expect(stopCheck(slit, pts, 550e-9, null).flagged).toBe(false);
  });
});

describe("rays that end up travelling backwards", () => {
  it("are counted even when every recorded state points forward", () => {
    const t = trace([{ launch: [0, 0, 0, 0, 0, 1], final: [0, 0, -0.01] }]);
    t.finalDir.set([0, 0, -1], 0);
    const e = applyStops(t, P, [{ name: "s", z: 0.02, cx: 0, cy: 0, f: () => 1 }]);
    expect(e.turnedBack).toBe(1);
  });
});

describe("spot centroid per line", () => {
  it("is the power-weighted mean uv of the detected rays", () => {
    const uv = new Float32Array([0.001, 0.002, NaN, NaN, 0.003, 0.004]);
    const power = new Float32Array([1, 1, 3]);
    const c = spotCentroid({ uv, power } as unknown as TraceData);
    expect(c![0]).toBeCloseTo((0.001 + 3 * 0.003) / 4, 9);
    expect(c![1]).toBeCloseTo((0.002 + 3 * 0.004) / 4, 9);
    expect(spotCentroid({ uv: new Float32Array([NaN, NaN]), power: new Float32Array([1]) } as unknown as TraceData)).toBeNull();
  });
});

describe("hits that carry light", () => {
  it("leaves out rays with no power (dark background points) and blocked rays", () => {
    const t = trace([
      { launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 1], uv: [0.001, 0] },
      { launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 1], uv: [0.002, 0] },
      { launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 1], uv: [0.003, 0] },
      { launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 1] },
    ]);
    t.power[1] = 0; // a black point of the background pattern
    const factor = new Float32Array([1, 1, 0, 1]); // ray 2 blocked by a stop; ray 3 missed
    const hits = litHits(t, factor);
    expect(hits.length).toBe(1);
    expect(hits[0].u).toBeCloseTo(0.001, 9); // uv is float32
  });
});

describe("hits follow the shown trace", () => {
  it("uses the reference trace on the reference tab, the object trace otherwise", () => {
    const obj = trace([{ launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 1], uv: [0.001, 0] }]);
    const ref = trace([{ launch: [0, 0, 0, 0, 0, 1], final: [0, 0, 1], uv: [0.002, 0] }]);
    const one = new Float32Array([1]);
    const im = { object: { effect: { factor: one } }, reference: { effect: { factor: one } } } as any;
    const run = { object: obj, reference: ref } as any;
    expect(hitsFor("reference", run, im)[0].u).toBeCloseTo(0.002, 9);
    expect(hitsFor("object", run, im)[0].u).toBeCloseTo(0.001, 9);
    expect(hitsFor("reference", { object: obj, reference: null } as any, { ...im, reference: null })).toEqual([]);
  });
});
