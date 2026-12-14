import { describe, expect, it } from "vitest";
import { grayLevel, imageMax, loadScale, saveScale, scaleLegend, whiteLevel } from "./scale";

describe("sensor grey scale", () => {
  it("linear: v / white, clipped, zero and negatives black", () => {
    expect(grayLevel(2, 4, false)).toBeCloseTo(0.5);
    expect(grayLevel(4, 4, false)).toBe(1);
    expect(grayLevel(8, 4, false)).toBe(1);
    expect(grayLevel(0, 4, false)).toBe(0);
    expect(grayLevel(-1, 4, false)).toBe(0);
    expect(grayLevel(1, 0, false)).toBe(0); // an empty image stays black
  });
  it("log: 4 decades below white, zero stays black", () => {
    expect(grayLevel(4, 4, true)).toBe(1);
    expect(grayLevel(4e-2, 4, true)).toBeCloseTo(0.5); // 2 of 4 decades
    expect(grayLevel(4e-3, 4, true)).toBeCloseTo(0.25);
    expect(grayLevel(4e-4, 4, true)).toBe(0);
    expect(grayLevel(4e-9, 4, true)).toBe(0);
    expect(grayLevel(0, 4, true)).toBe(0);
    expect(grayLevel(1, 0, true)).toBe(0);
  });
  it("white is the image's own maximum, or the larger of both when shared", () => {
    expect(imageMax(new Float32Array([0, 3, 1]))).toBe(3);
    expect(imageMax(new Float32Array())).toBe(0);
    expect(whiteLevel(1e-4, 1e-2, false)).toBe(1e-4);
    expect(whiteLevel(1e-4, 1e-2, true)).toBe(1e-2);
    expect(whiteLevel(1e-2, 1e-4, true)).toBe(1e-2);
    expect(whiteLevel(1e-4, null, true)).toBe(1e-4); // no other image: own scale
  });
  it("the legend says what white means", () => {
    expect(scaleLegend({ white: 2.4e-4, log: false })).toBe("linear, white = 2.4e-4 W/pixel");
    expect(scaleLegend({ white: 2.4e-4, log: true })).toBe("log, 4 decades, white = 2.4e-4 W/pixel");
    expect(scaleLegend({ white: 1e-2, log: false, other: { label: "reference", max: 1e-4 } }))
      .toBe("linear, white = 1.0e-2 W/pixel · reference max = 1 % of white");
    expect(scaleLegend({ white: 1e-2, log: false, other: { label: "with object", max: 1e-2 } }))
      .toBe("linear, white = 1.0e-2 W/pixel · with object max = 100 % of white");
    expect(scaleLegend({ white: 1e-2, log: false, other: { label: "reference", max: 1.23e-6 } }))
      .toContain("reference max = 0.012 % of white");
    expect(scaleLegend({ white: 0, log: true })).toBe("no light on the sensor");
  });
  it("remembers the settings per viewer, and falls back when storage fails", () => {
    const store = new Map<string, string>();
    const ls = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) };
    expect(loadScale(ls)).toEqual({ log: false, shared: false });
    saveScale({ log: true, shared: true }, ls);
    expect(loadScale(ls)).toEqual({ log: true, shared: true });
    store.set("grinray.sensorScale", "{bad json");
    expect(loadScale(ls)).toEqual({ log: false, shared: false });
    const broken = { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } };
    expect(loadScale(broken)).toEqual({ log: false, shared: false });
    expect(() => saveScale({ log: true, shared: false }, broken)).not.toThrow();
  });
});
