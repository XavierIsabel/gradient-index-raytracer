import { describe, expect, it } from "vitest";
import { loadSplit, saveSplit, splitAt } from "./split";

describe("scene | sensor split", () => {
  it("follows the pointer, clamped, and snaps near the ends", () => {
    expect(splitAt(600, 100, 1000)).toBeCloseTo(0.5);
    expect(splitAt(-50, 100, 1000)).toBe(0);
    expect(splitAt(125, 100, 1000)).toBe(0); // within 4 %: sensor only
    expect(splitAt(1080, 100, 1000)).toBe(1); // scene only
  });
  it("remembers the split, and falls back when storage fails", () => {
    const store = new Map<string, string>();
    const ls = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) };
    expect(loadSplit(ls)).toBe(0.65);
    saveSplit(0.3, ls);
    expect(loadSplit(ls)).toBeCloseTo(0.3);
    const broken = { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } };
    expect(loadSplit(broken)).toBe(0.65);
    expect(() => saveSplit(0.5, broken)).not.toThrow();
  });
});
