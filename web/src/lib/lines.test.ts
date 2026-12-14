import { describe, expect, it } from "vitest";
import { COMMON_LINES, formatRange, parseRange } from "./lines";

describe("lines", () => {
  it("offers F, d, C", () => {
    const fdc = COMMON_LINES.find((c) => c.title.startsWith("F/d/C"))!;
    expect(fdc.lines.map((l) => l.lam)).toEqual([486.13e-9, 587.56e-9, 656.27e-9]);
  });
  it("formats and parses ranges in display units", () => {
    expect(formatRange({ var: "lam", min: 310e-9, max: 2500e-9 })).toBe("λ 310–2500 nm");
    expect(formatRange({ var: "T", min: 253.15, max: 343.15 })).toBe("T 253.15–343.15 K");
    expect(parseRange("λ 400–700 nm")).toEqual({ var: "lam", min: 400e-9, max: 700e-9 });
    expect(parseRange("T 280-300 K")).toEqual({ var: "T", min: 280, max: 300 });
    expect(parseRange("nonsense")).toBeNull();
  });
});
