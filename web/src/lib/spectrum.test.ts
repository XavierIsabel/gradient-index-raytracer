import { describe, expect, it } from "vitest";
import { lamToRgb } from "./spectrum";

describe("lamToRgb", () => {
  it("is blue at 450 nm, green at 530 nm, red at 650 nm, grey outside", () => {
    const [r1, g1, b1] = lamToRgb(450e-9);
    expect(b1).toBeGreaterThan(r1 + g1 / 2);
    const [r2, g2, b2] = lamToRgb(530e-9);
    expect(g2).toBeGreaterThan(r2);
    expect(g2).toBeGreaterThan(b2);
    const [r3, g3, b3] = lamToRgb(650e-9);
    expect(r3).toBeGreaterThan(g3 + b3);
    expect(lamToRgb(1.0e-6)).toEqual([128, 128, 128]);
  });
});
