import { describe, expect, it } from "vitest";
import golden from "./tube_cases.json";
import { depositTubes, depositTubes64 } from "./tubes";

describe("tube deposit matches Python", () => {
  for (const c of golden as any[]) {
    it(c.name, () => {
      const s = { center: [0, 0, 0], u: [1, 0, 0], v: [0, 1, 0], width: c.width, height: c.height,
                  pixels: c.pixels } as any;
      const args = [new Float32Array(c.uv), () => true, new Int32Array(c.corners),
                    new Float64Array(c.power), s] as const;
      const img = depositTubes64(...args);
      expect(img.length).toBe(c.image.length);
      const scale = Math.max(...c.image.map(Math.abs), 1e-300);
      c.image.forEach((v: number, i: number) => expect(Math.abs(img[i] - v)).toBeLessThanOrEqual(1e-9 * scale));
      expect(depositTubes(...args)).toBeInstanceOf(Float32Array);
    });
  }
});
