import { describe, expect, it } from "vitest";
import golden from "./expr_cases.json";
import { compileExpression, compileTransmission, ExprError } from "./expr";

describe("transmission evaluator matches Python", () => {
  for (const c of golden.cases) {
    it(c.text, () => {
      const f = compileTransmission(c.text);
      c.points.forEach(([x, y], i) => {
        const want = c.values[i];
        const got = f(x, y);
        expect(Math.abs(got - want)).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(want)));
      });
    });
  }
  for (const text of golden.errors) {
    it(`rejects ${JSON.stringify(text)}`, () => {
      expect(() => compileTransmission(text)).toThrow(ExprError);
    });
  }
});

describe("component expression evaluator (x, y, z) matches Python", () => {
  for (const c of golden.shape_cases) {
    it(c.text, () => {
      const f = compileExpression(c.text);
      c.points.forEach(([x, y, z], i) => {
        const want = c.values[i];
        expect(Math.abs(f(x, y, z) - want)).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(want)));
      });
    });
  }
  for (const text of golden.shape_errors) {
    it(`rejects ${JSON.stringify(text)}`, () => {
      expect(() => compileExpression(text)).toThrow(ExprError);
    });
  }
  it("stop transmissions still reject z", () => {
    expect(() => compileTransmission("z")).toThrow(ExprError);
  });
});
