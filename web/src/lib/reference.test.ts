import { describe, expect, it } from "vitest";
import type { ComponentSpec } from "./types";
import { atRest, differs, setAtRest, setUnderTest } from "./reference";

const base: ComponentSpec = {
  name: "plate", center: [0, 0, 0], size: [0.06, 0.06, 0.01], ramp: 1e-5, T: "280", T_file: "",
  p: "101325", p_file: "", mode: "index", species: [], n: "1.5", n_valid: [], n_source: "", file: "",
  spacing: null, under_test: true, shape: "box", front: "", back: "", region: "", surface: "sharp",
  reference: {},
};

describe("at-rest state", () => {
  it("merges the reference over the loaded component", () => {
    const c = { ...base, reference: { T: "293.15" } };
    expect(atRest(c).T).toBe("293.15");
    expect(atRest(c).n).toBe("1.5");
    expect(atRest({ ...base, reference: null }).T).toBe("280");
  });
  it("stores only the fields that differ, and drops a field set back", () => {
    const c = setAtRest(base, { ...atRest(base), T: "293.15" });
    expect(c.reference).toEqual({ T: "293.15" });
    expect(c.T).toBe("280");
    expect(setAtRest(c, { ...atRest(c), T: "280" }).reference).toEqual({});
  });
  it("compares arrays deeply and never stores name / under_test / reference", () => {
    const c = setAtRest(base, { ...atRest(base), center: [0, 0, 0], name: "x", under_test: false });
    expect(c.reference).toEqual({});
    expect(setAtRest(base, { ...atRest(base), center: [0, 0, 1e-7] }).reference).toEqual({ center: [0, 0, 1e-7] });
  });
  it("lists the fields that differ", () => {
    expect(differs({ ...base, reference: { p: "1", T: "2" } })).toEqual(["T", "p"]);
    expect(differs({ ...base, reference: null })).toEqual([]);
  });
  it("unticking under test clears the at-rest state", () => {
    const c = setUnderTest({ ...base, reference: { T: "1" } }, false);
    expect(c.under_test).toBe(false);
    expect(c.reference).toBeNull();
    expect(setUnderTest({ ...base, under_test: false, reference: null }, true).reference).toBeNull();
  });
});
