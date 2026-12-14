import { describe, expect, it } from "vitest";
import { formatReadout, pressureProfiles, shadeLabel, temperatureProfiles, warningsByPath } from "./thermo";

describe("T and p profiles", () => {
  const size: [number, number, number] = [0.02, 0.02, 0.01];
  it("offers uniform, Gaussian hot spot and linear gradient around the ambient T", () => {
    const t = temperatureProfiles(size, 293.15);
    expect(t.map((p) => p.title)).toEqual(["uniform", "Gaussian hot spot", "linear gradient"]);
    expect(t[0].text).toBe("293.15");
    expect(t[1].text).toBe("293.15 + 300*exp(-(x**2 + y**2 + z**2)/(2*0.0015**2))");
    expect(t[2].text).toBe("293.15 + 2500*x");  // 50 K across the 20 mm box
  });
  it("pressure profiles use Pa", () => {
    const p = pressureProfiles(size, 101325);
    expect(p[0].text).toBe("101325");
    expect(p[1].text).toBe("101325 + 10000*exp(-(x**2 + y**2 + z**2)/(2*0.0015**2))");
    expect(p[2].text).toBe("101325 + 50000*x");  // 1000 Pa across the box
  });
});

describe("shading", () => {
  it("labels and readouts per quantity", () => {
    expect(shadeLabel("n")).toBe("n − n_amb");
    expect(shadeLabel("T")).toBe("T − T_amb (K)");
    expect(shadeLabel("p")).toBe("p − p_amb (Pa)");
    expect(formatReadout("n", 2.718e-4, 1)).toBe("n = 1.00027180");
    expect(formatReadout("T", 119.15, 293.15)).toBe("T = 412.3 K");
    expect(formatReadout("p", 0, 101325)).toBe("p = 101325 Pa");
  });
  it("groups warnings by spec path", () => {
    expect(warningsByPath([{ path: "a", message: "x" }, { path: "a", message: "y" }, { path: "b", message: "z" }]))
      .toEqual({ a: "x; y", b: "z" });
  });
});
