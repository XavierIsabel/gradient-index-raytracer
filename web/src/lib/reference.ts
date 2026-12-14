import type { AtRest, ComponentSpec } from "./types";

const FIXED = new Set(["name", "under_test", "reference"]);

/** The at-rest component: the loaded one with the reference fields over it. */
export function atRest(c: ComponentSpec): ComponentSpec {
  return { ...c, ...(c.reference ?? {}) } as ComponentSpec;
}

/** The loaded component whose reference holds the fields of `edited` that differ from it. */
export function setAtRest(c: ComponentSpec, edited: ComponentSpec): ComponentSpec {
  const diff: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(edited)) {
    if (FIXED.has(k)) continue;
    if (JSON.stringify(v) !== JSON.stringify((c as unknown as Record<string, unknown>)[k])) diff[k] = v;
  }
  return { ...c, reference: diff as AtRest };
}

/** The names of the fields that differ at rest, sorted. */
export function differs(c: ComponentSpec): string[] {
  return Object.keys(c.reference ?? {}).sort();
}

/** Tick or untick "under test"; a component not under test has no at-rest state. */
export function setUnderTest(c: ComponentSpec, on: boolean): ComponentSpec {
  return { ...c, under_test: on, reference: on ? c.reference : null };
}
