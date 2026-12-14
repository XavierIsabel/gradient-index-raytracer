import type { Shade } from "./thermo";
export type Vec3 = [number, number, number];
/** A validity range of an expression, in SI (lam in m, T in K, p in Pa). */
export interface Range { var: "lam" | "T" | "p"; min: number; max: number }
export interface Species {
  label: string; rho: string; rho_file: string; rho_valid: Range[]; rho_source: string;
  K: string; K_valid: Range[]; K_source: string; K_assumes_rho: string;
}
/** The fields of a component under test that differ at rest (the reference trace's state). */
export type AtRest = Partial<Omit<ComponentSpec, "name" | "under_test" | "reference">>;
export interface ComponentSpec {
  name: string; center: Vec3; size: Vec3; ramp: number;
  T: string; T_file: string; p: string; p_file: string; mode: "species" | "index";
  species: Species[]; n: string; n_valid: Range[]; n_source: string;
  file: string; spacing: number | null; under_test: boolean;
  shape: "box" | "surfaces" | "region"; front: string; back: string; region: string; surface: "smooth" | "sharp";
  reference: AtRest | null;
}
export interface StopSpec { name: string; center: Vec3; transmission: string }
export interface AmbientSpec {
  T: string; p: string; mode: "index" | "species"; n: string; n_valid: Range[]; n_source: string;
  species: Species[];
}
/** A wavelength line: vacuum wavelength (m) and weight. */
export interface Line { lam: number; weight: number }
export interface SourceSpec {
  kind: "collimated" | "point" | "background"; center: Vec3; direction: Vec3; width: number;
  height: number; n_u: number; n_v: number; aperture: string; spread: number; n_spread: number;
  half_angle: number; n_angle: number; dot_fraction: number; seed: number;
  cone_half_angle: number; n_cone: number; aim_point: Vec3 | null; power: number;
}
export interface DetectorSpec { center: Vec3; normal: Vec3; width: number; height: number; pixels: [number, number] }
export interface Spec {
  name: string; description: string; ambient: AmbientSpec; components: ComponentSpec[];
  source: SourceSpec; detector: DetectorSpec; stops: StopSpec[]; checkpoints: number[];
  wavelengths: Line[]; options: Record<string, number | null>; version: number;
}
export type Selection =
  | { kind: "component"; index: number } | { kind: "source" } | { kind: "detector" } | { kind: "ambient" }
  | { kind: "options" } | { kind: "stop"; index: number };
export interface FieldError { path: string; message: string }
export interface Grid { shape: number[]; data: Float32Array }
export interface Preview {
  quantity: Shade; reference: number; field_warnings: FieldError[];
  n_ambient: number; lo: Vec3; hi: Vec3; y_cut: number; side: Grid; volume: Grid; warnings: string[];
  boxes: { center: Vec3; size: Vec3 }[];
}
export interface RayPath { points: Vec3[]; status: number; ray: number }
/** A drawn ray path of one wavelength line of a run. */
export interface LinePath extends RayPath { line: number; lam: number }
/** One wavelength line of a run. */
export interface LineResult {
  lam: number; weight: number; paths: RayPath[]; counts: Record<string, number>;
  problems: string[]; verdict: string; warnings: string[]; trace_problems: string[];
  object: unknown; reference: unknown; sensor: unknown;
}
export interface RunResult { lines: LineResult[]; runtime: number; folder: string; planes_z: number[]; n_rays: number }
export interface Material { key: string; name: string; group: string; source: string; fill: Partial<Species> }
/** An equation-of-state menu entry; `fill` is merged into a Species. */
export interface EosEntry { key: string; name: string; group: string; source: string; fill: Partial<Species> }
export interface PresetInfo { key: string; name: string; description: string }
export interface SavedInfo { name: string; title: string }
export const STATUS = { 1: "detected", 3: "exited", 4: "failed", 5: "capped" } as Record<number, string>;
