/** Stops, images and the reference comparison, computed in the browser.
 *
 * Mirrors grinray.imaging (Python): a stop never bends a ray, so after a run every ray's
 * crossing with a stop plane follows from its last recorded state before the plane
 * (rays are straight in the ambient medium between components). This runs on every
 * change of a stop, including while dragging, without asking the server. */
import { decodeGrid } from "./api";
import { depositTubes } from "./tubes";
import { clipT } from "./expr";
import type { Vec3 } from "./types";

export interface Sensor { center: Vec3; u: Vec3; v: Vec3; width: number; height: number; pixels: [number, number] }
export interface TraceData {
  m: number; p: number;
  launch: Float32Array; // (m, 6) position, direction
  states: Float32Array; // (m, p, 6) NaN where not reached
  final: Float32Array; // (m, 3)
  finalDir: Float32Array; // (m, 3)
  uv: Float32Array; // (m, 2) sensor hit, NaN if not detected
  power: Float32Array; // (m)
  status: Float32Array; // (m)
  tubes: { corners: Int32Array; power: Float32Array } | null; // (T, 4) ray ids, (T) launch power
}
export interface RunData { planesZ: number[]; object: TraceData; reference: TraceData | null; sensor: Sensor }
export interface LiveStop { name: string; z: number; cx: number; cy: number; f: (x: number, y: number) => number }

function decodeTrace(t: any): TraceData {
  const g = (k: string) => decodeGrid(t[k]);
  const states = g("states");
  return {
    m: states.shape[0], p: states.shape[1], launch: g("launch").data, states: states.data,
    final: g("final").data, finalDir: g("final_dir").data, uv: g("uv").data, power: g("power").data,
    status: g("status").data,
    tubes: t.tubes ? { corners: Int32Array.from(decodeGrid(t.tubes.corners).data),
                       power: decodeGrid(t.tubes.power).data } : null,
  };
}

export function decodeRun(json: any): RunData {
  return {
    planesZ: json.planes_z, object: decodeTrace(json.object),
    reference: json.reference ? decodeTrace(json.reference) : null, sensor: json.sensor,
  };
}

/** (x, y) where each ray crosses the plane z (NaN if not), and rays that turned back. */
export function crossingXY(t: TraceData, planesZ: number[], z: number): { xy: Float32Array; back: Uint8Array } {
  const xy = new Float32Array(t.m * 2).fill(NaN);
  const back = new Uint8Array(t.m);
  for (let r = 0; r < t.m; r++) {
    let o = r * 6;
    let px = t.launch[o], py = t.launch[o + 1], pz = t.launch[o + 2];
    let dx = t.launch[o + 3], dy = t.launch[o + 4], dz = t.launch[o + 5];
    let ok = pz <= z;
    for (let k = 0; k < t.p; k++) {
      if (planesZ[k] > z) continue;
      o = (r * t.p + k) * 6;
      if (!Number.isFinite(t.states[o])) continue;
      px = t.states[o]; py = t.states[o + 1]; pz = t.states[o + 2];
      dx = t.states[o + 3]; dy = t.states[o + 4]; dz = t.states[o + 5];
      ok = true;
    }
    if (!ok || t.final[r * 3 + 2] < z) continue;
    if (dz <= 0) { back[r] = 1; continue; }
    const s = (z - pz) / dz;
    xy[r * 2] = px + s * dx;
    xy[r * 2 + 1] = py + s * dy;
  }
  return { xy, back };
}

export interface StopEffect { factor: Float32Array; blockedBy: Int16Array; crossings: Float32Array[]; turnedBack: number }

export function applyStops(t: TraceData, planesZ: number[], stops: LiveStop[]): StopEffect {
  const factor = new Float32Array(t.m).fill(1);
  const blockedBy = new Int16Array(t.m).fill(-1);
  const crossings: Float32Array[] = stops.map(() => new Float32Array(0));
  const backAny = new Uint8Array(t.m);
  const order = stops.map((_, i) => i).sort((a, b) => stops[a].z - stops[b].z);
  for (const i of order) {
    const s = stops[i];
    const { xy, back } = crossingXY(t, planesZ, s.z);
    crossings[i] = xy;
    for (let r = 0; r < t.m; r++) {
      if (back[r]) backAny[r] = 1;
      const x = xy[r * 2];
      if (!Number.isFinite(x)) continue;
      const T = clipT(s.f(x - s.cx, xy[r * 2 + 1] - s.cy));
      if (blockedBy[r] < 0 && factor[r] > 0 && T <= 0) blockedBy[r] = i;
      factor[r] *= T;
    }
  }
  // rays recorded going forward can still reverse later: any ray ending backwards counts
  if (stops.length) for (let r = 0; r < t.m; r++) if (t.finalDir[r * 3 + 2] <= 0) backAny[r] = 1;
  let turnedBack = 0;
  for (let r = 0; r < t.m; r++) turnedBack += backAny[r];
  return { factor, blockedBy, crossings, turnedBack };
}

/** Power per pixel (rows = v from −h/2 up, columns = u from −w/2), like Detector.image. */
export function binImage(t: TraceData, factor: Float32Array, s: Sensor): Float32Array {
  const [nu, nv] = s.pixels;
  const img = new Float32Array(nu * nv);
  for (let r = 0; r < t.m; r++) {
    const u = t.uv[r * 2], v = t.uv[r * 2 + 1];
    if (!Number.isFinite(u)) continue;
    const c = Math.floor(((u + s.width / 2) / s.width) * nu);
    const row = Math.floor(((v + s.height / 2) / s.height) * nv);
    if (c < 0 || c >= nu || row < 0 || row >= nv) continue;
    img[row * nu + c] += t.power[r] * factor[r];
  }
  return img;
}

export interface Comparison { rays: Int32Array; du: Float32Array; dv: Float32Array; deflection: Float32Array }

/** Sensor shift (object − reference) and direction change of rays detected in both. */
export function compare(o: TraceData, ref: TraceData): Comparison {
  const idx: number[] = [];
  for (let r = 0; r < o.m; r++) if (Number.isFinite(o.uv[r * 2]) && Number.isFinite(ref.uv[r * 2])) idx.push(r);
  const n = idx.length;
  const c: Comparison = { rays: Int32Array.from(idx), du: new Float32Array(n), dv: new Float32Array(n), deflection: new Float32Array(n) };
  idx.forEach((r, i) => {
    c.du[i] = o.uv[r * 2] - ref.uv[r * 2];
    c.dv[i] = o.uv[r * 2 + 1] - ref.uv[r * 2 + 1];
    const a = r * 3;
    c.deflection[i] = Math.hypot(o.finalDir[a] - ref.finalDir[a], o.finalDir[a + 1] - ref.finalDir[a + 1],
      o.finalDir[a + 2] - ref.finalDir[a + 2]);
  });
  return c;
}

export interface StopCheck { name: string; width: number; spread: number; median: number | null; flagged: boolean }

/** W = sqrt(area where T >= 1/2 over the light's footprint); flag when λ/W exceeds the
 *  median deflection by the object (heuristic, as grinray.imaging.stop_check). */
export function stopCheck(s: LiveStop, xy: Float32Array, lambda: number, median: number | null, n = 64): StopCheck {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, any = false;
  for (let i = 0; i < xy.length; i += 2) {
    const x = xy[i], y = xy[i + 1];
    if (!Number.isFinite(x)) continue;
    any = true;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (!any) return { name: s.name, width: NaN, spread: NaN, median, flagged: false };
  const sx = Math.max(x1 - x0, 1e-9), sy = Math.max(y1 - y0, 1e-9);
  let open = 0;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const x = x0 + (i / (n - 1)) * sx, y = y0 + (j / (n - 1)) * sy;
    if (clipT(s.f(x - s.cx, y - s.cy)) >= 0.5) open++;
  }
  const width = Math.sqrt((open / (n * n)) * sx * sy);
  const spread = width > 0 ? lambda / width : Infinity;
  const flagged = median !== null && median > 0 && spread > median;
  return { name: s.name, width, spread, median, flagged };
}

export interface Motion { mag: Float32Array; arrows: { u: number; v: number; du: number; dv: number }[] }

/** Mean |Δ| per pixel and mean Δ per coarse cell, at the object's hit positions. */
export function motionMaps(o: TraceData, c: Comparison, s: Sensor, cells = 16): Motion {
  const [nu, nv] = s.pixels;
  const sum = new Float32Array(nu * nv), cnt = new Float32Array(nu * nv);
  const cu = new Float64Array(cells * cells), cv = new Float64Array(cells * cells), cn = new Float64Array(cells * cells);
  for (let i = 0; i < c.rays.length; i++) {
    const r = c.rays[i];
    const fu = (o.uv[r * 2] + s.width / 2) / s.width, fv = (o.uv[r * 2 + 1] + s.height / 2) / s.height;
    if (fu < 0 || fu >= 1 || fv < 0 || fv >= 1) continue;
    const p = Math.floor(fv * nv) * nu + Math.floor(fu * nu);
    sum[p] += Math.hypot(c.du[i], c.dv[i]); cnt[p] += 1;
    const q = Math.floor(fv * cells) * cells + Math.floor(fu * cells);
    cu[q] += c.du[i]; cv[q] += c.dv[i]; cn[q] += 1;
  }
  const mag = new Float32Array(nu * nv);
  for (let p = 0; p < mag.length; p++) mag[p] = cnt[p] ? sum[p] / cnt[p] : 0;
  const arrows = [];
  for (let q = 0; q < cells * cells; q++) {
    if (!cn[q]) continue;
    const i = q % cells, j = Math.floor(q / cells);
    arrows.push({ u: ((i + 0.5) / cells - 0.5) * s.width, v: ((j + 0.5) / cells - 0.5) * s.height,
      du: cu[q] / cn[q], dv: cv[q] / cn[q] });
  }
  return { mag, arrows };
}

export interface TraceImaging { effect: StopEffect; image: Float32Array; imageModel: "ray tubes" | "ray hits" }
export interface LiveImaging {
  object: TraceImaging; reference: TraceImaging | null; difference: Float32Array | null;
  comparison: Comparison | null; motion: Motion | null; checks: StopCheck[];
}

function median(a: Float32Array): number | null {
  if (!a.length) return null;
  const s = Float32Array.from(a).sort();
  const h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
}

export function computeImaging(run: RunData, stops: LiveStop[], lambda: number): LiveImaging {
  const one = (t: TraceData): TraceImaging => {
    const effect = applyStops(t, run.planesZ, stops);
    if (!t.tubes) return { effect, image: binImage(t, effect.factor, run.sensor), imageModel: "ray hits" };
    const { corners, power } = t.tubes;
    const p = new Float64Array(power.length); // each tube's power × its corners' mean stop factor
    for (let k = 0; k < power.length; k++) {
      let f = 0;
      for (let j = 0; j < 4; j++) f += effect.factor[corners[4 * k + j]];
      p[k] = (power[k] * f) / 4;
    }
    const detected = (r: number) => Number.isFinite(t.uv[2 * r]);
    return { effect, image: depositTubes(t.uv, detected, corners, p, run.sensor), imageModel: "ray tubes" };
  };
  const object = one(run.object);
  const reference = run.reference ? one(run.reference) : null;
  let difference: Float32Array | null = null, comparison: Comparison | null = null, motion: Motion | null = null;
  if (reference && run.reference) {
    difference = object.image.map((v, i) => v - reference.image[i]);
    comparison = compare(run.object, run.reference);
    motion = motionMaps(run.object, comparison, run.sensor);
  }
  const med = comparison ? median(comparison.deflection) : null;
  const base = reference ?? object;
  const checks = stops.map((s, i) => stopCheck(s, base.effect.crossings[i], lambda, med));
  return { object, reference, difference, comparison, motion, checks };
}

/** Power-weighted mean (u, v) of the rays that reached the sensor, or null if none did. */
export function spotCentroid(t: TraceData): [number, number] | null {
  let su = 0, sv = 0, w = 0;
  for (let r = 0; r < t.power.length; r++) {
    const u = t.uv[2 * r], v = t.uv[2 * r + 1];
    if (!Number.isFinite(u) || !Number.isFinite(v)) continue;
    su += t.power[r] * u; sv += t.power[r] * v; w += t.power[r];
  }
  return w > 0 ? [su / w, sv / w] : null;
}

/** Sensor hits of the rays that bring light: launched with power (a dark point of a
 *  background pattern launches rays of zero power) and not blocked by a stop. */
export function litHits(t: TraceData, factor: Float32Array): { u: number; v: number }[] {
  const out: { u: number; v: number }[] = [];
  for (let r = 0; r < t.power.length; r++) {
    const u = t.uv[2 * r], v = t.uv[2 * r + 1];
    if (Number.isFinite(u) && Number.isFinite(v) && t.power[r] * factor[r] > 0) out.push({ u, v });
  }
  return out;
}

/** The light-carrying hits of the trace a sensor tab shows: the reference trace on the
 *  reference tab (none without one), the object trace on the others. */
export function hitsFor(tab: string, run: RunData, im: LiveImaging): { u: number; v: number }[] {
  if (tab === "reference") {
    return run.reference && im.reference ? litHits(run.reference, im.reference.effect.factor) : [];
  }
  return litHits(run.object, im.object.effect.factor);
}
