import type { Grid } from "./types";

/** x–y slice (ny*nx, row = y) of a (nz, ny, nx) volume at z, linear between layers. */
export function sliceAtZ(vol: Grid, z0: number, z1: number, z: number): Float32Array {
  const [nz, ny, nx] = vol.shape;
  const t = Math.max(0, Math.min(nz - 1, ((z - z0) / (z1 - z0)) * (nz - 1)));
  const k = Math.min(nz - 2, Math.floor(t));
  const f = nz > 1 ? t - k : 0;
  const n = ny * nx;
  const out = new Float32Array(n);
  const a = Math.max(0, k) * n;
  const b = Math.min(nz - 1, k + 1) * n;
  for (let i = 0; i < n; i++) out[i] = (1 - f) * vol.data[a + i] + f * vol.data[b + i];
  return out;
}

/** The one or two (nz, ny, nx) volume layers that sliceAtZ blends at z: their node values
 *  (ny*nx, row = y), their z and their weights (layers of zero weight left out). */
export function layersAtZ(vol: Grid, z0: number, z1: number, z: number): { values: Float32Array; z: number; weight: number }[] {
  const [nz, ny, nx] = vol.shape;
  const n = ny * nx;
  const layer = (k: number, weight: number) =>
    ({ values: vol.data.subarray(k * n, (k + 1) * n), z: nz > 1 ? z0 + (k * (z1 - z0)) / (nz - 1) : z0, weight });
  const t = Math.max(0, Math.min(nz - 1, nz > 1 ? ((z - z0) / (z1 - z0)) * (nz - 1) : 0));
  const k = Math.max(0, Math.min(nz - 2, Math.floor(t)));
  const f = nz > 1 ? t - k : 0;
  return [layer(k, 1 - f), ...(nz > 1 ? [layer(k + 1, f)] : [])].filter((l) => l.weight > 0);
}
