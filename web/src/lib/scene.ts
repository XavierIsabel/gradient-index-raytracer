import type { ComponentSpec, RayPath, Vec3 } from "./types";
import type { ImageGrid } from "./colormap";

/** Indices of components that an error map (path -> message) points at. */
export function componentsWithErrors(errors: Record<string, string>): Set<number> {
  const out = new Set<number>();
  for (const p of Object.keys(errors)) {
    const m = /^components\[(\d+)\]/.exec(p);
    if (m) out.add(Number(m[1]));
  }
  return out;
}

/** Where each ray path crosses the plane z (linear between recorded points). */
export function planeHits(paths: RayPath[], z: number): { x: number; y: number; status: number; lam?: number }[] {
  const out: { x: number; y: number; status: number; lam?: number }[] = [];
  for (const p of paths) {
    for (let i = 1; i < p.points.length; i++) {
      const a = p.points[i - 1], b = p.points[i];
      if ((a[2] - z) * (b[2] - z) > 0 || a[2] === b[2]) continue;
      const t = (z - a[2]) / (b[2] - a[2]);
      out.push({ x: a[0] + t * (b[0] - a[0]), y: a[1] + t * (b[1] - a[1]), status: p.status,
                 lam: (p as { lam?: number }).lam });
      break;
    }
  }
  return out;
}

/** Nearest sample of an image grid at world (h, v), or null outside it. */
export function sampleAt(values: Float32Array, g: ImageGrid, h: number, v: number): number | null {
  const c = Math.round(((h - g.h0) / (g.h1 - g.h0)) * (g.cols - 1));
  const r = Math.round(((v - g.v0) / (g.v1 - g.v0)) * (g.rows - 1));
  if (r < 0 || c < 0 || r >= g.rows || c >= g.cols) return null;
  return values[r * g.cols + c];
}

/** File components with a fixed node spacing get their size from the file; once the
 *  server has built them, take that size (and drop the spacing) so the outline, the
 *  handles and later resizes match the physics. Returns null when nothing changes. */
export function adoptBuiltBoxes(
  comps: ComponentSpec[], boxes: { center: Vec3; size: Vec3 }[],
): ComponentSpec[] | null {
  let changed = false;
  const out = comps.map((c, i) => {
    const b = boxes[i];
    if (c.spacing == null || !b) return c;
    changed = true;
    return { ...c, size: [...b.size] as Vec3, spacing: null };
  });
  return changed ? out : null;
}
