/** Diverging blue–white–red colour for t in [-1, 1] (0 = white). */
export function divergingRGB(t: number): [number, number, number] {
  const s = Math.max(-1, Math.min(1, t));
  const a = Math.abs(s);
  const hot: [number, number, number] = [178, 24, 43];
  const cold: [number, number, number] = [33, 102, 172];
  const c = s >= 0 ? hot : cold;
  return [0, 1, 2].map((i) => Math.round(255 + (c[i] - 255) * a)) as [number, number, number];
}

/** Image of values (row-major rows x cols); row 0 is drawn at the bottom. */
export function toImageData(values: Float32Array, rows: number, cols: number, scale: number): ImageData {
  const img = new ImageData(cols, rows);
  const inv = scale > 0 ? 1 / scale : 0;
  for (let r = 0; r < rows; r++) {
    const out = (rows - 1 - r) * cols;
    for (let c = 0; c < cols; c++) {
      const [R, G, B] = divergingRGB(values[r * cols + c] * inv);
      const k = 4 * (out + c);
      img.data[k] = R; img.data[k + 1] = G; img.data[k + 2] = B; img.data[k + 3] = 255;
    }
  }
  return img;
}

export function maxAbs(...arrays: Float32Array[]): number {
  let m = 0;
  for (const a of arrays) for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]));
  return m;
}

/** Sample grid of a 2D image: row r at v0 + r (v1 − v0)/(rows − 1), column c likewise in h. */
export interface ImageGrid { rows: number; cols: number; h0: number; h1: number; v0: number; v1: number }

/** Largest |value| among the samples that lie inside rect (world units). */
export function maxAbsInRect(
  values: Float32Array, g: ImageGrid, rect: { h0: number; h1: number; v0: number; v1: number },
): number {
  let m = 0;
  for (let r = 0; r < g.rows; r++) {
    const v = g.v0 + (r * (g.v1 - g.v0)) / Math.max(1, g.rows - 1);
    if (v < rect.v0 || v > rect.v1) continue;
    for (let c = 0; c < g.cols; c++) {
      const h = g.h0 + (c * (g.h1 - g.h0)) / Math.max(1, g.cols - 1);
      if (h >= rect.h0 && h <= rect.h1) m = Math.max(m, Math.abs(values[r * g.cols + c]));
    }
  }
  return m;
}
