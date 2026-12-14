/** Approximate sRGB of a monochromatic line (piecewise linear, dimmed at the edges). */
export function lamToRgb(lam: number): [number, number, number] {
  const w = lam * 1e9;
  if (w < 380 || w > 780) return [128, 128, 128];
  let r = 0, g = 0, b = 0;
  if (w < 440) { r = (440 - w) / 60; b = 1; }
  else if (w < 490) { g = (w - 440) / 50; b = 1; }
  else if (w < 510) { g = 1; b = (510 - w) / 20; }
  else if (w < 580) { r = (w - 510) / 70; g = 1; }
  else if (w < 645) { r = 1; g = (645 - w) / 65; }
  else { r = 1; }
  const f = w < 420 ? 0.3 + (0.7 * (w - 380)) / 40 : w > 700 ? 0.3 + (0.7 * (780 - w)) / 80 : 1;
  return [r, g, b].map((c) => Math.round(255 * Math.pow(c * f, 0.8))) as [number, number, number];
}

export const rgbCss = (lam: number) => `rgb(${lamToRgb(lam).join(",")})`;
