<script lang="ts">
  import { toImageData } from "../lib/colormap";
  import { rgbCss } from "../lib/spectrum";
  import type { LinePath, Preview, Selection, Spec, Vec3 } from "../lib/types";
  import { dragRect, fromPx, hitRect, toPx, type Handle, type Rect, type View } from "../lib/view";
  import { sampleAt } from "../lib/scene";
  import { outlinePolylines, svgPath, type ShapeSpec } from "../lib/outline";
  import { pendingImage, pixelValue, regionsFor, type PixelWindow } from "../lib/raster";
  import { formatReadout, type Shade } from "../lib/thermo";

  let { spec, preview, shade = "n", selection, paths, multi = false, stale, scale, previewCount, errored, showRays, stopCenters, yCut,
        rayFactors = [], blockedBys = [], exact, req, shadeComps, onsize, onselect, oncommit, oncursor, onstopdraft }:
    { spec: Spec; preview: Preview | null; shade?: Shade; selection: Selection; paths: LinePath[] | null; multi?: boolean; stale: boolean;
      scale: number; previewCount: number; errored: Set<number>; showRays: boolean;
      stopCenters: Vec3[]; yCut: number; rayFactors?: (Float32Array | null)[]; blockedBys?: (Int16Array | null)[];
      exact: { win: PixelWindow; values: Float32Array; reference?: number } | null; req: PixelWindow | null;
      shadeComps: ShapeSpec[]; onsize: (w: number, h: number) => void;
      onselect: (s: Selection) => void; oncommit: (s: Spec) => void;
      oncursor: (z: number | null, x: number | null) => void;
      onstopdraft: (i: number, center: Vec3 | null) => void } = $props();
  // dragging a stop: horizontal = z, vertical = centre x; live through onstopdraft
  let stopDrag: { i: number; start: [number, number]; center: Vec3; moved: boolean } | null = null;

  let wrap: HTMLDivElement;
  let canvas: HTMLCanvasElement;
  let width = $state(800);
  let height = $state(400);
  let drag = $state<null | { target: Selection; handle: Handle; start: [number, number]; rect: Rect; now: Rect }>(null);

  const view: View = $derived(preview
    ? { h0: preview.lo[2], h1: preview.hi[2], v0: preview.lo[0], v1: preview.hi[0], width, height }
    : { h0: -0.01, h1: 0.1, v0: -0.02, v1: 0.02, width, height });

  $effect(() => {
    const ro = new ResizeObserver(() => {
      width = wrap.clientWidth; height = wrap.clientHeight; onsize(width, height);
    });
    ro.observe(wrap);
    return () => ro.disconnect();
  });

  // Shading: the accurate image (one sample per device pixel) once it has arrived; until
  // then the coarse preview clipped to the components' exact shapes (lib/raster.ts).
  const coarseGrid = $derived(preview ? { rows: preview.side.shape[0], cols: preview.side.shape[1],
    h0: preview.lo[2], h1: preview.hi[2], v0: preview.lo[0], v1: preview.hi[0] } : null);
  const shading = $derived.by(() => {
    if (exact) return exact;
    if (!preview || !req || !coarseGrid) return null;
    const regions = regionsFor(shadeComps, "xz", preview.y_cut);
    return { win: req, values: pendingImage([{ values: preview.side.data, weight: 1, regions }], coarseGrid, req, regions) };
  });
  $effect(() => {
    if (!shading || !canvas) return;
    const { win, values } = shading;
    canvas.width = win.nx; canvas.height = win.ny;
    // 1:1 with device pixels: no smoothing; a capped (coarser) image is smoothed instead
    canvas.style.imageRendering = win.nx >= Math.round(canvas.clientWidth * devicePixelRatio) ? "pixelated" : "auto";
    canvas.getContext("2d")!.putImageData(toImageData(values, win.ny, win.nx, scale), 0, 0);
  });

  function compRect(i: number): Rect {
    const c = spec.components[i];
    return { h0: c.center[2] - c.size[2] / 2, h1: c.center[2] + c.size[2] / 2,
             v0: c.center[0] - c.size[0] / 2, v1: c.center[0] + c.size[0] / 2 };
  }
  // curved shapes: vector outline at the y cut, following the box while it is dragged
  const outlines = $derived(spec.components.map((c, i) => {
    if ((c.shape ?? "box") === "box") return null;
    const r = shown({ kind: "component", index: i });
    const moved = { ...c, center: [(r.v0 + r.v1) / 2, c.center[1], (r.h0 + r.h1) / 2] as Vec3,
                    size: [r.v1 - r.v0, c.size[1], r.h1 - r.h0] as Vec3 };
    return svgPath(outlinePolylines(moved, "xz", yCut, view), view);
  }));
  function lineRect(center: Vec3, w: number): Rect {
    return { h0: center[2], h1: center[2], v0: center[0] - w / 2, v1: center[0] + w / 2 };
  }
  const sourceRect = $derived(lineRect(spec.source.center, spec.source.kind === "point" ? 0 : spec.source.width));
  const detRect = $derived(lineRect(spec.detector.center, spec.detector.width));

  function rectFor(sel: Selection): Rect {
    if (sel.kind === "component") return compRect(sel.index);
    if (sel.kind === "source") return sourceRect;
    return detRect;
  }
  function shown(sel: Selection): Rect {
    return drag && JSON.stringify(drag.target) === JSON.stringify(sel) ? drag.now : rectFor(sel);
  }

  function local(e: PointerEvent): [number, number] {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  function targets(): Selection[] {
    const list: Selection[] = [{ kind: "source" }, { kind: "detector" },
      ...spec.components.map((_, index) => ({ kind: "component", index }) as Selection)];
    // the selected item is tested first so overlapping handles prefer it
    return list.sort((a, b) => Number(same(b, selection)) - Number(same(a, selection)));
  }
  const same = (a: Selection, b: Selection) => JSON.stringify(a) === JSON.stringify(b);

  function down(e: PointerEvent) {
    const [px, py] = local(e);
    for (let i = stopCenters.length - 1; i >= 0; i--) {
      const [sx] = toPx(view, stopCenters[i][2], 0);
      if (Math.abs(px - sx) <= 6) {
        onselect({ kind: "stop", index: i });
        stopDrag = { i, start: fromPx(view, px, py), center: [...stopCenters[i]] as Vec3, moved: false };
        (e.currentTarget as SVGElement).setPointerCapture(e.pointerId);
        return;
      }
    }
    for (const t of targets()) {
      const r = rectFor(t);
      const lineish = t.kind !== "component";
      let h = hitRect(view, lineish ? { ...r, h0: r.h0, h1: r.h1 } : r, px, py, lineish ? 8 : 6);
      if (lineish && h) h = h === "v0" || h === "v1" ? (t.kind === "detector" ? h : "body") : "body";
      if (h) {
        onselect(t);
        drag = { target: t, handle: h, start: fromPx(view, px, py), rect: r, now: r };
        (e.currentTarget as SVGElement).setPointerCapture(e.pointerId);
        return;
      }
    }
    onselect({ kind: "ambient" });
  }

  function move(e: PointerEvent) {
    const [px, py] = local(e);
    const [z, x] = fromPx(view, px, py);
    oncursor(z, x);
    if (stopDrag) {
      const c = stopDrag.center;
      stopDrag.moved = true;
      onstopdraft(stopDrag.i, [c[0] + (x - stopDrag.start[1]), c[1], c[2] + (z - stopDrag.start[0])]);
      return;
    }
    if (!drag) return;
    const min = Math.max(1e-5, (view.h1 - view.h0) * 1e-3);
    drag.now = dragRect(drag.rect, drag.handle, z - drag.start[0], x - drag.start[1], min);
  }

  function up(e: PointerEvent) {
    if (stopDrag) {
      const { i, start, center, moved } = stopDrag;
      stopDrag = null;
      if (!moved) return;
      const [z, x] = fromPx(view, ...local(e));
      const s: Spec = structuredClone($state.snapshot(spec)) as Spec;
      s.stops[i].center = [center[0] + (x - start[1]), center[1], center[2] + (z - start[0])];
      onstopdraft(i, null);
      oncommit(s);
      return;
    }
    if (!drag) return;
    const { target: t, now, rect } = drag;
    drag = null;
    if (now === rect) return; // a click without movement changes nothing
    const s: Spec = structuredClone($state.snapshot(spec)) as Spec;
    const cz = (now.h0 + now.h1) / 2, cx = (now.v0 + now.v1) / 2;
    if (t.kind === "component") {
      const c = s.components[t.index];
      c.center = [cx, c.center[1], cz];
      c.size = [now.v1 - now.v0, c.size[1], now.h1 - now.h0];
    } else if (t.kind === "source") {
      s.source.center = [cx, s.source.center[1], cz];
    } else if (t.kind === "detector") {
      s.detector.center = [cx, s.detector.center[1], cz];
      s.detector.width = now.v1 - now.v0;
    }
    if (JSON.stringify(s) !== JSON.stringify(spec)) oncommit(s);
  }

  /** One line: colour by status. Several lines: colour by wavelength. */
  const rayColor = (p: LinePath) => (stale ? "#8888" : multi ? rgbCss(p.lam)
    : p.status === 1 ? "#ffe066" : p.status === 3 ? "#ff922b" : "#ff6b6b");
  const pathD = (pts: Vec3[]) => pts.map((p, i) => { const [a, b] = toPx(view, p[2], p[0]); return `${i ? "L" : "M"}${a.toFixed(1)},${b.toFixed(1)}`; }).join("");
  /** A ray blocked by a stop is drawn only up to that stop. */
  function cut(pts: Vec3[], ray: number, line: number): Vec3[] {
    const blockedBy = blockedBys[line];
    const b = blockedBy ? blockedBy[ray] : -1;
    if (b < 0 || !stopCenters[b]) return pts;
    const z = stopCenters[b][2];
    const out: Vec3[] = [];
    for (let k = 0; k < pts.length; k++) {
      if (pts[k][2] <= z) { out.push(pts[k]); continue; }
      const a = pts[k - 1];
      if (a) { const t = (z - a[2]) / (pts[k][2] - a[2]); out.push([a[0] + t * (pts[k][0] - a[0]), a[1] + t * (pts[k][1] - a[1]), z]); }
      break;
    }
    return out;
  }
  const opacity = (ray: number, line: number) => {
    const f = rayFactors[line], b = blockedBys[line];
    return f && !(b && b[ray] >= 0) ? Math.max(0.12, f[ray]) : 1;
  };
  let cursorZ = $state<number | null>(null);
  let hover = $state<[number, number] | null>(null);
  // the shaded quantity at the cursor (n, T or p), formatted with its unit
  const hoverText = $derived.by(() => {
    if (!hover || !preview || !coarseGrid) return null;
    const d = exact ? pixelValue(exact.values, exact.win, hover[0], hover[1])
      : sampleAt(preview.side.data, coarseGrid, hover[0], hover[1]);
    return d === null ? null : formatReadout(shade, d, exact?.reference ?? preview.reference);
  });
</script>

<div class="wrap" bind:this={wrap}>
  <canvas bind:this={canvas} data-testid="side-shading" data-exact={exact ? 1 : 0}></canvas>
  <svg data-testid="side-view" data-preview={previewCount} width={width} height={height}
    onpointerdown={down} onpointermove={(e) => { move(e); hover = fromPx(view, ...local(e)); cursorZ = hover[0]; }}
    onpointerup={up} onpointerleave={() => { oncursor(null, null); cursorZ = null; hover = null; }} role="application">
    {#if paths && showRays}
      {#each paths as p}
        <path data-testid="ray" data-line={p.line} d={pathD(cut(p.points, p.ray, p.line))} stroke={rayColor(p)}
          fill="none" stroke-width="1" stroke-opacity={(multi ? 0.6 : 1) * opacity(p.ray, p.line)} />
      {/each}
    {/if}
    {#each spec.components as c, i}
      {@const r = shown({ kind: "component", index: i })}
      {@const [x0, y0] = toPx(view, r.h0, r.v1)}
      {@const [x1, y1] = toPx(view, r.h1, r.v0)}
      <rect data-testid={`box-${i}`} x={x0} y={y0} width={x1 - x0} height={y1 - y0}
        class:sel={selection.kind === "component" && selection.index === i} class:err={errored.has(i)}
        class:curved={outlines[i] !== null} class="box" />
      {#if outlines[i]}
        <path data-testid={`outline-${i}`} d={outlines[i]} class="outline"
          class:sel={selection.kind === "component" && selection.index === i} />
      {/if}
      <text x={x0 + 3} y={y0 + 12} class="lbl">{c.name}</text>
    {/each}
    {#each [{ t: { kind: "source" } as Selection, r: shown({ kind: "source" }), cls: "src" },
            { t: { kind: "detector" } as Selection, r: shown({ kind: "detector" }), cls: "det" }] as item}
      {@const [xa, ya] = toPx(view, item.r.h0, item.r.v1)}
      {@const [, yb] = toPx(view, item.r.h0, item.r.v0)}
      <line x1={xa} x2={xa} y1={ya - (ya === yb ? 6 : 0)} y2={yb + (ya === yb ? 6 : 0)}
        class={item.cls} class:sel={selection.kind === item.t.kind} />
    {/each}
    {#each stopCenters as c, i}
      {@const [sx] = toPx(view, c[2], 0)}
      {@const [, sy] = toPx(view, 0, c[0])}
      <line data-testid={`stop-${i}`} x1={sx} x2={sx} y1="0" y2={height} class="stop"
        class:sel={selection.kind === "stop" && selection.index === i} />
      <circle cx={sx} cy={sy} r="3.5" class="stopc" />
      <text x={sx + 4} y="30" class="lbl">{spec.stops[i]?.name}</text>
    {/each}
    {#if cursorZ !== null}
      {@const [cx] = toPx(view, cursorZ, 0)}
      <line x1={cx} x2={cx} y1="0" y2={height} class="cursor" />
    {/if}
    {#if hover}
      <text data-testid="side-readout" x="6" y="16" class="readout">z = {(hover[0] * 1e3).toFixed(3)} mm · x = {(hover[1] * 1e3).toFixed(3)} mm · y = {((preview?.y_cut ?? 0) * 1e3).toFixed(2)} mm{hoverText !== null ? ` · ${hoverText}` : ""}</text>
    {/if}
    {#if spec.source.kind !== "point" && spec.source.n_v > 1 && spec.source.height > 0}
      <text data-testid="overlap-note" x={width - 6} y={height - 6} text-anchor="end" class="axis">rays at different y overlap in this view (x–z); see them in the cross-section below</text>
    {/if}
    <text x="6" y={height - 6} class="axis">z → {(view.h0 * 1e3).toFixed(1)} … {(view.h1 * 1e3).toFixed(1)} mm · x ↑ {(view.v0 * 1e3).toFixed(1)} … {(view.v1 * 1e3).toFixed(1)} mm</text>
  </svg>
</div>

<style>
  .wrap { position: relative; width: 100%; height: 100%; overflow: hidden; background: #fff; }
  canvas, svg { position: absolute; inset: 0; }
  canvas { width: 100%; height: 100%; }
  svg { cursor: crosshair; touch-action: none; }
  .box { fill: transparent; stroke: #333; stroke-width: 1; stroke-dasharray: 4 3; }
  .box.sel { stroke: var(--accent); stroke-width: 2; stroke-dasharray: none; }
  .box.curved { stroke-opacity: 0.35; } .box.curved.sel { stroke-width: 1; stroke-dasharray: 4 3; stroke-opacity: 0.8; }
  .outline { fill: none; stroke: #222; stroke-width: 1.25; stroke-opacity: 0.85; stroke-linejoin: round; pointer-events: none; }
  .outline.sel { stroke: var(--accent); stroke-width: 2; stroke-opacity: 1; }
  .lbl { font-size: 11px; fill: #333; pointer-events: none; }
  .src { stroke: #2b8a3e; stroke-width: 3; } .det { stroke: #862e9c; stroke-width: 3; }
  .src.sel, .det.sel { stroke: var(--accent); stroke-width: 4; }
  .cursor { stroke: #0006; stroke-dasharray: 2 3; pointer-events: none; }
  .axis { font-size: 11px; fill: #555; }
  .readout { font-size: 12px; fill: #222; paint-order: stroke; stroke: #fffc; stroke-width: 3px; pointer-events: none; }
  .stop { stroke: #444; stroke-width: 2; stroke-dasharray: 6 3; cursor: ew-resize; }
  .stop.sel { stroke: var(--accent); stroke-width: 3; }
  .stopc { fill: #444; pointer-events: none; }
  .box.err { stroke: var(--error); stroke-width: 2; stroke-dasharray: none; }
</style>
