<script lang="ts">
  import { toImageData } from "../lib/colormap";
  import { rgbCss } from "../lib/spectrum";
  import type { LinePath, Preview, Selection, Spec, Vec3 } from "../lib/types";
  import type { LiveStop } from "../lib/imaging";
  import { clipT } from "../lib/expr";
  import { planeHits, sampleAt } from "../lib/scene";
  import { outlinePolylines, svgPath, type ShapeSpec } from "../lib/outline";
  import { pendingImage, pixelValue, regionsFor, type PixelWindow } from "../lib/raster";
  import { layersAtZ } from "../lib/volume";
  import { formatReadout, shadeLabel, type Shade } from "../lib/thermo";
  import { dragRect, fromPx, hitRect, toPx, type Handle, type Rect, type View } from "../lib/view";

  let { spec, preview, shade = "n", coarse, exact, req, shadeComps, onsize, z, yCut, scale, selection, paths, multi = false, stale, showRays, pinned, stopXY, stopBlocked,
        onselect, oncommit, onycut, onstopdraft }:
    { spec: Spec; preview: Preview | null; shade?: Shade; coarse: Float32Array | null; z: number; yCut: number;
      exact: { win: PixelWindow; values: Float32Array; reference?: number } | null; req: PixelWindow | null;
      shadeComps: ShapeSpec[]; onsize: (size: number) => void;
      scale: number; selection: Selection; paths: LinePath[] | null; multi?: boolean; stale: boolean; showRays: boolean;
      pinned: { index: number; stop: LiveStop } | null; stopXY: Float32Array | null; stopBlocked: Int16Array | null;
      onselect: (s: Selection) => void; oncommit: (s: Spec) => void; onycut: (y: number) => void;
      onstopdraft: (i: number, center: Vec3 | null) => void } = $props();
  const hits = $derived(paths && showRays && !pinned ? planeHits(paths, z) : []);
  // with a stop selected: where every ray crosses it (subsampled), dark red when this stop blocks it
  const stopDots = $derived.by(() => {
    if (!pinned || !stopXY || !showRays) return [];
    const n = stopXY.length / 2, step = Math.max(1, Math.ceil(n / 3000));
    const out: { x: number; y: number; blocked: boolean }[] = [];
    for (let r = 0; r < n; r += step) {
      const x = stopXY[r * 2];
      if (Number.isFinite(x)) out.push({ x, y: stopXY[r * 2 + 1], blocked: !!stopBlocked && stopBlocked[r] === pinned.index });
    }
    return out;
  });
  let stopShade: HTMLCanvasElement;
  let stopDrag: { start: [number, number]; center: Vec3; moved: boolean } | null = null;
  const dotColor = (status: number) => (stale ? "#888" : status === 1 ? "#e0a800" : status === 3 ? "#ff922b" : "#ff6b6b");

  let wrap: HTMLDivElement;
  let canvas: HTMLCanvasElement;
  let size = $state(240);
  let drag = $state<null | { index: number; handle: Handle | "ycut"; start: [number, number]; rect: Rect; now: Rect }>(null);
  let hover = $state<[number, number] | null>(null);

  const view: View = $derived(preview
    ? { h0: preview.lo[0], h1: preview.hi[0], v0: preview.lo[1], v1: preview.hi[1], width: size, height: size }
    : { h0: -0.01, h1: 0.01, v0: -0.01, v1: 0.01, width: size, height: size });

  $effect(() => {
    const ro = new ResizeObserver(() => {
      size = Math.max(120, Math.min(wrap.clientWidth, wrap.clientHeight)); onsize(size);
    });
    ro.observe(wrap);
    return () => ro.disconnect();
  });

  // Shading: the accurate image (one sample per device pixel) once it has arrived; until
  // then the coarse volume's slice clipped to the components' exact shapes (lib/raster.ts).
  const coarseGrid = $derived(preview ? { rows: preview.volume.shape[1], cols: preview.volume.shape[2],
    h0: preview.lo[0], h1: preview.hi[0], v0: preview.lo[1], v1: preview.hi[1] } : null);
  const shading = $derived.by(() => {
    if (exact) return exact;
    if (!preview || !req || !coarseGrid) return null;
    // the volume's two layers around z, each node judged by the shape at its own z
    const layers = layersAtZ(preview.volume, preview.lo[2], preview.hi[2], z)
      .map((l) => ({ ...l, regions: regionsFor(shadeComps, "xy", l.z) }));
    return { win: req, values: pendingImage(layers, coarseGrid, req, regionsFor(shadeComps, "xy", z)) };
  });
  $effect(() => {
    if (!shading || !canvas) return;
    const { win, values } = shading;
    canvas.width = win.nx; canvas.height = win.ny;
    // 1:1 with device pixels: no smoothing; a capped (coarser) image is smoothed instead
    canvas.style.imageRendering = win.nx >= Math.round(canvas.clientWidth * devicePixelRatio) ? "pixelated" : "auto";
    canvas.getContext("2d")!.putImageData(toImageData(values, win.ny, win.nx, scale), 0, 0);
  });

  const ycutPx = $derived(toPx(view, 0, yCut)[1]);

  // grey shading = how much the selected stop blocks (1 − T), recomputed while dragging
  $effect(() => {
    if (!stopShade || !pinned) return;
    const n = 64, s = pinned.stop;
    const img = new ImageData(n, n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const x = view.h0 + ((i + 0.5) / n) * (view.h1 - view.h0);
      const y = view.v1 - ((j + 0.5) / n) * (view.v1 - view.v0);
      const k = 4 * (j * n + i);
      img.data[k + 3] = Math.round(150 * (1 - clipT(s.f(x - s.cx, y - s.cy))));
    }
    const off = new OffscreenCanvas(n, n);
    off.getContext("2d")!.putImageData(img, 0, 0);
    stopShade.width = size; stopShade.height = size;
    const ctx = stopShade.getContext("2d")!;
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, size, size);
    ctx.drawImage(off, 0, 0, size, size);
  });

  const footprint = (i: number): Rect => {
    const c = spec.components[i];
    return { h0: c.center[0] - c.size[0] / 2, h1: c.center[0] + c.size[0] / 2,
             v0: c.center[1] - c.size[1] / 2, v1: c.center[1] + c.size[1] / 2 };
  };
  // curved shapes: vector outline at this z, following the footprint while it is dragged
  const outlines = $derived(spec.components.map((c, i) => {
    if ((c.shape ?? "box") === "box") return null;
    const r = drag && drag.index === i ? drag.now : footprint(i);
    const moved = { ...c, center: [(r.h0 + r.h1) / 2, (r.v0 + r.v1) / 2, c.center[2]] as Vec3,
                    size: [r.h1 - r.h0, r.v1 - r.v0, c.size[2]] as Vec3 };
    return svgPath(outlinePolylines(moved, "xy", z, view), view);
  }));
  const inSlice = (i: number) => Math.abs(z - spec.components[i].center[2]) <= spec.components[i].size[2] / 2;

  function local(e: PointerEvent): [number, number] {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }
  function down(e: PointerEvent) {
    const [px, py] = local(e);
    const [, yl] = toPx(view, 0, yCut);
    if (Math.abs(py - yl) < 5) {
      drag = { index: -1, handle: "ycut", start: fromPx(view, px, py), rect: footprint(0), now: footprint(0) };
      (e.currentTarget as SVGElement).setPointerCapture(e.pointerId);
      return;
    }
    if (pinned) { // drag the selected stop's centre in x, y
      const s = pinned.stop;
      stopDrag = { start: fromPx(view, px, py), center: [s.cx, s.cy, s.z], moved: false };
      (e.currentTarget as SVGElement).setPointerCapture(e.pointerId);
      return;
    }
    for (let i = spec.components.length - 1; i >= 0; i--) {
      if (!inSlice(i)) continue;
      const h = hitRect(view, footprint(i), px, py);
      if (h) {
        onselect({ kind: "component", index: i });
        drag = { index: i, handle: h, start: fromPx(view, px, py), rect: footprint(i), now: footprint(i) };
        (e.currentTarget as SVGElement).setPointerCapture(e.pointerId);
        return;
      }
    }
  }
  function move(e: PointerEvent) {
    const [px, py] = local(e);
    const [x, y] = fromPx(view, px, py);
    hover = [x, y];
    if (stopDrag && pinned) {
      const c = stopDrag.center;
      stopDrag.moved = true;
      onstopdraft(pinned.index, [c[0] + x - stopDrag.start[0], c[1] + y - stopDrag.start[1], c[2]]);
      return;
    }
    if (!drag) return;
    if (drag.handle === "ycut") { onycut(y); return; }
    drag.now = dragRect(drag.rect, drag.handle, x - drag.start[0], y - drag.start[1], 1e-5);
  }
  function up(e: PointerEvent) {
    if (stopDrag && pinned) {
      const { start, center, moved } = stopDrag;
      stopDrag = null;
      if (!moved) return;
      const [x, y] = fromPx(view, ...local(e));
      const s = structuredClone($state.snapshot(spec)) as Spec;
      s.stops[pinned.index].center = [center[0] + x - start[0], center[1] + y - start[1], center[2]];
      onstopdraft(pinned.index, null);
      oncommit(s);
      return;
    }
    if (!drag || drag.handle === "ycut") { drag = null; return; }
    const { index, now, rect } = drag;
    drag = null;
    if (now === rect) return; // a click without movement changes nothing
    const s = structuredClone($state.snapshot(spec)) as Spec;
    const c = s.components[index];
    c.center = [(now.h0 + now.h1) / 2, (now.v0 + now.v1) / 2, c.center[2]];
    c.size = [now.h1 - now.h0, now.v1 - now.v0, c.size[2]];
    oncommit(s);
  }
  const valueAt = (x: number, y: number) => {
    if (exact) return pixelValue(exact.values, exact.win, x, y);
    return coarse && coarseGrid ? sampleAt(coarse, coarseGrid, x, y) : null;
  };
</script>

<div class="cs" bind:this={wrap}>
  <div class="frame" style={`width:${size}px;height:${size}px`}>
    <canvas bind:this={canvas} class="shading" data-testid="cs-shading" data-exact={exact ? 1 : 0}></canvas>
    <canvas bind:this={stopShade} class:hidden={!pinned}></canvas>
    <svg data-testid="cross-section" data-z={z} width={size} height={size} onpointerdown={down}
      onpointermove={move} onpointerup={up} onpointerleave={() => (hover = null)} role="application">
      {#each spec.components as _, i}
        {#if inSlice(i)}
          {@const r = drag && drag.index === i ? drag.now : footprint(i)}
          {@const [x0, y0] = toPx(view, r.h0, r.v1)}
          {@const [x1, y1] = toPx(view, r.h1, r.v0)}
          <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} class="box"
            class:sel={selection.kind === "component" && selection.index === i} class:curved={outlines[i] !== null} />
          {#if outlines[i]}
            <path data-testid={`cs-outline-${i}`} d={outlines[i]} class="outline"
              class:sel={selection.kind === "component" && selection.index === i} />
          {/if}
        {/if}
      {/each}
      <line x1="0" x2={size} y1={ycutPx} y2={ycutPx} class="ycut" />
      {#each stopDots as d}
        {@const [hx, hy] = toPx(view, d.x, d.y)}
        <circle data-testid="stop-dot" cx={hx} cy={hy} r="1.6" fill={d.blocked ? "#8b0000" : "#e0a800"} />
      {/each}
      {#each hits as h}
        {@const [hx, hy] = toPx(view, h.x, h.y)}
        <circle data-testid="ray-dot" cx={hx} cy={hy} r="2" fill={multi && !stale && h.lam ? rgbCss(h.lam) : dotColor(h.status)}
          stroke="#0007" stroke-width="0.5" />
      {/each}
    </svg>
  </div>
  <div class="read">
    <div>z = {(z * 1e3).toFixed(3)} mm</div>
    {#if hover}
      {@const v = valueAt(hover[0], hover[1])}
      <div>x = {(hover[0] * 1e3).toFixed(3)} mm, y = {(hover[1] * 1e3).toFixed(3)} mm</div>
      {#if v !== null && preview}<div data-testid="cs-readout">{shade === "n" ? `n − n_amb = ${v.toExponential(3)}` : `${shadeLabel(shade)} = ${v.toPrecision(4)}`}<br />{formatReadout(shade, v, exact?.reference ?? preview.reference)}</div>{/if}
    {/if}
    {#if paths && showRays}<div class="muted">{hits.length} of {paths.length} drawn rays cross this plane</div>{/if}
    <div class="muted">side view cut at y = {(yCut * 1e3).toFixed(2)} mm (drag the dashed line)</div>
  </div>
</div>

<style>
  .cs { display: flex; gap: 10px; height: 100%; }
  .frame { position: relative; background: #fff; flex: none; }
  canvas, svg { position: absolute; inset: 0; }
  .shading { width: 100%; height: 100%; }
  svg { touch-action: none; cursor: crosshair; }
  .box { fill: transparent; stroke: #333; stroke-dasharray: 4 3; }
  .box.sel { stroke: var(--accent); stroke-width: 2; stroke-dasharray: none; }
  .box.curved { stroke-opacity: 0.35; } .box.curved.sel { stroke-width: 1; stroke-dasharray: 4 3; stroke-opacity: 0.8; }
  .outline { fill: none; stroke: #222; stroke-width: 1.25; stroke-opacity: 0.85; stroke-linejoin: round; pointer-events: none; }
  .outline.sel { stroke: var(--accent); stroke-width: 2; stroke-opacity: 1; }
  .hidden { display: none; }
  .ycut { stroke: #0008; stroke-dasharray: 6 4; cursor: ns-resize; }
  .read { font-size: 12px; display: flex; flex-direction: column; gap: 4px; }
</style>
