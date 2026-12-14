<script lang="ts">
  import { divergingRGB } from "../lib/colormap";
  import { hitsFor, spotCentroid, type LiveImaging, type RunData, type Sensor } from "../lib/imaging";
  import { grayLevel, imageMax, loadScale, saveScale, scaleLegend, whiteLevel } from "../lib/scale";
  import { lamToRgb, rgbCss } from "../lib/spectrum";

  export type SensorTab = "object" | "reference" | "difference" | "motion";
  let { imaging, sensor, lines = [], line = $bindable(0), tab = $bindable("object"), big = false }:
    { imaging: LiveImaging | null; sensor: Sensor | null; lines?: { lam: number; imaging: LiveImaging; data: RunData }[];
      line?: number | "all"; tab?: SensorTab; big?: boolean } = $props();
  const all = $derived(line === "all" && lines.length > 1);
  const centroids = $derived(lines.map((l) => ({ lam: l.lam, c: spotCentroid(l.data.object) })));

  let wrap: HTMLDivElement;
  let canvas = $state<HTMLCanvasElement>();
  let boxW = $state(240);
  let boxH = $state(240);
  let arrowScale = $state(10);
  let showHits = $state(false);
  // grey scale: each image its own white (default) or one shared by with object and reference;
  // linear or log (remembered per viewer)
  let scale = $state(loadScale());
  $effect(() => saveScale({ log: scale.log, shared: scale.shared }));
  // exact sensor hits (a spot diagram) of the shown line, or of every line in its colour
  // exact sensor hits (a spot diagram) of the rays that bring light, of the shown line or
  // of every line in its colour
  const hitDots = $derived.by(() => {
    if (!showHits || !imaging) return [] as { u: number; v: number; c: string }[];
    const pick = all ? lines.map((l) => ({ l, c: rgbCss(l.lam) }))
      : lines.length ? [{ l: lines[line === "all" ? 0 : line] ?? lines[0], c: "#ffd43b" }] : [];
    return pick.flatMap(({ l, c }) =>
      hitsFor(tab, l.data, l.imaging).map((h) => ({ ...h, c })));
  });

  $effect(() => {
    const ro = new ResizeObserver(() => { boxW = wrap.clientWidth; boxH = wrap.clientHeight; });
    ro.observe(wrap);
    return () => ro.disconnect();
  });

  // the image keeps the sensor's aspect ratio inside the available box
  const size = $derived.by(() => {
    if (!sensor) return { w: boxW, h: boxH };
    const a = sensor.width / sensor.height;
    return boxW / boxH > a ? { w: boxH * a, h: boxH } : { w: boxW, h: boxW / a };
  });

  const shown = $derived.by((): { data: Float32Array; kind: "gray" | "div" | "mag"; hint: string } | null => {
    if (!imaging) return null;
    if (all && tab !== "object") return { data: new Float32Array(), kind: "gray", hint: "pick one line for this view" };
    const needRef = "tick 'object under test' on a component, then run";
    if (tab === "object") return { data: imaging.object.image, kind: "gray", hint: "" };
    if (tab === "reference") return imaging.reference ? { data: imaging.reference.image, kind: "gray", hint: "" } : { data: new Float32Array(), kind: "gray", hint: needRef };
    if (tab === "difference") return imaging.difference ? { data: imaging.difference, kind: "div", hint: "" } : { data: new Float32Array(), kind: "div", hint: needRef };
    return imaging.motion ? { data: imaging.motion.mag, kind: "mag", hint: "" } : { data: new Float32Array(), kind: "mag", hint: needRef };
  });
  const sum = $derived(shown ? shown.data.reduce((a, b) => a + b, 0) : 0);
  const absSum = $derived(shown ? shown.data.reduce((a, b) => a + Math.abs(b), 0) : 0);
  const objMax = $derived(imaging ? imageMax(imaging.object.image) : 0);
  const refMax = $derived(imaging?.reference ? imageMax(imaging.reference.image) : null);
  // the grey image's white, and the other image of the pair (compared on a shared scale)
  const gray = $derived.by(() => {
    const ref = tab === "reference" && refMax != null;
    const own = ref ? refMax : objMax;
    const other = ref ? { label: "with object", max: objMax }
      : refMax != null ? { label: "reference", max: refMax } : null;
    const white = whiteLevel(own, other?.max ?? null, scale.shared);
    return { white, legend: scaleLegend({ white, log: scale.log, other: scale.shared && other ? other : undefined }) };
  });
  const absMax = $derived.by(() => {
    if (!shown) return 1;
    let m = 0;
    for (const v of shown.data) m = Math.max(m, Math.abs(v));
    return m || 1;
  });

  $effect(() => {
    if (!canvas || !sensor || !shown || !shown.data.length) return;
    const [nu, nv] = sensor.pixels;
    const img = new ImageData(nu, nv);
    // all lines: each line's image in its colour, normalised per line, added
    const colours = all ? lines.map((l) => lamToRgb(l.lam)) : [];
    const maxes = all ? lines.map((l) => l.imaging.object.image.reduce((m, v) => Math.max(m, v), 0) || 1) : [];
    for (let r = 0; r < nv; r++) {
      const out = (nv - 1 - r) * nu; // row 0 (v = −h/2) at the bottom
      for (let c = 0; c < nu; c++) {
        const v = shown.data[r * nu + c];
        let rgb: [number, number, number];
        if (all) {
          rgb = [0, 0, 0];
          lines.forEach((l, i) => {
            const f = l.imaging.object.image[r * nu + c] / maxes[i];
            for (let k = 0; k < 3; k++) rgb[k] = Math.min(255, rgb[k] + colours[i][k] * f);
          });
          const k = 4 * (out + c);
          img.data[k] = rgb[0]; img.data[k + 1] = rgb[1]; img.data[k + 2] = rgb[2]; img.data[k + 3] = 255;
          continue;
        }
        if (shown.kind === "gray") { const g = Math.round(255 * grayLevel(v, gray.white, scale.log)); rgb = [g, g, g]; }
        else if (shown.kind === "div") rgb = divergingRGB(v / absMax);
        else rgb = divergingRGB(v / absMax);
        const k = 4 * (out + c);
        img.data[k] = rgb[0]; img.data[k + 1] = rgb[1]; img.data[k + 2] = rgb[2]; img.data[k + 3] = 255;
      }
    }
    const off = new OffscreenCanvas(nu, nv);
    off.getContext("2d")!.putImageData(img, 0, 0);
    canvas.width = Math.max(1, Math.round(size.w));
    canvas.height = Math.max(1, Math.round(size.h));
    const ctx = canvas.getContext("2d")!;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  });

  const toPx = (u: number, v: number): [number, number] =>
    sensor ? [((u + sensor.width / 2) / sensor.width) * size.w, ((sensor.height / 2 - v) / sensor.height) * size.h] : [0, 0];
  const tabs: [SensorTab, string][] = [["object", "with object"], ["reference", "reference"], ["difference", "difference"], ["motion", "motion"]];
  const legend = $derived(!shown ? "" : shown.kind === "gray"
    ? `${imaging?.object.imageModel === "ray tubes" ? "power per pixel from ray tubes" : "power per pixel from ray hits (no tubes)"}; ${gray.legend}`
    : shown.kind === "div" ? `with − reference, ±${absMax.toExponential(2)} W`
    : `mean shift per pixel, up to ${(absMax * 1e6).toPrecision(3)} µm`);
</script>

<div class="sv" class:big>
  <div class="tabs">
    {#if lines.length > 1}
      <select data-testid="sensor-line-select" value={line === "all" ? "all" : String(line)}
        onchange={(e) => { const v = (e.target as HTMLSelectElement).value; line = v === "all" ? "all" : Number(v); }}>
        {#each lines as l, i}<option value={String(i)}>{(l.lam * 1e9).toFixed(1)} nm</option>{/each}
        <option value="all">all lines</option>
      </select>
    {/if}
    {#each tabs as [k, label]}
      <button data-testid={`tab-${k}`} class:on={tab === k} onclick={() => (tab = k)}>{label}</button>
    {/each}
    <label class="scale" title="grey scale: log over 4 decades below the brightest pixel (else linear)">
      <input data-testid="scale-log" type="checkbox" bind:checked={scale.log} /> log</label>
    <label class="scale" title="with object and reference on one grey scale, to compare their brightness (else each image's own brightest pixel is white)">
      <input data-testid="scale-shared" type="checkbox" bind:checked={scale.shared} /> same scale</label>
    <label class="scale" title="draw where each ray hit the sensor (a spot diagram)">
      <input data-testid="hits-toggle" type="checkbox" bind:checked={showHits} /> hits</label>
    {#if big && tab === "motion"}
      <label class="scale">arrows ×<input type="range" min="0" max="2" step="0.1" value={Math.log10(arrowScale)}
        oninput={(e) => (arrowScale = 10 ** Number((e.target as HTMLInputElement).value))} /> {arrowScale.toFixed(0)}</label>
    {/if}
  </div>
  <div class="box" bind:this={wrap}>
    {#if !imaging || !sensor}
      <p class="muted">Run the scene to see the sensor image.</p>
    {:else if shown && shown.hint}
      <p class="muted">{shown.hint}</p>
    {:else}
      <div class="frame" style={`width:${size.w}px;height:${size.h}px`}>
        <canvas data-testid="sensor-image" data-sum={sum} data-abssum={absSum} bind:this={canvas}></canvas>
        {#if hitDots.length}
          <svg width={size.w} height={size.h}>
            {#each hitDots as h}
              {@const [x, y] = toPx(h.u, h.v)}
              <circle data-testid="hit-dot" cx={x} cy={y} r="1.5" fill={h.c} fill-opacity="0.8" />
            {/each}
          </svg>
        {/if}
        {#if tab === "motion" && imaging.motion}
          <svg width={size.w} height={size.h}>
            {#each imaging.motion.arrows as a}
              {@const [x0, y0] = toPx(a.u, a.v)}
              {@const [x1, y1] = toPx(a.u + a.du * arrowScale, a.v + a.dv * arrowScale)}
              <line data-testid="arrow" x1={x0} y1={y0} x2={x1} y2={y1} class="arrow" />
              <circle cx={x1} cy={y1} r="1.5" class="tip" />
            {/each}
          </svg>
        {/if}
      </div>
    {/if}
  </div>
  {#if lines.length > 1 && sensor}
    <div class="cents">
      {#each centroids as cn}
        <small style:color={rgbCss(cn.lam)}>λ {(cn.lam * 1e9).toFixed(1)} nm: {cn.c ? `(u, v) = (${(cn.c[0] * 1e3).toFixed(4)}, ${(cn.c[1] * 1e3).toFixed(4)}) mm` : "no ray on the sensor"}</small>
      {/each}
    </div>
  {/if}
  <small class="muted" data-testid="sensor-legend">{all ? "all lines, each in its colour (normalised per line)" : legend}{sensor ? ` · u (≈ x) × v (≈ y) = ${(sensor.width * 1e3).toPrecision(3)} × ${(sensor.height * 1e3).toPrecision(3)} mm` : ""}</small>
</div>

<style>
  .sv { display: flex; flex-direction: column; gap: 4px; height: 100%; min-width: 0; }
  .tabs { display: flex; gap: 3px; flex-wrap: wrap; align-items: center; }
  .tabs button { font-size: 11px; padding: 1px 5px; }
  .tabs .on { border-color: var(--accent); color: var(--accent); }
  .box { flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; }
  .frame { position: relative; background: #000; }
  canvas, svg { position: absolute; inset: 0; }
  .arrow { stroke: #1e88e5; stroke-width: 1.2; }
  .tip { fill: #1e88e5; }
  .scale { font-size: 11px; display: flex; gap: 4px; align-items: center; }
  .cents { display: flex; flex-direction: column; font-size: 11px; }
</style>
